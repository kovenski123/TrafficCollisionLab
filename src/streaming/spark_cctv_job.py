"""PySpark Structured Streaming job for CCTV incidents:
Kafka `incidents.facts` -> (1) 5m Window Stats, (2) Embedded AI + 2-Stage Alert & Async Ollama VLM, (3) HDFS Bronze Parquet.
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.streaming.embedded_ai import score_cctv_incident_embedded
from src.streaming.ollama_vlm_client import OllamaVLMClient
from src.streaming.postgres_store import IncidentStore
from src.streaming.schemas import (
    KAFKA_BOOTSTRAP_SERVERS,
    LAKE_BASE_URI,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_URL,
    POSTGRES_DSN,
    STREAMING_RUNTIME_DIR,
    TOPIC_INCIDENT_FACTS,
    VLM_MODE,
)


def ensure_kafka_topic(
    bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
    topic: str = TOPIC_INCIDENT_FACTS,
    partitions: int = 3,
) -> bool:
    """Create Kafka topic before Spark starts reading if confluent_kafka is available."""
    try:
        from confluent_kafka.admin import AdminClient, NewTopic  # type: ignore

        admin = AdminClient({"bootstrap.servers": bootstrap_servers})
        meta = admin.list_topics(timeout=5.0)
        if topic in meta.topics:
            return True
        fs = admin.create_topics([NewTopic(topic, num_partitions=int(partitions), replication_factor=1)])
        for fut in fs.values():
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        return True
    except Exception:
        return False


class VLMBackgroundQueue:
    """
    Bounded async worker queue so Spark `foreachBatch` writes immediate deterministic alerts
    (`stage='alert'`) in <2s without blocking on 12-15s Ollama VLM inference.
    """

    def __init__(
        self,
        store: IncidentStore,
        vlm_client: OllamaVLMClient,
        max_workers: int = 2,
    ) -> None:
        self.store = store
        self.vlm_client = vlm_client
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="vlm-worker")
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._futures: List[Future] = []

    def _run_one(self, incident_id: str, enriched_facts: Dict[str, Any]) -> Dict[str, Any]:
        try:
            res = self.vlm_client.generate_validated_report(enriched_facts)
            self.store.finalize_report(incident_id, res, final_written_ms=int(time.time() * 1000.0))
            return res
        finally:
            with self._lock:
                self._in_flight.discard(incident_id)

    def submit(self, fact: Dict[str, Any], embedded: Dict[str, Any]) -> Optional[Future]:
        incident_id = str(fact["incident_id"])
        with self._lock:
            if incident_id in self._in_flight:
                return None
            self._in_flight.add(incident_id)

        merged = dict(fact)
        merged["camera_type"] = embedded.get("camera_type_pred", fact.get("camera_type", "cctv"))
        merged["severity"] = embedded.get("severity", "trung bình")
        merged["needs_review"] = embedded.get("needs_review", False)
        merged["review_reasons"] = embedded.get("review_reasons", [])

        fut = self._executor.submit(self._run_one, incident_id, merged)
        with self._lock:
            self._futures = [f for f in self._futures if not f.done()]
            self._futures.append(fut)
        return fut

    def wait_all(self, timeout: Optional[float] = 30.0) -> None:
        with self._lock:
            pending = list(self._futures)
        for fut in pending:
            fut.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)


def process_incident_microbatch(
    records: List[Dict[str, Any]],
    store: IncidentStore,
    vlm_queue: Optional[VLMBackgroundQueue],
    batch_id: int,
) -> Dict[str, Any]:
    """
    Core two-stage micro-batch handler (unit-testable without JVM):
      Stage 1: Embedded AI enrichment + immediate idempotent `stage='alert'` write to PostgreSQL.
      Stage 2: Non-blocking enqueue to Ollama VLM + validator background worker (`stage='final'`).
    """
    t0 = time.perf_counter()
    processed = 0
    for rec in records:
        if not rec or not rec.get("incident_id"):
            continue
        embedded = score_cctv_incident_embedded(rec)
        store.upsert_alert(rec, embedded, alert_written_ms=int(time.time() * 1000.0))
        if vlm_queue is not None:
            vlm_queue.submit(rec, embedded)
        processed += 1

    dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    store.log_batch(
        job_name="spark_cctv_alerts",
        batch_id=str(batch_id),
        record_count=processed,
        duration_ms=dur_ms,
    )
    return {"batch_id": batch_id, "processed": processed, "duration_ms": dur_ms}


def resolve_spark_kafka_package() -> str:
    try:
        import pyspark  # type: ignore

        ver = pyspark.__version__.split("+")[0]
        major = int(ver.split(".")[0])
        scala_ver = "2.13" if major >= 4 else "2.12"
        return f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{ver}"
    except Exception:
        return "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3"


def run_spark_cctv_streaming(
    bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
    topic: str = TOPIC_INCIDENT_FACTS,
    postgres_dsn: str = POSTGRES_DSN,
    lake_base_uri: str = LAKE_BASE_URI,
    ollama_url: str = OLLAMA_URL,
    ollama_model: str = OLLAMA_MODEL,
    vlm_mode: str = VLM_MODE,
    max_offsets_per_trigger: int = 50,
) -> None:
    """Start 3 concurrent Spark Structured Streaming queries for CCTV incidents."""
    from pyspark.sql import SparkSession  # type: ignore
    from pyspark.sql import functions as F  # type: ignore
    from pyspark.sql.types import (  # type: ignore
        ArrayType,
        BooleanType,
        DoubleType,
        IntegerType,
        LongType,
        MapType,
        StringType,
        StructField,
        StructType,
    )

    ensure_kafka_topic(bootstrap_servers, topic=topic, partitions=3)
    store = IncidentStore(dsn=postgres_dsn)
    store.ensure_schema()

    vlm_client = OllamaVLMClient(
        base_url=ollama_url,
        model=ollama_model,
        num_ctx=OLLAMA_NUM_CTX,
        mode=vlm_mode,
    )
    vlm_queue = VLMBackgroundQueue(store=store, vlm_client=vlm_client, max_workers=2)

    checkpoint_root = STREAMING_RUNTIME_DIR / "spark_checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName("SE363-CCTV-Incident-Streaming")
        .master(os.environ.get("SPARK_MASTER", "local[2]"))
        .config("spark.jars.packages", resolve_spark_kafka_package())
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    fact_schema = StructType(
        [
            StructField("incident_id", StringType(), True),
            StructField("event_ts", StringType(), True),
            StructField("ingest_ms", LongType(), True),
            StructField("camera_id", StringType(), True),
            StructField("location_name", StringType(), True),
            StructField("camera_type", StringType(), True),
            StructField("source_uri", StringType(), True),
            StructField("impact_time_s", DoubleType(), True),
            StructField("event_stage", StringType(), True),
            StructField("collision_type", StringType(), True),
            StructField("collision_type_vi", StringType(), True),
            StructField("involved_vehicles", StringType(), True),
            StructField("involved_track_ids", ArrayType(IntegerType()), True),
            StructField("bbox_roi", ArrayType(IntegerType()), True),
            StructField("bbox_norm", ArrayType(DoubleType()), True),
            StructField("roi_area_ratio", DoubleType(), True),
            StructField("kinematic_score", DoubleType(), True),
            StructField("stage2_prob", DoubleType(), True),
            StructField("calibrated_confidence", DoubleType(), True),
            StructField("motion_energy", DoubleType(), True),
            StructField("bg_global_flow_median", DoubleType(), True),
            StructField("fps_source", DoubleType(), True),
            StructField("edge_latency_ms", DoubleType(), True),
            StructField("post_impact_state", StringType(), True),
            StructField("evidence_frames", MapType(StringType(), StringType()), True),
            StructField("privacy_masked", BooleanType(), True),
            StructField("trigger_reason", StringType(), True),
        ]
    )

    raw_kafka = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("maxOffsetsPerTrigger", str(max_offsets_per_trigger))
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        raw_kafka.select(F.from_json(F.col("value").cast("string"), fact_schema).alias("f"))
        .select("f.*")
        .withColumn("event_ts_ts", F.to_timestamp("event_ts"))
        .filter(F.col("incident_id").isNotNull() & F.col("event_ts_ts").isNotNull())
    )

    # Query 1: 5-minute Event-Time Window + 10-minute Watermark -> PostgreSQL window_stats
    windowed = (
        parsed.withWatermark("event_ts_ts", "10 minutes")
        .groupBy(
            F.window("event_ts_ts", "5 minutes"),
            F.col("camera_id"),
            F.col("location_name"),
        )
        .agg(
            F.count("*").alias("incident_count"),
            F.sum(F.when(F.col("stage2_prob") >= 0.78, 1).otherwise(0)).alias("severe_count"),
            F.sum(
                F.when(
                    (F.col("roi_area_ratio") < 0.01) | (F.col("stage2_prob").between(0.40, 0.65)),
                    1,
                ).otherwise(0)
            ).alias("review_count"),
            F.round(F.avg("stage2_prob"), 4).alias("avg_stage2_prob"),
            F.round(F.avg("roi_area_ratio"), 5).alias("avg_roi_area_ratio"),
        )
        .select(
            F.date_format(F.col("window.start"), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("window_start"),
            F.date_format(F.col("window.end"), "yyyy-MM-dd'T'HH:mm:ss'Z'").alias("window_end"),
            "camera_id",
            "location_name",
            "incident_count",
            "severe_count",
            "review_count",
            "avg_stage2_prob",
            "avg_roi_area_ratio",
        )
    )

    def _write_windows(batch_df: Any, batch_id: int) -> None:
        if batch_df.isEmpty():
            return
        for row in batch_df.collect():
            store.upsert_window_stat(row.asDict(recursive=True))

    q_windows = (
        windowed.writeStream.outputMode("update")
        .foreachBatch(_write_windows)
        .option("checkpointLocation", str(checkpoint_root / "window_stats"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    # Query 2: Two-stage Alert + Embedded AI + Async VLM queue
    def _write_alerts(batch_df: Any, batch_id: int) -> None:
        if batch_df.isEmpty():
            return
        rows = [r.asDict(recursive=True) for r in batch_df.drop("event_ts_ts").collect()]
        process_incident_microbatch(rows, store=store, vlm_queue=vlm_queue, batch_id=batch_id)

    q_alerts = (
        parsed.writeStream.outputMode("append")
        .foreachBatch(_write_alerts)
        .option("checkpointLocation", str(checkpoint_root / "alerts"))
        .trigger(processingTime="2 seconds")
        .start()
    )

    # Query 3: Raw Bronze Parquet Data Lake (HDFS or local lake URI)
    bronze_df = parsed.withColumn("dt", F.date_format("event_ts_ts", "yyyy-MM-dd")).drop("event_ts_ts")
    bronze_path = f"{lake_base_uri.rstrip('/')}/bronze/incidents"
    q_bronze = (
        bronze_df.writeStream.format("parquet")
        .outputMode("append")
        .partitionBy("dt")
        .option("path", bronze_path)
        .option("checkpointLocation", str(checkpoint_root / "bronze"))
        .trigger(processingTime="10 seconds")
        .start()
    )

    print(f"[SparkCCTV] Started 3 streaming queries from topic='{topic}' -> Postgres + Bronze({bronze_path})")

    def _shutdown(_sig: int, _frame: Any) -> None:
        for q in (q_windows, q_alerts, q_bronze):
            try:
                q.stop()
            except Exception:
                pass
        vlm_queue.shutdown(wait=False)
        spark.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    spark.streams.awaitAnyTermination()


def main() -> None:
    parser = argparse.ArgumentParser(description="SE363 Spark Structured Streaming CCTV Incident Job")
    parser.add_argument("--bootstrap-servers", default=KAFKA_BOOTSTRAP_SERVERS)
    parser.add_argument("--topic", default=TOPIC_INCIDENT_FACTS)
    parser.add_argument("--postgres-dsn", default=POSTGRES_DSN)
    parser.add_argument("--lake-base-uri", default=LAKE_BASE_URI)
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--ollama-model", default=OLLAMA_MODEL)
    parser.add_argument("--vlm-mode", default=VLM_MODE)
    args = parser.parse_args()
    run_spark_cctv_streaming(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        postgres_dsn=args.postgres_dsn,
        lake_base_uri=args.lake_base_uri,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        vlm_mode=args.vlm_mode,
    )


if __name__ == "__main__":
    main()
