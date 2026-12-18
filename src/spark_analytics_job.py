"""PySpark Structured Streaming job: Kafka -> Watermarked Sliding Windows -> Apache Parquet Lakehouse."""

from __future__ import annotations

import argparse
import os
import signal
import sys
from pathlib import Path
from typing import Any

from src.config import (
    ALERTS_PARQUET,
    BASE_DIR,
    KAFKA_BOOTSTRAP_SERVERS,
    SPARK_CHECKPOINT_DIR,
    TELEMETRY_RAW_PARQUET,
    TOPIC_ALERTS,
    TOPIC_TELEMETRY,
    WINDOWED_KPIS_PARQUET,
    ensure_directories,
)


def resolve_spark_kafka_package() -> str:
    """Resolve matching spark-sql-kafka Maven artifact for Spark 4.x (Scala 2.13) or 3.x (Scala 2.12)."""
    try:
        import pyspark  # type: ignore

        ver = pyspark.__version__.split("+")[0]
        major = int(ver.split(".")[0])
        scala_ver = "2.13" if major >= 4 else "2.12"
        return f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{ver}"
    except Exception:
        return "org.apache.spark:spark-sql-kafka-0-10_2.13:4.1.1"


def build_spark_session(app_name: str = "SmartCityTrafficAccidentBigData") -> Any:
    """Create a lightweight local SparkSession configured for Kafka Structured Streaming."""
    from pyspark.sql import SparkSession  # type: ignore

    # Ensure JAVA_HOME is set cleanly on Colab from whichever Java is installed
    if "JAVA_HOME" not in os.environ or not Path(os.environ["JAVA_HOME"]).exists():
        import shutil

        java_bin = shutil.which("java")
        if java_bin:
            os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)
        else:
            for candidate in (
                "/usr/lib/jvm/java-17-openjdk-amd64",
                "/usr/lib/jvm/java-11-openjdk-amd64",
            ):
                if Path(candidate).exists():
                    os.environ["JAVA_HOME"] = candidate
                    break

    os.environ.setdefault("PYTHONPATH", str(BASE_DIR))
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    return (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.jars.packages", resolve_spark_kafka_package())
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.executorEnv.PYTHONPATH", str(BASE_DIR))
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def run_streaming_analytics(bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS) -> None:
    """Start 3 concurrent Structured Streaming queries writing live Apache Parquet tables."""
    from pyspark.sql import functions as F  # type: ignore
    from pyspark.sql.types import (  # type: ignore
        ArrayType,
        BooleanType,
        DoubleType,
        IntegerType,
        StringType,
        StructField,
        StructType,
    )

    ensure_directories()
    spark = build_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    telemetry_schema = StructType(
        [
            StructField("event_time", StringType(), True),
            StructField("camera_id", StringType(), True),
            StructField("location_name", StringType(), True),
            StructField("frame_idx", IntegerType(), True),
            StructField("fps_processing", DoubleType(), True),
            StructField("vehicle_count", IntegerType(), True),
            StructField("car_count", IntegerType(), True),
            StructField("motorcycle_count", IntegerType(), True),
            StructField("heavy_vehicle_count", IntegerType(), True),
            StructField("avg_speed_px_s", DoubleType(), True),
            StructField("min_ttc_sec", DoubleType(), True),
            StructField("max_iou_overlap", DoubleType(), True),
            StructField("kinematic_anomaly_score", DoubleType(), True),
            StructField("verifier_triggered", BooleanType(), True),
            StructField("crash_probability", DoubleType(), True),
            StructField("congestion_level", StringType(), True),
        ]
    )

    alerts_schema = StructType(
        [
            StructField("alert_id", StringType(), True),
            StructField("event_time", StringType(), True),
            StructField("camera_id", StringType(), True),
            StructField("location_name", StringType(), True),
            StructField("severity", StringType(), True),
            StructField("crash_probability", DoubleType(), True),
            StructField("kinematic_score", DoubleType(), True),
            StructField("trigger_reason", StringType(), True),
            StructField("involved_track_ids", ArrayType(IntegerType()), True),
            StructField("bbox_roi", ArrayType(IntegerType()), True),
            StructField("snapshot_path", StringType(), True),
            StructField("video_clip_path", StringType(), True),
            StructField("detection_latency_ms", DoubleType(), True),
            StructField("vlm_caption", StringType(), True),
            StructField("involved_vehicles", StringType(), True),
            StructField("collision_type", StringType(), True),
            StructField("incident_report_json", StringType(), True),
        ]
    )

    # 1) Telemetry Kafka source
    raw_tel = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", TOPIC_TELEMETRY)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_tel = (
        raw_tel.select(F.from_json(F.col("value").cast("string"), telemetry_schema).alias("d"))
        .select("d.*")
        .withColumn("event_ts", F.to_timestamp("event_time"))
        .filter(F.col("event_ts").isNotNull())
    )

    # Sink 1: Stateless raw telemetry Parquet (appears within 5 seconds)
    q_raw = (
        parsed_tel.writeStream.format("parquet")
        .outputMode("append")
        .option("path", str(TELEMETRY_RAW_PARQUET))
        .option("checkpointLocation", str(SPARK_CHECKPOINT_DIR / "telemetry_raw"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    # Sink 2: Stateful Watermarked Sliding Window KPIs (foreachBatch + update mode -> zero 90s stall!)
    windowed_df = (
        parsed_tel.withWatermark("event_ts", "30 seconds")
        .groupBy(
            F.window("event_ts", "60 seconds", "15 seconds"),
            F.col("camera_id"),
            F.col("location_name"),
        )
        .agg(
            F.count("*").alias("frame_samples"),
            F.round(F.avg("vehicle_count"), 2).alias("avg_vehicles"),
            F.max("vehicle_count").alias("max_vehicles"),
            F.round(F.avg("motorcycle_count"), 2).alias("avg_motorcycles"),
            F.round(F.avg("car_count"), 2).alias("avg_cars"),
            F.round(F.avg("avg_speed_px_s"), 2).alias("avg_speed_px_s"),
            F.round(F.max("kinematic_anomaly_score"), 4).alias("max_anomaly_score"),
            F.round(F.max("crash_probability"), 4).alias("max_crash_prob"),
            F.sum(F.when(F.col("verifier_triggered"), 1).otherwise(0)).alias("verifier_trigger_count"),
        )
        .select(
            F.col("window.start").alias("window_start"),
            F.col("window.end").alias("window_end"),
            "camera_id",
            "location_name",
            "frame_samples",
            "avg_vehicles",
            "max_vehicles",
            "avg_motorcycles",
            "avg_cars",
            "avg_speed_px_s",
            "max_anomaly_score",
            "max_crash_prob",
            "verifier_trigger_count",
        )
    )

    def _write_windowed_batch(batch_df: Any, batch_id: int) -> None:
        if batch_df.isEmpty():
            return
        batch_out = WINDOWED_KPIS_PARQUET / f"batch_{batch_id:06d}"
        batch_df.coalesce(1).write.mode("overwrite").parquet(str(batch_out))

    q_win = (
        windowed_df.writeStream.outputMode("update")
        .foreachBatch(_write_windowed_batch)
        .option("checkpointLocation", str(SPARK_CHECKPOINT_DIR / "telemetry_windowed"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    # Sink 3: Verified accident alerts Parquet
    raw_alerts = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", TOPIC_ALERTS)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_alerts = (
        raw_alerts.select(F.from_json(F.col("value").cast("string"), alerts_schema).alias("a"))
        .select("a.*")
        .withColumn("event_ts", F.to_timestamp("event_time"))
        .filter(F.col("alert_id").isNotNull())
    )

    q_alerts = (
        parsed_alerts.writeStream.format("parquet")
        .outputMode("append")
        .option("path", str(ALERTS_PARQUET))
        .option("checkpointLocation", str(SPARK_CHECKPOINT_DIR / "alerts"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    print("[SparkStreaming] Started 3 Structured Streaming queries -> Parquet Data Lake:")
    print(f"  - Raw Telemetry : {TELEMETRY_RAW_PARQUET}")
    print(f"  - Windowed KPIs : {WINDOWED_KPIS_PARQUET}")
    print(f"  - Alerts        : {ALERTS_PARQUET}")

    def _shutdown(_sig: int, _frame: Any) -> None:
        for q in (q_raw, q_win, q_alerts):
            try:
                q.stop()
            except Exception:
                pass
        spark.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    spark.streams.awaitAnyTermination()


def main() -> None:
    parser = argparse.ArgumentParser(description="PySpark Structured Streaming Traffic Analytics")
    parser.add_argument("--bootstrap-servers", default=KAFKA_BOOTSTRAP_SERVERS)
    args = parser.parse_args()
    run_streaming_analytics(bootstrap_servers=args.bootstrap_servers)


if __name__ == "__main__":
    main()
