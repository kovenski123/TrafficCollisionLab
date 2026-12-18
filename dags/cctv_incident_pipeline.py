"""Apache Airflow 3 DAGs for Real-Time CCTV Incident Streaming & Lakehouse Orchestration:
  1. incident_replay        (manual): trigger Edge CCTV Ingestion on sample/RTSP source -> Kafka `incidents.facts`
  2. incident_daily_metrics (@daily): compute SLA latency percentiles, VLM ratio & hard-example review CSV
  3. lake_export_daily      (@daily): export PostgreSQL final reports -> HDFS Silver (WebHDFS) + Spark Batch Gold
"""

from __future__ import annotations

import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from airflow import DAG  # type: ignore
    from airflow.operators.python import PythonOperator  # type: ignore
except ImportError:
    # Lightweight stub so syntax/unit tests run cleanly outside an Airflow runtime
    class DAG:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.dag_id = kwargs.get("dag_id", args[0] if args else "")

        def __enter__(self) -> "DAG":
            return self

        def __exit__(self, *args: Any) -> None:
            pass

    class PythonOperator:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.task_id = kwargs.get("task_id", "")

        def __rshift__(self, other: Any) -> Any:
            return other


def task_replay_cctv_incidents(
    source: Optional[str] = None,
    camera_id: str = "CAM_CCTV_REPLAY",
    dry_run: bool = False,
    max_seconds: float = 15.0,
    **_ctx: Any,
) -> Dict[str, Any]:
    """DAG 1 task: run Edge CCTV Ingestion Service on a configured sample clip / RTSP feed."""
    from src.streaming.edge_cctv_ingestion import EdgeCCTVIngestionWorker

    target_src = source or os.environ.get("CCTV_REPLAY_SOURCE", "samples/real_videos/c_fIpDR79Wo_00.mp4")
    worker = EdgeCCTVIngestionWorker(dry_run=dry_run)
    emitted = worker.run_source(
        source=target_src,
        camera_id=camera_id,
        location_name=f"Airflow Replay ({camera_id})",
        replay_paced=False,
        max_seconds=max_seconds,
    )
    return {"source": target_src, "emitted": len(emitted), "stats": worker.stats}


def task_compute_daily_metrics(
    dsn: Optional[str] = None,
    sqlite_path: Optional[Path] = None,
    local_lake_dir: Optional[Path] = None,
    dt_str: Optional[str] = None,
    **_ctx: Any,
) -> Dict[str, Any]:
    """DAG 2 task: compute daily SLA latency summary & export `needs_review=True` hard examples CSV."""
    from src.streaming.postgres_store import IncidentStore
    from src.streaming.schemas import LOCAL_LAKE_DIR

    dt = dt_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    store = IncidentStore(dsn=dsn, sqlite_path=sqlite_path)
    store.ensure_schema()

    summary = store.compute_latency_summary()
    review_rows = store.list_reports(limit=500, needs_review_only=True)

    lake_root = Path(local_lake_dir) if local_lake_dir else LOCAL_LAKE_DIR
    csv_path = lake_root / "review_queues" / f"hard_examples_{dt}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "incident_id",
        "event_ts",
        "camera_id",
        "collision_type",
        "severity",
        "stage2_prob",
        "roi_area_ratio",
        "vlm_source",
        "review_reasons_json",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in review_rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    store.log_batch(
        job_name="airflow_incident_daily_metrics",
        batch_id=dt,
        record_count=summary["total_reports"],
        duration_ms=0.0,
        metadata={**summary, "review_queue_count": len(review_rows), "review_csv": str(csv_path)},
    )
    return {"dt": dt, "summary": summary, "review_count": len(review_rows), "review_csv": str(csv_path)}


def task_export_silver_and_gold(
    dsn: Optional[str] = None,
    sqlite_path: Optional[Path] = None,
    local_lake_dir: Optional[Path] = None,
    webhdfs_url: Optional[str] = None,
    dt_str: Optional[str] = None,
    **_ctx: Any,
) -> Dict[str, Any]:
    """DAG 3 task: export PostgreSQL completed reports -> HDFS Silver (WebHDFS) + Spark Batch Gold."""
    from src.streaming.batch_lake_stats import run_gold_aggregation
    from src.streaming.lakehouse import export_silver_reports_jsonl
    from src.streaming.postgres_store import IncidentStore
    from src.streaming.schemas import LAKE_BASE_URI

    dt = dt_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    store = IncidentStore(dsn=dsn, sqlite_path=sqlite_path)
    store.ensure_schema()

    completed = store.list_completed_reports_for_date(dt)
    silver_res = export_silver_reports_jsonl(
        reports=completed,
        dt_str=dt,
        local_lake_dir=local_lake_dir,
        webhdfs_url=webhdfs_url,
    )
    gold_res = run_gold_aggregation(
        dt_str=dt,
        lake_base_uri=str(local_lake_dir) if local_lake_dir else LAKE_BASE_URI,
        local_lake_dir=local_lake_dir,
    )
    store.log_batch(
        job_name="airflow_lake_export_daily",
        batch_id=dt,
        record_count=len(completed),
        duration_ms=0.0,
        metadata={"silver": silver_res, "gold": gold_res},
    )
    return {"dt": dt, "silver": silver_res, "gold": gold_res}


_DEFAULT_ARGS = {
    "owner": "se363-cctv-streaming",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=3),
}

with DAG(
    dag_id="incident_replay",
    default_args=_DEFAULT_ARGS,
    description="Manual replay of CCTV incidents via Edge Ingestion Service into Kafka incidents.facts",
    schedule=None,
    start_date=datetime(2026, 9, 1),
    catchup=False,
    tags=["se363", "cctv", "streaming", "replay"],
) as dag_incident_replay:
    PythonOperator(
        task_id="replay_cctv_to_kafka",
        python_callable=task_replay_cctv_incidents,
    )

with DAG(
    dag_id="incident_daily_metrics",
    default_args=_DEFAULT_ARGS,
    description="Daily SLA latency percentiles, VLM fallback ratio & hard-example review queue export",
    schedule="@daily",
    start_date=datetime(2026, 9, 1),
    catchup=False,
    tags=["se363", "cctv", "metrics"],
) as dag_daily_metrics:
    PythonOperator(
        task_id="compute_daily_metrics",
        python_callable=task_compute_daily_metrics,
    )

with DAG(
    dag_id="lake_export_daily",
    default_args=_DEFAULT_ARGS,
    description="Export PostgreSQL completed CCTV reports to HDFS Silver via WebHDFS and aggregate Gold stats",
    schedule="@daily",
    start_date=datetime(2026, 9, 1),
    catchup=False,
    tags=["se363", "cctv", "hdfs", "lakehouse"],
) as dag_lake_export:
    PythonOperator(
        task_id="export_silver_and_gold",
        python_callable=task_export_silver_and_gold,
    )
