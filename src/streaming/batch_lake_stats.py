"""Spark Batch Gold Aggregation Job (`bronze/incidents` -> `gold/daily_stats`)."""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.streaming.schemas import LAKE_BASE_URI, LOCAL_LAKE_DIR


def _run_gold_with_pyspark(bronze_path: str, gold_path: str, dt_str: str) -> Dict[str, Any]:
    from pyspark.sql import SparkSession  # type: ignore
    from pyspark.sql import functions as F  # type: ignore

    spark = (
        SparkSession.builder.appName("SE363-CCTV-Batch-Gold-Stats")
        .master("local[2]")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        df = spark.read.parquet(bronze_path)
        if df.isEmpty():
            return {"engine": "pyspark", "dt": dt_str, "rows": 0, "gold_path": gold_path}
        agg = (
            df.groupBy("camera_id", "location_name", "collision_type")
            .agg(
                F.count("*").alias("incident_count"),
                F.round(F.avg("stage2_prob"), 4).alias("avg_stage2_prob"),
                F.round(F.avg("roi_area_ratio"), 5).alias("avg_roi_area_ratio"),
                F.sum(F.when(F.col("stage2_prob") >= 0.78, 1).otherwise(0)).alias("severe_count"),
                F.sum(
                    F.when(
                        (F.col("roi_area_ratio") < 0.01) | (F.col("stage2_prob").between(0.40, 0.65)),
                        1,
                    ).otherwise(0)
                ).alias("review_count"),
            )
            .withColumn("dt", F.lit(dt_str))
        )
        agg.coalesce(1).write.mode("overwrite").parquet(gold_path)
        return {"engine": "pyspark", "dt": dt_str, "rows": int(agg.count()), "gold_path": gold_path}
    finally:
        spark.stop()


def _run_gold_python_fallback(silver_jsonl: Path, gold_dir: Path, dt_str: str) -> Dict[str, Any]:
    """Fallback daily Gold aggregation when PySpark/Bronze Parquet is unavailable locally."""
    gold_dir.mkdir(parents=True, exist_ok=True)
    groups: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    if silver_jsonl.is_file():
        for line in silver_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            key = (
                str(item.get("camera_id") or "CAM_CCTV"),
                str(item.get("location_name") or ""),
                str(item.get("collision_type") or "unknown"),
            )
            groups[key].append(item)

    summary_rows: List[Dict[str, Any]] = []
    for (cam_id, loc, col_type), items in sorted(groups.items()):
        n = len(items)
        summary_rows.append(
            {
                "dt": dt_str,
                "camera_id": cam_id,
                "location_name": loc,
                "collision_type": col_type,
                "incident_count": n,
                "avg_stage2_prob": round(sum(float(i.get("stage2_prob") or 0.0) for i in items) / max(1, n), 4),
                "avg_roi_area_ratio": round(sum(float(i.get("roi_area_ratio") or 0.0) for i in items) / max(1, n), 5),
                "severe_count": sum(1 for i in items if str(i.get("severity") or "") == "nặng"),
                "review_count": sum(1 for i in items if bool(i.get("needs_review"))),
            }
        )

    out_json = gold_dir / "daily_stats.json"
    out_json.write_text(json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"engine": "python_fallback", "dt": dt_str, "rows": len(summary_rows), "gold_path": str(out_json)}


def run_gold_aggregation(
    dt_str: Optional[str] = None,
    lake_base_uri: str = LAKE_BASE_URI,
    local_lake_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    dt = dt_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    base = lake_base_uri.rstrip("/")
    bronze_part = f"{base}/bronze/incidents/dt={dt}"
    gold_part = f"{base}/gold/daily_stats/dt={dt}"

    is_local_path = not base.startswith(("hdfs://", "s3a://", "gs://"))
    bronze_exists = (not is_local_path) or Path(bronze_part).exists()

    if bronze_exists:
        try:
            return _run_gold_with_pyspark(bronze_part, gold_part, dt)
        except Exception:
            pass

    local_root = Path(local_lake_dir) if local_lake_dir else LOCAL_LAKE_DIR
    silver_file = local_root / "silver" / "reports" / f"dt={dt}" / "reports.jsonl"
    gold_dir = local_root / "gold" / "daily_stats" / f"dt={dt}"
    return _run_gold_python_fallback(silver_file, gold_dir, dt)


def main() -> None:
    parser = argparse.ArgumentParser(description="SE363 Spark Batch Gold Daily Stats Aggregation")
    parser.add_argument("--dt", default="", help="Partition date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--lake-base-uri", default=LAKE_BASE_URI)
    args = parser.parse_args()
    res = run_gold_aggregation(dt_str=args.dt or None, lake_base_uri=args.lake_base_uri)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
