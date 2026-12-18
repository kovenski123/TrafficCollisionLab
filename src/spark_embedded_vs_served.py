"""SE363 Slide 7 & 8 Benchmark: Embedded AI (Spark Arrow Pandas UDF) vs. Served AI (Spark -> FastAPI)."""

import base64
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Union

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover
    pd = None  # type: ignore

from src.config import BASE_DIR, DEFAULT_VERIFIER_CKPT, RUNTIME_DIR, ensure_directories, utc_now_iso

BENCHMARK_JSON_PATH = RUNTIME_DIR / "se363_serving_benchmark.json"


def _make_sample_clip_b64(num_frames: int = 8) -> List[str]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    out: List[str] = []
    for i in range(num_frames):
        img = np.full((112, 112, 3), 45, dtype=np.uint8)
        x = min(44, 10 + i * 6)
        cv2.rectangle(img, (x, 42), (x + 24, 62), (40, 190, 250), -1)
        cv2.rectangle(img, (max(48, 86 - i * 5), 46), (max(72, 110 - i * 5), 66), (40, 80, 250), -1)
        _, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        out.append(base64.b64encode(buf.tobytes()).decode("ascii"))
    return out


def _build_embedded_udf(ckpt_str: str, base_dir_str: str) -> Any:
    """Create a Spark Arrow Pandas UDF whose closure captures only plain strings."""
    from pyspark.sql import functions as F  # type: ignore
    from pyspark.sql.types import DoubleType  # type: ignore

    @F.pandas_udf(DoubleType())
    def embedded_crash_udf(kin_s: pd.Series, frames_s: pd.Series) -> pd.Series:
        import base64 as _b64
        import json as _json
        import sys as _sys
        import cv2 as _cv2
        import numpy as _np
        import pandas as _pd

        if base_dir_str not in _sys.path:
            _sys.path.insert(0, base_dir_str)
        from src.crash_verifier import SpatioTemporalCrashVerifier

        if not hasattr(embedded_crash_udf, "_verifier"):
            embedded_crash_udf._verifier = SpatioTemporalCrashVerifier(checkpoint_path=ckpt_str)
        verifier = embedded_crash_udf._verifier

        out_probs = []
        for kin_val, f_json in zip(kin_s.tolist(), frames_s.tolist()):
            frames = []
            for b in _json.loads(f_json):
                arr = _np.frombuffer(_b64.b64decode(b), dtype=_np.uint8)
                img = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
                if img is not None:
                    frames.append(img)
            res = verifier.verify(frames_bgr=frames, roi_xyxy=None, kinematic_score=float(kin_val))
            out_probs.append(float(res["crash_probability"]))
        return _pd.Series(out_probs, dtype="float64")

    return embedded_crash_udf


def _build_served_udf(served_api_url: str) -> Any:
    """Create a Spark Arrow Pandas UDF calling the dedicated FastAPI GPU microservice."""
    from pyspark.sql import functions as F  # type: ignore
    from pyspark.sql.types import DoubleType  # type: ignore

    @F.pandas_udf(DoubleType())
    def served_crash_udf(cam_s: pd.Series, kin_s: pd.Series, frames_s: pd.Series) -> pd.Series:
        import json as _json
        import pandas as _pd
        import requests as _req

        session = _req.Session()
        out_probs = []
        for cid, kin_val, f_json in zip(cam_s.tolist(), kin_s.tolist(), frames_s.tolist()):
            try:
                r = session.post(
                    served_api_url,
                    json={
                        "camera_id": str(cid),
                        "kinematic_score": float(kin_val),
                        "frames_b64": _json.loads(f_json),
                    },
                    timeout=10.0,
                )
                r.raise_for_status()
                out_probs.append(float(r.json().get("crash_probability", 0.0)))
            except Exception:
                out_probs.append(-1.0)
        return _pd.Series(out_probs, dtype="float64")

    return served_crash_udf


def run_embedded_vs_served_benchmark(
    num_clips: int = 24,
    served_api_url: str = "http://127.0.0.1:8000/v1/verify_clip",
    checkpoint_path: Union[str, Path] = DEFAULT_VERIFIER_CKPT,
) -> Dict[str, Any]:
    """
    Compare the two primary SE363 AI-on-Big-Data deployment architectures:
      1. Embedded AI: PySpark Arrow-vectorized `@pandas_udf` with `spark.python.worker.reuse=true`
         (exact pattern from SE363 Slide 7 - Deep Learning on Spark).
      2. Served AI: PySpark `@pandas_udf` calling dedicated FastAPI GPU microservice over HTTP.
    """
    from pyspark.sql import SparkSession  # type: ignore

    ensure_directories()
    if "JAVA_HOME" not in os.environ or not Path(os.environ["JAVA_HOME"]).exists():
        java_bin = shutil.which("java")
        if java_bin:
            os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)

    base_dir_str = str(BASE_DIR)
    os.environ["PYTHONPATH"] = base_dir_str
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    spark = (
        SparkSession.builder.appName("SE363-Embedded-vs-Served-AI-Benchmark")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "8")
        .config("spark.python.worker.reuse", "true")
        .config("spark.executorEnv.PYTHONPATH", base_dir_str)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    df = None
    try:
        sample_b64 = json.dumps(_make_sample_clip_b64(num_frames=8))
        rows = [
            (f"CLIP_{i:03d}", f"CAM_GOV_0{(i % 4) + 1}", 0.55 + (i % 4) * 0.1, sample_b64)
            for i in range(num_clips)
        ]
        df = spark.createDataFrame(rows, ["clip_id", "camera_id", "kinematic_score", "frames_json"]).repartition(2).cache()
        df.count()  # Materialize cache before timing

        ckpt_str = str(checkpoint_path)

        # Architecture 1: Embedded AI (Model cached once inside Spark worker)
        embedded_crash_udf = _build_embedded_udf(ckpt_str=ckpt_str, base_dir_str=base_dir_str)
        t0 = time.perf_counter()
        emb_res = df.withColumn("crash_prob", embedded_crash_udf("kinematic_score", "frames_json")).collect()
        emb_total_s = max(1e-3, time.perf_counter() - t0)
        emb_mean_ms = (emb_total_s * 1000.0) / max(1, len(emb_res))

        # Architecture 2: Served AI (Spark -> FastAPI HTTP Microservice)
        served_crash_udf = _build_served_udf(served_api_url=served_api_url)
        t1 = time.perf_counter()
        srv_res = df.withColumn("crash_prob", served_crash_udf("camera_id", "kinematic_score", "frames_json")).collect()
        srv_total_s = max(1e-3, time.perf_counter() - t1)
        srv_ok = sum(1 for r in srv_res if float(r["crash_prob"]) >= 0.0)
        srv_mean_ms = (srv_total_s * 1000.0) / max(1, len(srv_res))

        report = {
            "benchmarked_at": utc_now_iso(),
            "num_clips": int(num_clips),
            "results": [
                {
                    "architecture": "Embedded AI (Spark Arrow Pandas UDF)",
                    "clips_scored": len(emb_res),
                    "total_time_sec": round(emb_total_s, 3),
                    "throughput_clips_per_sec": round(len(emb_res) / emb_total_s, 2),
                    "mean_latency_ms_per_clip": round(emb_mean_ms, 2),
                    "fault_isolation": "Low (model crash affects Spark executor)",
                    "gpu_scaling": "Coupled to Spark executors",
                },
                {
                    "architecture": "Served AI (Spark -> FastAPI Microservice)",
                    "clips_scored": srv_ok,
                    "total_time_sec": round(srv_total_s, 3),
                    "throughput_clips_per_sec": round(srv_ok / srv_total_s, 2) if srv_ok else 0.0,
                    "mean_latency_ms_per_clip": round(srv_mean_ms, 2),
                    "fault_isolation": "High (independent GPU service & zero-downtime hot reload)",
                    "gpu_scaling": "Independent autoscaling (K8s / Triton / FastAPI replicas)",
                },
            ],
        }
        BENCHMARK_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    finally:
        if df is not None:
            try:
                df.unpersist()
            except Exception:
                pass
        try:
            spark.stop()
        except Exception:
            pass


if __name__ == "__main__":
    res = run_embedded_vs_served_benchmark(num_clips=24)
    print(json.dumps(res, indent=2, ensure_ascii=False))
