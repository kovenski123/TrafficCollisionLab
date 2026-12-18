"""Served AI Microservice (FastAPI) for SE363 Slide 7: Spark -> HTTP API -> Dedicated AI Service."""

import argparse
import base64
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Union

from src.config import DEFAULT_VERIFIER_CKPT


def create_app(checkpoint_path: Optional[Union[str, Path]] = None) -> Any:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    from fastapi import FastAPI  # type: ignore
    from pydantic import BaseModel, Field  # type: ignore

    from src.crash_verifier import SpatioTemporalCrashVerifier

    ckpt = Path(checkpoint_path) if checkpoint_path else DEFAULT_VERIFIER_CKPT
    state: Dict[str, Any] = {
        "verifier": SpatioTemporalCrashVerifier(checkpoint_path=ckpt),
        "checkpoint_path": str(ckpt),
        "requests_served": 0,
        "latencies_ms": deque(maxlen=500),
    }

    app = FastAPI(title="SE363 Served AI - Traffic Crash Verifier API", version="1.0.0")

    class VerifyClipRequest(BaseModel):
        camera_id: str = "CAM_GOV_01"
        kinematic_score: float = 0.65
        roi_xyxy: Optional[List[int]] = None
        frames_b64: List[str] = Field(default_factory=list)

    @app.get("/v1/health")
    def health() -> Dict[str, Any]:
        lats = sorted(state["latencies_ms"])
        mean_ms = round(sum(lats) / len(lats), 2) if lats else 0.0
        p95_ms = round(lats[int(0.95 * (len(lats) - 1))], 2) if lats else 0.0
        return {
            "status": "ok",
            "mode": state["verifier"].mode,
            "device": state["verifier"].device,
            "checkpoint_path": state["checkpoint_path"],
            "requests_served": state["requests_served"],
            "mean_latency_ms": mean_ms,
            "p95_latency_ms": p95_ms,
        }

    @app.post("/v1/verify_clip")
    def verify_clip(req: VerifyClipRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        frames = []
        for b64 in req.frames_b64:
            raw = base64.b64decode(b64)
            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                frames.append(img)
        if not frames:
            frames = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(4)]

        res = state["verifier"].verify(
            frames_bgr=frames,
            roi_xyxy=req.roi_xyxy,
            kinematic_score=req.kinematic_score,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state["requests_served"] += 1
        state["latencies_ms"].append(total_ms)
        return {
            "camera_id": req.camera_id,
            "crash_probability": res["crash_probability"],
            "verifier_prob": res["verifier_prob"],
            "mode": res["mode"],
            "inference_ms": res["latency_ms"],
            "api_total_ms": total_ms,
        }

    @app.post("/v1/reload_model")
    def reload_model(new_checkpoint: Optional[str] = None) -> Dict[str, Any]:
        target = Path(new_checkpoint) if new_checkpoint else Path(state["checkpoint_path"])
        state["verifier"] = SpatioTemporalCrashVerifier(checkpoint_path=target)
        state["checkpoint_path"] = str(target)
        return {"reloaded": True, "mode": state["verifier"].mode, "checkpoint_path": str(target)}

    return app


def main() -> None:
    import uvicorn  # type: ignore

    parser = argparse.ArgumentParser(description="SE363 Served AI FastAPI Microservice")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoint", default=str(DEFAULT_VERIFIER_CKPT))
    args = parser.parse_args()

    app = create_app(checkpoint_path=args.checkpoint)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
