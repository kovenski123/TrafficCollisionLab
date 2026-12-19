"""Replay cached YOLO outputs through Ultralytics trackers and Edge kinematics."""

import importlib.metadata
import itertools
import random
from pathlib import Path
from types import SimpleNamespace

from src.config import STAGE1_TRIGGER_THRESHOLD
from src.kinematics_tracker import KinematicAnomalyDetector
from src.streaming.actor_bench_data import sha256
from src.streaming.edge_cctv_ingestion import CCTVStaticMotionFilter, EDGE_YOLO_CLASSES, _resolve_tracker_yaml
from src.streaming.replay_timing import MediaClock, TimestampSampler


def cache_proposals(clip, weights, imgsz, conf, device):
    import cv2
    import torch
    from ultralytics import YOLO

    cap = cv2.VideoCapture(clip["path"])
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot decode {clip["path"]}')
        model = YOLO(str(weights))
        clock = MediaClock(float(clip["fps"]))
        metadata = {
            "kind": "cache", "schema": 1, "clip_id": clip["clip_id"], "sha256": sha256(clip["path"]),
            "weights_sha256": sha256(weights), "imgsz": imgsz, "conf_floor": conf, "device": device,
            "ultralytics": importlib.metadata.version("ultralytics"), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "classes": EDGE_YOLO_CLASSES, "fps": float(clip["fps"]), "end2end": bool(
                getattr(model.model, "end2end", False)
            ),
        }
        if metadata["sha256"] != clip["sha256"]:
            raise ValueError(f'Video has changed: {clip["clip_id"]}')
        yield metadata
        for i in itertools.count():
            ok, image = cap.read()
            if not ok:
                if i == 0:
                    raise ValueError(f'No decoded frames: {clip["clip_id"]}')
                break
            pts, source = clock.read(cap.get(cv2.CAP_PROP_POS_MSEC))
            result = model.predict(image, classes=EDGE_YOLO_CLASSES, conf=conf, imgsz=imgsz,
                                   device=device, verbose=False)[0]
            boxes = result.boxes.cpu().numpy()
            yield {"frame_idx": i, "video_time_s": pts, "clock_source": source,
                   "proposals": [{"bbox": box.tolist(), "conf": float(score), "cls_id": int(cls)}
                                 for box, score, cls in zip(boxes.xyxy, boxes.conf, boxes.cls)]}
    finally:
        cap.release()


def baseline_config(name):
    from ultralytics.utils import YAML

    return YAML.load(_resolve_tracker_yaml(name))


def candidate_configs(name, update_fps, count, seed):
    base = baseline_config(name)
    yield "baseline", base
    options = itertools.product(
        (0.05, 0.08, 0.12), (0.30, 0.45, 0.60), (0.35, 0.45, 0.55, 0.65),
        (0.70, 0.80, 0.85, 0.90), (0.5, 1.0, 2.0, None),
    )
    pool = [
        {**base, "track_low_thresh": low, "track_high_thresh": high, "new_track_thresh": new,
         "match_thresh": match, "track_buffer": round(seconds * update_fps) if seconds else base["track_buffer"]}
        for low, high, new, match, seconds in options if low < high <= new
    ]
    unique = list({tuple(sorted(cfg.items())): cfg for cfg in pool}.values())
    for i, cfg in enumerate(random.Random(seed).sample(unique, min(count, len(unique))), 1):
        yield f"{name}-{i:03d}", cfg


def schedule(clip, frames, fps, legacy=False, gate=False):
    """Apply a schedule before threshold sweeps; the gate sees only sampled frames."""
    import cv2

    source_fps = float(clip["fps"])
    sampler = TimestampSampler(min(source_fps, fps))
    stride = max(1, round(source_fps / fps))
    motion = CCTVStaticMotionFilter() if gate else None
    cap = cv2.VideoCapture(clip["path"]) if gate else None
    try:
        for row in frames:
            index = row["frame_idx"]
            pts = index / source_fps if legacy else row["video_time_s"]
            selected = index % stride == 0 if legacy else sampler.select(pts)
            status = "sampled" if selected else "sampling_skip"
            if gate:
                ok, image = cap.read()
                if not ok:
                    raise ValueError("Motion replay could not decode a cached frame")
                if selected and not motion.update(image, pts)["is_active"]:
                    status = "motion_gate_skip"
            yield {**row, "video_time_s": pts, "status": status}
    finally:
        if cap is not None:
            cap.release()


def replay(clip, frames, cfg, detector_conf, small_box_filter=False):
    import numpy as np
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers import BOTSORT, BYTETracker

    name = cfg["tracker_type"]
    if name not in {"botsort", "bytetrack"} or cfg.get("with_reid") or cfg.get("gmc_method", "none") != "none":
        raise ValueError("Cache replay supports ByteTrack and static BoT-SORT without ReID")
    tracker = (BOTSORT if name == "botsort" else BYTETracker)(SimpleNamespace(**cfg))
    kin = KinematicAnomalyDetector(trigger_threshold=STAGE1_TRIGGER_THRESHOLD,
                                  enable_small_box_motion_filter=small_box_filter, capture_candidates=True)
    shape = int(clip["height"]), int(clip["width"])
    for frame in frames:
        if frame["status"] != "sampled":
            yield {**frame, "proposals": [], "boxes": []}
            continue
        proposals = [box for box in frame["proposals"] if box["conf"] > detector_conf]
        data = [box["bbox"] + [box["conf"], box["cls_id"]] for box in proposals]
        tracked = tracker.update(Boxes(np.asarray(data, dtype=np.float32).reshape(-1, 6), shape))
        boxes = [
            {"bbox": [float(v) for v in row[:4]], "track_id": int(row[4]), "conf": float(row[5]),
             "cls_id": int(row[6]), "origin": "full_frame_track"}
            for row in tracked
        ]
        verdict = kin.update(clip["clip_id"], boxes, frame["video_time_s"], shape)
        yield {
            **frame, "proposals": proposals, "boxes": boxes, "status": "tracked",
            "involved_track_ids": verdict["involved_track_ids"], "candidate_roi": verdict["candidate_roi"],
            "kinematic_trigger": verdict["should_trigger_verifier"], "trigger_reason": verdict["trigger_reason"],
            "kinematic_candidates": verdict["kinematic_candidates"],
        }


def cache_file(directory, clip_id, imgsz):
    return Path(directory) / f"{clip_id}-{imgsz}.jsonl"
