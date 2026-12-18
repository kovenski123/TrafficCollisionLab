"""Single-camera bounded-buffer streaming demo (file replay or authorized RTSP).

python stream.py --source samples/real_videos/c_fIpDR79Wo_00.mp4 --replay
python stream.py --source rtsp://...  # use only with permission
"""

import argparse
import json
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from analysis import CandidateFinder, DEFAULT_YOLO_WEIGHTS, VEHICLES, load_detector, load_stage2_monitor
from temporal import CausalImpactMonitor, load_checkpoint


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local video or authorized RTSP/HTTP stream")
    parser.add_argument("--replay", action="store_true", help="Pace a video file at its source FPS")
    parser.add_argument("--max-seconds", type=float, default=0, help="0 = run to EOF / until Ctrl+C")
    parser.add_argument("--process-fps", type=float,
                        help="Cap inference FPS (default: CPU 8, GPU native; 0 = native)")
    parser.add_argument("--weights", default=DEFAULT_YOLO_WEIGHTS,
                        help="YOLO weights filename (default: yolo26s.pt, fallback yolo11n.pt)")
    args = parser.parse_args()
    is_file = Path(args.source).is_file()
    if args.replay and not is_file:
        parser.error("--replay requires a local video file")
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error("--max-seconds must be finite and nonnegative")
    if args.process_fps is not None and not 0 <= args.process_fps <= 120:
        parser.error("--process-fps must be between 0 and 120")
    device = 0 if torch.cuda.is_available() else "cpu"
    model_device = "cuda:0" if device == 0 else "cpu"
    target_fps = args.process_fps
    if target_fps is None:
        target_fps = 8 if device == "cpu" else 0
    detector, det_label = load_detector(args.weights)
    # Exclude model initialization from the replay clock and the queue.
    detector.predict(np.zeros((640, 640, 3), dtype=np.uint8),
                     imgsz=640, device=device, verbose=False)
    monitor, stage2_label = load_stage2_monitor(model_device)
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        cap.release()
        parser.error("Cannot open source")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 120:
        fps = 25.0
    finder = CandidateFinder(fps)
    frames = queue.Queue(maxsize=1)
    finished = threading.Event()
    stop = threading.Event()
    dropped = sampled_out = 0
    # Unpaced file analysis preserves every frame selected by the FPS cap.
    latest_only = args.replay or not is_file

    def producer():
        nonlocal dropped, sampled_out
        index = 0
        next_due = 0.0
        start = time.monotonic()
        try:
            while not stop.is_set():
                source_time = index / fps if is_file else time.monotonic() - start
                if args.max_seconds and source_time >= args.max_seconds:
                    break
                if args.replay:
                    wait = start + index / fps - time.monotonic()
                    if wait > 0 and stop.wait(wait):
                        break
                ok, frame = cap.read()
                if not ok:
                    break
                arrived = time.monotonic()
                if not is_file:
                    source_time = arrived - start
                item = (index, source_time, arrived, frame)
                index += 1
                if target_fps and source_time < next_due - 1e-9:
                    sampled_out += 1
                    continue
                if target_fps:
                    next_due = (math.floor(source_time * target_fps + 1e-8) + 1) / target_fps
                if latest_only:
                    try:
                        frames.put_nowait(item)
                    except queue.Full:
                        try:
                            frames.get_nowait()
                            dropped += 1
                        except queue.Empty:
                            pass
                        frames.put_nowait(item)
                else:
                    while not stop.is_set():
                        try:
                            frames.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
        finally:
            cap.release()
            finished.set()

    emit({"type": "start", "fps": fps, "target_fps": target_fps or None,
          "detector": det_label, "stage2": stage2_label, "device": model_device, "model_loaded": bool(monitor)})
    reader = threading.Thread(target=producer, daemon=True)
    reader.start()
    latencies = deque(maxlen=1024)
    processed = 0
    try:
        while not finished.is_set() or not frames.empty():
            try:
                index, source_time, arrived, frame = frames.get(timeout=0.2)
            except queue.Empty:
                continue
            tick = time.monotonic()
            height, width = frame.shape[:2]
            scale = min(1, 960 / width)
            if scale != 1:
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
            yolo_imgsz = 960 if device == 0 else 640
            result = detector.track(frame, persist=True, tracker="bytetrack.yaml",
                                    classes=list(VEHICLES), conf=0.28,
                                    imgsz=yolo_imgsz, device=device, verbose=False)[0]
            tracks = []
            if result.boxes is not None and result.boxes.id is not None:
                for box, ident, cls, conf in zip(
                    result.boxes.xyxy.cpu().numpy(),
                    result.boxes.id.int().cpu().tolist(),
                    result.boxes.cls.int().cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                ):
                    x1, y1, x2, y2 = map(float, box)
                    tracks.append({
                        "id": ident, "box": (x1, y1, x2, y2),
                        "foot": ((x1 + x2) / 2, y2), "height": y2 - y1,
                        "cls": str(detector.names[cls]), "conf": float(conf),
                    })
            events = finder.examine(tracks, index, time_s=source_time, frame_shape=frame.shape[:2])
            if monitor is not None:
                from analysis import CausalR2Plus1DMonitor
                if isinstance(monitor, CausalR2Plus1DMonitor):
                    active_roi, prox_kin = finder.find_active_pair_roi(tracks, frame.shape[:2])
                    model_event = monitor.update(frame, source_time, index, active_roi=active_roi, kinematic_score=prox_kin)
                else:
                    model_event = monitor.update(frame, source_time, index)
            else:
                model_event = None
            end = time.monotonic()
            latency_ms = (end - arrived) * 1000
            latencies.append(latency_ms)
            processed += 1
            for event in events:
                emit({"type": "heuristic_candidate", **event})
            if model_event:
                emit({"type": "model_flag", **model_event,
                      "inference_ms": round((end - tick) * 1000, 1),
                      "pipeline_ms": round(latency_ms, 1),
                      "dropped_frames": dropped})
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        reader.join(timeout=1)
    recent = sorted(latencies)
    p95 = round(recent[math.ceil(len(recent) * .95) - 1], 1) if recent else None
    emit({"type": "end", "processed_frames": processed, "sampled_out_frames": sampled_out,
          "dropped_frames": dropped, "pipeline_p95_ms": p95, "latency_samples": len(recent)})


if __name__ == "__main__":
    main()
