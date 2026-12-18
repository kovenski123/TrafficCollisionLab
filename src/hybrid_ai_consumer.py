"""GPU Hybrid 2-Stage AI Stream Consumer: YOLO26s+ByteTrack -> R(2+1)D-18 Verifier -> Kafka & Evidence."""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    ALERT_COOLDOWN_SEC,
    CLIP_POST_SECONDS,
    CLIP_PRE_SECONDS,
    CLIPS_DIR,
    DEFAULT_VERIFIER_CKPT,
    DRIVE_DIR,
    HYSTERESIS_MIN_HITS,
    HYSTERESIS_WINDOW,
    KAFKA_BOOTSTRAP_SERVERS,
    LIVE_FRAMES_DIR,
    RING_BUFFER_SECONDS,
    RUNTIME_DIR,
    SNAPSHOTS_DIR,
    STAGE1_TRIGGER_THRESHOLD,
    STAGE2_CONFIRM_THRESHOLD,
    TARGET_STREAM_FPS,
    TOPIC_ALERTS,
    TOPIC_RAW_FRAMES,
    TOPIC_TELEMETRY,
    AccidentAlertEvent,
    TelemetryEvent,
    ensure_directories,
    unpack_frame_message,
    utc_now_iso,
)
from src.crash_verifier import SpatioTemporalCrashVerifier
from src.kinematics_tracker import KinematicAnomalyDetector
from src.ring_buffer import AlertCooldownManager, FrameRingBuffer, export_h264_clip
from src.vlm_narrator import BLIPIncidentNarrator, build_forensic_incident_report


class _SimpleContourTracker:
    """Offline fallback detector/tracker for synthetic demo frames if YOLO weights are unavailable."""

    def __init__(self) -> None:
        self._bg_by_cam: Dict[str, Any] = {}
        self._next_id = 1
        self._prev_centroids: Dict[str, List[Tuple[int, float, float]]] = {}

    def track(self, camera_id: str, frame_bgr: Any) -> List[Dict[str, Any]]:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Moving vehicles in demo videos have higher color saturation than gray asphalt
        mask = cv2.inRange(hsv, np.array([0, 75, 75]), np.array([180, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        prev = self._prev_centroids.get(camera_id, [])
        used_tids: set[int] = set()
        new_centroids: List[Tuple[int, float, float]] = []
        dets: List[Dict[str, Any]] = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h < 220 or y < 30:
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            best_tid = None
            best_d = 65.0
            for tid, px, py in prev:
                if tid in used_tids:
                    continue
                d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_tid = tid
            if best_tid is None:
                best_tid = self._next_id
                self._next_id += 1
            used_tids.add(best_tid)
            new_centroids.append((best_tid, cx, cy))
            cls_id = 3 if min(w, h) < 24 else 2  # motorcycle vs car
            dets.append(
                {
                    "track_id": best_tid,
                    "cls_id": cls_id,
                    "conf": 0.85,
                    "bbox": [float(x), float(y), float(x + w), float(y + h)],
                }
            )
        self._prev_centroids[camera_id] = new_centroids
        return dets


class HybridAIAccidentWorker:
    """Kafka Consumer -> Hybrid 2-Stage AI Detector -> Kafka Telemetry & Alerts Producer."""

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
        yolo_weights: str = "yolo26s.pt",
        verifier_ckpt: Optional[str | Path] = None,
    ) -> None:
        from confluent_kafka import Consumer, Producer  # type: ignore

        ensure_directories()
        self.consumer = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": "hybrid-ai-accident-workers",
                "auto.offset.reset": "latest",
                "enable.auto.commit": True,
                "fetch.max.bytes": 10485760,
            }
        )
        self.consumer.subscribe([TOPIC_RAW_FRAMES])
        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "linger.ms": 5,
                "compression.type": "lz4",
            }
        )

        # Stage-1 YOLO26s + ByteTrack per camera (separate tracker state per camera!)
        self.yolo_weights = yolo_weights
        self._yolo_models: Dict[str, Any] = {}
        self._yolo_available = True
        self._fallback_tracker = _SimpleContourTracker()

        self.kinematics = KinematicAnomalyDetector(trigger_threshold=STAGE1_TRIGGER_THRESHOLD)
        ckpt_path = Path(verifier_ckpt) if verifier_ckpt else DEFAULT_VERIFIER_CKPT
        self.verifier = SpatioTemporalCrashVerifier(checkpoint_path=ckpt_path)
        self.vlm_narrator = BLIPIncidentNarrator(enabled=True)
        self.cooldown = AlertCooldownManager(
            window_size=HYSTERESIS_WINDOW,
            min_hits=HYSTERESIS_MIN_HITS,
            cooldown_sec=ALERT_COOLDOWN_SEC,
        )
        self._ring_buffers: Dict[str, FrameRingBuffer] = {}
        self._active_banner_until: Dict[str, float] = {}
        self._stats = {
            "total_frames": 0,
            "stage2_triggers": 0,
            "alerts_emitted": 0,
            "verifier_mode": self.verifier.mode,
            "verifier_alert_threshold": self.verifier.alert_threshold,
            "started_at": utc_now_iso(),
        }
        self._stats_path = RUNTIME_DIR / "worker_stats.json"
        self._stop_event = threading.Event()
        print(f"[AIWorker] Initialized Stage-2 Verifier in mode: {self.verifier.mode}")

    def _detect_and_track(self, camera_id: str, frame_bgr: Any, source_type: str) -> List[Dict[str, Any]]:
        if source_type == "demo":
            # Synthetic geometric demo rectangles are tracked cleanly by contour tracker
            return self._fallback_tracker.track(camera_id, frame_bgr)

        if self._yolo_available:
            try:
                if camera_id not in self._yolo_models:
                    from ultralytics import YOLO  # type: ignore

                    self._yolo_models[camera_id] = YOLO(self.yolo_weights)
                import torch  # type: ignore

                model = self._yolo_models[camera_id]
                imgsz = 960 if torch.cuda.is_available() else 640
                bt_cfg = Path(__file__).resolve().parent.parent / "models" / "bytetrack_cctv.yaml"
                tracker_name = str(bt_cfg) if bt_cfg.is_file() else "bytetrack.yaml"
                results = model.track(
                    frame_bgr,
                    persist=True,
                    tracker=tracker_name,
                    classes=[0, 1, 2, 3, 5, 7],
                    conf=0.25,
                    imgsz=imgsz,
                    verbose=False,
                )
                dets: List[Dict[str, Any]] = []
                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    xyxy = boxes.xyxy.cpu().numpy()
                    clss = boxes.cls.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    if boxes.id is None:
                        return []
                    ids = boxes.id.cpu().numpy()
                    for box, cls_id, conf, tid in zip(xyxy, clss, confs, ids):
                        dets.append(
                            {
                                "track_id": int(tid),
                                "cls_id": int(cls_id),
                                "conf": float(conf),
                                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                            }
                        )
                return dets
            except Exception as exc:
                print(f"[AIWorker] YOLO tracking error ({exc}); real-camera tracking disabled for this run.")
                self._yolo_available = False

        return []

    def _verify_candidate(self, ring_buf, kin, source_type):
        """Use the same model score for streaming alerts as for validation."""
        diagnostic_score = float(kin["kinematic_anomaly_score"]) * 0.45
        if not kin["should_trigger_verifier"]:
            return False, diagnostic_score, False
        is_demo = source_type == "demo"
        trained = self.verifier.mode == "r2plus1d_trained"
        frames = ring_buf.get_recent_frames(self.verifier.num_frames)
        if len(frames) < self.verifier.num_frames or not (trained or is_demo):
            return False, diagnostic_score, False
        result = self.verifier.verify(
            frames_bgr=frames,
            roi_xyxy=kin.get("candidate_roi") or None,
            kinematic_score=kin["kinematic_anomaly_score"],
        )
        if trained:
            score = float(result["verifier_prob"])
            return True, score, score >= self.verifier.alert_threshold
        score = float(result["crash_probability"])
        return True, score, score >= STAGE2_CONFIRM_THRESHOLD

    def _export_clip_async(
        self,
        ring_buf: FrameRingBuffer,
        alert_ts: float,
        clip_path: Path,
        drive_clip_path: Path,
    ) -> None:
        """Wait CLIP_POST_SECONDS so the ring buffer captures both pre- and post-crash frames."""
        time.sleep(CLIP_POST_SECONDS)
        frames = ring_buf.get_window(alert_ts - CLIP_PRE_SECONDS, alert_ts + CLIP_POST_SECONDS)
        if not frames:
            frames = ring_buf.get_recent_frames(int(TARGET_STREAM_FPS * 4))
        if not frames:
            return
        try:
            export_h264_clip(frames, clip_path, fps=TARGET_STREAM_FPS)
            drive_clip_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(clip_path, drive_clip_path)
            print(f"[AIWorker] Exported H.264 evidence clip -> {clip_path}")
        except Exception as exc:
            print(f"[AIWorker] Evidence clip export failed: {exc}")

    def _annotate_frame(
        self,
        frame_bgr: Any,
        camera_id: str,
        detections: List[Dict[str, Any]],
        kin: Dict[str, Any],
        crash_prob: float,
        verifier_triggered: bool,
        now_ts: float,
    ) -> Any:
        import cv2  # type: ignore

        CLS_NAMES = {0: "PERSON", 1: "BIKE", 2: "CAR", 3: "MOTO", 5: "BUS", 7: "TRUCK"}
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        vectors = kin.get("track_vectors", {})
        involved = set(kin.get("involved_track_ids", []))
        is_alert_active = now_ts <= self._active_banner_until.get(camera_id, 0.0)

        def _draw_corner_box(img: Any, x1: int, y1: int, x2: int, y2: int, color: Tuple[int, int, int], thick: int = 2) -> None:
            clen = max(8, min(18, (x2 - x1) // 3, (y2 - y1) // 3))
            # Thin outer box + bold tactical corners
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            for (cx, cy, dx, dy) in (
                (x1, y1, clen, clen),
                (x2, y1, -clen, clen),
                (x1, y2, clen, -clen),
                (x2, y2, -clen, -clen),
            ):
                cv2.line(img, (cx, cy), (cx + dx, cy), color, thick, cv2.LINE_AA)
                cv2.line(img, (cx, cy), (cx, cy + dy), color, thick, cv2.LINE_AA)

        # 1) Draw glowing trajectory trails & tactical boxes
        for det in detections:
            tid = int(det["track_id"])
            cls_id = int(det.get("cls_id", 2))
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            is_inv = tid in involved and kin["kinematic_anomaly_score"] >= STAGE1_TRIGGER_THRESHOLD
            color = (48, 68, 255) if is_inv else ((240, 200, 40) if cls_id in (1, 3) else (230, 210, 45))

            trail = vectors.get(tid, {}).get("trail", [])
            for k in range(1, len(trail)):
                thickness = max(1, int(1 + 2 * (k / max(1, len(trail)))))
                cv2.line(vis, trail[k - 1], trail[k], color, thickness, cv2.LINE_AA)

            _draw_corner_box(vis, x1, y1, x2, y2, color, thick=2)

            spd = vectors.get(tid, {}).get("speed", 0.0)
            tag = f"{CLS_NAMES.get(cls_id, 'VEH')} #{tid} {spd:.0f}px/s"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            ly1 = max(32, y1 - th - 6)
            cv2.rectangle(vis, (x1, ly1), (x1 + tw + 8, ly1 + th + 5), (15, 20, 30), -1)
            cv2.putText(vis, tag, (x1 + 4, ly1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

        # 2) Collision ROI highlight
        if kin.get("candidate_roi") and verifier_triggered:
            rx1, ry1, rx2, ry2 = kin["candidate_roi"]
            _draw_corner_box(vis, rx1, ry1, rx2, ry2, (0, 140, 255), thick=3)

        # 3) Translucent dark glass SOC top HUD bar
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (11, 17, 32), -1)
        if is_alert_active:
            cv2.rectangle(overlay, (0, h - 38), (w, h), (24, 24, 185), -1)
        cv2.addWeighted(overlay, 0.78, vis, 0.22, 0, vis)

        # Pulsing LIVE dot + telemetry text
        dot_color = (45, 55, 255) if int(now_ts * 2) % 2 == 0 else (90, 90, 150)
        cv2.circle(vis, (14, 17), 5, dot_color, -1, cv2.LINE_AA)
        hud_text = (
            f"LIVE {camera_id} | VEH:{kin['vehicle_count']} (M:{kin['motorcycle_count']} C:{kin['car_count']}) "
            f"| KIN:{kin['kinematic_anomaly_score']:.2f} | SCORE:{crash_prob:.2f} "
            f"| STAGE2:{'ACTIVE' if verifier_triggered else 'IDLE'}"
        )
        cv2.putText(vis, hud_text, (26, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv2.LINE_AA)

        # Mini anomaly risk gauge bar (top-right)
        bar_w = 72
        bx1, by1 = w - bar_w - 10, 12
        cv2.rectangle(vis, (bx1, by1), (bx1 + bar_w, by1 + 10), (45, 55, 72), -1)
        fill_w = int(bar_w * min(1.0, max(0.0, crash_prob)))
        bar_col = (50, 60, 245) if is_alert_active else ((40, 185, 245) if crash_prob >= 0.35 else (95, 215, 110))
        if fill_w > 0:
            cv2.rectangle(vis, (bx1, by1), (bx1 + fill_w, by1 + 10), bar_col, -1)

        if is_alert_active:
            cv2.putText(
                vis,
                "CANH BAO VA CHAM | CAN KIEM TRA",
                (14, h - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return vis

    def _save_live_preview(self, camera_id: str, frame_bgr: Any) -> None:
        import cv2  # type: ignore

        out = LIVE_FRAMES_DIR / f"{camera_id}.jpg"
        tmp = LIVE_FRAMES_DIR / f"{camera_id}.tmp.jpg"
        cv2.imwrite(str(tmp), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        tmp.replace(out)

    def process_message(self, payload: bytes) -> None:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        t_start = time.perf_counter()
        header, jpeg_bytes = unpack_frame_message(payload)
        camera_id = str(header["camera_id"])
        location_name = str(header.get("location_name", camera_id))
        frame_idx = int(header.get("frame_idx", 0))
        frame_ts = float(header.get("timestamp", time.time()))
        source_type = str(header.get("source_type", "video"))

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        ring_buf = self._ring_buffers.setdefault(
            camera_id, FrameRingBuffer(max_seconds=RING_BUFFER_SECONDS, fps=TARGET_STREAM_FPS)
        )
        ring_buf.append(frame_ts, frame)

        # Stage 1: Tracking + Kinematics
        detections = self._detect_and_track(camera_id, frame, source_type)
        kin = self.kinematics.update(
            camera_id=camera_id,
            detections=detections,
            timestamp=frame_ts,
            frame_shape=(frame.shape[0], frame.shape[1]),
        )

        # Stage 2: Event-Triggered Spatio-Temporal 3D CNN Verifier
        verifier_triggered, crash_prob, is_hit = self._verify_candidate(ring_buf, kin, source_type)
        if verifier_triggered:
            self._stats["stage2_triggers"] += 1

        fire_alert = self.cooldown.record_and_check(
            camera_id=camera_id,
            timestamp=frame_ts,
            is_hit=is_hit,
            bbox_roi=kin.get("candidate_roi"),
            involved_track_ids=kin.get("involved_track_ids"),
        )

        proc_ms = (time.perf_counter() - t_start) * 1000.0
        fps_proc = 1000.0 / max(1.0, proc_ms)
        now_ts = time.time()

        if fire_alert:
            self._active_banner_until[camera_id] = now_ts + 6.0

        annotated = self._annotate_frame(
            frame_bgr=frame,
            camera_id=camera_id,
            detections=detections,
            kin=kin,
            crash_prob=crash_prob,
            verifier_triggered=verifier_triggered,
            now_ts=now_ts,
        )
        self._save_live_preview(camera_id, annotated)

        # Publish high-velocity structured telemetry to Kafka `traffic-telemetry`
        telemetry = TelemetryEvent(
            event_time=utc_now_iso(frame_ts),
            camera_id=camera_id,
            location_name=location_name,
            frame_idx=frame_idx,
            fps_processing=round(fps_proc, 2),
            vehicle_count=int(kin["vehicle_count"]),
            car_count=int(kin["car_count"]),
            motorcycle_count=int(kin["motorcycle_count"]),
            heavy_vehicle_count=int(kin["heavy_vehicle_count"]),
            avg_speed_px_s=float(kin["avg_speed_px_s"]),
            min_ttc_sec=float(kin["min_ttc_sec"]),
            max_iou_overlap=float(kin["max_iou_overlap"]),
            kinematic_anomaly_score=float(kin["kinematic_anomaly_score"]),
            verifier_triggered=verifier_triggered,
            crash_probability=round(crash_prob, 4),
            congestion_level=str(kin["congestion_level"]),
        )
        self.producer.produce(
            topic=TOPIC_TELEMETRY,
            key=camera_id.encode("utf-8"),
            value=telemetry.to_json().encode("utf-8"),
        )

        if fire_alert:
            self._stats["alerts_emitted"] += 1
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            alert_id = f"ALT-{stamp}-{camera_id}"
            snap_path = SNAPSHOTS_DIR / f"{alert_id}.jpg"
            clip_path = CLIPS_DIR / f"{alert_id}.mp4"
            drive_snap = DRIVE_DIR / "evidence" / "snapshots" / f"{alert_id}.jpg"
            drive_clip = DRIVE_DIR / "evidence" / "clips" / f"{alert_id}.mp4"

            cv2.imwrite(str(snap_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            drive_snap.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snap_path, drive_snap)

            threading.Thread(
                target=self._export_clip_async,
                args=(ring_buf, frame_ts, clip_path, drive_clip),
                daemon=True,
            ).start()

            trigger_reason = str(kin["trigger_reason"])
            if source_type == "demo":
                trigger_reason = f"[DEMO] {trigger_reason}"
            vlm_caption = self.vlm_narrator.describe_incident(
                frame_bgr=frame,
                roi_xyxy=kin.get("candidate_roi"),
                trigger_reason=trigger_reason,
                camera_id=camera_id,
                location_name=location_name,
            )

            involved_vehicles = str(kin.get("involved_vehicles") or "")
            collision_type = str(kin.get("collision_type") or "")
            forensic = build_forensic_incident_report(
                report_id=alert_id,
                conclusion_code="ACCIDENT_DETECTED",
                involved_vehicles=involved_vehicles,
                collision_type=collision_type,
                impact_time_s=round(frame_idx / max(1.0, TARGET_STREAM_FPS), 2),
                yolo_conf_pct=85.0,
                kinematic_conf_pct=float(kin["kinematic_anomaly_score"]) * 100.0,
                stage2_conf_pct=float(crash_prob) * 100.0,
                calibrated_conf_pct=float(crash_prob) * 100.0,
                max_iou=float(kin.get("max_iou_overlap", 0.0)),
                location_name=location_name,
                clip_file=str(clip_path.name),
                vlm_caption=vlm_caption,
            )

            alert = AccidentAlertEvent(
                alert_id=alert_id,
                event_time=utc_now_iso(frame_ts),
                camera_id=camera_id,
                location_name=location_name,
                severity="CRITICAL" if crash_prob >= 0.75 else "HIGH",
                crash_probability=round(crash_prob, 4),
                kinematic_score=float(kin["kinematic_anomaly_score"]),
                trigger_reason=trigger_reason,
                involved_track_ids=[int(x) for x in kin.get("involved_track_ids", [])],
                bbox_roi=[int(x) for x in kin.get("candidate_roi", [])],
                snapshot_path=str(snap_path),
                video_clip_path=str(clip_path),
                detection_latency_ms=round(proc_ms, 2),
                vlm_caption=vlm_caption,
                involved_vehicles=involved_vehicles,
                collision_type=collision_type,
                incident_report_json=json.dumps(forensic, ensure_ascii=False),
            )
            self.producer.produce(
                topic=TOPIC_ALERTS,
                key=camera_id.encode("utf-8"),
                value=alert.to_json().encode("utf-8"),
            )
            print(f"[AIWorker] >>> ACCIDENT ALERT {alert_id} (P={crash_prob:.2f}) | {kin['trigger_reason']}")

        self.producer.poll(0)
        self._stats["total_frames"] += 1
        if self._stats["total_frames"] % 20 == 0:
            total = max(1, self._stats["total_frames"])
            self._stats["gpu_filter_savings_pct"] = round(
                100.0 * (1.0 - self._stats["stage2_triggers"] / total), 1
            )
            self._stats["updated_at"] = utc_now_iso()
            self._stats_path.write_text(json.dumps(self._stats, indent=2), encoding="utf-8")

    def run_forever(self) -> None:
        print(f"[AIWorker] Listening to Kafka topic '{TOPIC_RAW_FRAMES}' ...")
        try:
            while not self._stop_event.is_set():
                msg = self.consumer.poll(timeout=0.5)
                if msg is None:
                    continue
                if msg.error():
                    continue
                try:
                    self.process_message(msg.value())
                except Exception as exc:
                    print(f"[AIWorker] Frame processing error: {exc}")
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self.consumer.close()
        self.producer.flush(timeout=5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid 2-Stage AI Accident Detection Kafka Worker (YOLO26s + ByteTrack + R(2+1)D-18)")
    parser.add_argument("--bootstrap-servers", default=KAFKA_BOOTSTRAP_SERVERS)
    parser.add_argument("--yolo-weights", default="yolo26s.pt")
    parser.add_argument("--verifier-ckpt", default=str(DEFAULT_VERIFIER_CKPT))
    args = parser.parse_args()

    worker = HybridAIAccidentWorker(
        bootstrap_servers=args.bootstrap_servers,
        yolo_weights=args.yolo_weights,
        verifier_ckpt=args.verifier_ckpt,
    )

    def _handle_sig(_sig: int, _frame: Any) -> None:
        worker.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    worker.run_forever()


if __name__ == "__main__":
    main()
