"""Real-Time Edge / CCTV Ingestion Service: RTSP/Video -> Static Motion Gate -> YOLO + BoT-SORT -> R(2+1)D-18 -> Kafka `incidents.facts`."""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import (
    ALERT_COOLDOWN_SEC,
    DEFAULT_VERIFIER_CKPT,
    DEMO_VIDEOS_DIR,
    HYSTERESIS_MIN_HITS,
    HYSTERESIS_WINDOW,
    RING_BUFFER_SECONDS,
    STAGE1_TRIGGER_THRESHOLD,
    STAGE2_CONFIRM_THRESHOLD,
    TARGET_STREAM_FPS,
    load_cameras_config,
)
from src.crash_verifier import SpatioTemporalCrashVerifier, calibrate_confidence_score
from src.hybrid_ai_consumer import _SimpleContourTracker
from src.kafka_producer import generate_demo_cctv_videos
from src.kinematics_tracker import KinematicAnomalyDetector
from src.ring_buffer import AlertCooldownManager, FrameRingBuffer, bbox_iou
from src.streaming.replay_timing import MediaClock, TimestampSampler
from src.streaming.schemas import (
    CCTVIncidentFact,
    EVIDENCE_DIR,
    KAFKA_BOOTSTRAP_SERVERS,
    PROJECT_ROOT,
    TOPIC_INCIDENT_FACTS,
    extract_roi_zoom_crop,
    make_incident_id,
    mask_privacy_strips,
    normalize_collision_type,
    utc_iso_from_epoch,
)
from src.vlm_narrator import render_3keyframe_storyboard

EDGE_YOLO_CLASSES = [0, 1, 2, 3, 5, 7]

def _resolve_default_verifier_ckpt() -> Path:
    local_ckpt = PROJECT_ROOT / "models" / "r2plus1d_crash_verifier.pt"
    if local_ckpt.is_file():
        return local_ckpt
    return DEFAULT_VERIFIER_CKPT


def _resolve_default_yolo_weights(weights: str = "yolo26s.pt") -> str:
    candidate = Path(weights)
    if candidate.is_file():
        return str(candidate)
    local_w = PROJECT_ROOT / "models" / weights
    if local_w.is_file():
        return str(local_w)
    fallback = PROJECT_ROOT / "models" / "yolo11n.pt"
    if fallback.is_file():
        return str(fallback)
    return weights


def _resolve_tracker_yaml(tracker: str = "botsort") -> str:
    models_dir = PROJECT_ROOT / "models"
    if tracker == "botsort":
        p = models_dir / "botsort_cctv.yaml"
        if p.is_file():
            return str(p)
    p_bt = models_dir / "bytetrack_cctv.yaml"
    if p_bt.is_file():
        return str(p_bt)
    return "botsort.yaml" if tracker == "botsort" else "bytetrack.yaml"


class CCTVStaticMotionFilter:
    """
    Stage-0 lightweight pre-filter for fixed CCTV cameras.
    Uses MOG2 background subtraction + frame-diff on downscaled 320x180 grayscale frames
    to skip idle/quiet scenes and measure static-background stability (`bg_global_flow_median`).
    """

    def __init__(
        self,
        warmup_frames: int = 10,
        energy_threshold: float = 0.004,
        min_contour_area: int = 40,
        active_hold_sec: float = 3.0,
        work_width: int = 320,
        work_height: int = 180,
    ) -> None:
        import cv2  # type: ignore

        self.warmup_frames = max(1, int(warmup_frames))
        self.energy_threshold = float(energy_threshold)
        self.min_contour_area = int(min_contour_area)
        self.active_hold_sec = float(active_hold_sec)
        self.work_width = int(work_width)
        self.work_height = int(work_height)
        self._bg = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=28, detectShadows=False)
        self._prev_gray: Any = None
        self._frame_count: int = 0
        self._active_until: float = -1.0

    def update(self, frame_bgr: Any, timestamp: float) -> Dict[str, Any]:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        oh, ow = frame_bgr.shape[:2]
        small = cv2.resize(frame_bgr, (self.work_width, self.work_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        fg_mask = self._bg.apply(gray_blur)
        _, fg_bin = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        if self._prev_gray is not None:
            diff = cv2.absdiff(gray_blur, self._prev_gray)
            _, diff_bin = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
            combined = cv2.bitwise_and(fg_bin, diff_bin)
            # Background stability metric outside foreground motion mask:
            # near 0 on static CCTV, noticeably elevated on moving dashcam.
            bg_pixels = diff[fg_bin == 0]
            bg_global_flow_median = float(np.median(bg_pixels)) / 10.0 if bg_pixels.size > 0 else 0.0
        else:
            combined = np.zeros_like(fg_bin)
            bg_global_flow_median = 0.0

        self._prev_gray = gray_blur
        self._frame_count += 1

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_DILATE, kernel)

        motion_energy = float(np.count_nonzero(cleaned)) / float(max(1, cleaned.size))
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        sx = float(ow) / float(self.work_width)
        sy = float(oh) / float(self.work_height)
        raw_rois: List[Tuple[int, int, int, int, int]] = []
        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area < self.min_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            raw_rois.append(
                (
                    area,
                    max(0, int(round(x * sx))),
                    max(0, int(round(y * sy))),
                    min(ow, int(round((x + w) * sx))),
                    min(oh, int(round((y + h) * sy))),
                )
            )
        raw_rois.sort(key=lambda item: item[0], reverse=True)
        motion_rois = [[x1, y1, x2, y2] for _, x1, y1, x2, y2 in raw_rois[:3]]

        if self._frame_count <= self.warmup_frames:
            is_active = motion_energy >= self.energy_threshold and bool(motion_rois)
            reason = "warmup_motion" if is_active else "warmup_idle"
            if is_active:
                self._active_until = max(self._active_until, float(timestamp) + self.active_hold_sec)
        else:
            if motion_energy >= self.energy_threshold and motion_rois:
                self._active_until = max(self._active_until, float(timestamp) + self.active_hold_sec)
                is_active = True
                reason = "motion_detected"
            elif float(timestamp) <= self._active_until:
                is_active = True
                reason = "active_hold"
            else:
                is_active = False
                reason = "idle_skipped"

        return {
            "is_active": is_active,
            "motion_energy": round(motion_energy, 5),
            "motion_rois": motion_rois,
            "bg_global_flow_median": round(bg_global_flow_median, 4),
            "reason": reason,
        }


@dataclass
class _PendingIncidentEvidence:
    incident_id: str
    camera_id: str
    location_name: str
    source_uri: str
    impact_epoch_s: float
    impact_time_s: float
    ingest_ms: int
    fps_source: float
    frame_shape: Tuple[int, int]
    pre_frame: Any
    impact_frame: Any
    bbox_roi: List[int]
    collision_type_raw: str
    involved_vehicles: str
    involved_track_ids: List[int]
    kinematic_score: float
    stage2_prob: float
    calibrated_conf: float
    motion_energy: float
    bg_global_flow_median: float
    edge_latency_ms: float
    trigger_reason: str
    event_stage: str
    post_target_epoch_s: float


class EdgeCCTVIngestionWorker:
    """
    Real-time Edge/CCTV Ingestion Service replacing offline-only replay producers.
    Reads RTSP / HLS (.m3u8) / local video -> Stage-0 static motion gate ->
    Stage-1 YOLO + BoT-SORT (+ small-object ROI zoom) + kinematics ->
    Stage-2 R(2+1)D-18 verifier -> packs canonical CCTVIncidentFact JSON + 3 privacy-masked
    keyframes (-1s, 0s, +1s) + zoomed ROI crop -> publishes to Kafka `incidents.facts`.
    """

    def __init__(
        self,
        bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
        topic: str = TOPIC_INCIDENT_FACTS,
        yolo_weights: str = "yolo26s.pt",
        tracker: str = "botsort",
        verifier_ckpt: Optional[str | Path] = None,
        evidence_dir: Optional[Path] = None,
        dry_run: bool = False,
        output_jsonl: Optional[Path] = None,
        enable_motion_gate: bool = True,
        enable_small_roi_zoom: bool = True,
        target_fps: float = TARGET_STREAM_FPS,
        enable_small_box_motion_filter: bool = False,
        detector_conf: float = 0.25,
        frame_trace_jsonl: Optional[Path] = None,
        detector_imgsz: Optional[int] = None,
        tracker_yaml: Optional[Path] = None,
        timestamp_sampling: bool = False,
        burst_fps: Optional[float] = None,
        verifier_window_s: Optional[float] = None,
        merge_roi_tracks: bool = False,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.yolo_weights = _resolve_default_yolo_weights(yolo_weights)
        if tracker_yaml is not None and not Path(tracker_yaml).is_file():
            raise ValueError(f"Tracker YAML not found: {tracker_yaml}")
        self.tracker_yaml = str(tracker_yaml) if tracker_yaml is not None else _resolve_tracker_yaml(tracker)
        self.evidence_dir = Path(evidence_dir) if evidence_dir else EVIDENCE_DIR
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = bool(dry_run)
        self.output_jsonl = Path(output_jsonl) if output_jsonl else None
        if self.output_jsonl is not None:
            self.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self.enable_motion_gate = bool(enable_motion_gate)
        self.enable_small_roi_zoom = bool(enable_small_roi_zoom)
        self.target_fps = float(target_fps)
        if not math.isfinite(self.target_fps) or self.target_fps <= 0:
            raise ValueError("Target FPS must be finite and positive")
        if burst_fps is not None and (
            not timestamp_sampling or not math.isfinite(burst_fps) or burst_fps < self.target_fps
        ):
            raise ValueError("Burst FPS requires timestamp sampling and must be at least target FPS")
        if verifier_window_s is not None and not 0 < verifier_window_s < RING_BUFFER_SECONDS:
            raise ValueError("Verifier window must fit inside the frame buffer")
        if detector_imgsz is not None and detector_imgsz <= 0:
            raise ValueError("Detector image size must be positive")
        if merge_roi_tracks and not self.enable_small_roi_zoom:
            raise ValueError("ROI tracking requires ROI zoom")
        self.detector_imgsz = detector_imgsz
        self.timestamp_sampling = timestamp_sampling
        self.burst_fps = burst_fps
        self.verifier_window_s = verifier_window_s
        self.merge_roi_tracks = merge_roi_tracks
        self.detector_conf = float(detector_conf)
        if not 0 < self.detector_conf <= 1:
            raise ValueError("detector_conf must be in (0, 1]")
        self.frame_trace_jsonl = Path(frame_trace_jsonl) if frame_trace_jsonl is not None else None
        if self.frame_trace_jsonl is not None:
            if not self.dry_run:
                raise ValueError("Frame tracing is available only in dry-run mode")
            if self.output_jsonl is not None and self.output_jsonl.resolve() == self.frame_trace_jsonl.resolve():
                raise ValueError("Frame trace and incident output must use different files")
            self.frame_trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
        self._trace_lock = threading.Lock()

        self._producer: Any = None
        if not self.dry_run:
            self._init_kafka_producer()

        self._yolo_models: Dict[str, Any] = {}
        self._crop_models: Dict[str, Any] = {}
        self._proposal_traces: Dict[str, Dict[str, Any]] = {}
        self._tracking_rois: Dict[str, Sequence[Sequence[int]]] = {}
        self._yolo_available = True
        self._fallback_tracker = _SimpleContourTracker()
        self._motion_filters: Dict[str, CCTVStaticMotionFilter] = {}
        self._ring_buffers: Dict[str, FrameRingBuffer] = {}
        self._pending_evidence: List[_PendingIncidentEvidence] = []

        self.kinematics = KinematicAnomalyDetector(
            trigger_threshold=STAGE1_TRIGGER_THRESHOLD,
            enable_small_box_motion_filter=enable_small_box_motion_filter,
            capture_candidates=self.frame_trace_jsonl is not None,
        )
        ckpt_path = Path(verifier_ckpt) if verifier_ckpt else _resolve_default_verifier_ckpt()
        self.verifier = SpatioTemporalCrashVerifier(checkpoint_path=ckpt_path)
        self.cooldown = AlertCooldownManager(
            window_size=HYSTERESIS_WINDOW,
            min_hits=HYSTERESIS_MIN_HITS,
            cooldown_sec=ALERT_COOLDOWN_SEC,
        )
        self._stop_event = threading.Event()
        self._stats: Dict[str, Any] = {
            "frames_total": 0,
            "frames_skipped_motion": 0,
            "frames_yolo_active": 0,
            "stage2_triggers": 0,
            "incidents_emitted": 0,
            "verifier_mode": self.verifier.mode,
            "tracker_yaml": self.tracker_yaml,
            "small_box_motion_filter": bool(enable_small_box_motion_filter),
        }

    def _init_kafka_producer(self) -> None:
        from confluent_kafka import Producer  # type: ignore

        try:
            from confluent_kafka.admin import AdminClient, NewTopic  # type: ignore

            admin = AdminClient({"bootstrap.servers": self.bootstrap_servers})
            meta = admin.list_topics(timeout=5.0)
            if self.topic not in meta.topics:
                fs = admin.create_topics([NewTopic(self.topic, num_partitions=3, replication_factor=1)])
                for fut in fs.values():
                    try:
                        fut.result(timeout=5.0)
                    except Exception:
                        pass
        except Exception:
            pass

        self._producer = Producer(
            {
                "bootstrap.servers": self.bootstrap_servers,
                "compression.type": "lz4",
                "linger.ms": 5,
            }
        )

    @property
    def stats(self) -> Dict[str, Any]:
        return dict(self._stats)

    def _trace_frame(self, camera_id: str, video_time_s: float, status: str, **details: Any) -> None:
        # Opt-in developer trace; no image pixels or source URL/credentials.
        if self.frame_trace_jsonl is None:
            return
        row = {"camera_id": camera_id, "video_time_s": round(video_time_s, 6), "status": status, **details}
        with self._trace_lock, self.frame_trace_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def _zoom_boxes(self, model: Any, frame: Any, motion_rois: Sequence[Sequence[int]],
                    full_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not motion_rois:
            return []
        h, w = frame.shape[:2]
        rx1, ry1, rx2, ry2 = map(int, motion_rois[0])
        area = (rx2 - rx1) * (ry2 - ry1)
        if area < 400 or area >= 0.15 * h * w:
            return []
        nearby = sum(
            rx1 <= (box[0] + box[2]) * 0.5 <= rx2 and ry1 <= (box[1] + box[3]) * 0.5 <= ry2
            for box in (item["bbox"] for item in full_boxes)
        )
        if nearby >= 2:
            return []
        pad_x, pad_y = max(24, int((rx2 - rx1) * 0.4)), max(24, int((ry2 - ry1) * 0.4))
        cx1, cy1 = max(0, rx1 - pad_x), max(0, ry1 - pad_y)
        crop = frame[cy1:min(h, ry2 + pad_y), cx1:min(w, rx2 + pad_x)]
        if crop.size == 0:
            return []
        try:
            results = model.predict(crop, classes=EDGE_YOLO_CLASSES, conf=0.22, imgsz=640, verbose=False)
        except Exception as exc:
            print(f"[EdgeCCTV] ROI zoom failed ({type(exc).__name__}); keeping full-frame tracks.")
            return []
        extra = []
        if results and results[0].boxes is not None:
            for item in self._pretracker_boxes(results[0].boxes):
                x1, y1, x2, y2 = item["bbox"]
                mapped = [x1 + cx1, y1 + cy1, x2 + cx1, y2 + cy1]
                if not any(bbox_iou(mapped, det["bbox"]) >= 0.5 for det in [*full_boxes, *extra]):
                    extra.append({**item, "origin": "roi_frame_box", "bbox": mapped})
        return extra

    @staticmethod
    def _pretracker_boxes(boxes: Any) -> List[Dict[str, Any]]:
        return [
            {"bbox": bbox.tolist(), "cls_id": int(cls), "conf": float(conf), "origin": "full_frame_proposal"}
            for bbox, cls, conf in zip(
                boxes.xyxy.cpu().numpy(), boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy()
            )
        ]

    def _capture_tracker_input(self, camera_id: str, predictor: Any) -> None:
        # Installed before Ultralytics registers its tracking callback, which mutates results.
        if predictor.args.mode != "track":
            return
        for result in predictor.results:
            proposals = self._pretracker_boxes(result.boxes)
            zoom = []
            rois = self._tracking_rois.get(camera_id, ())
            if self.merge_roi_tracks and rois:
                if camera_id not in self._crop_models:
                    from ultralytics import YOLO

                    try:
                        self._crop_models[camera_id] = YOLO(self.yolo_weights)
                    except Exception as exc:
                        print(f"[EdgeCCTV] ROI model failed ({type(exc).__name__}); keeping full-frame tracks.")
                        self._crop_models[camera_id] = None
                crop_model = self._crop_models[camera_id]
                if crop_model is not None:
                    zoom = self._zoom_boxes(crop_model, result.orig_img, rois, proposals)
                if zoom:
                    import torch

                    data = result.boxes.data
                    rows = [item["bbox"] + [item["conf"], item["cls_id"]] for item in zoom]
                    result.update(boxes=torch.cat((data, data.new_tensor(rows)), dim=0))
            if self.frame_trace_jsonl is not None:
                self._proposal_traces[camera_id] = {"proposals": [*proposals, *zoom]}

    def _detect_and_track(
        self,
        camera_id: str,
        frame_bgr: Any,
        source_type: str,
        motion_rois: Sequence[Sequence[int]],
    ) -> List[Dict[str, Any]]:
        if source_type == "demo":
            return self._fallback_tracker.track(camera_id, frame_bgr)

        if not self._yolo_available:
            return []

        try:
            if camera_id not in self._yolo_models:
                from ultralytics import YOLO  # type: ignore

                model = YOLO(self.yolo_weights)
                if self.frame_trace_jsonl is not None or self.merge_roi_tracks:
                    model.add_callback("on_predict_postprocess_end", lambda p: self._capture_tracker_input(camera_id, p))
                self._yolo_models[camera_id] = model
            import torch  # type: ignore

            model = self._yolo_models[camera_id]
            if self.merge_roi_tracks:
                self._tracking_rois[camera_id] = motion_rois
            imgsz = self.detector_imgsz or (960 if torch.cuda.is_available() else 640)
            results = model.track(
                frame_bgr,
                persist=True,
                tracker=self.tracker_yaml,
                classes=EDGE_YOLO_CLASSES,
                conf=self.detector_conf,
                imgsz=imgsz,
                verbose=False,
            )
            dets: List[Dict[str, Any]] = []
            if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                clss = boxes.cls.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                if boxes.id is not None:
                    ids = boxes.id.cpu().numpy()
                    for box, cls_id, conf, tid in zip(xyxy, clss, confs, ids):
                        dets.append(
                            {
                                "track_id": int(tid),
                                "origin": "full_frame_track",
                                "cls_id": int(cls_id),
                                "conf": float(conf),
                                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                            }
                        )

            if self.enable_small_roi_zoom and not self.merge_roi_tracks:
                dets.extend(self._zoom_boxes(model, frame_bgr, motion_rois, dets))
            return dets
        except Exception as exc:
            print(f"[EdgeCCTV] YOLO/BoT-SORT error ({exc}); disabling YOLO for this run.")
            self._yolo_available = False
            return []

    def _verify_stage2(
        self,
        ring_buf: FrameRingBuffer,
        kin: Dict[str, Any],
        source_type: str,
        diagnostics: Dict[str, Any],
    ) -> Tuple[bool, float, bool]:
        diag = float(kin["kinematic_anomaly_score"]) * 0.45
        if not kin["should_trigger_verifier"]:
            return False, diag, False
        is_demo = source_type == "demo"
        trained = self.verifier.mode == "r2plus1d_trained"
        entries = (
            ring_buf.get_recent_entries(self.verifier.num_frames)
            if self.verifier_window_s is None
            else ring_buf.sample_past_window(self.verifier_window_s, self.verifier.num_frames)
        )
        diagnostics["context_ready"] = len(entries) == self.verifier.num_frames
        if not diagnostics["context_ready"] or not (trained or is_demo):
            return False, diag, False
        diagnostics["verifier_window"] = [entries[0][0], entries[-1][0]]
        diagnostics["verifier_distinct_frames"] = len({timestamp for timestamp, _ in entries})
        res = self.verifier.verify(
            frames_bgr=[frame for _, frame in entries],
            roi_xyxy=kin.get("candidate_roi") or None,
            kinematic_score=kin["kinematic_anomaly_score"],
        )
        if trained:
            score = float(res["verifier_prob"])
            return True, score, score >= self.verifier.alert_threshold
        score = float(res["crash_probability"])
        return True, score, score >= STAGE2_CONFIRM_THRESHOLD

    def _emit_fact(self, pending: _PendingIncidentEvidence, post_frame: Any) -> CCTVIncidentFact:
        import cv2  # type: ignore

        inc_dir = self.evidence_dir / pending.incident_id
        inc_dir.mkdir(parents=True, exist_ok=True)

        pre_masked = mask_privacy_strips(pending.pre_frame)
        imp_masked = mask_privacy_strips(pending.impact_frame)
        post_src = post_frame if post_frame is not None else pending.impact_frame
        post_masked = mask_privacy_strips(post_src)
        roi_crop = extract_roi_zoom_crop(pending.impact_frame, pending.bbox_roi)

        pre_path = inc_dir / "pre_m1s.jpg"
        imp_path = inc_dir / "impact_0s.jpg"
        post_path = inc_dir / "post_p1s.jpg"
        crop_path = inc_dir / "roi_crop.jpg"
        sb_path = inc_dir / "storyboard.jpg"

        cv2.imwrite(str(pre_path), pre_masked, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cv2.imwrite(str(imp_path), imp_masked, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cv2.imwrite(str(post_path), post_masked, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        cv2.imwrite(str(crop_path), roi_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        render_3keyframe_storyboard(
            pre_masked,
            imp_masked,
            post_masked,
            roi_xyxy=None,
            title_text=f"{pending.incident_id} | {pending.location_name}",
            out_path=sb_path,
        )

        fh, fw = pending.frame_shape
        roi = pending.bbox_roi if len(pending.bbox_roi) == 4 else [0, 0, fw, fh]
        bbox_norm = [
            round(max(0.0, min(1.0, roi[0] / max(1.0, float(fw)))), 4),
            round(max(0.0, min(1.0, roi[1] / max(1.0, float(fh)))), 4),
            round(max(0.0, min(1.0, roi[2] / max(1.0, float(fw)))), 4),
            round(max(0.0, min(1.0, roi[3] / max(1.0, float(fh)))), 4),
        ]
        roi_area_ratio = round(
            max(0.0, (bbox_norm[2] - bbox_norm[0]) * (bbox_norm[3] - bbox_norm[1])),
            5,
        )
        col_code, col_vi = normalize_collision_type(pending.collision_type_raw)

        post_state = "stopped_one" if "decel" in pending.trigger_reason.lower() or "stop" in pending.trigger_reason.lower() else "unobserved"
        if "fall" in pending.trigger_reason.lower():
            post_state = "stopped_both"

        fact = CCTVIncidentFact(
            incident_id=pending.incident_id,
            event_ts=utc_iso_from_epoch(pending.impact_epoch_s),
            ingest_ms=int(time.time() * 1000.0),
            camera_id=pending.camera_id,
            location_name=pending.location_name,
            camera_type="cctv",
            source_uri=pending.source_uri,
            impact_time_s=round(pending.impact_time_s, 2),
            event_stage=pending.event_stage,
            collision_type=col_code,
            collision_type_vi=col_vi,
            involved_vehicles=pending.involved_vehicles,
            involved_track_ids=list(pending.involved_track_ids),
            bbox_roi=[int(v) for v in roi],
            bbox_norm=bbox_norm,
            roi_area_ratio=roi_area_ratio,
            kinematic_score=round(pending.kinematic_score, 4),
            stage2_prob=round(pending.stage2_prob, 4),
            calibrated_confidence=round(pending.calibrated_conf, 4),
            motion_energy=round(pending.motion_energy, 5),
            bg_global_flow_median=round(pending.bg_global_flow_median, 4),
            fps_source=round(pending.fps_source, 2),
            edge_latency_ms=round(pending.edge_latency_ms, 2),
            post_impact_state=post_state,
            evidence_frames={
                "pre_m1s": str(pre_path),
                "impact_0s": str(imp_path),
                "post_p1s": str(post_path),
                "roi_crop": str(crop_path),
                "storyboard": str(sb_path),
            },
            privacy_masked=True,
            trigger_reason=pending.trigger_reason,
        )

        payload_json = fact.to_json()
        if self._producer is not None and not self.dry_run:
            self._producer.produce(
                topic=self.topic,
                key=fact.camera_id.encode("utf-8"),
                value=payload_json.encode("utf-8"),
            )
            self._producer.poll(0)

        if self.output_jsonl is not None:
            with self.output_jsonl.open("a", encoding="utf-8") as fh_out:
                fh_out.write(payload_json + "\n")

        self._stats["incidents_emitted"] += 1
        emitted_at = time.time()
        self._trace_frame(
            fact.camera_id, pending.impact_time_s, "incident_emitted",
            incident_id=fact.incident_id, emitted_epoch_s=emitted_at, impact_epoch_s=pending.impact_epoch_s,
            queue_to_emit_ms=max(0.0, round(emitted_at * 1000.0 - pending.ingest_ms, 2)),
            involved_track_ids=fact.involved_track_ids,
        )
        print(
            f"[EdgeCCTV] Emitted {fact.incident_id} | cam={fact.camera_id} "
            f"| type={fact.collision_type} | P2={fact.stage2_prob:.3f} | roi_ratio={fact.roi_area_ratio:.4f}"
        )
        return fact

    def _flush_ready_pending(self, current_epoch_s: float, latest_frame: Any, force_all: bool = False) -> List[CCTVIncidentFact]:
        emitted: List[CCTVIncidentFact] = []
        still_waiting: List[_PendingIncidentEvidence] = []
        for item in self._pending_evidence:
            if force_all or current_epoch_s >= item.post_target_epoch_s:
                emitted.append(self._emit_fact(item, latest_frame))
            else:
                still_waiting.append(item)
        self._pending_evidence = still_waiting
        return emitted

    def process_frame(
        self,
        camera_id: str,
        location_name: str,
        source_uri: str,
        source_type: str,
        frame_bgr: Any,
        frame_epoch_s: float,
        impact_time_s: float,
        fps_source: float,
        frame_idx: Optional[int] = None,
        clock_source: str = "nominal_fps",
        replay_lag_ms: Optional[float] = None,
    ) -> List[CCTVIncidentFact]:
        """Process one CCTV frame through Stage 0 -> Stage 1 -> Stage 2 -> Evidence packager."""
        t0 = time.perf_counter()
        self._stats["frames_total"] += 1

        ring_buf = self._ring_buffers.setdefault(
            camera_id, FrameRingBuffer(max_seconds=RING_BUFFER_SECONDS, fps=max(1.0, fps_source))
        )
        ring_buf.append(frame_epoch_s, frame_bgr)

        emitted = self._flush_ready_pending(frame_epoch_s, frame_bgr, force_all=False)

        motion_filter = self._motion_filters.setdefault(camera_id, CCTVStaticMotionFilter())
        motion = motion_filter.update(frame_bgr, frame_epoch_s)
        frame_details = {
            "frame_idx": frame_idx, "clock_source": clock_source, "replay_lag_ms": replay_lag_ms,
            "motion_energy": float(motion["motion_energy"]), "motion_rois": motion["motion_rois"],
        }

        if self.enable_motion_gate and not motion["is_active"]:
            self._stats["frames_skipped_motion"] += 1
            self._trace_frame(camera_id, impact_time_s, "motion_gate_skip",
                              processing_ms=round((time.perf_counter() - t0) * 1000, 2), **frame_details)
            return emitted

        self._stats["frames_yolo_active"] += 1
        self._proposal_traces.pop(camera_id, None)
        detect_start = time.perf_counter()
        detections = self._detect_and_track(camera_id, frame_bgr, source_type, motion["motion_rois"])
        detect_ms = (time.perf_counter() - detect_start) * 1000.0
        kin = self.kinematics.update(
            camera_id=camera_id,
            # Crop-only detections have no persistent association. Never infer speed
            # or a collision trajectory from their per-frame ordering.
            detections=[d for d in detections if d.get("origin") != "roi_frame_box"],
            timestamp=frame_epoch_s,
            frame_shape=(frame_bgr.shape[0], frame_bgr.shape[1]),
        )

        verifier_diag: Dict[str, Any] = {}
        triggered, stage2_prob, is_hit = self._verify_stage2(ring_buf, kin, source_type, verifier_diag)
        if triggered:
            self._stats["stage2_triggers"] += 1

        alert_diagnostics: Optional[Dict[str, str]] = {} if self.frame_trace_jsonl is not None else None
        fire_alert = self.cooldown.record_and_check(
            camera_id=camera_id,
            timestamp=frame_epoch_s,
            is_hit=is_hit,
            bbox_roi=kin.get("candidate_roi"),
            involved_track_ids=kin.get("involved_track_ids"),
            diagnostics=alert_diagnostics,
        )

        if self.frame_trace_jsonl is not None:
            if triggered:
                status = "verified_hit" if is_hit else "verified_below_threshold"
            elif not self._yolo_available and source_type != "demo":
                status = "detector_unavailable"
            elif not kin["should_trigger_verifier"]:
                status = "kinematic_gate_skip"
            elif not verifier_diag["context_ready"]:
                status = "insufficient_video_context"
            else:
                status = "trained_verifier_unavailable"
            verifier_window = verifier_diag.get("verifier_window")
            self._trace_frame(
                camera_id, impact_time_s, status,
                **frame_details,
                **self._proposal_traces.pop(camera_id, {}),
                **(alert_diagnostics or {}),
                detector_conf=self.detector_conf,
                detection_tracking_ms=round(detect_ms, 2),
                small_box_motion_filter=self.kinematics.enable_small_box_motion_filter,
                boxes=[
                    {"track_id": (None if d.get("origin") == "roi_frame_box" else int(d["track_id"])),
                     "origin": d.get("origin", "demo_track"),
                     "confidence": float(d["conf"]), "cls_id": d.get("cls_id"),
                     "bbox": [float(x) for x in d["bbox"]]}
                    for d in detections
                ],
                kinematic_score=float(kin["kinematic_anomaly_score"]),
                kinematic_trigger=bool(kin["should_trigger_verifier"]),
                kinematic_candidates=kin.get("kinematic_candidates", []),
                involved_track_ids=kin.get("involved_track_ids", []),
                trigger_reason=kin.get("trigger_reason"),
                candidate_roi=[int(x) for x in (kin.get("candidate_roi") or [])],
                verifier_mode=self.verifier.mode,
                verifier_score=stage2_prob if triggered else None,
                verifier_threshold=self.verifier.alert_threshold if triggered and self.verifier.mode == "r2plus1d_trained" else (
                    STAGE2_CONFIRM_THRESHOLD if triggered else None
                ),
                alert_queued=bool(fire_alert),
                queued_epoch_s=time.time() if fire_alert else None,
                verifier_window_s=(
                    [round(impact_time_s + ts - frame_epoch_s, 6) for ts in verifier_window]
                    if verifier_window else None
                ),
                verifier_distinct_frames=verifier_diag.get("verifier_distinct_frames"),
                processing_ms=round((time.perf_counter() - t0) * 1000, 2),
            )

        if fire_alert:
            edge_ms = (time.perf_counter() - t0) * 1000.0
            pre_frames = ring_buf.get_window(frame_epoch_s - 1.25, frame_epoch_s - 0.75)
            pre_frame = pre_frames[0] if pre_frames else frame_bgr
            inc_id = make_incident_id(camera_id, frame_epoch_s)
            cal_conf = calibrate_confidence_score(stage2_prob, threshold=self.verifier.alert_threshold)
            self._pending_evidence.append(
                _PendingIncidentEvidence(
                    incident_id=inc_id,
                    camera_id=camera_id,
                    location_name=location_name,
                    source_uri=source_uri,
                    impact_epoch_s=frame_epoch_s,
                    impact_time_s=impact_time_s,
                    ingest_ms=int(time.time() * 1000.0),
                    fps_source=fps_source,
                    frame_shape=(int(frame_bgr.shape[0]), int(frame_bgr.shape[1])),
                    pre_frame=pre_frame.copy(),
                    impact_frame=frame_bgr.copy(),
                    bbox_roi=[int(v) for v in (kin.get("candidate_roi") or [])],
                    collision_type_raw=str(kin.get("collision_type") or ""),
                    involved_vehicles=str(kin.get("involved_vehicles") or ""),
                    involved_track_ids=[int(x) for x in kin.get("involved_track_ids", [])],
                    kinematic_score=float(kin.get("kinematic_anomaly_score", 0.0)),
                    stage2_prob=float(stage2_prob),
                    calibrated_conf=float(cal_conf),
                    motion_energy=float(motion["motion_energy"]),
                    bg_global_flow_median=float(motion["bg_global_flow_median"]),
                    edge_latency_ms=edge_ms,
                    trigger_reason=str(kin.get("trigger_reason") or "kinematic_and_stage2"),
                    event_stage="confirmed",
                    post_target_epoch_s=frame_epoch_s + 1.0,
                )
            )
        return emitted

    def run_source(
        self,
        source: str,
        camera_id: str = "CAM_CCTV_01",
        location_name: str = "CCTV Intersection",
        replay_paced: bool = False,
        max_seconds: float = 0.0,
        loop_forever: bool = False,
    ) -> List[CCTVIncidentFact]:
        """Ingest frames from RTSP / HLS (.m3u8) / local video / `demo:cam01`."""
        import cv2  # type: ignore

        source_type = "video"
        resolved = source
        if source.startswith("demo:"):
            source_type = "demo"
            key = source.split(":", 1)[1]
            demo_map = generate_demo_cctv_videos(DEMO_VIDEOS_DIR)
            resolved = str(demo_map.get(key, next(iter(demo_map.values()))))
        elif source.startswith(("rtsp://", "http://", "https://")):
            source_type = "live"

        all_emitted: List[CCTVIncidentFact] = []
        last_frame: Any = None
        last_ts = time.time()
        start_wall = time.monotonic()

        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(resolved)
            if not cap.isOpened():
                cap.release()
                if source_type == "live" and loop_forever:
                    time.sleep(2.0)
                    continue
                raise RuntimeError(f"Cannot open CCTV source: {resolved}")

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not (1.0 <= src_fps <= 120.0):
                src_fps = self.target_fps
            stride = max(1, int(round(src_fps / max(1.0, self.target_fps))))
            eff_fps = src_fps / float(stride)
            sampler = TimestampSampler(min(src_fps, self.target_fps)) if self.timestamp_sampling else None
            media_clock = MediaClock(src_fps) if sampler is not None else None
            if sampler is not None:
                eff_fps = min(src_fps, self.burst_fps or self.target_fps)
            previous_gray = None
            burst_until = -1.0

            frame_idx = 0
            base_epoch = time.time()
            try:
                while not self._stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        break
                    current_idx = frame_idx
                    frame_idx += 1
                    video_t, clock_source = float(current_idx) / src_fps, "nominal_fps"
                    if media_clock is not None:
                        video_t, clock_source = media_clock.read(cap.get(cv2.CAP_PROP_POS_MSEC))
                    if max_seconds > 0.0 and video_t > max_seconds:
                        break
                    if self.burst_fps is not None:
                        gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
                        if previous_gray is not None and cv2.mean(cv2.absdiff(gray, previous_gray))[0] >= 2.0:
                            burst_until = video_t + 1.0
                        previous_gray = gray
                    burst_rate = min(src_fps, self.burst_fps) if video_t <= burst_until else None
                    selected = sampler.select(video_t, burst_rate) if sampler is not None else current_idx % stride == 0
                    if not selected:
                        self._trace_frame(
                            camera_id, video_t, "sampling_skip", frame_idx=current_idx, clock_source=clock_source,
                        )
                        continue
                    replay_lag_ms = None
                    if replay_paced:
                        due = start_wall + video_t
                        wait = due - time.monotonic()
                        if wait > 0:
                            time.sleep(wait if sampler is not None else min(wait, 0.25))
                        replay_lag_ms = max(0.0, (time.monotonic() - due) * 1000.0)
                    frame_epoch_s = time.time() if source_type == "live" and sampler is None else base_epoch + video_t
                    last_frame = frame
                    last_ts = frame_epoch_s
                    emitted = self.process_frame(
                        camera_id=camera_id,
                        location_name=location_name,
                        source_uri=source,
                        source_type=source_type,
                        frame_bgr=frame,
                        frame_epoch_s=frame_epoch_s,
                        impact_time_s=video_t,
                        fps_source=eff_fps,
                        frame_idx=current_idx,
                        clock_source=clock_source,
                        replay_lag_ms=replay_lag_ms,
                    )
                    all_emitted.extend(emitted)
            finally:
                cap.release()

            if not loop_forever or self._stop_event.is_set():
                break

        all_emitted.extend(self._flush_ready_pending(last_ts, last_frame, force_all=True))
        if self._producer is not None:
            self._producer.flush(timeout=5.0)
        return all_emitted

    def stop(self) -> None:
        self._stop_event.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Edge/CCTV Ingestion Service -> Kafka incidents.facts")
    parser.add_argument("--source", default="", help="RTSP URL, HLS .m3u8, local video, or demo:cam01")
    parser.add_argument("--camera-id", default="CAM_CCTV_01")
    parser.add_argument("--location", default="CCTV Fixed Intersection")
    parser.add_argument("--cameras-config", default="", help="Optional cameras_config.json for multi-camera mode")
    parser.add_argument("--bootstrap-servers", default=KAFKA_BOOTSTRAP_SERVERS)
    parser.add_argument("--topic", default=TOPIC_INCIDENT_FACTS)
    parser.add_argument("--weights", default="yolo26s.pt")
    parser.add_argument("--tracker", choices=("botsort", "bytetrack"), default="botsort")
    parser.add_argument("--verifier-ckpt", default="")
    parser.add_argument("--output-jsonl", default="")
    parser.add_argument("--dry-run", action="store_true", help="Do not publish to Kafka; write JSONL/evidence only")
    parser.add_argument("--replay", action="store_true", help="Pace file playback to source FPS")
    parser.add_argument("--loop", action="store_true", help="Loop source / reconnect RTSP continuously")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--target-fps", type=float, default=TARGET_STREAM_FPS)
    parser.add_argument("--disable-motion-gate", action="store_true")
    parser.add_argument("--enable-small-box-motion-filter", action="store_true",
                        help="Ablation: suppress subpixel/small bouncing-box motion without changing the box")
    parser.add_argument("--disable-small-roi-zoom", action="store_true", help="Ablation: disable zoom pass")
    parser.add_argument("--detector-conf", type=float, default=0.25,
                        help="YOLO minimum proposal confidence, not the event alert threshold")
    parser.add_argument("--frame-trace-jsonl", default="",
                        help="Append frame-level decisions and boxes (dry-run single local file only)")
    parser.add_argument("--detector-imgsz", type=int, help="Override the full-frame YOLO resolution")
    parser.add_argument("--tracker-yaml", type=Path, help="Load an explicit tracker configuration")
    parser.add_argument("--timestamp-sampling", action="store_true", help="Sample by elapsed time rather than stride")
    parser.add_argument("--burst-fps", type=float, help="With timestamp sampling, increase cadence on frame motion")
    parser.add_argument("--verifier-window-s", type=float, help="Sample the verifier input over a fixed past window")
    parser.add_argument("--merge-roi-tracks", action="store_true", help="Associate nonduplicate zoom boxes in the full-frame tracker")

    args = parser.parse_args()
    if args.frame_trace_jsonl and (not args.dry_run or not args.source or not Path(args.source).is_file() or args.loop):
        parser.error("--frame-trace-jsonl requires --dry-run and a single local file without --loop")
    if not 0 < args.detector_conf <= 1:
        parser.error("--detector-conf must be in (0, 1]")

    worker = EdgeCCTVIngestionWorker(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        yolo_weights=args.weights,
        tracker=args.tracker,
        verifier_ckpt=args.verifier_ckpt or None,
        dry_run=args.dry_run,
        output_jsonl=Path(args.output_jsonl) if args.output_jsonl else None,
        enable_motion_gate=not args.disable_motion_gate,
        enable_small_roi_zoom=not args.disable_small_roi_zoom,
        target_fps=args.target_fps,
        enable_small_box_motion_filter=args.enable_small_box_motion_filter,
        detector_conf=args.detector_conf,
        frame_trace_jsonl=Path(args.frame_trace_jsonl) if args.frame_trace_jsonl else None,
        detector_imgsz=args.detector_imgsz,
        tracker_yaml=args.tracker_yaml,
        timestamp_sampling=args.timestamp_sampling,
        burst_fps=args.burst_fps,
        verifier_window_s=args.verifier_window_s,
        merge_roi_tracks=args.merge_roi_tracks,
    )

    def _handle_sig(_sig: int, _frame: Any) -> None:
        worker.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    if args.source:
        emitted = worker.run_source(
            source=args.source,
            camera_id=args.camera_id,
            location_name=args.location,
            replay_paced=args.replay,
            max_seconds=args.max_seconds,
            loop_forever=args.loop,
        )
        stats = worker.stats
        if args.frame_trace_jsonl and worker._yolo_models:
            import torch

            if torch.cuda.is_available():
                stats["gpu_peak_torch_mib"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        print(f"[EdgeCCTV] Done. stats={json.dumps(stats, ensure_ascii=False)} emitted={len(emitted)}")
        return

    cameras = load_cameras_config(Path(args.cameras_config) if args.cameras_config else None)
    enabled = [c for c in cameras if c.get("enabled", True)]
    threads: List[threading.Thread] = []
    for cam in enabled:
        t = threading.Thread(
            target=worker.run_source,
            kwargs={
                "source": str(cam["source"]),
                "camera_id": str(cam["camera_id"]),
                "location_name": str(cam.get("location_name", cam["camera_id"])),
                "replay_paced": True,
                "max_seconds": args.max_seconds,
                "loop_forever": args.loop,
            },
            daemon=True,
        )
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    print(f"[EdgeCCTV] Multi-camera done. stats={json.dumps(worker.stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
