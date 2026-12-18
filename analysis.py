"""Vehicle tracking and *candidate* incident detection; not a crash classifier."""

import csv
import json
import math
import shutil
import subprocess
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml

from temporal import CausalImpactMonitor, load_checkpoint
from src.collision_v3 import (
    RoadPlaneProjector,
    TrackingSanitizer,
    VirtualLaneModel,
    _bbox_ios,
    _box_edge_gap,
    classify_contact_zone,
    compute_dcpa_tcpa,
    evaluate_post_impact_v3,
)
from src.crash_verifier import calibrate_confidence_score
from src.kinematics_tracker import (
    PERSPECTIVE_Y_SCALE,
    _expand_stage2_context_roi,
    _expand_union_roi,
    classify_collision_mechanism,
    format_vehicle_vi,
)
from src.vlm_narrator import build_forensic_incident_report, render_3keyframe_storyboard

VEHICLES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
UPLOAD_CLASSES = VEHICLES | {0, 1}  # Include pedestrians and cyclists when they interact with a vehicle.
FIELDS = ("time_s", "frame", "track_id", "class", "confidence",
          "x1", "y1", "x2", "y2", "foot_x", "foot_y", "speed_px_s")

DEFAULT_YOLO_WEIGHTS = "yolo26s.pt"
TRAJECTORY_WINDOW_SEC = 1.0  # Sliding 1.0s trajectory window for sudden impact cues
VERIFIER_WINDOWS_SEC = (0.75, 1.0, 1.25)
VERIFIER_WINDOW_SEC = 1.25
VERIFIER_STRIDE_SEC = 0.25
MIN_VERIFIER_SPAN_SEC = 0.35
PAIR_CONTACT_SEARCH_SEC = 1.20
CLIP_PRE_SECONDS = 2.5       # Capture 2.5s before impact
CLIP_POST_SECONDS = 2.5      # Capture 2.5s after impact


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _perspective_ground_distance(a, b, y_scale: float = PERSPECTIVE_Y_SCALE):
    """CCTV ground-plane distance compensating vertical perspective foreshortening."""
    return math.hypot(a[0] - b[0], (a[1] - b[1]) * float(y_scale))


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = ix * iy
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1, area_a + area_b - intersection)


def _velocity_vector(segment):
    """Return (vx, vy, speed) across a list of (frame_index, time_s, foot) tuples."""
    if len(segment) < 2:
        return 0.0, 0.0, 0.0
    dt = max(segment[-1][1] - segment[0][1], 1e-3)
    vx = (segment[-1][2][0] - segment[0][2][0]) / dt
    vy = (segment[-1][2][1] - segment[0][2][1]) / dt
    return vx, vy, math.hypot(vx, vy)


def _displacement(segment):
    """Return Euclidean pixel displacement between first and last point of a segment."""
    if len(segment) < 2:
        return 0.0
    return _distance(segment[0][2], segment[-1][2])


def _angle_between_deg(v1, v2):
    """Return angle in degrees [0, 180] between two 2D vectors."""
    m1 = math.hypot(v1[0], v1[1])
    m2 = math.hypot(v2[0], v2[1])
    if m1 < 1e-6 or m2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)))
    return math.degrees(math.acos(cos_t))


def load_detector(weights_name: str = DEFAULT_YOLO_WEIGHTS):
    """Load preferred YOLO26s weights from models/ (auto-download into models/ if online) with fallback."""
    models_dir = Path(__file__).parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    local_preferred = models_dir / weights_name
    if local_preferred.is_file():
        return YOLO(str(local_preferred)), Path(weights_name).stem.upper()
    try:
        model = YOLO(str(local_preferred))
        return model, Path(weights_name).stem.upper()
    except Exception:
        fallback = models_dir / "yolo11n.pt"
        return YOLO(str(fallback)), "YOLO11N (fallback)"


class CausalR2Plus1DMonitor:
    """Causal sliding-window adapter bridging src/crash_verifier.py R(2+1)D-18 into local analysis/stream."""

    def __init__(self, verifier, threshold: float = 0.58, consecutive: int = 2, cooldown: float = 5.0):
        self.verifier = verifier
        self.threshold = float(threshold)
        self.consecutive = int(consecutive)
        self.cooldown = float(cooldown)
        self.samples = deque(maxlen=16)
        self.sample_interval = 0.1
        self.next_sample = None
        self.last_sample = None
        self.sample_count = 0
        self.streak = 0
        self.last_alert = float("-inf")
        self.last_probability = None

    def update(self, frame, time_s: float, frame_index: int, active_roi=None, kinematic_score: float = 0.5):
        if self.last_sample is None or time_s - self.last_sample > 0.5:
            self.samples.clear()
            self.streak = 0
            self.sample_count = 0
            self.last_probability = None
            self.next_sample = time_s
        if time_s < self.next_sample - 1e-9:
            return None
        self.next_sample = max(self.next_sample + self.sample_interval, time_s)
        self.last_sample = time_s
        self.samples.append(frame.copy())
        self.sample_count += 1
        if len(self.samples) < 16 or self.sample_count % 4 != 0:
            return None
        # Evaluate on focused >=45% context ROI when a candidate/pair is active,
        # otherwise fall back to full-frame 3D CNN so solo crashes / occluded border impacts are never missed.
        res = self.verifier.verify(
            frames_bgr=list(self.samples),
            roi_xyxy=active_roi,
            kinematic_score=float(kinematic_score),
        )
        self.last_probability = float(res["verifier_prob"])
        cal_conf = float(res.get("calibrated_confidence", calibrate_confidence_score(self.last_probability, self.threshold)))
        self.streak = self.streak + 1 if self.last_probability >= self.threshold else 0
        if self.streak < self.consecutive or time_s - self.last_alert < self.cooldown:
            return None
        self.last_alert = time_s
        return {
            "time_s": round(time_s, 2),
            "frame": frame_index,
            "probability": round(self.last_probability, 3),
            "calibrated_confidence_pct": round(cal_conf * 100.0, 1),
            "status": "R(2+1)D-18 XÁC NHẬN (cần người xác minh)",
        }


class UploadedVideoVerifier:
    """Score overlapping scene windows and keep separate scores for each candidate ROI."""

    def __init__(self, monitor, window_seconds):
        self.verifier = monitor.verifier
        self.threshold = monitor.threshold
        self.window_seconds = window_seconds
        self.pending = []
        self.next_scene_end = MIN_VERIFIER_SPAN_SEC
        self.last_scene_end = None
        self.previous_scene_score = None
        self.scene_review = None

    def _score(self, buffer, end_s, roi=None, kinematic_score=0.0):
        start_s, last_s, frames = buffer.sample_window(
            end_s - self.window_seconds, end_s, self.verifier.num_frames,
        )
        if len(frames) < 3 or last_s - start_s < MIN_VERIFIER_SPAN_SEC - 1e-6:
            return None
        if roi is None:
            # Approximate the checkpoint's motion-focused crop without picking an unrelated vehicle pair.
            gray = [cv2.cvtColor(cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    for frame in frames]
            heatmaps = [cv2.absdiff(a, b) for a, b in zip(gray, gray[1:])]
            peak = max(range(len(heatmaps)), key=lambda i: heatmaps[i].mean())
            heat = np.mean(heatmaps[max(0, peak - 1):peak + 2], axis=0)
            cutoff = float(np.percentile(heat, 88))
            if cutoff > 4.0:
                ys, xs = np.where(heat >= cutoff)
                h, w = frames[0].shape[:2]
                x1, x2 = np.percentile(xs, [10, 90]) * w / 96
                y1, y2 = np.percentile(ys, [10, 90]) * h / 72
                roi = _expand_stage2_context_roi([(x1, y1, x2, y2)], (h, w))
        result = self.verifier.verify(frames_bgr=frames, roi_xyxy=roi, kinematic_score=kinematic_score)
        return {"start_s": start_s, "end_s": last_s, "time_s": round((start_s + last_s) / 2, 3),
                "prob": float(result["verifier_prob"])}

    def update_pairs(self, buffer, now_s, candidates=(), *, final=False):
        for event in candidates:
            event["visual_windows"] = []
            if event.get("stage2_roi"):
                self.pending.extend((event["time_s"] + offset, event) for offset in (0.25, 0.50))
        pending = []
        for end_s, event in self.pending:
            if now_s + 1e-6 < end_s and not final:
                pending.append((end_s, event))
                continue
            previous = event["visual_windows"]
            if previous and min(now_s, end_s) - previous[-1]["end_s"] < VERIFIER_STRIDE_SEC / 2:
                continue
            score = self._score(buffer, min(now_s, end_s), event["stage2_roi"], event["kinematic_score"])
            if score is not None and score["start_s"] <= event["time_s"] <= score["end_s"]:
                event["visual_windows"].append(score)
        self.pending = pending

    def rescore_pair(self, cap, event, fps, size, last_frame):
        """Score around the revised contact from source frames, including at EOF."""
        t0 = event["frame"] / fps
        first = max(0, math.ceil((t0 + VERIFIER_STRIDE_SEC - self.window_seconds) * fps - 1e-6))
        last = min(last_frame, math.floor((t0 + 2 * VERIFIER_STRIDE_SEC) * fps + 1e-6))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        buffer = EvidenceClipBuffer(fps)
        for index in range(first, last + 1):
            ok, frame = cap.read()
            if not ok:
                break
            buffer.append(index / fps, cv2.resize(frame, size))
        event["visual_windows"] = []
        for offset in (VERIFIER_STRIDE_SEC, 2 * VERIFIER_STRIDE_SEC):
            end = min(last / fps, t0 + offset)
            previous = event["visual_windows"]
            if previous and end - previous[-1]["end_s"] < VERIFIER_STRIDE_SEC / 2:
                continue
            score = self._score(buffer, end, event["stage2_roi"], event["kinematic_score"])
            if score is not None and score["start_s"] <= t0 <= score["end_s"]:
                previous.append(score)

    def update_scene(self, buffer, now_s, *, final=False):
        if final:
            if self.last_scene_end is not None and now_s - self.last_scene_end < 0.10:
                return None
        elif now_s + 1e-6 < self.next_scene_end:
            return None
        score = self._score(buffer, now_s)
        if score is not None:
            self.last_scene_end = now_s
            self.next_scene_end = now_s + VERIFIER_STRIDE_SEC
            previous = self.previous_scene_score
            threshold = max(0.70, self.threshold)
            short_clip = final and previous is None and score["prob"] >= max(0.85, threshold)
            repeated = previous is not None and score["start_s"] <= previous["end_s"] and min(score["prob"], previous["prob"]) >= threshold
            if (short_clip or repeated) and (self.scene_review is None or score["prob"] > self.scene_review["prob"]):
                self.scene_review = score
            self.previous_scene_score = score
        return score


def load_stage2_monitor(model_device: str):
    """Auto-load R(2+1)D-18 checkpoint (from Colab Notebook 01) first, else ImpactNet, else None."""
    models_dir = Path(__file__).parent / "models"
    r2p1d_ckpt = models_dir / "r2plus1d_crash_verifier.pt"
    if r2p1d_ckpt.is_file():
        try:
            from src.crash_verifier import SpatioTemporalCrashVerifier

            verifier = SpatioTemporalCrashVerifier(checkpoint_path=r2p1d_ckpt, device=model_device)
            if verifier.mode == "r2plus1d_trained":
                inp_size = verifier.input_size
                label = f"R(2+1)D-18 v2 ({inp_size}x{inp_size})" if inp_size >= 160 else "R(2+1)D-18"
                return CausalR2Plus1DMonitor(verifier, threshold=verifier.alert_threshold), label
        except Exception as exc:
            print(f"[Local] Không tải được R(2+1)D-18: {exc}")

    impact_ckpt = models_dir / "impactnet.pt"
    if impact_ckpt.is_file():
        temporal, threshold = load_checkpoint(impact_ckpt, model_device)
        return CausalImpactMonitor(temporal, model_device, threshold=threshold), "ImpactNet"
    return None, "kinematics"


class EvidenceClipBuffer:
    """Bounded RAM ring buffer holding the last (pre + post) seconds of frames for clip cropping."""

    def __init__(self, fps: float, pre_seconds: float = CLIP_PRE_SECONDS, post_seconds: float = CLIP_POST_SECONDS):
        self.fps = max(1.0, float(fps))
        self.pre_seconds = float(pre_seconds)
        self.post_seconds = float(post_seconds)
        self.max_seconds = self.pre_seconds + self.post_seconds + 1.5
        maxlen = max(16, int(round(self.max_seconds * self.fps)) + 8)
        self._frames = deque(maxlen=maxlen)

    def append(self, time_s: float, frame) -> None:
        ts = float(time_s)
        self._frames.append((ts, frame.copy() if hasattr(frame, "copy") else frame))
        cutoff = ts - self.max_seconds
        while len(self._frames) > 1 and self._frames[0][0] < cutoff:
            self._frames.popleft()

    def slice_window(self, start_s: float, end_s: float):
        return [f for ts, f in self._frames if start_s <= ts <= end_s]

    def sample_window(self, start_s, end_s, max_frames):
        samples = [(ts, frame) for ts, frame in self._frames if start_s - 1e-6 <= ts <= end_s + 1e-6]
        if not samples:
            return 0.0, 0.0, []
        if len(samples) > max_frames:
            step = (len(samples) - 1) / (max_frames - 1)
            samples = [samples[round(i * step)] for i in range(max_frames)]
        return samples[0][0], samples[-1][0], [frame for _, frame in samples]

    def __len__(self) -> int:
        return len(self._frames)


def _export_evidence_clip(frames, output_path: Path, fps: float, size: tuple[int, int]) -> bool:
    """Write buffered incident frames and transcode to browser-playable H.264 MP4."""
    if not frames:
        return False
    raw_tmp = output_path.with_name(output_path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        return False
    try:
        for frame in frames:
            if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                frame = cv2.resize(frame, size)
            writer.write(frame)
    finally:
        writer.release()

    if _encode_browser_video(raw_tmp, output_path):
        try:
            raw_tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return True
    try:
        raw_tmp.replace(output_path)
        return True
    except Exception:
        return False


class CandidateFinder:
    """Require sustained proximity plus a sudden kinematic cue within a 1.0s trajectory window."""

    def __init__(self, fps: float, window_seconds: float = TRAJECTORY_WINDOW_SEC):
        self.fps = max(1.0, float(fps))
        self.window_seconds = max(0.3, float(window_seconds))
        self.history = defaultdict(deque)
        self.bev_history = defaultdict(deque)
        self.aspect_history = defaultdict(deque)
        self.track_meta = {}
        self.lane_meta = {}
        self.pairs = {}
        self.sanitizer = TrackingSanitizer(preserve_established_pairs=True)
        self.projector = RoadPlaneProjector()
        self.lane_model = VirtualLaneModel()

    def get_trail(self, track_id: int):
        """Return recent (x, y) foot coordinates within the 1.0s window."""
        return [item[2] for item in self.history.get(track_id, ())]

    def find_active_pair_roi(self, tracks, frame_shape):
        """Return (context_roi, proxy_kinematic_score) for a close foreground pair, or (None, 0.0)."""
        min_max_h = max(20.0, float(frame_shape[0]) * 0.045)
        min_min_h = max(14.0, float(frame_shape[0]) * 0.028)
        best_gap = float("inf")
        best_boxes = None
        best_iou = 0.0
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                if max(a["height"], b["height"]) < min_max_h or min(a["height"], b["height"]) < min_min_h:
                    continue
                size = max(16.0, (a["height"] + b["height"]) / 2.0)
                min_h = max(16.0, min(a["height"], b["height"]))
                gap = _perspective_ground_distance(a["foot"], b["foot"]) / size
                ov = _iou(a["box"], b["box"])
                ios = _bbox_ios(a["box"], b["box"])
                egap = _box_edge_gap(a["box"], b["box"])
                if (ov >= 0.06 or ios >= 0.14 or gap < 1.10 or egap <= max(14.0, 0.30 * min_h)) and gap < best_gap:
                    best_gap = gap
                    best_boxes = (a["box"], b["box"])
                    best_iou = max(ov, ios * 0.5)
        if best_boxes is None:
            return None, 0.0
        roi = _expand_stage2_context_roi(best_boxes, frame_shape, min_frac=0.45, margin_ratio=0.40)
        prox = max(min(1.0, best_iou * 2.0), max(0.0, 1.0 - best_gap / 1.5))
        return roi, round(min(1.0, prox * 0.65), 3)

    def examine(self, tracks, frame_index, time_s=None, frame_shape=None):
        now_s = float(time_s) if time_s is not None else float(frame_index) / self.fps
        cutoff = now_s - self.window_seconds
        for tid in [tid for tid, meta in self.track_meta.items() if meta["last_s"] < now_s - 5.0]:
            for histories in (self.history, self.bev_history, self.aspect_history, self.track_meta, self.lane_meta):
                histories.pop(tid, None)
        self.sanitizer.prune(now_s)
        self.pairs = {key: state for key, state in self.pairs.items() if now_s - state["seen"] <= 5.0}

        def _at_border(bx, h_img, w_img, pad=10.0):
            return bx[0] <= pad or bx[1] <= pad or bx[2] >= (w_img - pad) or bx[3] >= (h_img - pad)

        tracks = self.sanitizer.suppress_duplicate_tracks(tracks)
        for obj in tracks:
            tid = obj["id"]
            bx = obj["box"]
            t_info = self.sanitizer.update_track(tid, now_s, bx, frame_shape)
            hist = self.history[tid]
            if hist and now_s - hist[-1][1] > 0.30:
                hist.clear()
                self.bev_history[tid].clear()
                self.aspect_history[tid].clear()
            hist.append((frame_index, now_s, obj["foot"]))
            while len(hist) > 1 and hist[0][1] < cutoff:
                hist.popleft()
            self.projector.observe_vehicle(obj["foot"][1], obj["height"], frame_shape)
            bev_pt = self.projector.project(obj["foot"], frame_shape, local_height=obj["height"])
            b_hist = self.bev_history[tid]
            b_hist.append((frame_index, now_s, bev_pt))
            while len(b_hist) > 1 and b_hist[0][1] < cutoff:
                b_hist.popleft()
            bev_vx, bev_vy, _ = _velocity_vector(list(b_hist))
            self.lane_meta[tid] = self.lane_model.observe_and_classify(tid, now_s, bev_pt, (bev_vx, bev_vy))
            if frame_shape is None or not _at_border(bx, frame_shape[0], frame_shape[1]):
                ar = max(0.1, (bx[2] - bx[0]) / max(1.0, bx[3] - bx[1]))
                ah = self.aspect_history[tid]
                ah.append((now_s, ar))
                while len(ah) > 1 and ah[0][0] < cutoff:
                    ah.popleft()
            self.track_meta[tid] = {
                "cls": obj.get("cls", "car"),
                "conf": float(obj.get("conf", 0.0)),
                "last_s": now_s,
                "age_sec": t_info["age_sec"],
                "is_mature": t_info["is_mature"],
                "border_clipped": t_info["border_clipped"],
                "reliability": t_info["reliability"],
            }

        min_max_h = max(20.0, float(frame_shape[0]) * 0.045) if frame_shape is not None else 0.0
        min_min_h = max(14.0, float(frame_shape[0]) * 0.028) if frame_shape is not None else 0.0

        candidates = []
        for i, a in enumerate(tracks):
            for b in tracks[i + 1:]:
                if a.get("cls") == b.get("cls") == "person":
                    continue
                if frame_shape is not None and (
                    max(a["height"], b["height"]) < min_max_h or min(a["height"], b["height"]) < min_min_h
                ):
                    continue
                ma_meta = self.track_meta.get(a["id"], {})
                mb_meta = self.track_meta.get(b["id"], {})
                # V3.1: Skip freshly spawned (< 0.35s) border-clipped tracks unless deep engulfment (IoS >= 0.35)
                init_ios = _bbox_ios(a["box"], b["box"])
                if frame_shape is not None and init_ios < 0.35 and (
                    (not ma_meta.get("is_mature", True) and ma_meta.get("border_clipped", False))
                    or (not mb_meta.get("is_mature", True) and mb_meta.get("border_clipped", False))
                ):
                    continue
                key = tuple(sorted((a["id"], b["id"])))
                ha, hb = list(self.history[a["id"]]), list(self.history[b["id"]])
                if len(ha) < 3 or len(hb) < 3:
                    continue

                foot_gap = _perspective_ground_distance(a["foot"], b["foot"])
                size = max(16.0, (a["height"] + b["height"]) / 2.0)
                min_h = max(16.0, min(a["height"], b["height"]))
                normalized_gap = foot_gap / size
                overlap = _iou(a["box"], b["box"])
                ios = _bbox_ios(a["box"], b["box"])
                edge_gap = _box_edge_gap(a["box"], b["box"])
                # Perspective-scaled proximity + box edge-to-edge / IoS for size-asymmetric pairs (e.g. truck vs car)
                near = (
                    (normalized_gap < 1.5 and (overlap > 0.015 or normalized_gap < 0.75))
                    or (edge_gap <= max(16.0, 0.35 * min_h) and normalized_gap < 2.2)
                    or (ios >= 0.12)
                )

                shared_b = {obs[0]: obs for obs in hb}
                aligned = [(obs, shared_b[obs[0]]) for obs in ha if obs[0] in shared_b]
                old_gap = _perspective_ground_distance(aligned[0][0][2], aligned[0][1][2])
                closing = (old_gap - foot_gap) / size

                def _split_pre_recent(hist_list):
                    mid = max(2, len(hist_list) // 2)
                    pre = hist_list[:mid]
                    recent = hist_list[max(0, len(hist_list) - max(3, len(hist_list) // 3)):]
                    return pre, recent

                pre_a, rec_a = _split_pre_recent(ha)
                pre_b, rec_b = _split_pre_recent(hb)
                v_pre_a, v_rec_a = _velocity_vector(pre_a), _velocity_vector(rec_a)
                v_pre_b, v_rec_b = _velocity_vector(pre_b), _velocity_vector(rec_b)
                disp_pre_a, disp_rec_a = _displacement(pre_a), _displacement(rec_a)
                disp_pre_b, disp_rec_b = _displacement(pre_b), _displacement(rec_b)

                min_decel_spd = max(24.0, size * 0.75)
                min_decel_disp = max(10.0, size * 0.35)
                decel_a = (
                    max(0.0, (v_pre_a[2] - v_rec_a[2]) / v_pre_a[2])
                    if (v_pre_a[2] > min_decel_spd and disp_pre_a >= min_decel_disp)
                    else 0.0
                )
                decel_b = (
                    max(0.0, (v_pre_b[2] - v_rec_b[2]) / v_pre_b[2])
                    if (v_pre_b[2] > min_decel_spd and disp_pre_b >= min_decel_disp)
                    else 0.0
                )
                max_decel = max(decel_a, decel_b)
                abrupt = any(
                    vp[2] > min_decel_spd and dp >= min_decel_disp and vr[2] < vp[2] * 0.46
                    for vp, vr, dp in ((v_pre_a, v_rec_a, disp_pre_a), (v_pre_b, v_rec_b, disp_pre_b))
                )

                min_defl_pre_spd = max(22.0, size * 0.55)
                min_defl_rec_spd = max(18.0, size * 0.45)
                min_defl_pre_disp = max(8.0, size * 0.28)
                min_defl_rec_disp = max(6.0, size * 0.22)
                defl_a = (
                    _angle_between_deg((v_pre_a[0], v_pre_a[1]), (v_rec_a[0], v_rec_a[1]))
                    if (
                        v_pre_a[2] > min_defl_pre_spd and v_rec_a[2] > min_defl_rec_spd
                        and disp_pre_a >= min_defl_pre_disp and disp_rec_a >= min_defl_rec_disp
                    )
                    else 0.0
                )
                defl_b = (
                    _angle_between_deg((v_pre_b[0], v_pre_b[1]), (v_rec_b[0], v_rec_b[1]))
                    if (
                        v_pre_b[2] > min_defl_pre_spd and v_rec_b[2] > min_defl_rec_spd
                        and disp_pre_b >= min_defl_pre_disp and disp_rec_b >= min_defl_rec_disp
                    )
                    else 0.0
                )
                max_defl = max(defl_a, defl_b)
                heading_shock = max_defl >= 38.0

                def _box_deform(tid):
                    ah_list = list(self.aspect_history.get(tid, ()))
                    if len(ah_list) < 3:
                        return 0.0
                    base_ar = max(0.2, ah_list[0][1])
                    return abs(ah_list[-1][1] - base_ar) / base_ar

                box_deform = max(_box_deform(a["id"]), _box_deform(b["id"]))

                # Trajectory direction alignment to suppress parallel-lane overtaking & divided-highway passing
                cos_pre = 0.0
                if v_pre_a[2] > size * 0.40 and v_pre_b[2] > size * 0.40:
                    cos_pre = (v_pre_a[0] * v_pre_b[0] + v_pre_a[1] * v_pre_b[1]) / max(1e-6, v_pre_a[2] * v_pre_b[2])
                cos_rec = 0.0
                if v_rec_a[2] > size * 0.40 and v_rec_b[2] > size * 0.40:
                    cos_rec = (v_rec_a[0] * v_rec_b[0] + v_rec_a[1] * v_rec_b[1]) / max(1e-6, v_rec_a[2] * v_rec_b[2])

                # V3.2/V3.3/V3.4: Auto-BEV DCPA/TCPA + Virtual Lane relationship + Oriented Footprint
                bha, bhb = list(self.bev_history[a["id"]]), list(self.bev_history[b["id"]])
                bev_pa = bha[-1][2] if bha else (0.0, 0.0)
                bev_pb = bhb[-1][2] if bhb else (0.0, 0.0)
                bev_va = _velocity_vector(bha)[:2]
                bev_vb = _velocity_vector(bhb)[:2]
                cpa = compute_dcpa_tcpa(bev_pa, bev_va, bev_pb, bev_vb, combined_radius=1.0)
                lane_rel = self.lane_model.evaluate_pair_lanes(
                    self.lane_meta.get(a["id"], {}),
                    self.lane_meta.get(b["id"], {}),
                )
                cz = classify_contact_zone(bev_pa, bev_va, bev_pb, bev_vb)

                approach = closing > 0.22 and aligned[-1][0][1] - aligned[0][0][1] >= 0.10
                close_contact = normalized_gap < 0.75 or overlap >= 0.08 or ios >= 0.18
                lane_separated = lane_rel["different_lane_stable"] or lane_rel["opposite_divided_lanes"]
                reliable_motion = min(ma_meta.get("reliability", 0.0), mb_meta.get("reliability", 0.0)) >= 0.55
                # Lateral gap separates steady overtaking from same-direction rear-end approaches.
                direction = v_pre_a if v_pre_a[2] >= v_pre_b[2] else v_pre_b
                vx, vy, speed = direction
                lateral_gap = abs(vx * (b["foot"][1] - a["foot"][1]) - vy * (b["foot"][0] - a["foot"][0]))
                lateral_gap /= max(1e-6, speed * min_h)
                same_dir_occlusion = (
                    max(cos_pre, cos_rec) > 0.78
                    and not heading_shock
                    and not abrupt
                    and (not approach or lateral_gap >= 0.32)
                    and min(v_rec_a[2], v_rec_b[2]) > max(15.0, size * 0.30)
                )
                parallel_overtake = (same_dir_occlusion or (lane_separated and not heading_shock)) and not lane_rel["lane_intrusion"]
                has_strong_impulse = reliable_motion and (abrupt or heading_shock) and not parallel_overtake
                crossing_contact = (reliable_motion and not lane_separated and cos_pre < 0.50 and closing >= 0.65
                                    and normalized_gap < 1.65 and edge_gap <= 0.12 * min_h)
                close_contact = close_contact or crossing_contact
                contact_evidence = close_contact and not parallel_overtake and (
                    approach or lane_rel["lane_intrusion"] or (heading_shock and normalized_gap < 0.70)
                )
                impact_geometry = reliable_motion and contact_evidence and (
                    (crossing_contact and closing >= 0.95)
                    or (approach and normalized_gap < 0.72 and (overlap >= 0.08 or ios >= 0.20)
                        and (not lane_separated or lane_rel["lane_intrusion"]))
                )
                motion_cue = not parallel_overtake and (has_strong_impulse or approach)
                state = self.pairs.get(key)
                if not near or not motion_cue:
                    if state is not None:
                        state["since"] = None
                    continue
                if state is None:
                    state = self.pairs[key] = {"since": None, "last": -math.inf, "level": 0, "seen": now_s}
                if state["since"] is None or now_s - state["seen"] > 0.20:
                    state["since"] = now_s
                state["seen"] = now_s
                level = 2 if has_strong_impulse and contact_evidence else 1
                ready = level == 2 or now_s - state["since"] >= 0.08 - 1e-6
                if ready and (now_s - state["last"] >= 5.0 or level > state["level"]):
                    state["last"] = now_s
                    state["level"] = level
                    if abrupt:
                        reason = f"giảm tốc đột ngột ({max_decel * 100:.0f}%) + gần nhau"
                    elif heading_shock:
                        reason = f"ngoặt hướng đột ngột ({max_defl:.0f}°) + gần nhau"
                    else:
                        reason = "tiếp cận + gần nhau"

                    meta_a = self.track_meta.get(key[0], {"cls": "car", "conf": 0.0})
                    meta_b = self.track_meta.get(key[1], {"cls": "car", "conf": 0.0})
                    lbl_a = format_vehicle_vi(meta_a["cls"], key[0])
                    lbl_b = format_vehicle_vi(meta_b["cls"], key[1])
                    pair_label = f"{lbl_a} ↔ {lbl_b}"
                    col_type = classify_collision_mechanism(
                        v_pre_a[0], v_pre_a[1], v_pre_b[0], v_pre_b[1],
                        max_defl=max_defl,
                        fall_score=0.6 if (box_deform >= 0.45 and "motorcycle" in (meta_a["cls"], meta_b["cls"])) else 0.0,
                    )
                    kin_score = min(
                        1.0,
                        0.35 * min(1.0, max_decel)
                        + 0.25 * min(1.0, max_defl / 75.0)
                        + 0.20 * min(1.0, overlap * 3.0 + max(0.0, 1.0 - normalized_gap / 1.5) * 0.5)
                        + 0.20 * min(1.0, box_deform / 0.5),
                    )
                    yolo_avg_conf = (
                        0.5 * (meta_a["conf"] + meta_b["conf"]) * 100.0
                        if (meta_a["conf"] > 0 or meta_b["conf"] > 0) else 0.0
                    )
                    union_roi = (
                        _expand_union_roi([a["box"], b["box"]], frame_shape, margin_ratio=0.40)
                        if frame_shape is not None else []
                    )
                    stage2_roi = (
                        _expand_stage2_context_roi([a["box"], b["box"]], frame_shape, min_frac=0.45, margin_ratio=0.40)
                        if frame_shape is not None else []
                    )
                    mid_x = int(round(0.5 * (a["foot"][0] + b["foot"][0])))
                    mid_y = int(round(0.5 * (a["foot"][1] + b["foot"][1])))
                    candidates.append({
                        "time_s": round(now_s, 2),
                        "frame": frame_index, "vehicle_a": key[0], "vehicle_b": key[1],
                        "class_a": meta_a["cls"], "class_b": meta_b["cls"],
                        "pair_label": pair_label,
                        "collision_type": col_type,
                        "contact_zone": cz["contact_zone"],
                        "contact_mechanism_vi": cz["mechanism_vi"],
                        "dcpa_norm": cpa["dcpa_norm"],
                        "tcpa_sec": cpa["tcpa_sec"],
                        "lane_context": lane_rel,
                        "iou": round(overlap, 3), "foot_gap_in_vehicle_heights": round(normalized_gap, 2),
                        "closing_in_vehicle_heights": round(closing, 2),
                        "pre_cos_dir": round(cos_pre, 3),
                        "heading_deflection_deg": round(max_defl, 1),
                        "decel_pct": round(max_decel * 100.0, 1),
                        "box_deformation_pct": round(box_deform * 100.0, 1),
                        "yolo_conf_pct": round(yolo_avg_conf, 1),
                        "kinematic_score": round(kin_score, 3),
                        "has_strong_impulse": bool(has_strong_impulse),
                        "contact_evidence": bool(contact_evidence),
                        "impact_geometry": bool(impact_geometry),
                        "crossing_contact": bool(crossing_contact),
                        "parallel_overtake": bool(parallel_overtake),
                        "union_roi": union_roi,
                        "stage2_roi": stage2_roi,
                        "impact_center": [mid_x, mid_y],
                        "reason": reason,
                        "status": "CẦN KIỂM TRA (không phải kết luận tai nạn)",
                        "clip_file": "",
                        "snapshot_file": "",
                    })
        return candidates


def evaluate_post_impact_kinematics(cand: dict, track_frames: dict, fps: float, frame_shape=None, observed_until=None) -> dict:
    """Describe each involved track around the suspected contact time."""
    return evaluate_post_impact_v3(cand, track_frames, fps, frame_shape=frame_shape, observed_until=observed_until)


def _refine_pair_contact(candidate, track_frames, fps, frame_shape):
    """Locate sustained physical proximity after the pair first triggered."""
    first = candidate["frame"]
    fa = track_frames[candidate["vehicle_a"]]
    fb = track_frames[candidate["vehicle_b"]]
    samples = []
    for frame in range(first, first + round(PAIR_CONTACT_SEARCH_SEC * fps) + 1):
        if frame not in fa or frame not in fb:
            continue
        a, b = fa[frame][1:5], fb[frame][1:5]
        if min(a[3] - a[1], b[3] - b[1]) < 12:
            continue
        size = ((a[3] - a[1]) + (b[3] - b[1])) * 0.5
        foot_gap = _perspective_ground_distance(((a[0] + a[2]) * 0.5, a[3]), ((b[0] + b[2]) * 0.5, b[3])) / size
        samples.append((frame, foot_gap, _iou(a, b), _bbox_ios(a, b)))
    if not samples:
        return None
    peak = max(sample[3] for sample in samples)
    if candidate["closing_in_vehicle_heights"] < 0.22 and samples[0][1] - min(s[1] for s in samples) < 0.25:
        return None
    cutoff = max(0.12, 0.45 * peak)
    run = []
    max_gap = max(1, math.floor(0.10 * fps))
    for sample in samples:
        frame, _, iou, ios = sample
        overlaps = iou >= 0.025 and ios >= cutoff
        if run and (frame - run[-1][0] > max_gap or not overlaps):
            if len(run) >= 3 and (run[-1][0] - run[0][0]) / fps >= 0.08 - 1e-6:
                break
            run.clear()
        if overlaps:
            run.append(sample)
    if len(run) < 3 or (run[-1][0] - run[0][0]) / fps < 0.08 - 1e-6:
        return None
    contact_frame, gap, iou, _ = run[0]
    # An earlier impact with good geometry/visual evidence (e.g. a fast occlusion) stays valid.
    if candidate["impact_geometry"]:
        contact_frame = first
    closest = min(run, key=lambda sample: sample[1])
    tight_contact = max(sample[3] for sample in run) >= 0.30 and closest[1] <= 0.95
    result = {
        "contact_sequence": True, "tight_contact_sequence": tight_contact,
        "contact_duration_s": round((run[-1][0] - run[0][0]) / fps, 3),
        "contact_peak_ios": round(max(sample[3] for sample in run), 3),
    }
    if contact_frame != first:
        a, b = fa[contact_frame][1:5], fb[contact_frame][1:5]
        boxes = [obs[1:5] for track in (fa, fb)
                 for frame in range(max(0, contact_frame - round(fps * 0.25)), contact_frame + round(fps * 0.25) + 1)
                 if (obs := track.get(frame)) is not None]
        result.update(
            proposal_time_s=candidate["time_s"], time_s=round(contact_frame / fps, 2), frame=contact_frame,
            foot_gap_in_vehicle_heights=round(gap, 2), iou=round(iou, 3),
            impact_center=[round((a[0] + a[2] + b[0] + b[2]) * 0.25), round((a[3] + b[3]) * 0.5)],
            union_roi=_expand_union_roi((a, b), frame_shape, margin_ratio=0.40),
            stage2_roi=_expand_stage2_context_roi(boxes, frame_shape, min_frac=0.45, margin_ratio=0.40),
            reason="hai xe áp sát qua nhiều khung hình",
        )
    return result


def _rank_candidates(candidates, threshold):
    """Rank complete incidents before choosing what to report for an upload."""
    for cand in candidates:
        scores = [window["prob"] for window in cand["visual_windows"]]
        cand["pair_probability"] = max(scores, default=None)
        visual_hits = sum(prob >= threshold for prob in scores)
        crossing_contact = cand.get("crossing_contact", False)
        strong_motion = cand["is_high_impulse"] or (
            cand["has_strong_impulse"] and (crossing_contact or cand.get("heading_deflection_deg", 0.0) >= 48.0)
        )
        stopped = [
            tid for tid in cand.get("post_stopped_ids", ())
            if cand["post_tracks"][tid]["stop_start_s"] <= cand["time_s"] + 3.0
        ]
        both_stopped = len(stopped) >= 2 and all(
            cand["post_tracks"][tid]["stop_duration_s"] >= 0.50 for tid in stopped
        )
        verified_stop = cand.get("contact_sequence", False) and bool(stopped) and (
            both_stopped or cand.get("tight_contact_sequence", False)
        ) and (cand["has_strong_impulse"] or cand.get("post_violent_oscillation", False))
        # A projected path crossing is weaker than observed contact. A brief
        # slowdown while one vehicle passes another can trigger the same geometry.
        motion_corroborated = not crossing_contact or (
            (cand.get("contact_sequence", False) or cand.get("post_violent_oscillation", False))
            and scores and min(scores) >= max(0.80, threshold)
        )
        legacy_confirmation = cand["impact_geometry"] and (
            (strong_motion and motion_corroborated and visual_hits >= 2)
            or (strong_motion and motion_corroborated and visual_hits == 1 and max(scores) >= max(0.80, threshold))
            or (crossing_contact and cand.get("vanished_mid_frame") and visual_hits >= 2
                and max(scores) >= max(0.60, threshold))
        )
        stop_confirmation = verified_stop and len(scores) >= 2 and min(scores) >= max(0.80, threshold)
        veto = cand["is_clean_overtake"] or cand.get("continued_normally", False)
        cand["confirmed"] = not veto and (legacy_confirmation or stop_confirmation)
        cand["confirmation_reason"] = (
            "contact_and_observed_stop" if cand["confirmed"] and stop_confirmation else
            "impact_geometry_and_visual" if cand["confirmed"] else
            "continued_normally" if veto else
            "contact_not_established" if not (cand["impact_geometry"] or verified_stop) else
            "insufficient_corroboration"
        )
        cand["needs_review"] = not veto and (
            verified_stop or strong_motion or (cand["contact_evidence"] and (
                crossing_contact or cand["post_stall"] or cand["pair_probability"] is None
                or cand["pair_probability"] >= max(0.80, threshold)
            ))
        )
    viable = [cand for cand in candidates if cand["confirmed"] or cand["needs_review"]]
    return max(viable, default=None, key=lambda cand: (
        cand["confirmed"], cand["confirmation_reason"] == "contact_and_observed_stop",
        cand["impact_geometry"], cand.get("contact_sequence", False), cand["contact_evidence"],
        cand["has_strong_impulse"] or cand["is_high_impulse"],
        cand["pair_probability"] if cand["pair_probability"] is not None else -1.0,
        cand["kinematic_score"],
    ))


def _encode_browser_video(source, target):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    command = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
               "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    return subprocess.run(command, capture_output=True).returncode == 0 and target.exists()


def analyze(video_path: Path, output_dir: Path, progress: callable, *, max_seconds=35,
            weights_name: str = DEFAULT_YOLO_WEIGHTS, verifier_window_sec=VERIFIER_WINDOW_SEC):
    """Yield progress via callback; one model/tracker instance per video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Không mở được video. Hãy thử MP4 mã hoá H.264.")
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        if not (1 <= fps <= 120):
            fps = 25
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = None if max_seconds is None else max(1, int(fps * max_seconds))
        total = min(count, limit) if count > 0 and limit is not None else count or limit or 0
        model, det_label = load_detector(weights_name)
        finder = CandidateFinder(fps, window_seconds=TRAJECTORY_WINDOW_SEC)
        clip_buffer = EvidenceClipBuffer(fps, pre_seconds=CLIP_PRE_SECONDS, post_seconds=CLIP_POST_SECONDS)
        output_dir.mkdir(parents=True, exist_ok=True)
        trajectories = output_dir / "trajectories.csv"
        incidents = output_dir / "candidates.csv"
        raw = output_dir / "annotated_raw.mp4"
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width < 1 or height < 1:
            raise ValueError("Video không có kích thước hợp lệ.")
        scale = min(1, 960 / width)
        size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
        writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError("Không thể tạo video đầu ra.")
        device = 0 if torch.cuda.is_available() else "cpu"
        model_device = "cuda:0" if device == 0 else "cpu"
        yolo_imgsz = 960 if device == 0 else 640
        bt_cfg = Path(__file__).parent / "models" / "bytetrack_cctv.yaml"
        tracker_name = check_yaml(str(bt_cfg) if bt_cfg.is_file() else "bytetrack.yaml")
        # Keep weak detections available for ByteTrack's second association pass.
        detector_conf = float(YAML.load(tracker_name)["track_low_thresh"])
        monitor, stage2_label = load_stage2_monitor(model_device)
        uploaded_verifier = (
            UploadedVideoVerifier(monitor, verifier_window_sec) if isinstance(monitor, CausalR2Plus1DMonitor) else None
        )
        progress(status="processing", total=total,
                 mode=f"{det_label} (imgsz={yolo_imgsz}) + ByteTrack + {stage2_label} ({device})")
        seen = set()
        last_positions = {}
        pending_clips = []
        exported_clips = []
        clip_counter = 0
        track_frames = defaultdict(dict)
        all_candidates = []
        all_model_events = []
        model_timeline = []
        last_logged_sample = None
        highlighted_until = {}
        active_crosshairs = []
        raw_buffer = EvidenceClipBuffer(fps, pre_seconds=CLIP_PRE_SECONDS, post_seconds=CLIP_POST_SECONDS)
        model_events = output_dir / "model_events.csv"
        candidate_fields = (
            "time_s", "frame", "vehicle_a", "vehicle_b", "class_a", "class_b", "pair_label",
            "collision_type", "iou", "foot_gap_in_vehicle_heights", "closing_in_vehicle_heights",
            "heading_deflection_deg", "decel_pct", "box_deformation_pct", "yolo_conf_pct",
            "kinematic_score", "reason", "status", "clip_file", "snapshot_file",
            "contact_evidence", "impact_geometry", "crossing_contact", "has_strong_impulse",
            "post_stall", "post_violent_oscillation",
            "vanished_mid_frame", "pair_probability", "confirmed", "needs_review",
            "proposal_time_s", "contact_sequence", "contact_duration_s", "contact_peak_ios",
            "post_stopped_ids", "post_tracks", "visual_windows", "confirmation_reason",
        )
        with trajectories.open("w", newline="", encoding="utf-8-sig") as ft, \
             model_events.open("w", newline="", encoding="utf-8-sig") as fm:
            tw = csv.DictWriter(ft, fieldnames=FIELDS)
            tw.writeheader()
            mw = csv.DictWriter(
                fm,
                fieldnames=("time_s", "frame", "probability", "calibrated_confidence_pct", "status", "clip_file", "snapshot_file"),
                extrasaction="ignore",
            )
            mw.writeheader()

            frame_index = -1
            while limit is None or frame_index + 1 < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index += 1
                now_s = frame_index / fps
                if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                    frame = cv2.resize(frame, size)
                raw_frame = frame.copy()
                raw_buffer.append(now_s, raw_frame)

                result = model.track(frame, persist=True, tracker=tracker_name,
                                     classes=sorted(UPLOAD_CLASSES), conf=detector_conf,
                                     imgsz=yolo_imgsz, device=device, verbose=False)[0]
                tracks = []
                boxes = result.boxes
                if boxes is not None and boxes.id is not None:
                    raw_tracks = []
                    for box, ident, cls, confidence in zip(
                        boxes.xyxy.cpu().numpy(), boxes.id.int().cpu().tolist(),
                        boxes.cls.int().cpu().tolist(), boxes.conf.cpu().tolist()
                    ):
                        x1, y1, x2, y2 = map(float, box)
                        foot = ((x1 + x2) / 2, y2)
                        cls_name = str(model.names[cls])
                        raw_tracks.append({
                            "id": ident, "box": (x1, y1, x2, y2), "foot": foot,
                            "height": y2 - y1, "cls": cls_name, "conf": float(confidence),
                        })
                    # V3.1: Suppress duplicate ByteTrack IDs (same physical vehicle split into 2 IDs)
                    tracks = finder.sanitizer.suppress_duplicate_tracks(raw_tracks)
                    for obj in tracks:
                        ident = obj["id"]
                        x1, y1, x2, y2 = obj["box"]
                        foot = obj["foot"]
                        cls_name = obj["cls"]
                        confidence = obj["conf"]
                        last = last_positions.get(ident)
                        dt = (frame_index - last[0]) / fps if last else 0
                        velocity = _distance(foot, last[1]) / dt if dt else 0
                        last_positions[ident] = (frame_index, foot)
                        seen.add(ident)
                        cx_n = ((x1 + x2) * 0.5) / max(1.0, float(size[0]))
                        cy_n = ((y1 + y2) * 0.5) / max(1.0, float(size[1]))
                        track_frames[ident][frame_index] = (round(now_s, 3), x1, y1, x2, y2, cx_n, cy_n, round(velocity, 1))
                        tw.writerow(dict(time_s=round(now_s, 2), frame=frame_index,
                                         track_id=ident, **{"class": cls_name},
                                         confidence=round(confidence, 3),
                                         x1=round(x1), y1=round(y1), x2=round(x2), y2=round(y2),
                                         foot_x=round(foot[0]), foot_y=round(foot[1]),
                                         speed_px_s=round(velocity, 1)))

                new_events = finder.examine(tracks, frame_index, time_s=now_s, frame_shape=(size[1], size[0]))
                for ev in new_events:
                    highlighted_until[int(ev["vehicle_a"])] = now_s + 2.0
                    highlighted_until[int(ev["vehicle_b"])] = now_s + 2.0
                    if ev.get("impact_center"):
                        active_crosshairs.append((now_s + 1.8, ev["impact_center"]))

                model_event = None
                if uploaded_verifier:
                    uploaded_verifier.update_pairs(raw_buffer, now_s, new_events)
                    scene_score = uploaded_verifier.update_scene(raw_buffer, now_s)
                    if scene_score is not None:
                        model_timeline.append(scene_score)
                elif monitor is not None:
                    model_event = monitor.update(raw_frame, now_s, frame_index)
                    sc = getattr(monitor, "sample_count", frame_index)
                    if monitor.last_probability is not None and sc != last_logged_sample:
                        last_logged_sample = sc
                        model_timeline.append({
                            "time_s": round(now_s, 2),
                            "prob": round(float(monitor.last_probability), 4),
                        })

                # Draw 1.0s trajectory trails + vehicle boxes (highlight offending pair in red-orange!)
                for obj in tracks:
                    x1, y1, x2, y2 = obj["box"]
                    ident = obj["id"]
                    is_flagged = highlighted_until.get(ident, -1.0) >= now_s
                    box_color = (48, 68, 255) if is_flagged else (76, 225, 192)
                    trail_color = (48, 68, 255) if is_flagged else (255, 195, 82)
                    trail = finder.get_trail(ident)
                    for k in range(1, len(trail)):
                        p1 = (round(trail[k - 1][0]), round(trail[k - 1][1]))
                        p2 = (round(trail[k][0]), round(trail[k][1]))
                        cv2.line(frame, p1, p2, trail_color, 3 if is_flagged else 2, cv2.LINE_AA)
                    cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), box_color, 3 if is_flagged else 2)
                    cv2.circle(frame, (round(obj["foot"][0]), round(obj["foot"][1])), 4, trail_color, -1)
                    tag = f"#{ident} {obj.get('cls', '')} {int(round(obj.get('conf', 0.0) * 100))}%"
                    cv2.putText(frame, tag.strip(), (round(x1), max(16, round(y1) - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, box_color, 2)

                active_crosshairs = [(exp, pt) for exp, pt in active_crosshairs if exp >= now_s]
                for _, (cx, cy) in active_crosshairs:
                    cv2.circle(frame, (cx, cy), 14, (48, 68, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (cx - 18, cy), (cx + 18, cy), (48, 68, 255), 2, cv2.LINE_AA)
                    cv2.line(frame, (cx, cy - 18), (cx, cy + 18), (48, 68, 255), 2, cv2.LINE_AA)

                cv2.rectangle(frame, (0, 0), (size[0], 38), (16, 24, 35), -1)
                cv2.putText(frame, f"TrafficCollisionLab ({det_label}) | {now_s:.1f}s | vehicles: {len(tracks)}",
                            (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .58, (240, 250, 255), 2)
                if model_event or new_events:
                    cv2.rectangle(frame, (0, size[1] - 45), (size[0], size[1]), (32, 85, 210), -1)
                    cv2.putText(frame, "MODEL: can kiem tra video" if model_event else
                                "UNG VIEN (1.0s): can kiem tra video", (12, size[1] - 15),
                                cv2.FONT_HERSHEY_SIMPLEX, .62, (255, 255, 255), 2)

                clip_buffer.append(now_s, frame)

                if model_event:
                    clip_counter += 1
                    snap_name = f"clip_{clip_counter:03d}_t{now_s:.2f}s.jpg"
                    clip_name = f"clip_{clip_counter:03d}_t{now_s:.2f}s.mp4"
                    cv2.imwrite(str(output_dir / snap_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    model_event["snapshot_file"] = snap_name
                    model_event["clip_file"] = clip_name
                    pending_clips.append((now_s - CLIP_PRE_SECONDS, now_s + CLIP_POST_SECONDS, clip_name))
                    all_model_events.append(dict(model_event))
                    mw.writerow(model_event)
                    progress(model_event=model_event)

                for event in new_events:
                    clip_counter += 1
                    snap_name = f"clip_{clip_counter:03d}_t{now_s:.2f}s.jpg"
                    clip_name = f"clip_{clip_counter:03d}_t{now_s:.2f}s.mp4"
                    cv2.imwrite(str(output_dir / snap_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    event["snapshot_file"] = snap_name
                    event["clip_file"] = clip_name
                    pending_clips.append((now_s - CLIP_PRE_SECONDS, now_s + CLIP_POST_SECONDS, clip_name))
                    all_candidates.append(event)
                    # The live preview describes the initial proposal; final verification may revise it.
                    progress(event={**event, "visual_windows": list(event.get("visual_windows", ()))})

                # Flush any pending 5s evidence clips whose post-impact window has elapsed
                still_pending = []
                for start_s, end_s, clip_name in pending_clips:
                    if now_s >= end_s:
                        seg = clip_buffer.slice_window(start_s, end_s)
                        if _export_evidence_clip(seg, output_dir / clip_name, fps, size):
                            exported_clips.append(clip_name)
                    else:
                        still_pending.append((start_s, end_s, clip_name))
                pending_clips = still_pending

                writer.write(frame)
                if frame_index % 3 == 0:
                    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    progress(current=frame_index + 1, vehicles=len(seen), preview=jpg.tobytes() if ok else None)

            if frame_index < 0:
                raise ValueError("Video không có khung hình giải mã được.")
            if uploaded_verifier:
                uploaded_verifier.update_pairs(raw_buffer, now_s, final=True)
                scene_score = uploaded_verifier.update_scene(raw_buffer, now_s, final=True)
                if scene_score is not None:
                    model_timeline.append(scene_score)
            scene_review = uploaded_verifier.scene_review if uploaded_verifier else None
            # Flush remaining evidence clips at EOF
            for start_s, end_s, clip_name in pending_clips:
                seg = clip_buffer.slice_window(start_s, end_s)
                if _export_evidence_clip(seg, output_dir / clip_name, fps, size):
                    exported_clips.append(clip_name)

            progress(current=frame_index + 1, total=frame_index + 1, vehicles=len(seen))
            analyzed_seconds = (frame_index + 1) / fps
            threshold = monitor.threshold if monitor is not None else 0.5
            for cand in all_candidates:
                cand.setdefault("visual_windows", [])
                contact = _refine_pair_contact(cand, track_frames, fps, (size[1], size[0]))
                if contact is not None and "proposal_time_s" in contact and uploaded_verifier:
                    revised = {**cand, **contact}
                    revised.update(evaluate_post_impact_kinematics(
                        revised, track_frames, fps, frame_shape=(size[1], size[0]), observed_until=now_s,
                    ))
                    if revised["post_stall"] or (cand["contact_evidence"] and revised["post_violent_oscillation"]):
                        uploaded_verifier.rescore_pair(cap, revised, fps, size, frame_index)
                        if revised["visual_windows"]:
                            revised["clip_file"] = ""
                            revised["snapshot_file"] = ""
                            cand.update(revised)
                            continue
                elif contact is not None and "proposal_time_s" not in contact:
                    cand.update(contact)
                cand.update(evaluate_post_impact_kinematics(
                    cand, track_frames, fps, frame_shape=(size[1], size[0]), observed_until=now_s,
                ))
            primary_cand = _rank_candidates(all_candidates, threshold)
        writer.release()
        writer = None
        primary_model = max(all_model_events, key=lambda event: event["probability"], default=None)
        if primary_model is not None:
            scene_review = {"prob": primary_model["probability"], "time_s": primary_model["time_s"],
                            "clip_file": primary_model["clip_file"]}

        verdict = {
            "code": "NORMAL_TRAFFIC", "is_accident": False, "label": "CHƯA PHÁT HIỆN TAI NẠN",
            "involved_vehicles": "", "collision_type": "", "confidence_pct": None,
            "impact_time_s": None, "clip_file": "", "event_state": "NORMAL",
            "summary": f"Không có đủ dấu hiệu va chạm trong {analyzed_seconds:.2f}s đã phân tích.",
        }
        pair_stage2_prob = None
        if primary_cand is not None:
            confirmed = primary_cand["confirmed"]
            pair_label = primary_cand["pair_label"]
            pair_stage2_prob = primary_cand["pair_probability"]
            visual_text = ("Chưa có cửa sổ hình ảnh hợp lệ của cặp xe."
                           if pair_stage2_prob is None else f"Điểm 3D CNN của cặp xe: {pair_stage2_prob:.1%}.")
            verdict.update(
                code="ACCIDENT_DETECTED" if confirmed else "SUSPECTED_INCIDENT",
                is_accident=confirmed,
                label=f"{'PHÁT HIỆN TAI NẠN' if confirmed else 'NGHI NGỜ VA CHẠM'}: {pair_label}",
                involved_vehicles=pair_label,
                collision_type=f"Ước tính: {primary_cand['contact_mechanism_vi']}" if confirmed else "Cần xác minh",
                contact_zone=primary_cand["contact_zone"],
                event_state="CONFIRMED" if confirmed else primary_cand["event_state"],
                impact_time_s=primary_cand["time_s"], clip_file=primary_cand["clip_file"],
                confidence_pct=None if pair_stage2_prob is None else round(pair_stage2_prob * 100, 1),
                proposal_time_s=primary_cand.get("proposal_time_s"),
                post_tracks=primary_cand["post_tracks"],
                confirmation_reason=primary_cand["confirmation_reason"],
                summary=f"{primary_cand['reason']}. {primary_cand['post_behavior_summary']} {visual_text}",
            )
        else:
            primary_cand = None
            if scene_review is not None:
                verdict.update(
                    code="SUSPECTED_INCIDENT", label="NGHI NGỜ SỰ CỐ — CẦN XEM LẠI",
                    event_state="UNCERTAIN", collision_type="Chưa xác định",
                    impact_time_s=scene_review["time_s"], clip_file=scene_review.get("clip_file", ""),
                    confidence_pct=round(scene_review["prob"] * 100, 1),
                    summary="3D CNN thấy dấu hiệu bất thường trong khung cảnh, chưa đủ bằng chứng xác nhận phương tiện va chạm.",
                )
            elif not model_timeline:
                verdict.update(
                    code="INSUFFICIENT_EVIDENCE", label="CHƯA ĐỦ DỮ LIỆU ĐỂ KẾT LUẬN",
                    event_state="UNCERTAIN",
                    summary="Không có điểm 3D CNN hợp lệ. Clip có thể quá ngắn, hoặc chưa tải được mô hình xác thực.",
                )
        truncated = limit is not None and frame_index + 1 == limit and (count <= 0 or count > limit)
        if truncated:
            verdict["summary"] += f" Chỉ phân tích {analyzed_seconds:.2f}s đầu video."

        # Plot the same pair and time interval that the verdict describes.
        pair_series = None
        event_windows = []
        if primary_cand is not None:
            id_a, id_b = primary_cand["vehicle_a"], primary_cand["vehicle_b"]
            fa, fb = track_frames[id_a], track_frames[id_b]
            points = []
            for f_idx in sorted(fa.keys() & fb.keys()):
                ts, ax1, ay1, ax2, ay2, acx, acy, _ = fa[f_idx]
                if abs(ts - primary_cand["time_s"]) > CLIP_POST_SECONDS:
                    continue
                _, bx1, by1, bx2, by2, bcx, bcy, _ = fb[f_idx]
                points.append({
                    "time_s": round(ts, 2), "center_distance": round(math.hypot(acx - bcx, acy - bcy), 4),
                    "iou": round(_iou((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2)), 4),
                })
            pair_series = {"vehicle_a": id_a, "vehicle_b": id_b, "points": points}
            event_windows = [{**window, "kind": "rule"} for window in primary_cand["visual_windows"]]
        elif scene_review is not None and "start_s" in scene_review:
            event_windows = [{**scene_review, "kind": "model"}]

        # Build 3-Keyframe Storyboard & Vietnamese Forensic Incident Scene Report when an event occurred
        incident_report = None
        if verdict["code"] != "NORMAL_TRAFFIC" and verdict.get("impact_time_s") is not None:
            t_imp = float(verdict["impact_time_s"])
            revised_contact = primary_cand is not None and "proposal_time_s" in primary_cand
            center_frame = primary_cand["frame"] if primary_cand else round(t_imp * fps)
            sb_name = "storyboard_001.jpg"
            if not verdict["clip_file"]:
                first = max(0, math.ceil((t_imp - CLIP_PRE_SECONDS) * fps))
                last = min(frame_index, math.floor((t_imp + CLIP_POST_SECONDS) * fps))
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                evidence_frames = []
                for _ in range(first, last + 1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    evidence_frames.append(cv2.resize(frame, size))
                proof_name = f"clip_{'contact' if primary_cand else 'scene'}_t{t_imp:.2f}s.mp4"
                if _export_evidence_clip(evidence_frames, output_dir / proof_name, fps, size):
                    verdict["clip_file"] = proof_name
                    exported_clips.append(proof_name)
                    if primary_cand:
                        primary_cand["clip_file"] = proof_name
            storyboard_frames = []
            for offset in (-round(fps), 0, round(fps)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, min(frame_index, max(0, center_frame + offset)))
                ok, frame = cap.read()
                storyboard_frames.append(cv2.resize(frame, size) if ok else None)
            if revised_contact and storyboard_frames[1] is not None:
                snapshot_name = f"clip_contact_t{t_imp:.2f}s.jpg"
                if cv2.imwrite(str(output_dir / snapshot_name), storyboard_frames[1]):
                    primary_cand["snapshot_file"] = snapshot_name
            roi_sb = primary_cand.get("union_roi") if primary_cand else None
            sb_ok = render_3keyframe_storyboard(
                pre_frame=storyboard_frames[0],
                impact_frame=storyboard_frames[1],
                post_frame=storyboard_frames[2],
                roi_xyxy=roi_sb,
                title_text=f"{verdict['code']} | t={t_imp:.2f}s",
                out_path=output_dir / sb_name,
            )
            min_dist_val = min((p["center_distance"] for p in pair_series["points"]), default=0.0) if pair_series else 0.0
            cand_iou_default = float(primary_cand.get("iou", 0.0)) if primary_cand else 0.0
            max_iou_val = (
                max((p["iou"] for p in pair_series["points"]), default=cand_iou_default)
                if pair_series else cand_iou_default
            )
            incident_report = build_forensic_incident_report(
                report_id=f"INC-{output_dir.name[:8].upper()}",
                conclusion_code=verdict["code"],
                involved_vehicles=verdict.get("involved_vehicles", ""),
                collision_type=verdict.get("collision_type", ""),
                impact_time_s=t_imp,
                yolo_conf_pct=float(primary_cand.get("yolo_conf_pct", 0.0)) if primary_cand else 0.0,
                kinematic_conf_pct=float(primary_cand.get("kinematic_score", 0.0)) * 100.0 if primary_cand else 0.0,
                stage2_conf_pct=verdict["confidence_pct"],
                calibrated_conf_pct=None,
                min_distance_norm=min_dist_val,
                max_iou=max_iou_val,
                speed_drop_pct=float(primary_cand.get("decel_pct", 0.0)) if primary_cand else 0.0,
                heading_deflection_deg=float(primary_cand.get("heading_deflection_deg", 0.0)) if primary_cand else 0.0,
                box_deformation_pct=float(primary_cand.get("box_deformation_pct", 0.0)) if primary_cand else 0.0,
                post_speed_retention_pct=float(primary_cand.get("post_speed_retention_pct", 100.0)) if primary_cand else 100.0,
                location_name=video_path.name,
                clip_file=verdict.get("clip_file", ""),
                storyboard_file=sb_name if sb_ok else "",
                contact_zone=primary_cand.get("contact_zone", "") if primary_cand else "",
                dcpa_norm=float(primary_cand.get("dcpa_norm", -1.0)) if primary_cand else -1.0,
                tcpa_sec=float(primary_cand.get("tcpa_sec", -1.0)) if primary_cand else -1.0,
                post_behavior_summary=primary_cand.get("post_behavior_summary", "") if primary_cand else "",
                event_state=verdict["event_state"],
            )
            (output_dir / "incident_report.json").write_text(
                json.dumps(incident_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (output_dir / "incident_report.md").write_text(
                incident_report["markdown_report"], encoding="utf-8"
            )

        with incidents.open("w", newline="", encoding="utf-8-sig") as stream:
            ew = csv.DictWriter(stream, fieldnames=candidate_fields, extrasaction="ignore")
            ew.writeheader()
            for candidate in all_candidates:
                status = candidate["status"]
                if candidate["confirmed"]:
                    status = "ĐÃ XÁC NHẬN TAI NẠN"
                elif not candidate["needs_review"]:
                    status = "KHÔNG ĐỦ BẰNG CHỨNG VA CHẠM"
                ew.writerow({**candidate, "status": status,
                             "post_tracks": json.dumps(candidate["post_tracks"], ensure_ascii=False),
                             "visual_windows": json.dumps(candidate["visual_windows"])})

        analytics = {
            "duration_s": round(analyzed_seconds, 2),
            "analysis_truncated": truncated,
            "verifier_window_sec": verifier_window_sec if uploaded_verifier else None,
            "stage2": stage2_label,
            "threshold": round(float(threshold), 4) if monitor is not None else None,
            "pair_series": pair_series,
            "model_timeline": model_timeline,
            "pair_model_timeline": primary_cand["visual_windows"] if primary_cand else [],
            "event_windows": event_windows,
            "verdict": verdict,
            "incident_report": incident_report,
        }
        (output_dir / "analytics.json").write_text(json.dumps(analytics, indent=2, ensure_ascii=False), encoding="utf-8")

        final = output_dir / "annotated.mp4"
        encoded = _encode_browser_video(raw, final)
        progress(status="done", video="annotated.mp4" if encoded else None,
                 raw_video="annotated_raw.mp4",
                 clips=exported_clips,
                 verdict=verdict,
                 incident_report=incident_report,
                 analytics=analytics,
                 message=f"Hoàn tất {analyzed_seconds:.2f}s video · {len(exported_clips)} clip bằng chứng.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
