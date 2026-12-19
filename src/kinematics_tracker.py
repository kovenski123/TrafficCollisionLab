"""Stage-1 Kinematic Anomaly Detector for fixed CCTV cameras & mixed traffic (cars + motorcycles)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from src.config import STAGE1_TRIGGER_THRESHOLD
from src.collision_v3 import (
    RoadPlaneProjector,
    TrackingSanitizer,
    VirtualLaneModel,
    classify_contact_zone,
    compute_dcpa_tcpa,
)
from src.ring_buffer import bbox_iou


# COCO class indices used by YOLO26 / YOLO11 / YOLOv8
PERSON_CLASSES = {0}
MOTORCYCLE_CLASSES = {1, 3}  # bicycle, motorcycle
CAR_CLASSES = {2}
HEAVY_CLASSES = {5, 7}       # bus, truck
VEHICLE_CLASSES = MOTORCYCLE_CLASSES | CAR_CLASSES | HEAVY_CLASSES

VI_CLASS_NAMES: Dict[int, str] = {
    0: "Người đi bộ",
    1: "Xe đạp",
    2: "Ô tô",
    3: "Xe máy",
    5: "Xe buýt",
    7: "Xe tải",
}
VI_CLASS_NAME_STR: Dict[str, str] = {
    "person": "Người đi bộ",
    "bicycle": "Xe đạp",
    "car": "Ô tô",
    "motorcycle": "Xe máy",
    "bus": "Xe buýt",
    "truck": "Xe tải",
}
PERSPECTIVE_Y_SCALE = 1.35


def format_vehicle_vi(cls_id_or_name: Any, track_id: int) -> str:
    """Return human-readable Vietnamese vehicle label with track ID (e.g., 'Ô tô #7')."""
    if isinstance(cls_id_or_name, int):
        label = VI_CLASS_NAMES.get(cls_id_or_name, "Phương tiện")
    else:
        key = str(cls_id_or_name or "").strip().lower()
        label = VI_CLASS_NAME_STR.get(key, "Phương tiện")
    return f"{label} #{int(track_id)}"


def classify_collision_mechanism(
    vx_a: float,
    vy_a: float,
    vx_b: float,
    vy_b: float,
    max_defl: float = 0.0,
    fall_score: float = 0.0,
) -> str:
    """Classify collision geometry from pre-impact velocity vectors & motorbike fall signature."""
    if fall_score >= 0.5:
        return "Ngã xe máy / Mất lái"
    ma = math.hypot(vx_a, vy_a)
    mb = math.hypot(vx_b, vy_b)
    if ma < 6.0 and mb < 6.0:
        return "Va chạm tốc độ thấp / Dừng đột ngột"
    if ma < 6.0 or mb < 6.0:
        return "Đâm vào phương tiện đang dừng (Rear-end / Stationary)"
    dot = vx_a * vx_b + vy_a * vy_b
    cos_t = max(-1.0, min(1.0, dot / (ma * mb + 1e-6)))
    angle = math.degrees(math.acos(cos_t))
    if angle < 30.0:
        return "Tông đuôi / Cùng chiều (Rear-end)"
    if angle < 65.0:
        return "Tạt đầu / Va chạm chéo hông (Sideswipe)"
    if angle <= 125.0:
        return "Va chạm vuông góc (T-Bone)"
    return "Đấu đầu ngược chiều (Head-on)"


@dataclass
class _TrackObservation:
    timestamp: float
    bbox: Tuple[float, float, float, float]
    ground_pt: Tuple[float, float]
    aspect_ratio: float
    vx: float
    vy: float
    speed: float
    motion_observed: bool = True


@dataclass
class TrackHistory:
    """Sliding kinematic history for a single tracked road user."""

    track_id: int
    cls_id: int
    observations: Deque[_TrackObservation] = field(default_factory=lambda: deque(maxlen=25))
    peak_recent_speed: float = 0.0
    baseline_aspect_ratio: float = 1.0
    small_box_height_px: float = 0.0

    def _small_box_velocity(
        self, timestamp: float, ground_pt: Tuple[float, float],
    ) -> Tuple[float, float, bool]:
        # Observe displacement across multiple timestamps, not one jittery frame.
        # The gate is in image pixels, never divided by a small box dimension.
        measurements = []
        for recent in reversed(self.observations):
            age = timestamp - recent.timestamp
            if age > 0.32 or recent.bbox[3] - recent.bbox[1] > self.small_box_height_px:
                break
            if age >= 0.12:
                measurements.append(
                    ((ground_pt[0] - recent.ground_pt[0]) / age,
                     (ground_pt[1] - recent.ground_pt[1]) / age, age)
                )
        if len(measurements) < 2:
            return 0.0, 0.0, False
        vx = median(m[0] for m in measurements)
        vy = median(m[1] for m in measurements)
        if math.hypot(vx, vy) * median(m[2] for m in measurements) <= 3.0:
            return 0.0, 0.0, True
        return vx, vy, True

    def update(self, timestamp: float, bbox: Sequence[float], alpha: float = 0.45) -> _TrackObservation:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        cx = 0.5 * (x1 + x2)
        ground_pt = (cx, y2)  # Bottom-center ground contact point reduces CCTV perspective error
        aspect_ratio = w / h

        is_small = 0.0 < h <= self.small_box_height_px
        if self.observations and self.small_box_height_px > 0.0:
            prev = self.observations[-1]
            if timestamp <= prev.timestamp:
                return prev
            if timestamp - prev.timestamp > 0.35 and (
                is_small or prev.bbox[3] - prev.bbox[1] <= self.small_box_height_px
            ):
                # Do not interpret a newly reacquired observation as deceleration
                # or direction change across a gap with no measurements.
                self.observations.clear()
                self.peak_recent_speed = 0.0

        if not self.observations:
            obs = _TrackObservation(
                timestamp=timestamp,
                bbox=(x1, y1, x2, y2),
                ground_pt=ground_pt,
                aspect_ratio=aspect_ratio,
                vx=0.0,
                vy=0.0,
                speed=0.0,
                motion_observed=not is_small,
            )
            self.baseline_aspect_ratio = aspect_ratio
            self.observations.append(obs)
            return obs

        prev = self.observations[-1]
        dt = max(1e-3, timestamp - prev.timestamp)
        raw_vx = (ground_pt[0] - prev.ground_pt[0]) / dt
        raw_vy = (ground_pt[1] - prev.ground_pt[1]) / dt

        motion_observed = True
        small_pair = is_small and prev.bbox[3] - prev.bbox[1] <= self.small_box_height_px
        # Retain the original rapid-motion path for clearly resolved displacement.
        if small_pair and math.hypot(raw_vx, raw_vy) * dt <= 6.0:
            vx, vy, motion_observed = self._small_box_velocity(timestamp, ground_pt)
        elif len(self.observations) == 1 or not prev.motion_observed:
            vx, vy = raw_vx, raw_vy
        else:
            vx = alpha * raw_vx + (1.0 - alpha) * prev.vx
            vy = alpha * raw_vy + (1.0 - alpha) * prev.vy

        speed = math.hypot(vx, vy)
        # Slowly adapt baseline aspect ratio only when moving normally
        if speed > 15.0:
            self.baseline_aspect_ratio = 0.85 * self.baseline_aspect_ratio + 0.15 * aspect_ratio

        obs = _TrackObservation(
            timestamp=timestamp,
            bbox=(x1, y1, x2, y2),
            ground_pt=ground_pt,
            aspect_ratio=aspect_ratio,
            vx=vx,
            vy=vy,
            speed=speed,
            motion_observed=motion_observed,
        )
        self.observations.append(obs)

        # Rolling peak speed over recent ~1.2 seconds (excluding current frame)
        recent_speeds = [o.speed for o in list(self.observations)[-12:-1] if o.motion_observed]
        self.peak_recent_speed = max(recent_speeds) if recent_speeds else speed
        return obs

    @property
    def latest(self) -> _TrackObservation:
        return self.observations[-1]

    def deceleration_ratio(self) -> float:
        """Fractional drop from recent peak speed (0..1); requires prior motion > 25 px/s and >= 8px travel."""
        if len(self.observations) < 3 or not self.latest.motion_observed:
            return 0.0
        peak = self.peak_recent_speed
        if peak < 25.0:
            return 0.0
        ref = self.observations[max(0, len(self.observations) - 6)]
        curr = self.latest
        if math.hypot(curr.ground_pt[0] - ref.ground_pt[0], curr.ground_pt[1] - ref.ground_pt[1]) < 8.0:
            return 0.0
        drop = max(0.0, peak - curr.speed) / peak
        return min(1.0, drop)

    def heading_deflection_deg(self) -> float:
        """Abrupt heading direction change (degrees) compared to ~3 frames earlier."""
        if len(self.observations) < 4:
            return 0.0
        ref = self.observations[-4]
        curr = self.latest
        if not ref.motion_observed or not curr.motion_observed or ref.speed < 20.0 or curr.speed < 10.0:
            return 0.0
        if math.hypot(curr.ground_pt[0] - ref.ground_pt[0], curr.ground_pt[1] - ref.ground_pt[1]) < 8.0:
            return 0.0
        dot = ref.vx * curr.vx + ref.vy * curr.vy
        cos_theta = max(-1.0, min(1.0, dot / (ref.speed * curr.speed + 1e-6)))
        return math.degrees(math.acos(cos_theta))

    def box_deformation_ratio(self) -> float:
        """Relative bounding-box aspect-ratio deformation vs. moving baseline (detects spin/fall/crumple)."""
        if len(self.observations) < 3:
            return 0.0
        base = max(0.2, self.baseline_aspect_ratio)
        return abs(self.latest.aspect_ratio - base) / base

    def motorcycle_fall_score(self) -> float:
        """Detect sudden aspect-ratio widening + speed drop typical of motorbike/rider falls."""
        if self.cls_id not in MOTORCYCLE_CLASSES and self.cls_id not in PERSON_CLASSES:
            return 0.0
        if len(self.observations) < 3:
            return 0.0
        ratio_jump = self.latest.aspect_ratio / max(0.2, self.baseline_aspect_ratio)
        decel = self.deceleration_ratio()
        if ratio_jump >= 1.45 and (decel >= 0.45 or (self.latest.motion_observed and self.latest.speed < 20.0)):
            return min(1.0, 0.55 + 0.45 * min(1.0, (ratio_jump - 1.3) / 0.8))
        return 0.0


def _compute_pairwise_ttc(
    obs_a: _TrackObservation,
    obs_b: _TrackObservation,
    perspective_y_scale: float = PERSPECTIVE_Y_SCALE,
) -> Tuple[float, float]:
    """Return (perspective_ground_distance_px, time_to_collision_sec) between two moving objects."""
    dx = obs_b.ground_pt[0] - obs_a.ground_pt[0]
    dy = (obs_b.ground_pt[1] - obs_a.ground_pt[1]) * float(perspective_y_scale)
    dist = math.hypot(dx, dy)
    if not obs_a.motion_observed or not obs_b.motion_observed:
        return dist, 99.0
    if dist < 1e-3:
        return 0.0, 0.0
    rvx = obs_b.vx - obs_a.vx
    rvy = (obs_b.vy - obs_a.vy) * float(perspective_y_scale)
    # Closing speed > 0 means objects are moving toward each other
    closing_speed = -(dx * rvx + dy * rvy) / dist
    if closing_speed <= 5.0:
        return dist, 99.0
    ttc = dist / closing_speed
    return dist, min(99.0, max(0.0, ttc))


def _expand_union_roi(
    boxes: Sequence[Tuple[float, float, float, float]],
    frame_shape: Tuple[int, int],
    margin_ratio: float = 0.40,
) -> List[int]:
    """Compute union bounding box expanded by margin_ratio and clamped to frame bounds."""
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    if not boxes:
        return [0, 0, frame_w, frame_h]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    bw = max(32.0, x2 - x1)
    bh = max(32.0, y2 - y1)
    pad_x = bw * margin_ratio
    pad_y = bh * margin_ratio
    rx1 = max(0, int(round(x1 - pad_x)))
    ry1 = max(0, int(round(y1 - pad_y)))
    rx2 = min(frame_w, int(round(x2 + pad_x)))
    ry2 = min(frame_h, int(round(y2 + pad_y)))
    return [rx1, ry1, max(rx1 + 16, rx2), max(ry1 + 16, ry2)]


def _expand_stage2_context_roi(
    boxes: Sequence[Tuple[float, float, float, float]],
    frame_shape: Tuple[int, int],
    min_frac: float = 0.45,
    margin_ratio: float = 0.40,
) -> List[int]:
    """
    Compute a Stage-2 3D CNN ROI centered on `boxes` with at least `min_frac` of the frame span
    so R(2+1)D-18 receives road-lane context matching its training distribution.
    """
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    if not boxes:
        return [0, 0, frame_w, frame_h]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    target_w = min(float(frame_w), max(48.0, frame_w * float(min_frac), (x2 - x1) * (1.0 + 2.0 * margin_ratio)))
    target_h = min(float(frame_h), max(48.0, frame_h * float(min_frac), (y2 - y1) * (1.0 + 2.0 * margin_ratio)))
    rx1 = int(round(cx - 0.5 * target_w))
    ry1 = int(round(cy - 0.5 * target_h))
    rx2 = rx1 + int(round(target_w))
    ry2 = ry1 + int(round(target_h))
    if rx1 < 0:
        rx2 = min(frame_w, rx2 - rx1)
        rx1 = 0
    if ry1 < 0:
        ry2 = min(frame_h, ry2 - ry1)
        ry1 = 0
    if rx2 > frame_w:
        rx1 = max(0, rx1 - (rx2 - frame_w))
        rx2 = frame_w
    if ry2 > frame_h:
        ry1 = max(0, ry1 - (ry2 - frame_h))
        ry2 = frame_h
    return [rx1, ry1, max(rx1 + 16, rx2), max(ry1 + 16, ry2)]


class KinematicAnomalyDetector:
    """Multi-camera Stage-1 kinematic collision candidate detector."""

    def __init__(
        self,
        trigger_threshold: float = STAGE1_TRIGGER_THRESHOLD,
        track_ttl_sec: float = 3.0,
        *,
        enable_small_box_motion_filter: bool = False,
        capture_candidates: bool = False,
    ) -> None:
        self.trigger_threshold = float(trigger_threshold)
        self.track_ttl_sec = float(track_ttl_sec)
        self.enable_small_box_motion_filter = bool(enable_small_box_motion_filter)
        self.capture_candidates = capture_candidates
        self._tracks_by_cam: Dict[str, Dict[int, TrackHistory]] = {}
        self._sanitizers_by_cam: Dict[str, TrackingSanitizer] = {}
        self._projectors_by_cam: Dict[str, RoadPlaneProjector] = {}
        self._lanes_by_cam: Dict[str, VirtualLaneModel] = {}

    def update(
        self,
        camera_id: str,
        detections: List[Dict[str, Any]],
        timestamp: float,
        frame_shape: Tuple[int, int],
    ) -> Dict[str, Any]:
        """Update tracks for one frame and compute Stage-1 V3 lane-aware kinematic collision metrics."""
        cam_tracks = self._tracks_by_cam.setdefault(camera_id, {})
        sanitizer = self._sanitizers_by_cam.setdefault(camera_id, TrackingSanitizer())
        projector = self._projectors_by_cam.setdefault(camera_id, RoadPlaneProjector())
        lane_model = self._lanes_by_cam.setdefault(camera_id, VirtualLaneModel())
        detections = sanitizer.suppress_duplicate_tracks(detections)
        active_ids: List[int] = []
        lane_meta_by_id: Dict[int, Dict[str, Any]] = {}
        bev_pos_by_id: Dict[int, Tuple[float, float]] = {}
        bev_vel_by_id: Dict[int, Tuple[float, float]] = {}

        car_count = 0
        motorcycle_count = 0
        heavy_count = 0
        person_count = 0

        for det in detections:
            tid = int(det["track_id"])
            cls_id = int(det["cls_id"])
            bbox = det["bbox"]
            sanitizer.update_track(tid, float(timestamp), bbox, frame_shape)
            if tid not in cam_tracks:
                cam_tracks[tid] = TrackHistory(track_id=tid, cls_id=cls_id)
            track = cam_tracks[tid]
            track.cls_id = cls_id
            track.small_box_height_px = (
                max(12.0, min(28.0, frame_shape[0] * 0.045))
                if self.enable_small_box_motion_filter and cls_id in VEHICLE_CLASSES else 0.0
            )
            obs = track.update(timestamp=float(timestamp), bbox=bbox)
            h_px = max(12.0, float(bbox[3]) - float(bbox[1]))
            projector.observe_vehicle(obs.ground_pt[1], h_px, frame_shape)
            b_pos = projector.project(obs.ground_pt, frame_shape, local_height=h_px)
            b_vel = (obs.vx / max(16.0, h_px), (obs.vy * PERSPECTIVE_Y_SCALE) / max(16.0, h_px))
            bev_pos_by_id[tid] = b_pos
            bev_vel_by_id[tid] = b_vel
            lane_meta_by_id[tid] = lane_model.observe_and_classify(tid, float(timestamp), b_pos, b_vel)
            active_ids.append(tid)

            if cls_id in CAR_CLASSES:
                car_count += 1
            elif cls_id in MOTORCYCLE_CLASSES:
                motorcycle_count += 1
            elif cls_id in HEAVY_CLASSES:
                heavy_count += 1
            elif cls_id in PERSON_CLASSES:
                person_count += 1

        # Evict stale tracks
        stale = [
            tid
            for tid, hist in cam_tracks.items()
            if (float(timestamp) - hist.latest.timestamp) > self.track_ttl_sec
        ]
        for tid in stale:
            del cam_tracks[tid]

        active_ids = list(dict.fromkeys(active_ids))
        active_tracks = [cam_tracks[tid] for tid in active_ids if tid in cam_tracks]
        vehicle_tracks = [t for t in active_tracks if t.cls_id in VEHICLE_CLASSES]
        candidates = []

        speeds = [t.latest.speed for t in vehicle_tracks if len(t.observations) >= 2 and t.latest.motion_observed]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0

        best_score = 0.0
        best_reason = "Normal traffic flow"
        best_ids: List[int] = []
        best_boxes: List[Tuple[float, float, float, float]] = []
        best_involved_label = ""
        best_collision_type = ""
        best_interaction_level = "NORMAL"
        best_features: List[float] = [0.0] * 8
        max_iou = 0.0
        min_ttc = 99.0
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])

        def _touches_border(box: Tuple[float, float, float, float], pad: float = 8.0) -> bool:
            return box[0] <= pad or box[1] <= pad or box[2] >= (frame_w - pad) or box[3] >= (frame_h - pad)

        # 1) Single-vehicle severe anomaly (e.g., solo motorcycle fall / abrupt violent halt)
        for tr in active_tracks:
            if _touches_border(tr.latest.bbox):
                continue
            fall_score = tr.motorcycle_fall_score()
            if self.capture_candidates and fall_score > 0.0:
                candidates.append({"track_ids": [tr.track_id], "score": round(fall_score, 4),
                                   "passes_threshold": fall_score >= self.trigger_threshold})
            if fall_score > best_score:
                best_score = fall_score
                v_lbl = format_vehicle_vi(tr.cls_id, tr.track_id)
                best_reason = f"Motorcycle/rider fall signature ({v_lbl})"
                best_ids = [tr.track_id]
                best_boxes = [tr.latest.bbox]
                best_involved_label = v_lbl
                best_collision_type = "Ngã xe máy / Mất lái"
                best_interaction_level = "ACCIDENT" if fall_score >= 0.5 else "MINOR_CONTACT"
                best_features = [
                    round(tr.deceleration_ratio(), 4),
                    round(min(1.0, tr.heading_deflection_deg() / 90.0), 4),
                    round(min(1.0, tr.box_deformation_ratio()), 4),
                    0.0,
                    0.0,
                    round(fall_score, 4),
                    0.5,
                    round(1.0 if tr.latest.motion_observed and tr.latest.speed < 15.0 else 0.0, 4),
                ]

        # 2) Pairwise collision interaction analysis (suppresses parallel-lane 2D overlap FPs!)
        n = len(active_tracks)
        for i in range(n):
            for j in range(i + 1, n):
                ta = active_tracks[i]
                tb = active_tracks[j]
                if ta.track_id == tb.track_id:
                    continue
                if ta.cls_id in PERSON_CLASSES and tb.cls_id in PERSON_CLASSES:
                    continue

                ha_px = ta.latest.bbox[3] - ta.latest.bbox[1]
                hb_px = tb.latest.bbox[3] - tb.latest.bbox[1]
                if max(ha_px, hb_px) < max(18.0, frame_h * 0.042):
                    continue

                iou = bbox_iou(ta.latest.bbox, tb.latest.bbox)
                max_iou = max(max_iou, iou)

                dist, ttc = _compute_pairwise_ttc(ta.latest, tb.latest)
                min_ttc = min(min_ttc, ttc)

                # Scale proximity threshold relative to object widths
                wa = ta.latest.bbox[2] - ta.latest.bbox[0]
                wb = tb.latest.bbox[2] - tb.latest.bbox[0]
                scale_dist = max(35.0, 0.75 * (wa + wb))
                close_proximity = dist <= scale_dist or iou >= 0.08
                if not close_proximity:
                    continue

                decel_a = ta.deceleration_ratio()
                decel_b = tb.deceleration_ratio()
                max_decel = max(decel_a, decel_b)
                defl_a = ta.heading_deflection_deg()
                defl_b = tb.heading_deflection_deg()
                max_defl = max(defl_a, defl_b)
                deform_pair = max(ta.box_deformation_ratio(), tb.box_deformation_ratio())
                fall_pair = max(ta.motorcycle_fall_score(), tb.motorcycle_fall_score())

                # Key CCTV anti-false-positive rule:
                # Two cars passing in adjacent parallel lanes overlap in 2D (high IoU)
                # WITHOUT abrupt deceleration, sharp heading deflection, or rapid convergence.
                kinematic_shock = (
                    0.45 * max_decel
                    + 0.25 * min(1.0, max_defl / 75.0)
                    + 0.15 * min(1.0, deform_pair / 0.6)
                    + 0.15 * fall_pair
                )
                # Dampen partial-occlusion flicker during smooth same-direction overtaking or separated virtual lanes
                lane_rel = lane_model.evaluate_pair_lanes(
                    lane_meta_by_id.get(ta.track_id, {}),
                    lane_meta_by_id.get(tb.track_id, {}),
                )
                cpa = compute_dcpa_tcpa(
                    bev_pos_by_id.get(ta.track_id, (0.0, 0.0)),
                    bev_vel_by_id.get(ta.track_id, (0.0, 0.0)),
                    bev_pos_by_id.get(tb.track_id, (0.0, 0.0)),
                    bev_vel_by_id.get(tb.track_id, (0.0, 0.0)),
                    combined_radius=1.0,
                )
                if (
                    ta.latest.speed > 18.0
                    and tb.latest.speed > 18.0
                    and max_defl < 35.0
                    and fall_pair < 0.5
                ):
                    cos_dir = (ta.latest.vx * tb.latest.vx + ta.latest.vy * tb.latest.vy) / (
                        ta.latest.speed * tb.latest.speed + 1e-6
                    )
                    if (
                        lane_rel["different_lane_stable"]
                        or lane_rel["opposite_divided_lanes"]
                        or (cos_dir > 0.78 and (iou < 0.25 or cpa["dcpa_norm"] > 0.95))
                    ):
                        kinematic_shock *= 0.25
                convergence_signal = 0.0
                if ttc < 1.2:
                    convergence_signal = min(1.0, (1.2 - ttc) / 1.2)

                # Require at least some real kinematic shock or very strong convergence+overlap
                proximity_factor = max(min(1.0, iou * 2.2), max(0.0, 1.0 - dist / (scale_dist * 1.2)))
                if kinematic_shock < 0.18 and convergence_signal < 0.55:
                    pair_score = 0.12 * iou  # Keep parallel-lane overlap well below threshold!
                else:
                    pair_score = min(
                        1.0,
                        0.45 * proximity_factor + 0.40 * kinematic_shock + 0.25 * convergence_signal,
                    )

                if self.capture_candidates and pair_score > 0.0:
                    candidates.append({"track_ids": [ta.track_id, tb.track_id], "score": round(pair_score, 4),
                                       "passes_threshold": pair_score >= self.trigger_threshold})
                if pair_score > best_score:
                    best_score = pair_score
                    reasons = []
                    if iou >= 0.10 or dist <= scale_dist:
                        reasons.append(f"overlap/proximity(IoU={iou:.2f})")
                    if max_decel >= 0.35:
                        reasons.append(f"abrupt decel({max_decel:.0%})")
                    if max_defl >= 35.0:
                        reasons.append(f"heading shock({max_defl:.0f}deg)")
                    if deform_pair >= 0.30:
                        reasons.append(f"box deform({deform_pair:.0%})")
                    if ttc < 1.2:
                        reasons.append(f"low TTC({ttc:.2f}s)")
                    if fall_pair >= 0.5:
                        reasons.append("motorbike fall")
                    lbl_a = format_vehicle_vi(ta.cls_id, ta.track_id)
                    lbl_b = format_vehicle_vi(tb.cls_id, tb.track_id)
                    best_involved_label = f"{lbl_a} ↔ {lbl_b}"
                    best_collision_type = (
                        classify_collision_mechanism(
                            ta.latest.vx, ta.latest.vy, tb.latest.vx, tb.latest.vy,
                            max_defl=max_defl, fall_score=fall_pair,
                        )
                        if fall_pair >= 0.5 or (ta.latest.motion_observed and tb.latest.motion_observed)
                        else ""
                    )
                    best_interaction_level = (
                        "ACCIDENT" if (kinematic_shock >= 0.30 or fall_pair >= 0.5)
                        else ("MINOR_CONTACT" if pair_score >= 0.25 else "NORMAL")
                    )
                    best_reason = f"Collision candidate {best_involved_label}: " + ", ".join(reasons)
                    best_ids = [ta.track_id, tb.track_id]
                    best_boxes = [ta.latest.bbox, tb.latest.bbox]
                    stall_flag = 1.0 if (
                        (ta.latest.motion_observed and ta.peak_recent_speed > 25.0
                         and ta.latest.speed < 0.35 * ta.peak_recent_speed)
                        or (tb.latest.motion_observed and tb.peak_recent_speed > 25.0
                            and tb.latest.speed < 0.35 * tb.peak_recent_speed)
                    ) else 0.0
                    best_features = [
                        round(max_decel, 4),
                        round(min(1.0, max_defl / 90.0), 4),
                        round(min(1.0, deform_pair), 4),
                        round(min(1.0, iou), 4),
                        round(convergence_signal, 4),
                        round(fall_pair, 4),
                        round(proximity_factor, 4),
                        round(stall_flag, 4),
                    ]

        vehicle_count = car_count + motorcycle_count + heavy_count
        if vehicle_count >= 12 and avg_speed < 30.0:
            congestion = "CONGESTED"
        elif vehicle_count >= 6 or (vehicle_count >= 3 and avg_speed < 45.0):
            congestion = "MODERATE"
        else:
            congestion = "FREE"

        should_trigger = best_score >= self.trigger_threshold
        candidate_roi = _expand_union_roi(best_boxes, frame_shape) if best_boxes else []

        track_vectors = {
            t.track_id: {
                "cls_id": t.cls_id,
                "speed": round(t.latest.speed, 1),
                "vx": round(t.latest.vx, 1),
                "vy": round(t.latest.vy, 1),
                "ground_pt": (int(t.latest.ground_pt[0]), int(t.latest.ground_pt[1])),
                "trail": [(int(o.ground_pt[0]), int(o.ground_pt[1])) for o in list(t.observations)[-12:]],
            }
            for t in active_tracks
        }

        return {
            "vehicle_count": vehicle_count,
            "car_count": car_count,
            "motorcycle_count": motorcycle_count,
            "heavy_vehicle_count": heavy_count,
            "person_count": person_count,
            "avg_speed_px_s": round(avg_speed, 2),
            "min_ttc_sec": round(min_ttc, 2),
            "max_iou_overlap": round(max_iou, 3),
            "kinematic_anomaly_score": round(best_score, 4),
            "should_trigger_verifier": should_trigger,
            "candidate_roi": candidate_roi,
            "involved_track_ids": best_ids,
            "involved_vehicles": best_involved_label,
            "collision_type": best_collision_type,
            "interaction_level": best_interaction_level,
            "kinematic_features": best_features,
            "trigger_reason": best_reason,
            "congestion_level": congestion,
            "track_vectors": track_vectors,
            **({"kinematic_candidates": candidates} if self.capture_candidates else {}),
        }
