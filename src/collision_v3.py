"""
Unified V3 Lane-Aware Spatio-Temporal Collision & Post-Impact Verification Engine.

Implements V3.1 -> V3.5 + V3.7 shared across Flask Local (analysis.py / stream.py)
and Colab Big Data Streaming (src/kinematics_tracker.py / src/hybrid_ai_consumer.py):
  - V3.1: TrackingSanitizer (Duplicate-ID suppression, track maturity, border-cut weighting, EMA smoothing)
  - V3.2: Relative Velocity, DCPA / TCPA, and Extended Post-Impact Behavior Verifier
          (Immediate Stall, Delayed Roll-Then-Stop, ByteTrack Violent Oscillation, and Normal-Drive Veto)
  - V3.3: VirtualLaneModel (Online trajectory-clustered virtual lanes & opposing traffic divider)
  - V3.4: RoadPlaneProjector (Auto-BEV pinhole road projection + optional 4-point Homography)
  - V3.5: Oriented Vehicle Footprint & Contact Zone Classification (Front/Rear/Left/Right)
"""

from __future__ import annotations

import math
from collections import deque
from statistics import median
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, area_a + area_b - inter)


def _box_edge_gap(a: Sequence[float], b: Sequence[float]) -> float:
    """Minimum Euclidean pixel distance between two bounding-box edges (0.0 when overlapping)."""
    dx = max(0.0, max(float(a[0]) - float(b[2]), float(b[0]) - float(a[2])))
    dy = max(0.0, max(float(a[1]) - float(b[3]), float(b[1]) - float(a[3])))
    return math.hypot(dx, dy)


def _bbox_ios(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-Smaller-Box (detects small car/moto engulfed by a large truck)."""
    ix = max(0.0, min(float(a[2]), float(b[2])) - max(float(a[0]), float(b[0])))
    iy = max(0.0, min(float(a[3]), float(b[3])) - max(float(a[1]), float(b[1])))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / min(area_a, area_b)


def _angle_deg(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    m1 = math.hypot(v1[0], v1[1])
    m2 = math.hypot(v2[0], v2[1])
    if m1 < 1e-6 or m2 < 1e-6:
        return 0.0
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (m1 * m2)))
    return math.degrees(math.acos(cos_t))


# ---------------------------------------------------------------------------
# V3.1: Tracking Hygiene (Duplicate-ID Suppression, Track Maturity, EMA Smooth)
# ---------------------------------------------------------------------------
class TrackingSanitizer:
    """Filters duplicate ByteTrack IDs, tracks maturity/border clipping, and smooths ground points."""

    def __init__(
        self,
        duplicate_iou_thresh: float = 0.72,
        min_mature_age_sec: float = 0.35,
        min_mature_frames: int = 5,
        ema_alpha: float = 0.55,
        preserve_established_pairs: bool = False,
    ) -> None:
        self.duplicate_iou_thresh = float(duplicate_iou_thresh)
        self.min_mature_age_sec = float(min_mature_age_sec)
        self.min_mature_frames = int(min_mature_frames)
        self.ema_alpha = float(ema_alpha)
        self.preserve_established_pairs = preserve_established_pairs
        self._first_seen: Dict[int, float] = {}
        self._seen_frames: Dict[int, int] = {}
        self._smooth_foot: Dict[int, Tuple[float, float]] = {}
        self._last_seen: Dict[int, float] = {}

    def suppress_duplicate_tracks(
        self,
        detections: Sequence[Dict[str, Any]],
        iou_thresh: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Remove duplicate track IDs pointing to the same physical vehicle (e.g. IoU >= 0.72).
        Supports both local `analysis.py` dicts (`id`, `box`) and streaming dicts (`track_id`, `bbox`).
        Prefers the older / more confident track ID.
        """
        if len(detections) <= 1:
            return list(detections)
        thr = self.duplicate_iou_thresh if iou_thresh is None else float(iou_thresh)

        def _tid(d: Dict[str, Any]) -> int:
            return int(d.get("id", d.get("track_id", -1)))

        def _box(d: Dict[str, Any]) -> Sequence[float]:
            return d.get("box", d.get("bbox", (0.0, 0.0, 1.0, 1.0)))

        def _conf(d: Dict[str, Any]) -> float:
            return float(d.get("conf", d.get("confidence", 0.5)))

        ordered = sorted(
            detections,
            key=lambda d: (self._seen_frames.get(_tid(d), 0), _conf(d)),
            reverse=True,
        )
        kept: List[Dict[str, Any]] = []
        for cand in ordered:
            c_box = _box(cand)
            c_cx = 0.5 * (float(c_box[0]) + float(c_box[2]))
            c_cy = 0.5 * (float(c_box[1]) + float(c_box[3]))
            c_sz = max(12.0, float(c_box[3]) - float(c_box[1]))
            is_dup = False
            for existing in kept:
                eid, cid = _tid(existing), _tid(cand)
                if (self.preserve_established_pairs and eid != cid
                        and min(self._seen_frames.get(eid, 0), self._seen_frames.get(cid, 0)) >= self.min_mature_frames
                        and abs(self._last_seen[eid] - self._last_seen[cid]) <= 0.20):
                    # Both IDs were independently observed before this overlap.
                    continue
                e_box = _box(existing)
                ov = _bbox_iou(c_box, e_box)
                if ov >= thr:
                    is_dup = True
                    break
                if ov >= 0.58:
                    e_cx = 0.5 * (float(e_box[0]) + float(e_box[2]))
                    e_cy = 0.5 * (float(e_box[1]) + float(e_box[3]))
                    e_sz = max(12.0, float(e_box[3]) - float(e_box[1]))
                    dist_norm = math.hypot(c_cx - e_cx, c_cy - e_cy) / max(12.0, 0.5 * (c_sz + e_sz))
                    if dist_norm < 0.25:
                        is_dup = True
                        break
            if not is_dup:
                kept.append(cand)
        return kept

    def update_track(
        self,
        tid: int,
        now_s: float,
        bbox: Sequence[float],
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Update track maturity, border-clipping flag, and EMA-smoothed ground contact point."""
        tid = int(tid)
        ts = float(now_s)
        if tid not in self._first_seen:
            self._first_seen[tid] = ts
            self._seen_frames[tid] = 0
        self._seen_frames[tid] += 1
        self._last_seen[tid] = ts

        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        raw_foot = (0.5 * (x1 + x2), y2)
        if tid in self._smooth_foot:
            px, py = self._smooth_foot[tid]
            a = self.ema_alpha
            sm_foot = (a * raw_foot[0] + (1.0 - a) * px, a * raw_foot[1] + (1.0 - a) * py)
        else:
            sm_foot = raw_foot
        self._smooth_foot[tid] = sm_foot

        border_clipped = False
        if frame_shape is not None:
            fh, fw = float(frame_shape[0]), float(frame_shape[1])
            pad = 10.0
            border_clipped = x1 <= pad or y1 <= pad or x2 >= (fw - pad) or y2 >= (fh - pad)

        age_sec = max(0.0, ts - self._first_seen[tid])
        seen = self._seen_frames[tid]
        is_mature = (age_sec >= self.min_mature_age_sec) or (seen >= self.min_mature_frames)
        reliability = 1.0
        if not is_mature:
            reliability *= 0.40
        if border_clipped:
            reliability *= 0.45

        return {
            "age_sec": round(age_sec, 3),
            "seen_frames": seen,
            "is_mature": is_mature,
            "border_clipped": border_clipped,
            "reliability": round(reliability, 3),
            "smooth_foot": sm_foot,
        }

    def prune(self, now_s: float, ttl_sec: float = 5.0) -> None:
        stale = [tid for tid, ts in self._last_seen.items() if (now_s - ts) > ttl_sec]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self._first_seen.pop(tid, None)
            self._seen_frames.pop(tid, None)
            self._smooth_foot.pop(tid, None)


# ---------------------------------------------------------------------------
# V3.4: Auto-BEV Perspective & Optional 4-Point Homography Projector
# ---------------------------------------------------------------------------
class RoadPlaneProjector:
    """
    Projects image ground-contact points (cx, y2) onto a flat top-down road plane:
      - Calibrated Mode: applies a 3x3 Homography matrix H (meters).
      - Auto-BEV Mode (default): fits a pinhole linear height-vs-y model online to remove
        CCTV foreshortening and apparent acceleration as vehicles approach the camera.
    """

    def __init__(
        self,
        homography_matrix: Optional[Sequence[Sequence[float]]] = None,
        y_scale: float = 1.40,
    ) -> None:
        self.homography: Optional[List[List[float]]] = (
            [[float(v) for v in row] for row in homography_matrix]
            if homography_matrix is not None and len(homography_matrix) == 3
            else None
        )
        self.y_scale = float(y_scale)
        self._samples: Deque[Tuple[float, float]] = deque(maxlen=240)
        self._slope: float = 0.0
        self._intercept: float = 40.0
        self._fitted: bool = False

    def observe_vehicle(self, foot_y: float, box_height: float, frame_shape: Optional[Tuple[int, int]] = None) -> None:
        """Observe (foot_y, height) to refine online Auto-BEV horizon estimation."""
        if self.homography is not None or frame_shape is None:
            return
        fh = float(frame_shape[0])
        if box_height < max(14.0, fh * 0.03) or box_height > fh * 0.55:
            return
        self._samples.append((float(foot_y), float(box_height)))
        if len(self._samples) >= 16 and len(self._samples) % 8 == 0:
            ys = [p[0] for p in self._samples]
            hs = [p[1] for p in self._samples]
            if (max(ys) - min(ys)) < fh * 0.14:
                return
            my = sum(ys) / len(ys)
            mh = sum(hs) / len(hs)
            num = sum((y - my) * (h - mh) for y, h in zip(ys, hs))
            den = sum((y - my) ** 2 for y in ys)
            if den > 1e-3:
                slope = num / den
                if 0.03 <= slope <= 0.65:
                    self._slope = slope
                    self._intercept = mh - slope * my
                    self._fitted = True

    def project(
        self,
        foot_pt: Tuple[float, float],
        frame_shape: Optional[Tuple[int, int]] = None,
        local_height: float = 30.0,
    ) -> Tuple[float, float]:
        """Project image ground point (x, y) to road-plane coordinates (rx, ry)."""
        x, y = float(foot_pt[0]), float(foot_pt[1])
        if self.homography is not None:
            h = self.homography
            w = h[2][0] * x + h[2][1] * y + h[2][2]
            if abs(w) < 1e-6:
                w = 1e-6
            rx = (h[0][0] * x + h[0][1] * y + h[0][2]) / w
            ry = (h[1][0] * x + h[1][1] * y + h[1][2]) / w
            return rx, ry

        if frame_shape is None:
            ref = max(16.0, float(local_height))
            return x / ref, (y * self.y_scale) / ref

        fh, fw = float(frame_shape[0]), float(frame_shape[1])
        if self._fitted and self._slope > 1e-3:
            y_horizon = max(-0.4 * fh, min(0.42 * fh, -self._intercept / self._slope))
            ref_h = max(24.0, self._slope * (0.60 * fh) + self._intercept)
        else:
            y_horizon = 0.16 * fh
            ref_h = max(24.0, float(local_height), 0.10 * fh)

        dy_h = max(24.0, y - y_horizon)
        dy_ref = max(60.0, 0.60 * fh - y_horizon)
        # Exact flat-road pinhole projection: both X and Z scale as 1 / (y - y_horizon)
        scale_unit = dy_ref / max(24.0, ref_h)
        rx = ((x - 0.5 * fw) / dy_h) * scale_unit
        ry = -(dy_ref / dy_h) * scale_unit * self.y_scale
        return rx, ry


# ---------------------------------------------------------------------------
# V3.3: Online Virtual Lane & Divider Learner (Works on Lined & Unlined Roads)
# ---------------------------------------------------------------------------
class VirtualLaneModel:
    """
    Learns dominant road traffic axis & virtual lane structure online from moving tracks.
    Requires no extra neural model and naturally degrades confidence on chaotic intersections.
    """

    def __init__(self, lane_width_units: float = 1.45) -> None:
        self.lane_width = float(lane_width_units)
        self._axis_sum: List[float] = [0.0, 0.0]
        self._sample_count: int = 0
        self._coherence_hits: int = 0
        self._lat_history: Dict[int, Deque[Tuple[float, float]]] = {}

    def _road_basis(self) -> Tuple[Tuple[float, float], Tuple[float, float], float]:
        mag = math.hypot(self._axis_sum[0], self._axis_sum[1])
        if mag < 1e-6 or self._sample_count < 10:
            return (1.0, 0.0), (0.0, 1.0), 0.0
        ux, uy = self._axis_sum[0] / mag, self._axis_sum[1] / mag
        nx, ny = -uy, ux
        coherence = self._coherence_hits / max(1, self._sample_count)
        conf = min(1.0, self._sample_count / 35.0) * max(0.0, min(1.0, coherence))
        return (ux, uy), (nx, ny), conf

    def observe_and_classify(
        self,
        tid: int,
        now_s: float,
        bev_pos: Tuple[float, float],
        bev_vel: Tuple[float, float],
    ) -> Dict[str, Any]:
        """Update online flow axis and return virtual lane metadata for track `tid`."""
        vx, vy = float(bev_vel[0]), float(bev_vel[1])
        spd = math.hypot(vx, vy)
        if spd > 0.35:
            ux_v, uy_v = vx / spd, vy / spd
            # Fold opposing directions onto the same undirected highway axis
            cur_mag = math.hypot(self._axis_sum[0], self._axis_sum[1])
            if cur_mag > 1e-6:
                dot = (ux_v * self._axis_sum[0] + uy_v * self._axis_sum[1]) / cur_mag
                if abs(dot) >= 0.72:
                    self._coherence_hits += 1
                sign = 1.0 if dot >= 0.0 else -1.0
            else:
                sign = 1.0
                self._coherence_hits += 1
            self._axis_sum[0] += sign * ux_v
            self._axis_sum[1] += sign * uy_v
            self._sample_count += 1

        (ux, uy), (nx, ny), lane_conf = self._road_basis()
        lat_pos = bev_pos[0] * nx + bev_pos[1] * ny
        v_along = vx * ux + vy * uy
        v_lat = vx * nx + vy * ny

        hist = self._lat_history.setdefault(int(tid), deque(maxlen=15))
        hist.append((float(now_s), lat_pos))
        lat_drift_rate = abs(v_lat)
        if len(hist) >= 4:
            dt = max(1e-3, hist[-1][0] - hist[0][0])
            lat_drift_rate = max(lat_drift_rate, abs(hist[-1][1] - hist[0][1]) / dt)

        if spd < 0.25:
            direction = "stationary"
        elif v_along > 0.45 * spd:
            direction = "forward"
        elif v_along < -0.45 * spd:
            direction = "opposite"
        else:
            direction = "crossing"

        lane_float = lat_pos / max(0.3, self.lane_width)
        lane_id = int(round(lane_float))
        lane_offset = round(lane_float - lane_id, 3)
        is_changing_lane = bool(spd > 0.35 and abs(v_lat) > max(0.28, 0.30 * spd) and lat_drift_rate > 0.30)

        return {
            "track_id": int(tid),
            "lane_id": lane_id,
            "lane_offset": lane_offset,
            "lat_pos": round(lat_pos, 3),
            "v_lat": round(v_lat, 3),
            "lane_direction": direction,
            "is_changing_lane": is_changing_lane,
            "lane_confidence": round(lane_conf, 3),
        }

    def evaluate_pair_lanes(self, lane_a: Dict[str, Any], lane_b: Dict[str, Any]) -> Dict[str, Any]:
        """Classify pairwise lane relationship (parallel safe vs divided opposite vs lane intrusion)."""
        conf = min(float(lane_a.get("lane_confidence", 0.0)), float(lane_b.get("lane_confidence", 0.0)))
        dir_a = str(lane_a.get("lane_direction", "crossing"))
        dir_b = str(lane_b.get("lane_direction", "crossing"))
        lat_gap = abs(float(lane_a.get("lat_pos", 0.0)) - float(lane_b.get("lat_pos", 0.0)))
        lat_gap_lanes = lat_gap / max(0.3, self.lane_width)

        # Lateral closing speed > 0 means vehicles are moving toward each other laterally
        d_lat = float(lane_b.get("lat_pos", 0.0)) - float(lane_a.get("lat_pos", 0.0))
        dv_lat = float(lane_b.get("v_lat", 0.0)) - float(lane_a.get("v_lat", 0.0))
        lat_closing = -(d_lat * dv_lat) / max(0.1, abs(d_lat)) if abs(d_lat) > 0.05 else 0.0

        changing = bool(lane_a.get("is_changing_lane")) or bool(lane_b.get("is_changing_lane"))
        same_dir = dir_a in ("forward", "opposite") and dir_a == dir_b
        opp_dir = {dir_a, dir_b} == {"forward", "opposite"}

        different_lane_stable = bool(
            conf >= 0.55
            and same_dir
            and lat_gap_lanes >= 0.72
            and not changing
            and lat_closing < 0.25
        )
        opposite_divided_lanes = bool(
            conf >= 0.55
            and opp_dir
            and lat_gap_lanes >= 0.95
            and not changing
            and lat_closing < 0.25
        )
        lane_intrusion = bool(conf >= 0.45 and changing and lat_closing >= 0.25)

        return {
            "lane_confidence": round(conf, 3),
            "lat_gap_lanes": round(lat_gap_lanes, 3),
            "lat_closing": round(lat_closing, 3),
            "different_lane_stable": different_lane_stable,
            "opposite_divided_lanes": opposite_divided_lanes,
            "lane_intrusion": lane_intrusion,
        }


# ---------------------------------------------------------------------------
# V3.2 & V3.5: Relative Velocity, DCPA / TCPA & Oriented Vehicle Footprint
# ---------------------------------------------------------------------------
def compute_dcpa_tcpa(
    pa: Tuple[float, float],
    va: Tuple[float, float],
    pb: Tuple[float, float],
    vb: Tuple[float, float],
    combined_radius: float = 1.0,
) -> Dict[str, float]:
    """
    Compute relative motion CPA metrics between two road-plane trajectories:
      - TCPA: Time to Closest Point of Approach (sec, >= 0)
      - DCPA: Predicted minimum distance at TCPA (in road-plane units)
      - dcpa_norm: DCPA divided by combined footprint radius (< 0.85 => footprint overlap risk)
      - closing_speed: current rate of approach (> 0 converging)
      - ttc: direct time-to-collision along current line-of-sight
    """
    dx = float(pb[0]) - float(pa[0])
    dy = float(pb[1]) - float(pa[1])
    dvx = float(vb[0]) - float(va[0])
    dvy = float(vb[1]) - float(va[1])

    dist = math.hypot(dx, dy)
    dv_sq = dvx * dvx + dvy * dvy
    closing_speed = -(dx * dvx + dy * dvy) / max(1e-6, dist) if dist > 1e-6 else 0.0

    if dv_sq < 1e-6:
        tcpa = 0.0
        dcpa = dist
    else:
        tcpa = max(0.0, -(dx * dvx + dy * dvy) / dv_sq)
        tcpa = min(tcpa, 15.0)
        dcpa = math.hypot(dx + dvx * tcpa, dy + dvy * tcpa)

    rad = max(0.25, float(combined_radius))
    dcpa_norm = dcpa / rad
    ttc = min(99.0, max(0.0, (dist - 0.5 * rad) / closing_speed)) if closing_speed > 0.10 else 99.0

    return {
        "dist": round(dist, 4),
        "closing_speed": round(closing_speed, 4),
        "tcpa_sec": round(tcpa, 3),
        "dcpa": round(dcpa, 4),
        "dcpa_norm": round(dcpa_norm, 3),
        "ttc_sec": round(ttc, 3),
    }


def classify_contact_zone(
    pa: Tuple[float, float],
    va: Tuple[float, float],
    pb: Tuple[float, float],
    vb: Tuple[float, float],
) -> Dict[str, str]:
    """
    Estimate oriented Vehicle Footprint contact zones (FRONT / REAR / LEFT / RIGHT)
    from relative contact vector projected onto each vehicle's heading basis.
    """
    def _side_of(vel: Tuple[float, float], rel_vec: Tuple[float, float]) -> str:
        spd = math.hypot(vel[0], vel[1])
        rmag = math.hypot(rel_vec[0], rel_vec[1])
        if spd < 1e-3 or rmag < 1e-6:
            return "BODY"
        fx, fy = vel[0] / spd, vel[1] / spd
        rx, ry = -fy, fx  # right-hand lateral vector
        f_proj = (rel_vec[0] * fx + rel_vec[1] * fy) / rmag
        r_proj = (rel_vec[0] * rx + rel_vec[1] * ry) / rmag
        if abs(f_proj) >= abs(r_proj) * 0.90:
            return "FRONT" if f_proj >= 0.0 else "REAR"
        return "RIGHT" if r_proj >= 0.0 else "LEFT"

    rel_ab = (float(pb[0]) - float(pa[0]), float(pb[1]) - float(pa[1]))
    rel_ba = (-rel_ab[0], -rel_ab[1])
    za = _side_of(va, rel_ab)
    zb = _side_of(vb, rel_ba)

    pair_set = {za, zb}
    sides = {"LEFT", "RIGHT"}
    if za == "FRONT" and zb == "FRONT":
        mech = "Đấu đầu (Front → Front)"
    elif pair_set == {"FRONT", "REAR"}:
        mech = "Tông đuôi (Front → Rear)"
    elif ("FRONT" in pair_set) and (pair_set & sides):
        mech = "Tông ngang / T-Bone (Front → Side)"
    elif (za in sides) and (zb in sides):
        mech = "Quẹt hông / Lấn làn (Side → Side)"
    elif "FRONT" in pair_set and "BODY" in pair_set:
        mech = "Đâm vào xe đang dừng (Front → Stationary)"
    else:
        mech = f"Va chạm ({za} → {zb})"

    return {
        "zone_a": za,
        "zone_b": zb,
        "contact_zone": f"{za} → {zb}",
        "mechanism_vi": mech,
    }


# ---------------------------------------------------------------------------
# V3.2 Extended Post-Impact Behavior & ByteTrack Violent Oscillation Verifier
# ---------------------------------------------------------------------------
def evaluate_post_impact_v3(
    cand: Dict[str, Any],
    track_frames: Dict[int, Dict[int, Tuple[Any, ...]]],
    fps: float,
    frame_shape: Optional[Tuple[int, int]] = None,
    observed_until: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Describe observed behavior around a candidate. A stop supports an existing
    contact hypothesis; losing a track is missing evidence.
    """
    t0 = float(cand["time_s"])
    proposal_s = float(cand.get("proposal_time_s", t0))
    id_a, id_b = int(cand["vehicle_a"]), int(cand["vehicle_b"])

    def _analyze_track(tid: int) -> Dict[str, Any]:
        fmap = track_frames.get(tid, {})
        pre_spds: List[float] = []
        approach_spds: List[float] = []
        post_early_spds: List[float] = []
        post_samples: List[Tuple[float, float, float, float, float]] = []
        pre_pts: List[Tuple[float, float, float]] = []
        post_pts: List[Tuple[float, float, float]] = []
        osc_pts: List[Tuple[float, float, float, float]] = []  # (ts, fx, fy, spd)
        last_box_near: Optional[Tuple[float, float, float, float]] = None
        last_ts_seen = -1.0

        for f_idx in sorted(fmap.keys()):
            ts, ax1, ay1, ax2, ay2, cx_n, cy_n, spd = fmap[f_idx]
            ts = float(ts)
            spd = float(spd)
            fx = 0.5 * (float(ax1) + float(ax2))
            fy = float(ay2)
            if ts > last_ts_seen:
                last_ts_seen = ts
                last_box_near = (float(ax1), float(ay1), float(ax2), float(ay2))
            if (t0 - 1.2) <= ts <= (t0 - 0.10):
                pre_spds.append(spd)
                pre_pts.append((ts, fx, fy))
            if (proposal_s - 1.2) <= ts <= (proposal_s - 0.10):
                approach_spds.append(spd)
            if (t0 + 0.15) <= ts <= (t0 + 1.15):
                post_early_spds.append(spd)
                post_pts.append((ts, fx, fy))
            if (t0 + 0.15) <= ts <= (t0 + 5.00):
                clipped = frame_shape is not None and (
                    ax1 <= 10 or ay1 <= 10 or ax2 >= frame_shape[1] - 10 or ay2 >= frame_shape[0] - 10
                )
                post_samples.append((ts, fx, fy, max(1.0, ay2 - ay1), math.inf if clipped else spd))
            if (t0 - 0.15) <= ts <= (t0 + 1.50):
                osc_pts.append((ts, fx, fy, spd))

        v_pre = (sum(pre_spds) / len(pre_spds)) if pre_spds else 0.0
        v_early = (sum(post_early_spds) / len(post_early_spds)) if post_early_spds else 0.0
        has_post = len(post_pts) >= 2 and post_pts[-1][0] - post_pts[0][0] >= 0.18
        v_post_ref = v_early
        retention = (v_post_ref / v_pre) if (v_pre > 15.0 and has_post) else (1.0 if has_post else 0.0)

        confirmed_stop_start = None
        stop_end = None
        pre_motion = max(median(values) for values in (pre_spds, approach_spds, [0.0]) if values)
        max_gap = max(0.12, 1.6 / fps)
        if len(pre_pts) >= 2 and pre_pts[-1][0] - pre_pts[0][0] >= 0.15:
            window = deque()
            run_start, run_end, anchor = None, None, None
            for sample in post_samples:
                ts, _, _, _, speed = sample
                if window and ts - window[-1][0] > max_gap + 1e-6:
                    window.clear()
                if not math.isfinite(speed):
                    window.clear()
                    continue
                window.append(sample)
                while len(window) > 1 and ts - window[1][0] >= 0.30 - 1e-6:
                    window.popleft()
                if len(window) < 3 or ts - window[0][0] < 0.30 - 1e-6:
                    continue
                _, xs, ys, heights, speeds = zip(*window)
                height = median(heights)
                spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
                if (
                    pre_motion > max(12.0, 0.24 * height)
                    and spread <= max(2.5, 0.09 * height)
                    and median(speeds) <= min(max(6.0, 0.22 * height), 0.35 * pre_motion)
                ):
                    position = (median(xs), median(ys))
                    if (
                        run_end is None or ts > run_end + max_gap + 1e-6
                        or math.dist(position, anchor) > max(2.5, 0.08 * height)
                    ):
                        run_start, anchor = window[0][0], position
                    run_end = ts
                    if stop_end is None or run_end - run_start > stop_end - confirmed_stop_start:
                        confirmed_stop_start, stop_end = run_start, run_end
        immediate_stall = confirmed_stop_start is not None and confirmed_stop_start <= t0 + 0.90
        roll_then_stop = confirmed_stop_start is not None and not immediate_stall

        terminated = bool(v_pre > 12.0 and len(post_samples) <= 1)
        # Mid-frame disappearance: track vanished deep inside the scene right at contact and NEVER reappeared
        vanished_mid_frame = False
        enough_followup = observed_until is None or observed_until >= t0 + 0.65
        if enough_followup and terminated and last_box_near is not None and abs(last_ts_seen - t0) <= 0.30:
            if frame_shape is not None:
                fh, fw = float(frame_shape[0]), float(frame_shape[1])
                pad_x = max(24.0, fw * 0.05)
                pad_y = max(20.0, fh * 0.05)
                in_interior = (
                    last_box_near[0] > pad_x
                    and last_box_near[1] > pad_y
                    and last_box_near[2] < (fw - pad_x)
                    and last_box_near[3] < (fh - pad_y)
                )
                vanished_mid_frame = bool(in_interior)
            else:
                vanished_mid_frame = True

        # Sustained pre-vs-post heading deflection (guarded against stationary pixel jitter)
        defl = 0.0
        if v_pre > 15.0 and v_post_ref > 10.0 and len(pre_pts) >= 2 and len(post_pts) >= 2:
            dv1 = (pre_pts[-1][1] - pre_pts[0][1], pre_pts[-1][2] - pre_pts[0][2])
            dv2 = (post_pts[-1][1] - post_pts[0][1], post_pts[-1][2] - post_pts[0][2])
            if math.hypot(dv1[0], dv1[1]) >= 8.0 and math.hypot(dv2[0], dv2[1]) >= 8.0:
                defl = _angle_deg(dv1, dv2)

        # ByteTrack violent trajectory oscillation / directional whip across ~0.18s chords
        chords: List[Tuple[float, float, float]] = []
        if len(osc_pts) >= 4:
            anchor = osc_pts[0]
            for pt in osc_pts[1:]:
                dt = pt[0] - anchor[0]
                if dt >= 0.14:
                    dx = pt[1] - anchor[1]
                    dy = pt[2] - anchor[2]
                    disp = math.hypot(dx, dy)
                    if disp >= 7.0:
                        chords.append((dx, dy, disp))
                    anchor = pt
        max_chord_turn = 0.0
        sharp_turns = 0
        for idx in range(1, len(chords)):
            ang = _angle_deg((chords[idx - 1][0], chords[idx - 1][1]), (chords[idx][0], chords[idx][1]))
            if ang > max_chord_turn:
                max_chord_turn = ang
            if ang >= 45.0:
                sharp_turns += 1

        osc_spds = [p[3] for p in osc_pts if p[0] >= t0]
        peak_post_spd = max(osc_spds) if osc_spds else 0.0
        speed_whip_ratio = peak_post_spd / max(20.0, v_pre) if v_pre > 15.0 else 0.0

        violent_osc = bool(
            defl >= 40.0
            or (
                max_chord_turn >= 55.0
                and (speed_whip_ratio >= 1.85 or sharp_turns >= 2 or (v_pre > 20.0 and v_early < 0.48 * v_pre))
            )
        )

        return {
            "v_pre": v_pre,
            "v_early": v_early,
            "continued_moving": v_pre > 15.0 and v_post_ref >= 0.55 * v_pre and has_post,
            "retention": retention,
            "immediate_stall": immediate_stall,
            "roll_then_stop": roll_then_stop,
            "terminated": terminated,
            "vanished_mid_frame": vanished_mid_frame,
            "defl": defl,
            "max_chord_turn": max_chord_turn,
            "speed_whip_ratio": speed_whip_ratio,
            "violent_osc": violent_osc,
            "has_post": has_post,
            "stop_start_s": None if confirmed_stop_start is None else round(confirmed_stop_start, 3),
            "stop_duration_s": None if stop_end is None else round(stop_end - confirmed_stop_start, 3),
            "observed_until_s": None if last_ts_seen < 0.0 else round(last_ts_seen, 3),
        }

    sa, sb = _analyze_track(id_a), _analyze_track(id_b)
    fa, fb = track_frames.get(id_a, {}), track_frames.get(id_b, {})
    shared_frames = sorted(fa.keys() & fb.keys())
    peak_pair_iou = float(cand.get("iou", 0.0))
    post_dists: List[float] = []
    post_ious: List[float] = []
    for f_idx in shared_frames:
        ta, ax1, ay1, ax2, ay2, acx, acy, _ = fa[f_idx]
        _, bx1, by1, bx2, by2, bcx, bcy, _ = fb[f_idx]
        ov = _bbox_iou((ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2))
        if (t0 - 0.25) <= float(ta) <= (t0 + 0.65):
            peak_pair_iou = max(peak_pair_iou, ov)
        if t0 <= float(ta) <= (t0 + 1.40):
            post_dists.append(math.hypot(float(acx) - float(bcx), float(acy) - float(bcy)))
            post_ious.append(ov)

    separating = bool(
        len(post_dists) >= 2
        and (
            (post_dists[-1] > post_dists[0] * 1.12 and post_ious[-1] < 0.06)
            or max(post_ious[-2:]) < 0.01
        )
    )

    retentions = [s["retention"] for s in (sa, sb) if s["v_pre"] > 15.0 and s["has_post"]]
    min_retention = min(retentions) if retentions else 1.0
    post_immediate_stall = sa["immediate_stall"] or sb["immediate_stall"]
    post_roll_then_stop = sa["roll_then_stop"] or sb["roll_then_stop"]
    post_stall = post_immediate_stall or post_roll_then_stop
    post_defl = max(sa["defl"], sb["defl"])
    max_osc_deg = max(sa["max_chord_turn"], sb["max_chord_turn"], post_defl)
    max_whip = max(sa["speed_whip_ratio"], sb["speed_whip_ratio"])
    post_violent_osc = sa["violent_osc"] or sb["violent_osc"]
    impact_term = sa["terminated"] or sb["terminated"]
    vanished_mid = (sa["vanished_mid_frame"] or sb["vanished_mid_frame"]) and float(cand.get("pre_cos_dir", 0.0)) < 0.55
    has_any_post = sa["has_post"] or sb["has_post"]
    stop_tracks = {}
    for tid, motion in ((id_a, sa), (id_b, sb)):
        if motion["immediate_stall"]:
            state = "stopped_immediately"
        elif motion["roll_then_stop"]:
            state = "rolled_then_stopped"
        elif not motion["has_post"]:
            state = "insufficient_observations"
        elif motion["continued_moving"]:
            state = "continued_moving"
        elif motion["v_pre"] <= 12.0 and motion["v_early"] <= 12.0:
            state = "already_stationary"
        else:
            state = "no_sustained_stop"
        stop_tracks[tid] = {
            "state": state, "stop_start_s": motion["stop_start_s"],
            "stop_duration_s": motion["stop_duration_s"], "observed_until_s": motion["observed_until_s"],
        }
    stopped_ids = [tid for tid, motion in stop_tracks.items() if motion["stop_start_s"] is not None]

    contact_evidence = bool(cand.get("contact_evidence"))
    has_post_crash_evidence = contact_evidence and post_violent_osc
    continued_normally = bool(
        sa["continued_moving"] and sb["continued_moving"]
        and not post_stall and not post_violent_osc
        and post_defl < 26.0
    )
    is_clean_overtake = bool(
        continued_normally and not contact_evidence
        and min_retention >= 0.60
        and post_defl < 22.0
        and (separating or float(cand.get("pre_cos_dir", 0.0)) > 0.72)
    )
    event_state = "CONTACT_SUSPECTED"
    if is_clean_overtake:
        event_state = "NORMAL"
    elif not has_any_post or vanished_mid:
        event_state = "UNCERTAIN"
    reasons_vi = []
    if stopped_ids:
        reasons_vi.append(f"đã quan sát thấy dừng sau mốc nghi tiếp xúc: {', '.join(f'#{tid}' for tid in stopped_ids)}")
    if post_violent_osc:
        reasons_vi.append(f"quỹ đạo lệch hoặc dao động {max_osc_deg:.0f}°")
    if vanished_mid or not has_any_post:
        reasons_vi.append("thiếu quỹ đạo đáng tin cậy sau thời điểm nghi vấn")
    elif continued_normally:
        reasons_vi.append("cả hai xe tiếp tục di chuyển ổn định")
    behavior_summary = "Hậu kiểm: " + "; ".join(reasons_vi or ["chưa thấy thay đổi rõ"]) + "."

    return {
        "interaction_level": "ACCIDENT" if has_post_crash_evidence else "MINOR_CONTACT",
        "event_state": event_state,
        "is_high_impulse": has_post_crash_evidence,
        "continued_normally": bool(continued_normally),
        "is_clean_overtake": bool(is_clean_overtake),
        "peak_pair_iou": round(peak_pair_iou, 4),
        "post_speed_retention_pct": round(min(100.0, max(0.0, min_retention * 100.0)), 1),
        "post_stall": bool(post_stall),
        "post_immediate_stall": bool(post_immediate_stall),
        "post_roll_then_stop": bool(post_roll_then_stop),
        "post_stopped_ids": stopped_ids,
        "post_tracks": stop_tracks,
        "post_violent_oscillation": bool(post_violent_osc),
        "vanished_mid_frame": bool(vanished_mid),
        "max_oscillation_deg": round(max_osc_deg, 1),
        "post_heading_change_deg": round(post_defl, 1),
        "impact_track_terminated": bool(impact_term),
        "post_behavior_summary": behavior_summary,
    }
