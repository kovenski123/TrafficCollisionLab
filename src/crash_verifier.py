"""Stage-2 Spatio-Temporal 3D CNN Crash Verifier (R(2+1)D-18) & Colab Pro Training Engine."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.config import STAGE2_CONFIRM_THRESHOLD

# Kinetics-400 normalization constants for torchvision video models
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def build_r2plus1d_verifier(
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> Any:
    """Build an R(2+1)D-18 3D CNN binary crash verifier."""
    import torch.nn as nn  # type: ignore
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18  # type: ignore

    weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r2plus1d_18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_crash_verifier_model(
    model_arch: str = "r2plus1d_18",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> Any:
    """Build Stage-2 video crash verifier (`r2plus1d_18` or Kinetics-400 `swin3d_t` for trajectory self-attention)."""
    arch = str(model_arch or "r2plus1d_18").strip().lower()
    if arch == "swin3d_t":
        import torch.nn as nn  # type: ignore
        from torchvision.models.video import Swin3D_T_Weights, swin3d_t  # type: ignore

        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        model = swin3d_t(weights=weights)
        in_features = model.head.in_features
        model.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model
    if arch == "r2plus1d_18":
        return build_r2plus1d_verifier(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    raise ValueError(f"Unsupported crash verifier architecture: {model_arch}")


def _sample_indices(total: int, num_frames: int) -> List[int]:
    if total <= 0:
        return []
    if total >= num_frames:
        step = (total - 1) / max(1, num_frames - 1)
        return [int(round(i * step)) for i in range(num_frames)]
    # Pad by repeating last available frame when clip is shorter than num_frames
    idxs = list(range(total))
    while len(idxs) < num_frames:
        idxs.append(total - 1)
    return idxs


def preprocess_roi_clip(
    frames_bgr: Sequence[Any],
    roi_xyxy: Optional[Sequence[int]] = None,
    num_frames: int = 16,
    size: int = 112,
    augment: bool = False,
) -> Any:
    """Convert a list of BGR frames into normalized (1, 3, T, H, W) PyTorch tensor."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore

    idxs = _sample_indices(len(frames_bgr), num_frames)
    if not idxs:
        raise ValueError("Empty frame list passed to preprocess_roi_clip")

    do_flip = augment and (random.random() < 0.5)
    brightness_scale = random.uniform(0.85, 1.15) if augment else 1.0
    contrast_scale = random.uniform(0.88, 1.12) if augment else 1.0
    crop_scale = random.uniform(0.75, 1.0) if (augment and random.random() < 0.6) else 1.0
    crop_rx = random.random() if crop_scale < 1.0 else 0.5
    crop_ry = random.random() if crop_scale < 1.0 else 0.5

    processed = []
    for idx in idxs:
        frame = frames_bgr[idx]
        h, w = frame.shape[:2]
        if roi_xyxy and len(roi_xyxy) == 4:
            x1 = max(0, min(w - 1, int(roi_xyxy[0])))
            y1 = max(0, min(h - 1, int(roi_xyxy[1])))
            x2 = max(x1 + 1, min(w, int(roi_xyxy[2])))
            y2 = max(y1 + 1, min(h, int(roi_xyxy[3])))
            crop = frame[y1:y2, x1:x2]
        else:
            crop = frame

        if crop_scale < 1.0:
            ch, cw = crop.shape[:2]
            nh, nw = max(16, int(ch * crop_scale)), max(16, int(cw * crop_scale))
            sy = int((ch - nh) * crop_ry)
            sx = int((cw - nw) * crop_rx)
            crop = crop[sy : sy + nh, sx : sx + nw]

        resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
        if do_flip:
            resized = cv2.flip(resized, 1)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if augment:
            mean_v = float(rgb.mean())
            rgb = (rgb - mean_v) * contrast_scale + mean_v
            rgb = np.clip(rgb * brightness_scale, 0.0, 1.0)
        processed.append(rgb)

    # (T, H, W, C) -> (C, T, H, W)
    clip = np.stack(processed, axis=0).transpose(3, 0, 1, 2)
    mean = np.array(KINETICS_MEAN, dtype=np.float32)[:, None, None, None]
    std = np.array(KINETICS_STD, dtype=np.float32)[:, None, None, None]
    clip = (clip - mean) / std
    return torch.from_numpy(clip).unsqueeze(0)


def _motion_energy_crash_score(
    frames_bgr: Sequence[Any],
    roi_xyxy: Optional[Sequence[int]],
    kinematic_score: float,
) -> float:
    """Calibrated fallback scorer combining ROI temporal motion-shock energy + Stage-1 kinematics."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    if len(frames_bgr) < 4:
        return round(min(1.0, max(0.0, kinematic_score)), 4)

    energies: List[float] = []
    prev_gray = None
    for frame in frames_bgr[-12:]:
        h, w = frame.shape[:2]
        if roi_xyxy and len(roi_xyxy) == 4:
            x1, y1, x2, y2 = (
                max(0, int(roi_xyxy[0])),
                max(0, int(roi_xyxy[1])),
                min(w, int(roi_xyxy[2])),
                min(h, int(roi_xyxy[3])),
            )
            patch = frame[y1:max(y1 + 8, y2), x1:max(x1 + 8, x2)]
        else:
            patch = frame
        small = cv2.resize(patch, (96, 96), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_gray is not None:
            diff = float(np.mean(np.abs(gray - prev_gray)))
            energies.append(diff)
        prev_gray = gray

    if len(energies) < 3:
        return round(min(1.0, max(0.0, kinematic_score)), 4)

    # Crash signature: spike in motion energy followed by abrupt drop (post-impact stall)
    peak_e = max(energies)
    mean_e = sum(energies) / len(energies)
    tail_e = sum(energies[-2:]) / 2.0
    spike_ratio = peak_e / (mean_e + 1e-3)
    drop_ratio = max(0.0, (peak_e - tail_e) / (peak_e + 1e-3))
    motion_signal = min(1.0, 0.5 * min(1.0, (spike_ratio - 1.0) / 1.2) + 0.5 * drop_ratio)
    fused = 0.72 * kinematic_score + 0.28 * motion_signal
    return round(min(1.0, max(0.0, fused)), 4)


def calibrate_confidence_score(prob: float, threshold: float = 0.5) -> float:
    """
    Odds-ratio confidence calibration mapping decision threshold tau* -> 0.50:
      - prob < threshold maps smoothly to [0.0, 0.50)
      - prob == threshold maps to 0.50
      - prob > threshold maps smoothly to (0.50, 1.0]
    Makes raw probabilities from imbalanced checkpoints intuitive as 0-100% confidence.
    """
    p = min(1.0 - 1e-6, max(1e-6, float(prob)))
    t = min(0.95, max(0.05, float(threshold)))
    odds_p = p / (1.0 - p)
    odds_t = t / (1.0 - t)
    cal = odds_p / (odds_p + odds_t)
    return round(min(1.0, max(0.0, cal)), 4)


def fit_temperature_scaling(
    raw_logits: Sequence[Sequence[float]],
    y_true: Sequence[int],
    min_temp: float = 0.35,
    max_temp: float = 4.0,
) -> float:
    """Fit scalar Temperature Scaling T* on validation logits by minimizing cross-entropy NLL."""
    if not raw_logits or not y_true or len(raw_logits) != len(y_true):
        return 1.0

    def _nll(temp: float) -> float:
        total = 0.0
        for row, lbl in zip(raw_logits, y_true):
            z0 = float(row[0]) / temp
            z1 = float(row[1]) / temp
            m = max(z0, z1)
            e0 = math.exp(z0 - m)
            e1 = math.exp(z1 - m)
            p1 = e1 / (e0 + e1)
            p_true = p1 if int(lbl) == 1 else (1.0 - p1)
            total -= math.log(max(1e-9, p_true))
        return total / len(y_true)

    best_t = 1.0
    best_loss = _nll(1.0)
    # Coarse sweep + local refinement (fast, deterministic, dependency-free)
    for step in range(37):
        t_cand = min_temp + (max_temp - min_temp) * (step / 36.0)
        loss = _nll(t_cand)
        if loss < best_loss:
            best_loss = loss
            best_t = t_cand
    lo = max(min_temp, best_t - 0.12)
    hi = min(max_temp, best_t + 0.12)
    for step in range(25):
        t_cand = lo + (hi - lo) * (step / 24.0)
        loss = _nll(t_cand)
        if loss < best_loss:
            best_loss = loss
            best_t = t_cand
    return round(float(best_t), 4)


def find_peak_motion_window_and_roi(
    video_path: Path,
    num_frames: int = 16,
    target_fps: float = 10.0,
    margin_ratio: float = 0.40,
) -> Tuple[int, int, int, Optional[List[int]]]:
    """
    Locate the dense ~1.6s peak motion-shock window and active collision ROI in a surveillance video.
    Returns (start_frame, end_frame, peak_frame, roi_xyxy_or_None).
    Eliminates temporal & spatial dilution on long wide-angle CCTV videos.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, max(1, num_frames - 1), 0, None

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not (1.0 <= fps <= 120.0):
        fps = 25.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

    if total <= 0:
        cap.release()
        return 0, max(1, num_frames - 1), 0, None

    # Scan up to ~64 evenly spaced probe frames for fast motion-shock localization
    probe_count = min(total, 64)
    probe_idxs = _sample_indices(total, probe_count)
    prev_gray = None
    energies: List[float] = []
    diffs: List[Tuple[int, Any]] = []
    for idx in probe_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        small = cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev_gray is not None:
            diff = np.abs(gray - prev_gray)
            energies.append(float(np.mean(diff)))
            diffs.append((idx, diff))
        prev_gray = gray
    cap.release()

    if not energies:
        return 0, max(1, total - 1), total // 2, None

    # Peak shock score = local energy spike * (1 + 0.5 * post-spike deceleration drop)
    best_i = 0
    best_shock = -1.0
    for i, e in enumerate(energies):
        after = energies[i + 1 : min(len(energies), i + 4)]
        drop = max(0.0, (e - (sum(after) / len(after))) / (e + 1e-3)) if after else 0.0
        shock = e * (1.0 + 0.5 * drop)
        if shock > best_shock:
            best_shock = shock
            best_i = i

    peak_frame = diffs[best_i][0]
    # Dense 1.6s window centered around peak_frame
    win_span = max(num_frames, int(round((num_frames / max(1.0, target_fps)) * fps)))
    start_f = max(0, peak_frame - win_span // 2)
    end_f = min(total - 1, start_f + win_span)
    start_f = max(0, end_f - win_span)

    # Motion hotspot ROI aggregated over [best_i - 1 .. best_i + 1]
    roi_xyxy: Optional[List[int]] = None
    lo_i = max(0, best_i - 1)
    hi_i = min(len(diffs), best_i + 2)
    heat = np.mean([diffs[k][1] for k in range(lo_i, hi_i)], axis=0)
    thresh = float(np.percentile(heat, 88))
    if thresh > 4.0:
        ys, xs = np.where(heat >= thresh)
        if len(xs) >= 8:
            sx = orig_w / 96.0
            sy = orig_h / 72.0
            x1 = float(np.percentile(xs, 10)) * sx
            x2 = float(np.percentile(xs, 90)) * sx
            y1 = float(np.percentile(ys, 10)) * sy
            y2 = float(np.percentile(ys, 90)) * sy
            bw = max(orig_w * 0.25, x2 - x1)
            bh = max(orig_h * 0.25, y2 - y1)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            pad_x = bw * (0.5 + margin_ratio)
            pad_y = bh * (0.5 + margin_ratio)
            rx1 = max(0, int(round(cx - pad_x)))
            ry1 = max(0, int(round(cy - pad_y)))
            rx2 = min(orig_w, int(round(cx + pad_x)))
            ry2 = min(orig_h, int(round(cy + pad_y)))
            if (rx2 - rx1) >= 48 and (ry2 - ry1) >= 48:
                roi_xyxy = [rx1, ry1, rx2, ry2]

    return int(start_f), int(end_f), int(peak_frame), roi_xyxy


def mine_hard_negative_samples(
    train_samples: Sequence[Tuple[str, Any, int]],
    num_frames: int = 16,
    max_ratio: float = 0.65,
) -> List[Tuple[str, Any, int]]:
    """
    Hard-Negative Pre-Crash Mining:
    From long accident videos in the TRAINING split only, extract normal pre-crash segments
    strictly before peak impact so R(2+1)D-18 learns NOT to fire early on normal intersection scenes.
    """
    hard_negs: List[Tuple[str, Any, int]] = []
    pos_videos = [(k, ref, lbl) for k, ref, lbl in train_samples if lbl == 1 and k == "video"]
    max_to_add = max(1, int(round(len(pos_videos) * max_ratio)))
    for _, ref, _ in pos_videos:
        if len(hard_negs) >= max_to_add:
            break
        try:
            start_f, _, peak_f, roi = find_peak_motion_window_and_roi(Path(ref), num_frames=num_frames)
            # Only mine if there is a clean pre-crash margin strictly before the impact window
            if start_f >= 20 and peak_f >= 32:
                pre_end = max(16, start_f - 6)
                hard_negs.append(("video_window", (Path(ref), 0, pre_end, roi), 0))
        except Exception:
            continue
    return hard_negs


def _expand_pair_context_box(
    boxes: Sequence[Sequence[float]],
    frame_w: int,
    frame_h: int,
    min_frac: float = 0.45,
    margin_ratio: float = 0.40,
) -> List[int]:
    """Expand union of vehicle boxes to match analysis.py's stage2_roi context geometry (>=45% frame)."""
    ux1 = min(float(b[0]) for b in boxes)
    uy1 = min(float(b[1]) for b in boxes)
    ux2 = max(float(b[2]) for b in boxes)
    uy2 = max(float(b[3]) for b in boxes)
    bw = max(16.0, ux2 - ux1)
    bh = max(16.0, uy2 - uy1)
    cx = 0.5 * (ux1 + ux2)
    cy = 0.5 * (uy1 + uy2)
    target_w = max(bw * (1.0 + 2.0 * margin_ratio), frame_w * float(min_frac))
    target_h = max(bh * (1.0 + 2.0 * margin_ratio), frame_h * float(min_frac))
    rx1 = max(0, int(round(cx - 0.5 * target_w)))
    ry1 = max(0, int(round(cy - 0.5 * target_h)))
    rx2 = min(frame_w, int(round(cx + 0.5 * target_w)))
    ry2 = min(frame_h, int(round(cy + 0.5 * target_h)))
    if rx2 - rx1 < 48:
        rx1, rx2 = 0, frame_w
    if ry2 - ry1 < 48:
        ry1, ry2 = 0, frame_h
    return [rx1, ry1, rx2, ry2]


def mine_pair_roi_hard_negatives(
    train_samples: Sequence[Tuple[str, Any, int]],
    num_frames: int = 16,
    max_ratio: float = 0.65,
    seed: int = 42,
    yolo_weights: Optional[str | Path] = None,
) -> List[Tuple[str, Any, int]]:
    """
    Hard-Negative Pair-ROI Mining on NORMAL training videos (label == 0):
    Extracts dense ~1.4s clips cropped around close normal vehicle pairs (matching stage2_roi geometry)
    so R(2+1)D-18 stops firing 0.90+ on normal passing/queuing vehicles in tight ROI crops.
    Uses YOLO if weights are available, otherwise falls back cleanly to OpenCV moving-blob pairs.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    neg_videos = [(k, ref, lbl) for k, ref, lbl in train_samples if lbl == 0 and k == "video"]
    if not neg_videos or max_ratio <= 0.0:
        return []

    rng = random.Random(seed)
    rng.shuffle(neg_videos)
    max_to_add = max(1, int(round(len(neg_videos) * float(max_ratio))))

    yolo_model = None
    if yolo_weights is not None and str(yolo_weights).strip() and Path(yolo_weights).is_file():
        try:
            from ultralytics import YOLO  # type: ignore

            yolo_model = YOLO(str(yolo_weights))
        except Exception:
            yolo_model = None

    mined: List[Tuple[str, Any, int]] = []
    for _, ref, _ in neg_videos:
        if len(mined) >= max_to_add:
            break
        vpath = Path(ref)
        if not vpath.is_file():
            continue
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if not (1.0 <= fps <= 120.0):
                fps = 25.0
            orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
            if total < 6:
                continue

            probe_idxs = _sample_indices(total, min(total, 12))
            best_frame = total // 2
            best_roi: Optional[List[int]] = None

            # Tier 1: YOLO closest vehicle pair on up to 5 evenly spaced probe frames.
            if yolo_model is not None:
                yolo_probes = _sample_indices(total, min(total, 5))
                best_pair_dist = float("inf")
                for idx in yolo_probes:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    try:
                        res = yolo_model.predict(
                            frame, classes=[0, 1, 2, 3, 5, 7], conf=0.25, imgsz=640, verbose=False
                        )
                        boxes = res[0].boxes.xyxy.cpu().numpy().tolist() if (res and res[0].boxes is not None) else []
                    except Exception:
                        boxes = []
                    if len(boxes) >= 2:
                        for i in range(len(boxes)):
                            bx1, by1, bx2, by2 = boxes[i]
                            cx1, cy1 = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
                            h1 = max(8.0, by2 - by1)
                            for j in range(i + 1, len(boxes)):
                                ax1, ay1, ax2, ay2 = boxes[j]
                                cx2, cy2 = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
                                h2 = max(8.0, ay2 - ay1)
                                dist = math.hypot(cx1 - cx2, cy1 - cy2) / max(12.0, 0.5 * (h1 + h2))
                                if dist < best_pair_dist:
                                    best_pair_dist = dist
                                    best_frame = idx
                                    best_roi = _expand_pair_context_box([boxes[i], boxes[j]], orig_w, orig_h)

            # Tier 2: OpenCV moving-blob pair fallback (works with zero YOLO weights).
            if best_roi is None:
                prev_gray = None
                best_motion = -1.0
                for idx in probe_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None:
                        diff = cv2.absdiff(gray, prev_gray)
                        score = float(np.mean(diff))
                        if score > best_motion:
                            _, mask = cv2.threshold(diff, 14, 255, cv2.THRESH_BINARY)
                            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            sx, sy = orig_w / 160.0, orig_h / 90.0
                            rects = []
                            for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
                                if cv2.contourArea(cnt) < 8:
                                    continue
                                x, y, w, h = cv2.boundingRect(cnt)
                                rects.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
                            if rects:
                                best_motion = score
                                best_frame = idx
                                best_roi = _expand_pair_context_box(rects[:2], orig_w, orig_h)
                    prev_gray = gray

            if best_roi is None:
                # Final center-crop fallback matching 50% context window so normal scenes still teach tight crops.
                best_roi = _expand_pair_context_box(
                    [[orig_w * 0.25, orig_h * 0.25, orig_w * 0.75, orig_h * 0.75]], orig_w, orig_h
                )

            win_span = max(num_frames, int(round(1.4 * fps)))
            start_f = max(0, best_frame - win_span // 2)
            end_f = min(total - 1, start_f + win_span)
            start_f = max(0, end_f - win_span)
            mined.append(("video_window", (str(vpath), int(start_f), int(end_f), best_roi), 0))
        except Exception:
            continue
        finally:
            cap.release()
    return mined


class SpatioTemporalCrashVerifier:
    """Stage-2 event-triggered 3D CNN verifier with automatic GPU bf16/fp16, temperature scaling & fallback."""

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        device: Optional[str] = None,
        num_frames: int = 16,
        input_size: int = 112,
    ) -> None:
        self.num_frames = int(num_frames)
        self.input_size = int(input_size)
        self.mode = "kinematic_motion_fallback"
        self.model = None
        self.device = device or "cpu"
        self.use_amp = False
        self.amp_dtype = None
        self.alert_threshold = STAGE2_CONFIRM_THRESHOLD
        self.optimal_threshold = self.alert_threshold
        self.temperature = 1.0

        ckpt = Path(checkpoint_path) if checkpoint_path else None
        if ckpt and ckpt.exists():
            try:
                import torch  # type: ignore

                self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
                payload = torch.load(str(ckpt), map_location="cpu", weights_only=True)
                state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
                arch = str(payload.get("model_arch", "r2plus1d_18")) if isinstance(payload, dict) else "r2plus1d_18"
                self.model_arch = arch
                if arch == "r2plus1d_18":
                    model = build_r2plus1d_verifier(num_classes=2, pretrained=False)
                else:
                    model = build_crash_verifier_model(model_arch=arch, num_classes=2, pretrained=False)
                model.load_state_dict(state_dict, strict=True)
                if isinstance(payload, dict):
                    threshold = payload.get("optimal_threshold")
                    if isinstance(threshold, (float, int)) and 0.0 < threshold <= 1.0:
                        self.alert_threshold = float(threshold)
                        self.optimal_threshold = float(threshold)
                    saved_size = payload.get("input_size")
                    if isinstance(saved_size, int) and 64 <= saved_size <= 256:
                        self.input_size = int(saved_size)
                    saved_temp = payload.get("temperature")
                    if isinstance(saved_temp, (float, int)) and 0.1 <= float(saved_temp) <= 10.0:
                        self.temperature = float(saved_temp)
                model.to(self.device)
                model.eval()
                self.model = model
                self.mode = "r2plus1d_trained"
                if self.device.startswith("cuda"):
                    self.use_amp = True
                    self.amp_dtype = (
                        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    )
            except Exception as exc:
                print(f"[CrashVerifier] Failed to load checkpoint {ckpt}: {exc}. Using fallback mode.")

    def verify(
        self,
        frames_bgr: Sequence[Any],
        roi_xyxy: Optional[Sequence[int]],
        kinematic_score: float,
        kinematic_features: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Return the model score, threshold-calibrated fused confidence, and inference latency."""
        t0 = time.perf_counter()
        if self.model is None:
            prob = _motion_energy_crash_score(frames_bgr, roi_xyxy, kinematic_score)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "crash_probability": prob,
                "verifier_prob": prob,
                "calibrated_confidence": prob,
                "mode": self.mode,
                "latency_ms": round(latency_ms, 2),
            }

        import torch  # type: ignore

        clip_tensor = preprocess_roi_clip(
            frames_bgr=frames_bgr,
            roi_xyxy=roi_xyxy,
            num_frames=self.num_frames,
            size=self.input_size,
            augment=False,
        ).to(self.device, non_blocking=True)

        with torch.no_grad():
            if self.use_amp and self.amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    logits = self.model(clip_tensor)
            else:
                logits = self.model(clip_tensor)
            scaled_logits = logits.float() / max(0.1, float(self.temperature))
            probs = torch.softmax(scaled_logits, dim=1)
            verifier_prob = float(probs[0, 1].item())

        # Threshold-aware calibrated confidence + multimodal kinematic fusion
        cal_visual = calibrate_confidence_score(verifier_prob, self.alert_threshold)
        kin_val = float(kinematic_score)
        if kinematic_features and len(kinematic_features) >= 4:
            # Blend kinematic anomaly score with explicit deceleration/deflection/deformation cues
            feat_signal = min(
                1.0,
                0.40 * float(kinematic_features[0])
                + 0.30 * float(kinematic_features[1])
                + 0.15 * float(kinematic_features[2])
                + 0.15 * float(kinematic_features[3]),
            )
            kin_val = max(kin_val, 0.5 * kin_val + 0.5 * feat_signal)

        calibrated_conf = round(min(1.0, max(0.0, 0.65 * cal_visual + 0.35 * kin_val)), 4)
        fused = min(1.0, max(0.0, 0.45 * float(kinematic_score) + 0.55 * verifier_prob))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "crash_probability": round(fused, 4),
            "verifier_prob": verifier_prob,
            "calibrated_confidence": calibrated_conf,
            "mode": self.mode,
            "latency_ms": round(latency_ms, 2),
        }


# ---------------------------------------------------------------------------
# Dataset Discovery, Synthetic Smoke-Test Generator & Training Loop (Notebook 01)
# ---------------------------------------------------------------------------
def _infer_label_from_path(path: Path) -> Optional[int]:
    """Infer binary label (1=Accident, 0=Normal) from parent directory / filename."""
    tokens = " ".join(p.lower().replace("-", "_").replace(" ", "_") for p in path.parts[-3:])
    if any(k in tokens for k in ("non_accident", "no_accident", "normal", "negative", "safe")):
        return 0
    if any(k in tokens for k in ("accident", "crash", "collision", "positive")):
        return 1
    return None


def discover_cctv_samples(dataset_root: str | Path, clip_len: int = 16) -> List[Tuple[str, Any, int]]:
    """
    Scan dataset_root for either:
      - Video files (.mp4/.avi/.mkv/.mov) -> ("video", path, label)
      - Image folders (e.g. Kaggle CCTV frame datasets) -> grouped ("images", [paths], label)
    """
    root = Path(dataset_root)
    samples: List[Tuple[str, Any, int]] = []

    video_files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    for vf in sorted(video_files):
        label = _infer_label_from_path(vf)
        if label is not None:
            samples.append(("video", vf, label))

    if samples:
        return samples

    # Fallback: group sequential CCTV images inside each labeled folder
    by_dir: Dict[Path, List[Path]] = {}
    for img in sorted(root.rglob("*")):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            by_dir.setdefault(img.parent, []).append(img)

    for folder, imgs in by_dir.items():
        label = _infer_label_from_path(folder)
        if label is None:
            continue
        stride = max(4, clip_len // 2)
        if len(imgs) < clip_len:
            samples.append(("images", imgs, label))
        else:
            for start in range(0, len(imgs) - clip_len + 1, stride):
                samples.append(("images", imgs[start : start + clip_len], label))
    return samples


def generate_synthetic_training_clips(
    output_dir: str | Path,
    num_per_class: int = 16,
    num_frames: int = 16,
    width: int = 160,
    height: int = 120,
) -> Path:
    """Create a tiny synthetic CCTV dataset for 45-second CPU smoke testing on Colab."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    out = Path(output_dir)
    for sub in ("accident", "non_accident"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for label_name in ("accident", "non_accident"):
        is_crash = label_name == "accident"
        for i in range(num_per_class):
            vp = out / label_name / f"sim_{label_name}_{i:03d}.mp4"
            writer = cv2.VideoWriter(str(vp), fourcc, 10.0, (width, height))
            y_lane = 45 + (i % 3) * 15
            for f in range(num_frames):
                canvas = np.full((height, width, 3), 55, dtype=np.uint8)
                cv2.line(canvas, (0, height // 2), (width, height // 2), (180, 180, 180), 1)
                if is_crash:
                    # Two vehicles converge and collide at frame 8, then stall with flash
                    t = min(f, 8)
                    x1 = 15 + t * 7
                    x2 = width - 35 - t * 7
                    cv2.rectangle(canvas, (x1, y_lane), (x1 + 22, y_lane + 14), (40, 200, 255), -1)
                    cv2.rectangle(canvas, (x2, y_lane + 2), (x2 + 22, y_lane + 16), (255, 160, 40), -1)
                    if f >= 8:
                        cv2.circle(canvas, (width // 2, y_lane + 8), 8 + (f - 8), (0, 60, 255), 2)
                else:
                    # Smooth parallel-lane motion without collision
                    x1 = 10 + f * 7
                    x2 = width - 30 - f * 6
                    cv2.rectangle(canvas, (x1 % (width - 24), y_lane - 14), ((x1 % (width - 24)) + 22, y_lane), (60, 220, 120), -1)
                    cv2.rectangle(canvas, (max(2, x2), y_lane + 16), (max(2, x2) + 22, y_lane + 30), (220, 180, 60), -1)
                writer.write(canvas)
            writer.release()
    return out


class CCTVAccidentClipDataset:
    """PyTorch Dataset yielding (C, T, H, W) normalized clips and binary labels (supports Peak-ROI & windows)."""

    def __init__(
        self,
        samples: Sequence[Tuple[str, Any, int]],
        num_frames: int = 16,
        input_size: int = 112,
        augment: bool = False,
        use_motion_roi: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.num_frames = int(num_frames)
        self.input_size = int(input_size)
        self.augment = bool(augment)
        self.use_motion_roi = bool(use_motion_roi)
        self._roi_cache: Dict[str, Tuple[int, int, Optional[List[int]]]] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _read_video_window(
        self,
        path: Path,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
    ) -> List[Any]:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: List[Any] = []
        if total > 0:
            lo = max(0, int(start_frame)) if start_frame is not None else 0
            hi = min(total - 1, int(end_frame)) if end_frame is not None else (total - 1)
            span = max(1, hi - lo + 1)
            rel_idxs = _sample_indices(span, self.num_frames)
            for r_idx in rel_idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, lo + r_idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
        else:
            while len(frames) < self.num_frames * 2:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                frames.append(frame)
        cap.release()
        return frames

    def _read_video_frames(self, path: Path) -> List[Any]:
        return self._read_video_window(path)

    def _read_image_sequence(self, paths: Sequence[Path]) -> List[Any]:
        import cv2  # type: ignore

        frames = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is not None:
                frames.append(img)
        return frames

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        import numpy as np  # type: ignore

        kind, ref, label = self.samples[index]
        roi_xyxy: Optional[List[int]] = None
        if kind == "video_window":
            vpath, start_f, end_f, roi_xyxy = ref
            frames = self._read_video_window(Path(vpath), start_frame=start_f, end_frame=end_f)
        elif kind == "video":
            vpath = Path(ref)
            if self.use_motion_roi:
                key = str(vpath)
                if key not in self._roi_cache:
                    sf, ef, _, roi = find_peak_motion_window_and_roi(vpath, num_frames=self.num_frames)
                    self._roi_cache[key] = (sf, ef, roi)
                sf, ef, roi_xyxy = self._roi_cache[key]
                frames = self._read_video_window(vpath, start_frame=sf, end_frame=ef)
            else:
                frames = self._read_video_frames(vpath)
        else:
            frames = self._read_image_sequence(ref)

        if not frames:
            frames = [np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)]
        tensor = preprocess_roi_clip(
            frames_bgr=frames,
            roi_xyxy=roi_xyxy,
            num_frames=self.num_frames,
            size=self.input_size,
            augment=self.augment,
        ).squeeze(0)  # (C, T, H, W)
        return tensor, int(label)


def discover_cctv_splits(
    dataset_root: str | Path,
    clip_len: int = 16,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, Any, int]]]:
    """
    Create a leak-free 3-way Train / Validation / Held-out Test split:
      1. If dataset_root already contains explicit train / val / test directories
          respect them directly.
      2. If only train / test exist, split train 85/15 into train and val.
      3. Otherwise perform a stratified 70% Train / 15% Val / 15% Test split.
    """
    root = Path(dataset_root)

    def _find_split_dir(names: Sequence[str]) -> Optional[Path]:
        for cand in root.rglob("*"):
            if cand.is_dir() and cand.name.lower() in names:
                return cand
        return None

    train_dir = _find_split_dir(("train", "training"))
    val_dir = _find_split_dir(("val", "valid", "validation"))
    test_dir = _find_split_dir(("test", "testing"))

    rng = random.Random(seed)
    if train_dir and test_dir:
        tr = discover_cctv_samples(train_dir, clip_len=clip_len)
        te = discover_cctv_samples(test_dir, clip_len=clip_len)
        va = discover_cctv_samples(val_dir, clip_len=clip_len) if val_dir else []
        if tr and te:
            rng.shuffle(tr)
            rng.shuffle(te)
            if not va:
                # Split 15% stratified from train for validation
                pos_tr = [s for s in tr if s[2] == 1]
                neg_tr = [s for s in tr if s[2] == 0]
                p_cut = max(1, int(0.85 * len(pos_tr))) if len(pos_tr) > 1 else len(pos_tr)
                n_cut = max(1, int(0.85 * len(neg_tr))) if len(neg_tr) > 1 else len(neg_tr)
                va = pos_tr[p_cut:] + neg_tr[n_cut:]
                tr = pos_tr[:p_cut] + neg_tr[:n_cut]
                rng.shuffle(va)
            else:
                rng.shuffle(va)
            return {"train": tr, "val": va, "test": te}

    # Stratified 70 / 15 / 15 split
    all_samples = discover_cctv_samples(root, clip_len=clip_len)
    pos = [s for s in all_samples if s[2] == 1]
    neg = [s for s in all_samples if s[2] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _split_class(items: List[Tuple[str, Any, int]]) -> Tuple[List[Any], List[Any], List[Any]]:
        n = len(items)
        if n == 0:
            return [], [], []
        if n < 3:
            return items, items[:1], items[-1:]
        n_tr = max(1, int(round(0.70 * n)))
        n_va = max(1, int(round(0.15 * n)))
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2)
            n_va = 1
        return items[:n_tr], items[n_tr : n_tr + n_va], items[n_tr + n_va :]

    p_tr, p_va, p_te = _split_class(pos)
    n_tr, n_va, n_te = _split_class(neg)
    train_s = p_tr + n_tr
    val_s = p_va + n_va
    test_s = p_te + n_te
    rng.shuffle(train_s)
    rng.shuffle(val_s)
    rng.shuffle(test_s)
    return {"train": train_s, "val": val_s, "test": test_s}


def _auc_trapezoid(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Version-safe trapezoidal area under curve (works across NumPy 1.x & 2.x)."""
    area = 0.0
    for i in range(1, len(xs)):
        area += 0.5 * (xs[i] - xs[i - 1]) * (ys[i] + ys[i - 1])
    return float(area)


def select_far_constrained_threshold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    max_far: float = 0.10,
    min_threshold: float = 0.35,
) -> float:
    """
    Select the threshold >= min_threshold maximizing F1 subject to FAR <= max_far.
    Prevents imbalanced validation sets from collapsing tau* down to 0.25-0.30.
    """
    yt = [int(v) for v in y_true]
    yp = [float(min(1.0, max(0.0, v))) for v in y_prob]
    if not yt or len(yt) != len(yp):
        return float(max(0.5, min_threshold))

    floor = float(min(0.95, max(0.05, min_threshold)))
    cands = sorted(
        set(
            [floor, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8]
            + [round(p, 4) for p in yp if p >= floor]
        )
    )
    cands = [c for c in cands if c >= floor - 1e-9]

    best_feasible: Optional[Tuple[float, float, float]] = None  # (f1, rec, thr)
    best_fallback: Optional[Tuple[float, float, float]] = None  # (-far, f1, thr)
    for thr in cands:
        tp = tn = fp = fn = 0
        for t, p in zip(yt, yp):
            pred = 1 if p >= thr else 0
            if t == 1 and pred == 1:
                tp += 1
            elif t == 0 and pred == 0:
                tn += 1
            elif t == 0 and pred == 1:
                fp += 1
            else:
                fn += 1
        far = fp / max(1, fp + tn)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if far <= float(max_far) + 1e-9:
            cand_key = (f1, rec, thr)
            if best_feasible is None or cand_key > best_feasible:
                best_feasible = cand_key
        fb_key = (-far, f1, thr)
        if best_fallback is None or fb_key > best_fallback:
            best_fallback = fb_key

    if best_feasible is not None:
        return round(float(best_feasible[2]), 4)
    assert best_fallback is not None
    return round(float(best_fallback[2]), 4)


def compute_binary_classification_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    find_optimal_threshold: bool = False,
) -> Dict[str, Any]:
    """
    Compute comprehensive research-grade metrics for CCTV traffic accident detection:
      Accuracy, Precision, Recall, Specificity, Binary F1, Macro-F1, MCC, FAR,
      ROC-AUC, PR-AUC (Average Precision), Recall@FAR<=5%, Recall@FAR<=10%,
      Brier Score, ECE (Expected Calibration Error), Optimal Val Threshold, and curves.
    """
    yt = [int(v) for v in y_true]
    yp = [float(min(1.0, max(0.0, v))) for v in y_prob]
    n = len(yt)
    if n == 0:
        return {"accuracy": 0.0, "f1": 0.0, "macro_f1": 0.0, "mcc": 0.0, "roc_auc": 0.0, "pr_auc": 0.0}

    def _counts_at(thr: float) -> Tuple[int, int, int, int]:
        tp = tn = fp = fn = 0
        for t, p in zip(yt, yp):
            pred = 1 if p >= thr else 0
            if t == 1 and pred == 1:
                tp += 1
            elif t == 0 and pred == 0:
                tn += 1
            elif t == 0 and pred == 1:
                fp += 1
            else:
                fn += 1
        return tp, tn, fp, fn

    # Sweep thresholds to find optimal F1 threshold (used on Validation set)
    opt_thr = float(threshold)
    best_sweep_f1 = -1.0
    cand_thresholds = sorted(set([0.2, 0.3, 0.4, 0.5, 0.6, 0.7] + [round(p, 4) for p in yp]))
    for cand in cand_thresholds:
        tp_c, _, fp_c, fn_c = _counts_at(cand)
        p_c = tp_c / max(1, tp_c + fp_c)
        r_c = tp_c / max(1, tp_c + fn_c)
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        if f1_c > best_sweep_f1:
            best_sweep_f1 = f1_c
            opt_thr = float(cand)

    eval_thr = opt_thr if find_optimal_threshold else float(threshold)
    tp, tn, fp, fn = _counts_at(eval_thr)

    acc = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1_neg = (2.0 * prec_neg * spec / (prec_neg + spec)) if (prec_neg + spec) > 0 else 0.0
    macro_f1 = 0.5 * (f1 + f1_neg)

    mcc_denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / mcc_denom) if mcc_denom > 0.0 else 0.0

    # Brier Score, 10-bin Expected Calibration Error (ECE) & Reliability Diagram curve
    brier = sum((p - t) ** 2 for t, p in zip(yt, yp)) / n
    ece = 0.0
    cal_conf: List[float] = []
    cal_acc: List[float] = []
    cal_cnt: List[int] = []
    for b in range(10):
        lo = b / 10.0
        hi = (b + 1) / 10.0
        bucket = [(t, p) for t, p in zip(yt, yp) if (lo <= p <= hi if b == 9 else lo <= p < hi)]
        if bucket:
            avg_conf = sum(p for _, p in bucket) / len(bucket)
            avg_acc = sum(t for t, _ in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
            cal_conf.append(round(avg_conf, 4))
            cal_acc.append(round(avg_acc, 4))
            cal_cnt.append(len(bucket))

    # Prediction Confidence distribution (TP vs FP confidence separation)
    all_confs = [p if p >= eval_thr else (1.0 - p) for p in yp]
    tp_confs = [p for t, p in zip(yt, yp) if t == 1 and p >= eval_thr]
    fp_confs = [p for t, p in zip(yt, yp) if t == 0 and p >= eval_thr]
    mean_conf = sum(all_confs) / n
    mean_tp_conf = (sum(tp_confs) / len(tp_confs)) if tp_confs else 0.0
    mean_fp_conf = (sum(fp_confs) / len(fp_confs)) if fp_confs else 0.0

    # Deterministic Bootstrap 95% Confidence Intervals (F1, Accuracy, ROC-AUC)
    rng_boot = random.Random(42)
    boot_f1s: List[float] = []
    boot_accs: List[float] = []
    boot_aucs: List[float] = []
    n_boot = 300
    for _ in range(n_boot):
        idxs_b = [rng_boot.randrange(n) for _ in range(n)]
        bt = [yt[k] for k in idxs_b]
        bp = [yp[k] for k in idxs_b]
        btp = btn = bfp = bfn = 0
        for t_b, p_b in zip(bt, bp):
            pr_b = 1 if p_b >= eval_thr else 0
            if t_b == 1 and pr_b == 1:
                btp += 1
            elif t_b == 0 and pr_b == 0:
                btn += 1
            elif t_b == 0 and pr_b == 1:
                bfp += 1
            else:
                bfn += 1
        boot_accs.append((btp + btn) / n)
        b_prec = btp / (btp + bfp) if (btp + bfp) > 0 else 0.0
        b_rec = btp / (btp + bfn) if (btp + bfn) > 0 else 0.0
        boot_f1s.append((2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0)
        b_pos = sum(bt)
        b_neg = n - b_pos
        if b_pos > 0 and b_neg > 0:
            ord_b = sorted(range(n), key=lambda k: bp[k], reverse=True)
            ctp = cfp = 0
            bfprs, btprs = [0.0], [0.0]
            for r_i, k_i in enumerate(ord_b):
                if bt[k_i] == 1:
                    ctp += 1
                else:
                    cfp += 1
                if r_i == n - 1 or bp[ord_b[r_i + 1]] != bp[k_i]:
                    bfprs.append(cfp / b_neg)
                    btprs.append(ctp / b_pos)
            boot_aucs.append(_auc_trapezoid(bfprs, btprs))

    def _ci95(vals: List[float], fallback: float) -> List[float]:
        if not vals:
            return [round(fallback, 4), round(fallback, 4)]
        sv = sorted(vals)
        lo_v = sv[max(0, int(0.025 * len(sv)))]
        hi_v = sv[min(len(sv) - 1, int(0.975 * len(sv)))]
        return [round(lo_v, 4), round(hi_v, 4)]

    # Exact ROC curve, PR curve, ROC-AUC, PR-AUC (AP), Recall@FAR<=5% & <=10%
    pos_total = sum(yt)
    neg_total = n - pos_total
    fprs: List[float] = [0.0]
    tprs: List[float] = [0.0]
    pr_recalls: List[float] = [0.0]
    pr_precs: List[float] = [1.0]
    roc_auc = 0.0
    pr_auc = 0.0
    rec_at_far5 = 0.0
    rec_at_far10 = 0.0

    if pos_total > 0 and neg_total > 0:
        order = sorted(range(n), key=lambda i: yp[i], reverse=True)
        cum_tp = 0
        cum_fp = 0
        prev_r = 0.0
        for rank, idx in enumerate(order):
            if yt[idx] == 1:
                cum_tp += 1
            else:
                cum_fp += 1
            # Emit point at score boundaries (handles tied probabilities cleanly)
            is_last = rank == n - 1
            if is_last or yp[order[rank + 1]] != yp[idx]:
                tpr = cum_tp / pos_total
                fpr = cum_fp / neg_total
                p_val = cum_tp / (cum_tp + cum_fp)
                fprs.append(fpr)
                tprs.append(tpr)
                pr_recalls.append(tpr)
                pr_precs.append(p_val)
                pr_auc += (tpr - prev_r) * p_val
                prev_r = tpr
                if fpr <= 0.05:
                    rec_at_far5 = max(rec_at_far5, tpr)
                if fpr <= 0.10:
                    rec_at_far10 = max(rec_at_far10, tpr)
        roc_auc = _auc_trapezoid(fprs, tprs)

    opt_far_thr = select_far_constrained_threshold(yt, yp, max_far=0.10, min_threshold=0.35)
    return {
        "threshold": round(eval_thr, 4),
        "optimal_f1_threshold": round(opt_thr, 4),
        "optimal_far_threshold": round(opt_far_thr, 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "mcc": round(mcc, 4),
        "far": round(far, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "recall_at_far_5pct": round(rec_at_far5, 4),
        "recall_at_far_10pct": round(rec_at_far10, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "mean_confidence": round(mean_conf, 4),
        "mean_tp_confidence": round(mean_tp_conf, 4),
        "mean_fp_confidence": round(mean_fp_conf, 4),
        "confidence_gap_tp_vs_fp": round(mean_tp_conf - mean_fp_conf, 4),
        "ci95_f1": _ci95(boot_f1s, f1),
        "ci95_accuracy": _ci95(boot_accs, acc),
        "ci95_roc_auc": _ci95(boot_aucs, roc_auc),
        "calibration_curve": {
            "bin_confidence": cal_conf,
            "bin_accuracy": cal_acc,
            "bin_count": cal_cnt,
        },
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "roc_curve": {"fpr": [round(x, 4) for x in fprs], "tpr": [round(y, 4) for y in tprs]},
        "pr_curve": {"recall": [round(x, 4) for x in pr_recalls], "precision": [round(y, 4) for y in pr_precs]},
    }


def evaluate_temporal_ttd_simulation(
    prob_sequences: Sequence[Sequence[float]],
    gt_onset_frames: Sequence[Optional[int]],
    fps: float = 10.0,
    threshold: float = 0.5,
    min_hits: int = 2,
) -> Dict[str, Any]:
    """
    Evaluate streaming temporal accident metrics across continuous camera sequences:
      - Mean Time-To-Detect (MTTD, sec): delay from ground-truth crash onset to confirmed M-of-N alert
      - Event Detection Rate (Event Recall) & False Alarm Sequence Rate
      - Mean Temporal IoU (tIoU) between predicted alert interval and ground-truth crash interval
    """
    ttds: List[float] = []
    tious: List[float] = []
    crash_seqs = 0
    detected_crashes = 0
    normal_seqs = 0
    false_alarm_seqs = 0

    for probs, onset in zip(prob_sequences, gt_onset_frames):
        hits = [1 if p >= threshold else 0 for p in probs]
        # Find first confirmed M-of-4 alert index
        confirm_idx: Optional[int] = None
        for i in range(len(hits)):
            win = hits[max(0, i - 3) : i + 1]
            if hits[i] == 1 and sum(win) >= min_hits:
                confirm_idx = i
                break

        if onset is None:
            normal_seqs += 1
            if confirm_idx is not None:
                false_alarm_seqs += 1
        else:
            crash_seqs += 1
            if confirm_idx is not None and confirm_idx >= onset:
                detected_crashes += 1
                ttds.append((confirm_idx - onset) / max(1e-3, fps))
            # Temporal IoU between predicted positive frames and [onset .. end]
            gt_mask = [1 if i >= onset else 0 for i in range(len(hits))]
            inter = sum(1 for a, b in zip(hits, gt_mask) if a == 1 and b == 1)
            union = sum(1 for a, b in zip(hits, gt_mask) if a == 1 or b == 1)
            tious.append(inter / union if union > 0 else 0.0)

    mean_ttd = (sum(ttds) / len(ttds)) if ttds else 0.0
    sorted_ttds = sorted(ttds)
    median_ttd = sorted_ttds[len(sorted_ttds) // 2] if sorted_ttds else 0.0
    return {
        "event_detection_rate": round(detected_crashes / max(1, crash_seqs), 4) if crash_seqs else 0.0,
        "false_alarm_sequences_rate": round(false_alarm_seqs / max(1, normal_seqs), 4) if normal_seqs else 0.0,
        "mean_ttd_sec": round(mean_ttd, 3),
        "median_ttd_sec": round(median_ttd, 3),
        "mean_temporal_iou": round(sum(tious) / max(1, len(tious)), 4) if tious else 0.0,
    }


def _configure_finetune_phase(model: Any, epoch: int, warmup_epochs: int = 2) -> str:
    """
    3-stage progressive pretrained unfreezing schedule per epoch for Kinetics-400 R(2+1)D-18:
      - Phase 1 (Epochs 1..warmup): Freeze pretrained 3D backbone -> train fc head cleanly.
      - Phase 2a (Next 2 epochs): Unfreeze high-level spatio-temporal blocks (layer3, layer4, fc).
      - Phase 2b (Remaining epochs): Full network fine-tune with 3-tier differential LR.
    """
    if epoch <= warmup_epochs:
        phase = "Phase1_HeadWarmup"
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(("fc.", "head."))
    elif epoch <= warmup_epochs + 2:
        phase = "Phase2a_UnfreezeL3L4"
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith(
                ("fc.", "layer4.", "layer3.", "head.", "norm.", "features.5.", "features.6.", "features.7.")
            )
    else:
        phase = "Phase2b_FullFineTune"
        for _, p in model.named_parameters():
            p.requires_grad = True
    return phase


def evaluate_crash_verifier(
    model: Any,
    dataloader: Any,
    device: str,
    threshold: float = 0.5,
    tune_threshold: bool = False,
    use_tta: bool = False,
    temperature: float = 1.0,
    return_logits: bool = False,
) -> Dict[str, Any]:
    """Evaluate model across all 15+ classification, calibration, confidence, and GPU latency metrics."""
    import numpy as np  # type: ignore
    import torch  # type: ignore

    model.eval()
    y_true: List[int] = []
    y_prob: List[float] = []
    raw_logits_all: List[List[float]] = []
    latencies: List[float] = []

    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    temp = max(0.1, float(temperature))

    with torch.no_grad():
        for clips, labels in dataloader:
            clips = clips.to(device, non_blocking=True)
            t0 = time.perf_counter()
            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(clips)
                    logits_f = logits.float()
                    if use_tta:
                        logits_flip = model(torch.flip(clips, dims=[-1])).float()
                        logits_f = 0.5 * (logits_f + logits_flip)
                    probs_t = torch.softmax(logits_f / temp, dim=1)[:, 1]
            else:
                logits = model(clips)
                logits_f = logits.float()
                if use_tta:
                    logits_flip = model(torch.flip(clips, dims=[-1])).float()
                    logits_f = 0.5 * (logits_f + logits_flip)
                probs_t = torch.softmax(logits_f / temp, dim=1)[:, 1]
            if use_amp:
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(batch_ms / max(1, clips.shape[0]))

            y_prob.extend(probs_t.cpu().numpy().tolist())
            y_true.extend(labels.numpy().tolist())
            if return_logits:
                raw_logits_all.extend(logits_f.cpu().numpy().tolist())

    metrics = compute_binary_classification_metrics(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        find_optimal_threshold=tune_threshold,
    )
    avg_latency_ms = float(np.mean(latencies)) if latencies else 0.0
    p95_latency_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    metrics["avg_clip_latency_ms"] = round(avg_latency_ms, 2)
    metrics["p95_clip_latency_ms"] = round(p95_latency_ms, 2)
    metrics["throughput_clips_per_sec"] = round(1000.0 / max(1e-3, avg_latency_ms), 2)
    metrics["temperature"] = round(temp, 4)
    if return_logits:
        metrics["_raw_logits"] = raw_logits_all
        metrics["_y_true"] = y_true
    return metrics


def evaluate_video_sliding_windows(
    model: Any,
    samples: Sequence[Tuple[str, Any, int]],
    device: str,
    threshold: float = 0.5,
    temperature: float = 1.0,
    input_size: int = 160,
    num_frames: int = 16,
    max_windows: int = 6,
) -> Dict[str, Any]:
    """
    Evaluate long Held-out Test surveillance videos using dense 1.6s sliding windows + Motion ROI
    so brief 1-second crashes inside 20-40s CCTV clips are never diluted by uniform sampling.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore
    import torch  # type: ignore

    model.eval()
    y_true: List[int] = []
    y_prob: List[float] = []
    latencies: List[float] = []
    use_amp = device.startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    temp = max(0.1, float(temperature))

    with torch.no_grad():
        for kind, ref, label in samples:
            t0 = time.perf_counter()
            win_probs: List[float] = []
            if kind == "video":
                vpath = Path(ref)
                cap = cv2.VideoCapture(str(vpath))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                if not (1.0 <= fps <= 120.0):
                    fps = 25.0
                sf, ef, _, roi = find_peak_motion_window_and_roi(vpath, num_frames=num_frames)
                win_span = max(num_frames, int(round(1.6 * fps)))
                windows: List[Tuple[int, int]] = [(sf, ef)]
                if total > win_span * 1.4:
                    stride = max(1, (total - win_span) // max(1, max_windows - 1))
                    for st in range(0, max(1, total - win_span + 1), stride):
                        if len(windows) >= max_windows:
                            break
                        windows.append((st, min(total - 1, st + win_span)))
                for lo, hi in windows:
                    span = max(1, hi - lo + 1)
                    idxs = _sample_indices(span, num_frames)
                    frames: List[Any] = []
                    for r_i in idxs:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, lo + r_i)
                        ok, fr = cap.read()
                        if ok and fr is not None:
                            frames.append(fr)
                    if not frames:
                        continue
                    clip = preprocess_roi_clip(frames, roi_xyxy=roi, num_frames=num_frames, size=input_size).to(device)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=amp_dtype):
                            lg = 0.5 * (model(clip).float() + model(torch.flip(clip, dims=[-1])).float())
                    else:
                        lg = 0.5 * (model(clip).float() + model(torch.flip(clip, dims=[-1])).float())
                    win_probs.append(float(torch.softmax(lg / temp, dim=1)[0, 1].item()))
                cap.release()
            else:
                ds_one = CCTVAccidentClipDataset([(kind, ref, label)], num_frames=num_frames, input_size=input_size)
                clip, _ = ds_one[0]
                clip = clip.unsqueeze(0).to(device)
                lg = model(clip).float()
                win_probs.append(float(torch.softmax(lg / temp, dim=1)[0, 1].item()))

            if use_amp:
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if not win_probs:
                agg_p = 0.0
            elif len(win_probs) == 1:
                agg_p = win_probs[0]
            else:
                # Top-2 smooth pooling (equivalent to M=2 temporal confirmation across windows)
                top2 = sorted(win_probs, reverse=True)[:2]
                agg_p = 0.65 * top2[0] + 0.35 * top2[1]
            y_prob.append(agg_p)
            y_true.append(int(label))

    metrics = compute_binary_classification_metrics(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        find_optimal_threshold=False,
    )
    avg_latency_ms = float(np.mean(latencies)) if latencies else 0.0
    p95_latency_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    metrics["avg_clip_latency_ms"] = round(avg_latency_ms, 2)
    metrics["p95_clip_latency_ms"] = round(p95_latency_ms, 2)
    metrics["throughput_clips_per_sec"] = round(1000.0 / max(1e-3, avg_latency_ms), 2)
    metrics["temperature"] = round(temp, 4)
    return metrics


def train_crash_verifier(
    train_samples: Sequence[Tuple[str, Any, int]],
    val_samples: Sequence[Tuple[str, Any, int]],
    save_path: str | Path,
    test_samples: Optional[Sequence[Tuple[str, Any, int]]] = None,
    epochs: int = 14,
    batch_size: int = 8,
    lr: float = 2e-4,
    pretrained: bool = True,
    num_workers: int = 2,
    warmup_epochs: int = 2,
    input_size: int = 160,
    use_motion_roi: bool = True,
    mine_hard_negatives: bool = True,
    sliding_window_test: bool = True,
    mine_pair_hard_negatives: bool = False,
    pair_hard_neg_ratio: float = 0.65,
    yolo_weights: Optional[str | Path] = None,
    max_val_far: Optional[float] = None,
    min_calibrated_threshold: float = 0.35,
    min_temperature: float = 0.35,
    model_arch: str = "r2plus1d_18",
    *,
    resume_from: Optional[str | Path] = None,
    resume_save_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Train R(2+1)D-18 v2 with Kinetics-400 progressive unfreezing per epoch:
      - Peak 1.6s Motion-ROI Cropping (160x160) + Hard-Negative Pre-Crash Mining.
      - Phase 1 (Epochs 1..warmup): Freeze pretrained 3D backbone -> train fc head cleanly.
      - Phase 2a (Next 2 epochs): Unfreeze layer3 + layer4 + fc.
      - Phase 2b (Remaining epochs): Full differential-LR fine-tune + CosineAnnealingLR + Grad Clipping.
      - Temperature Scaling Calibration + Val threshold calibration + Blind Sliding-Window Test evaluation.
      - Persistent `training_console.log` flushed to disk every epoch for background Colab runs.

    `resume_save_path` records the last completed epoch independently of the best model.
    Older best-model checkpoints can also be loaded, but lack optimizer and scheduler state.
    """
    import json
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_path.parent / "training_console.log"
    last_path = Path(resume_save_path) if resume_save_path is not None else None
    if last_path is not None and last_path.resolve() == out_path.resolve():
        raise ValueError("The last-epoch checkpoint must use a separate path from the best model.")
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    def _log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")
            fh.flush()

    def _save_checkpoint(payload: Dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent, delete=False) as stream:
            partial = Path(stream.name)
        try:
            torch.save(payload, partial)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    eff_warmup = warmup_epochs if (pretrained and epochs >= 4) else 0
    training_config = {
        "epochs": epochs, "lr": lr, "scratch": not pretrained, "warmup_epochs": eff_warmup,
        "input_size": input_size, "use_motion_roi": use_motion_roi, "mine_hard_negatives": mine_hard_negatives,
    }
    if mine_pair_hard_negatives:
        training_config["mine_pair_hard_negatives"] = True
        training_config["pair_hard_neg_ratio"] = float(pair_hard_neg_ratio)
    if max_val_far is not None:
        training_config["max_val_far"] = float(max_val_far)
        training_config["min_calibrated_threshold"] = float(min_calibrated_threshold)
    if str(model_arch) != "r2plus1d_18":
        training_config["model_arch"] = str(model_arch)
    saved = None
    full_resume = False
    last_epoch = 0
    if resume_from is not None:
        saved = torch.load(str(resume_from), map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or "model_state_dict" not in saved:
            raise ValueError(f"{resume_from} is not a crash verifier checkpoint.")
        if saved.get("model_arch", "r2plus1d_18") != model_arch:
            raise ValueError(f"{resume_from} architecture mismatch: expected {model_arch}.")
        last_epoch = int(saved.get("epoch", 0))
        if not 1 <= last_epoch <= epochs:
            raise ValueError(f"Cannot continue from {resume_from}: saved epoch {last_epoch}, planned total {epochs}.")
        if int(saved.get("input_size", input_size)) != input_size:
            raise ValueError("Set input_size to the saved checkpoint's input_size before resuming.")
        if "resume_format" in saved:
            if saved["resume_format"] != 1 or saved["training_config"] != training_config:
                raise ValueError("Resume checkpoint format or training settings do not match this run.")
            full_resume = True
        detail = "Restoring optimizer and scheduler." if full_resume else "Legacy checkpoint: starting a new optimizer."
        _log(f"[Resume] Loaded epoch {last_epoch}/{epochs} from {resume_from}. {detail}")
    else:
        log_path.write_text("", encoding="utf-8")

    effective_train = list(train_samples)
    hard_negs = []
    pair_hard_negs = []
    if mine_hard_negatives and last_epoch < epochs and not (full_resume and saved["stopped_early"]):
        if full_resume:
            hard_negs = saved["hard_negatives"]
            _log(f"[HardNegMining] Reusing {len(hard_negs)} saved pre-crash clips.")
        else:
            hard_negs = [
                (kind, (str(path), start, end, roi), label)
                for kind, (path, start, end, roi), label in mine_hard_negative_samples(effective_train, num_frames=16)
            ]
            if hard_negs:
                _log(f"[HardNegMining] Added {len(hard_negs)} pre-crash hard-negative clips to Train split.")
        effective_train.extend(hard_negs)
    if mine_pair_hard_negatives and last_epoch < epochs and not (full_resume and saved["stopped_early"]):
        if full_resume and "pair_hard_negatives" in saved:
            pair_hard_negs = saved["pair_hard_negatives"]
            _log(f"[PairHardNegMining] Reusing {len(pair_hard_negs)} saved pair-ROI negative clips.")
        else:
            pair_hard_negs = mine_pair_roi_hard_negatives(
                train_samples,
                num_frames=16,
                max_ratio=pair_hard_neg_ratio,
                yolo_weights=yolo_weights,
            )
            if pair_hard_negs:
                _log(f"[PairHardNegMining] Added {len(pair_hard_negs)} tight pair-ROI hard-negative clips to Train split.")
        effective_train.extend(pair_hard_negs)

    train_ds = CCTVAccidentClipDataset(
        effective_train, input_size=input_size, augment=True, use_motion_roi=use_motion_roi
    )
    val_ds = CCTVAccidentClipDataset(
        val_samples, input_size=input_size, augment=False, use_motion_roi=use_motion_roi
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)

    if str(model_arch) == "r2plus1d_18":
        model = build_r2plus1d_verifier(num_classes=2, pretrained=pretrained and saved is None).to(device)
    else:
        model = build_crash_verifier_model(
            model_arch=model_arch, num_classes=2, pretrained=pretrained and saved is None
        ).to(device)
    if saved is not None:
        model.load_state_dict(saved["model_state_dict"], strict=True)

    pos_cnt = sum(1 for _, _, lbl in effective_train if lbl == 1)
    neg_cnt = max(1, len(effective_train) - pos_cnt)
    pos_weight = min(4.0, neg_cnt / max(1, pos_cnt))
    class_weights = torch.tensor([1.0, pos_weight], dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    early_params, mid_params, head_params = [], [], []
    for name, p in model.named_parameters():
        if name.startswith(("fc.", "head.")):
            head_params.append(p)
        elif name.startswith(("layer3.", "layer4.", "norm.", "features.5.", "features.6.", "features.7.")):
            mid_params.append(p)
        else:
            early_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": early_params, "lr": lr * 0.15},
            {"params": mid_params, "lr": lr * 0.45},
            {"params": head_params, "lr": lr * 2.5},
        ],
        weight_decay=1e-2,
    )
    # Legacy checkpoints know the epoch but have no moments or scheduler state.
    legacy_epoch = last_epoch if not full_resume else 0
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, last_epoch=legacy_epoch - 1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_payload = saved
    no_improve = 0
    patience = 5
    history: List[Dict[str, Any]] = []
    stopped_early = False
    if full_resume:
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        if use_scaler and saved["scaler_state_dict"]:
            scaler.load_state_dict(saved["scaler_state_dict"])
        random.setstate(saved["python_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        if use_amp and saved["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng_state"])
        best_payload = saved["best_checkpoint"]
        history = saved["history"]
        no_improve = saved["no_improve"]
        stopped_early = saved["stopped_early"]
    del saved

    best_score = -1.0
    best_f1 = -1.0
    if best_payload is not None:
        metrics = best_payload.get("val_metrics", {})
        best_f1 = float(best_payload.get("best_f1", metrics.get("f1", 0.0)))
        best_score = 0.6 * best_f1 + 0.4 * float(metrics.get("pr_auc", 0.0))

    start_epoch = epochs + 1 if stopped_early else last_epoch + 1
    if start_epoch <= epochs:
        _log(f"[Training] Starting epoch {start_epoch:02d}/{epochs}.")
    else:
        _log("[Training] No training epochs remaining; running calibration and evaluation.")

    for epoch in range(start_epoch, epochs + 1):
        phase = _configure_finetune_phase(model, epoch=epoch, warmup_epochs=eff_warmup) if pretrained else "FullScratch"
        model.train()
        running_loss = 0.0
        steps = 0
        for clips, labels in train_loader:
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(clips)
                    loss = criterion(logits, labels)
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            else:
                logits = model(clips)
                loss = criterion(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, steps)
        val_metrics = evaluate_crash_verifier(model, val_loader, device, threshold=0.5, tune_threshold=False, use_tta=False)
        compact_row = {
            k: v for k, v in val_metrics.items() if k not in ("roc_curve", "pr_curve", "calibration_curve")
        }
        history.append({"epoch": epoch, "phase": phase, "train_loss": round(train_loss, 4), **compact_row})

        # Select the best model on validation, independently of the resumable epoch.
        if max_val_far is not None:
            composite = (
                0.5 * val_metrics.get("macro_f1", val_metrics["f1"])
                + 0.3 * val_metrics.get("pr_auc", 0.0)
                + 0.2 * val_metrics.get("recall_at_far_10pct", val_metrics["f1"])
            )
        else:
            composite = 0.6 * val_metrics["f1"] + 0.4 * val_metrics["pr_auc"]
        improved = composite > best_score
        current_weights = model.state_dict()
        if improved:
            best_score = composite
            best_f1 = val_metrics["f1"]
            no_improve = 0
            for name, tensor in current_weights.items():
                current_weights[name] = tensor.to(device="cpu", copy=True)
            best_payload = {
                "model_arch": str(model_arch),
                "model_state_dict": current_weights,
                "best_f1": best_f1,
                "optimal_threshold": val_metrics["optimal_f1_threshold"],
                "input_size": int(input_size),
                "temperature": 1.0,
                "val_metrics": compact_row,
                "epoch": epoch,
                "phase": phase,
            }
        else:
            no_improve += 1
        stopped_early = no_improve >= patience and epoch >= max(6, eff_warmup + 4)

        if last_path is not None:
            _save_checkpoint(
                {
                    "resume_format": 1,
                    "model_arch": str(model_arch),
                    "epoch": epoch,
                    "input_size": int(input_size),
                    "training_config": training_config,
                    "model_state_dict": current_weights,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "python_rng_state": random.getstate(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state() if use_amp else None,
                    "best_checkpoint": best_payload,
                    "history": history,
                    "hard_negatives": hard_negs,
                    "pair_hard_negatives": pair_hard_negs,
                    "no_improve": no_improve,
                    "stopped_early": stopped_early,
                },
                last_path,
            )
        if improved:
            _save_checkpoint(best_payload, out_path)
        _log(
            f"[Epoch {epoch:02d}/{epochs} | {phase:20s}] loss={train_loss:.4f} | acc={val_metrics['accuracy']:.4f} | "
            f"f1={val_metrics['f1']:.4f} | macro_f1={val_metrics['macro_f1']:.4f} | "
            f"pr_auc={val_metrics['pr_auc']:.4f} | mcc={val_metrics['mcc']:.4f} | far={val_metrics['far']:.3f} | "
            f"conf={val_metrics['mean_confidence']:.3f}"
        )
        if stopped_early:
            _log(f"[EarlyStopping] No Val (F1+PR-AUC) improvement for {patience} epochs. Stopping.")
            break

    # Reload best checkpoint -> Fit Temperature Scaling on Val -> Calibrate threshold -> Blind Held-out Test!
    if best_payload is None:
        raise RuntimeError("Training did not produce a valid validation checkpoint.")
    model.load_state_dict(best_payload["model_state_dict"], strict=True)

    val_raw = evaluate_crash_verifier(
        model, val_loader, device, threshold=0.5, tune_threshold=True, use_tta=True, return_logits=True
    )
    opt_temp = fit_temperature_scaling(
        val_raw.get("_raw_logits", []), val_raw.get("_y_true", []), min_temp=float(min_temperature)
    )
    val_final = evaluate_crash_verifier(
        model, val_loader, device, threshold=0.5, tune_threshold=True, use_tta=True, temperature=opt_temp
    )
    f1_thr = float(val_final["optimal_f1_threshold"])
    if max_val_far is not None:
        raw_logits_val = val_raw.get("_raw_logits") or []
        y_true_val = val_raw.get("_y_true") or []
        if raw_logits_val and len(raw_logits_val) == len(y_true_val):
            y_prob_cal = []
            t_div = max(0.1, float(opt_temp))
            for row in raw_logits_val:
                z0 = float(row[0]) / t_div
                z1 = float(row[1]) / t_div
                m_z = max(z0, z1)
                e0 = math.exp(z0 - m_z)
                e1 = math.exp(z1 - m_z)
                y_prob_cal.append(e1 / (e0 + e1))
            calibrated_thr = select_far_constrained_threshold(
                y_true_val, y_prob_cal, max_far=float(max_val_far), min_threshold=float(min_calibrated_threshold)
            )
            val_final = evaluate_crash_verifier(
                model, val_loader, device, threshold=calibrated_thr, tune_threshold=False, use_tta=True, temperature=opt_temp
            )
        else:
            calibrated_thr = float(val_final.get("optimal_far_threshold", f1_thr))
        _log(
            f"[Calibration] Temperature T*={opt_temp:.4f} | Val ECE: {val_raw['ece']:.4f} -> {val_final['ece']:.4f} | "
            f"F1-tau={f1_thr:.4f} -> FAR-constrained tau*={calibrated_thr:.4f} (FAR<={float(max_val_far):.0%})"
        )
    else:
        calibrated_thr = f1_thr
        _log(
            f"[Calibration] Temperature T*={opt_temp:.4f} | Val ECE: {val_raw['ece']:.4f} -> {val_final['ece']:.4f} | "
            f"Calibrated tau*={calibrated_thr:.4f}"
        )

    test_final: Optional[Dict[str, Any]] = None
    if test_samples:
        if sliding_window_test:
            test_final = evaluate_video_sliding_windows(
                model,
                test_samples,
                device=device,
                threshold=calibrated_thr,
                temperature=opt_temp,
                input_size=input_size,
            )
        else:
            test_ds = CCTVAccidentClipDataset(
                test_samples, input_size=input_size, augment=False, use_motion_roi=use_motion_roi
            )
            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=use_amp)
            test_final = evaluate_crash_verifier(
                model, test_loader, device, threshold=calibrated_thr, tune_threshold=False, use_tta=True, temperature=opt_temp
            )
        _log(
            f"[Held-out Test] Acc={test_final['accuracy']:.4f} | F1={test_final['f1']:.4f} "
            f"(95% CI: {test_final['ci95_f1']}) | Recall={test_final['recall']:.4f} | "
            f"FAR={test_final['far']:.4f} | ECE={test_final['ece']:.4f}"
        )

    # Persist calibrated threshold & temperature back into checkpoint & save clean JSON report
    best_payload["optimal_threshold"] = calibrated_thr
    best_payload["temperature"] = opt_temp
    best_payload["input_size"] = int(input_size)
    if test_final is not None:
        best_payload["test_metrics"] = {
            k: v for k, v in test_final.items() if k not in ("roc_curve", "pr_curve", "calibration_curve")
        }
    _save_checkpoint(best_payload, out_path)

    report = {
        "best_f1": best_f1,
        "optimal_threshold": calibrated_thr,
        "temperature": opt_temp,
        "input_size": int(input_size),
        "checkpoint_path": str(out_path),
        "console_log_path": str(log_path),
        "history": history,
        "val_final": val_final,
        "test_final": test_final,
    }
    report_path = out_path.parent / "training_report.json"
    report_path.write_text(
        json.dumps(
            {
                "best_f1": best_f1,
                "optimal_threshold": calibrated_thr,
                "temperature": opt_temp,
                "input_size": int(input_size),
                "val_final": {
                    k: v for k, v in val_final.items() if k not in ("roc_curve", "pr_curve", "calibration_curve")
                },
                "test_final": (
                    {k: v for k, v in test_final.items() if k not in ("roc_curve", "pr_curve", "calibration_curve")}
                    if test_final
                    else None
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return report
