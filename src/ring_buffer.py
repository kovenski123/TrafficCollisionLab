"""Thread-safe RAM ring buffer, M-of-N alert cooldown hysteresis, and H.264 clip exporter."""

from __future__ import annotations

import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    denom = area_a + area_b - inter_area
    return inter_area / denom if denom > 0.0 else 0.0


class FrameRingBuffer:
    """Thread-safe circular buffer holding the last N seconds of camera frames in RAM."""

    def __init__(self, max_seconds: float = 10.0, fps: float = 12.0) -> None:
        self.max_seconds = float(max_seconds)
        self.fps = float(fps)
        maxlen = max(16, int(round(self.max_seconds * self.fps)) + 12)
        self._buffer: Deque[Tuple[float, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, timestamp: float, frame: Any) -> None:
        """Append a (timestamp, frame) pair and prune entries older than max_seconds."""
        with self._lock:
            self._buffer.append((float(timestamp), frame))
            cutoff = float(timestamp) - self.max_seconds
            while len(self._buffer) > 1 and self._buffer[0][0] < cutoff:
                self._buffer.popleft()

    def get_recent_frames(self, count: int) -> List[Any]:
        """Return up to `count` most recent frames in chronological order."""
        return [frame for _, frame in self.get_recent_entries(count)]

    def get_recent_entries(self, count: int) -> List[Tuple[float, Any]]:
        if count <= 0:
            return []
        with self._lock:
            return list(self._buffer)[-count:]

    def sample_past_window(self, duration_s: float, count: int) -> List[Tuple[float, Any]]:
        """Sample equally spaced targets ending at the latest frame; require full history."""
        from bisect import bisect_left

        if count < 1 or duration_s <= 0:
            return []
        with self._lock:
            items = list(self._buffer)
        if not items or items[-1][0] - items[0][0] + 1e-6 < duration_s:
            return []
        timestamps = [timestamp for timestamp, _ in items]
        start = timestamps[-1] - duration_s
        first = max(0, bisect_left(timestamps, start) - 1)
        max_gap = max(0.35, 3.0 / self.fps)
        if any(b - a > max_gap for a, b in zip(timestamps[first:], timestamps[first + 1:])):
            return []
        selected = []
        for i in range(count):
            target = start + duration_s * i / max(1, count - 1)
            index = min(len(items) - 1, bisect_left(timestamps, target - 1e-6))
            selected.append(items[index])
        return selected

    def get_window(self, start_ts: float, end_ts: float) -> List[Any]:
        """Return all frames with start_ts <= timestamp <= end_ts in chronological order."""
        with self._lock:
            return [f for ts, f in self._buffer if start_ts <= ts <= end_ts]

    def latest_timestamp(self) -> Optional[float]:
        with self._lock:
            return self._buffer[-1][0] if self._buffer else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._buffer)


@dataclass
class _CooldownRecord:
    timestamp: float
    bbox: List[float]
    track_ids: Set[int]


class AlertCooldownManager:
    """M-of-N temporal voting hysteresis + spatial/track-ID cooldown deduplication."""

    def __init__(
        self,
        window_size: int = 4,
        min_hits: int = 2,
        cooldown_sec: float = 20.0,
        iou_threshold: float = 0.3,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.min_hits = max(1, int(min_hits))
        self.cooldown_sec = float(cooldown_sec)
        self.iou_threshold = float(iou_threshold)
        self._votes: Dict[str, Deque[bool]] = {}
        self._cooldowns: Dict[str, List[_CooldownRecord]] = {}
        self._lock = threading.Lock()

    def record_and_check(
        self,
        camera_id: str,
        timestamp: float,
        is_hit: bool,
        bbox_roi: Optional[Sequence[float]] = None,
        involved_track_ids: Optional[Iterable[int]] = None,
        *,
        diagnostics: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Record a frame/window verdict and return True only when a fresh alert should fire."""
        ts = float(timestamp)
        roi = [float(v) for v in bbox_roi] if bbox_roi and len(bbox_roi) == 4 else []
        tracks = set(int(t) for t in involved_track_ids) if involved_track_ids else set()

        with self._lock:
            # Prune expired cooldown records
            active = [
                rec
                for rec in self._cooldowns.get(camera_id, [])
                if (ts - rec.timestamp) < self.cooldown_sec
            ]
            self._cooldowns[camera_id] = active

            # Check if this incident is already covered by an active cooldown BEFORE accumulating votes
            if is_hit:
                for rec in active:
                    if ((tracks and rec.track_ids and (tracks & rec.track_ids))
                            or (roi and rec.bbox and bbox_iou(roi, rec.bbox) >= self.iou_threshold)
                            or (not tracks and not roi)):
                        if diagnostics is not None:
                            diagnostics["alert_decision"] = "cooldown"
                        return False

            votes = self._votes.setdefault(camera_id, deque(maxlen=self.window_size))
            votes.append(bool(is_hit))

            if not is_hit:
                if diagnostics is not None:
                    diagnostics["alert_decision"] = "no_verifier_hit"
                return False

            if sum(1 for v in votes if v) < self.min_hits:
                if diagnostics is not None:
                    diagnostics["alert_decision"] = "waiting_for_hysteresis"
                return False

            # Fire alert and register cooldown; clear vote window to prevent immediate double-fire
            active.append(_CooldownRecord(timestamp=ts, bbox=roi, track_ids=tracks))
            votes.clear()
            if diagnostics is not None:
                diagnostics["alert_decision"] = "queued"
            return True


def export_h264_clip(frames: Sequence[Any], output_path: str | Path, fps: float = 12.0) -> str:
    """Encode BGR numpy frames to browser-playable H.264 MP4 via ffmpeg (OpenCV fallback)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("Cannot export video clip from empty frame list")

    height, width = frames[0].shape[:2]
    # Ensure even dimensions required by yuv420p / libx264
    even_w = width - (width % 2)
    even_h = height - (height % 2)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{even_w}x{even_h}",
            "-r",
            f"{fps:.2f}",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for frame in frames:
                if frame.shape[0] != even_h or frame.shape[1] != even_w:
                    cropped = frame[:even_h, :even_w]
                else:
                    cropped = frame
                proc.stdin.write(cropped.tobytes())
            proc.stdin.close()
            ret = proc.wait(timeout=30)
            if ret == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return str(out_path)
        except Exception:
            proc.kill()

    # Fallback: OpenCV VideoWriter
    import cv2  # type: ignore

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (even_w, even_h))
    try:
        for frame in frames:
            writer.write(frame[:even_h, :even_w])
    finally:
        writer.release()
    return str(out_path)
