"""Time-based controls for opt-in CCTV experiments."""

import math


class TimestampSampler:
    def __init__(self, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Sampling FPS must be finite and positive")
        self.period = 1.0 / fps
        self.next_time = None
        self.last_selected = None

    def select(self, timestamp, burst_fps=None):
        if self.next_time is None:
            self.next_time = timestamp
        if (burst_fps is not None and self.last_selected is not None
                and timestamp - self.last_selected + 1e-8 < 1.0 / burst_fps):
            return False
        if timestamp + 1e-8 >= self.next_time:
            elapsed = max(0.0, timestamp + 1e-8 - self.next_time)
            self.next_time += (1 + math.floor(elapsed / self.period)) * self.period
        elif burst_fps is None:
            return False
        self.last_selected = timestamp
        return True


class MediaClock:
    """Use decoder PTS when monotonic, otherwise advance by one nominal frame."""

    def __init__(self, fps):
        self.period = 1.0 / fps
        self.previous = None
        self.origin = None

    def read(self, pos_ms):
        valid = math.isfinite(pos_ms) and pos_ms >= 0
        if valid and self.origin is None:
            self.origin = pos_ms / 1000.0 - (
                0.0 if self.previous is None else self.previous + self.period
            )
        pts = pos_ms / 1000.0 - self.origin if valid else None
        if pts is not None and (self.previous is None or pts > self.previous + 1e-8):
            self.previous = pts
            return pts, "decoder_pts"
        self.previous = 0.0 if self.previous is None else self.previous + self.period
        return self.previous, "nominal_fps"
