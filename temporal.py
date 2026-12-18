"""Causal, clip-level impact classifier shared by training and inference."""

from collections import deque

import cv2
import numpy as np
import torch
from torch import nn

FRAMES = 8
SIDE = 96
WINDOW_SECONDS = 1.6
SAMPLE_INTERVAL = WINDOW_SECONDS / (FRAMES - 1)


class ImpactNet(nn.Module):
    """Small 3D CNN; outputs a logit for 'impact already visible'."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 16, 3, padding=1), nn.BatchNorm3d(16), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(16, 32, 3, padding=1), nn.BatchNorm3d(32), nn.ReLU(),
            nn.MaxPool3d((2, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1), nn.BatchNorm3d(64), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1)).squeeze(1)


def resize_rgb(frame):
    return cv2.cvtColor(cv2.resize(frame, (SIDE, SIDE)), cv2.COLOR_BGR2RGB)


def clip_tensor(frames):
    """Input: FRAMES RGB uint8 images; output: C,T,H,W in [0,1]."""
    return torch.from_numpy(np.stack(frames).copy()).permute(3, 0, 1, 2).float() / 255


def load_checkpoint(path, device):
    # We only load state dictionaries; never unpickle arbitrary model objects.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "ImpactNet-v1":
        raise ValueError("Checkpoint không tương thích ImpactNet-v1.")
    model = ImpactNet().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, float(checkpoint.get("threshold", 0.8))


class CausalImpactMonitor:
    """Samples past/current frames only; no look-ahead or uploaded ground truth."""

    def __init__(self, model, device, threshold=0.8, consecutive=2, cooldown=5):
        self.model, self.device, self.threshold = model, device, threshold
        self.consecutive, self.cooldown = consecutive, cooldown
        self.samples = deque(maxlen=FRAMES)
        self.next_sample = None
        self.last_sample = None
        self.sample_count = 0
        self.streak = 0
        self.last_alert = float("-inf")
        self.last_probability = None

    def update(self, frame, time_s, frame_index):
        # Schedule against video time: the stream can drop arbitrary frame indexes.
        if self.last_sample is None or time_s - self.last_sample > 2 * SAMPLE_INTERVAL:
            self.samples.clear()
            self.streak = 0
            self.sample_count = 0
            self.last_probability = None
            self.next_sample = time_s
        if time_s < self.next_sample - 1e-9:
            return None
        self.next_sample = max(self.next_sample + SAMPLE_INTERVAL, time_s)
        self.last_sample = time_s
        self.samples.append(resize_rgb(frame))
        self.sample_count += 1
        # Evaluate every ~0.4 s once the causal window is full.
        if len(self.samples) < FRAMES or self.sample_count % 2:
            return None
        with torch.inference_mode():
            score = self.model(clip_tensor(self.samples).unsqueeze(0).to(self.device))
            self.last_probability = float(torch.sigmoid(score).item())
        self.streak = self.streak + 1 if self.last_probability >= self.threshold else 0
        if self.streak < self.consecutive or time_s - self.last_alert < self.cooldown:
            return None
        self.last_alert = time_s
        return {"time_s": round(time_s, 2), "frame": frame_index,
                "probability": round(self.last_probability, 3),
                "status": "MÔ HÌNH GẮN CỜ (cần người xác minh)"}
