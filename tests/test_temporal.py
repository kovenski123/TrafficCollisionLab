import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from temporal import CausalImpactMonitor, FRAMES, WINDOW_SECONDS, ImpactNet, clip_tensor, load_checkpoint
from train_accident import make_splits, metrics, source_id, windows


class AlwaysPositive(torch.nn.Module):
    def forward(self, clips):
        return torch.full((len(clips),), 5.0)


class TemporalTests(unittest.TestCase):
    def test_source_excerpts_stay_in_one_split(self):
        rows = [{"path": f"real_videos/camera{i}_00.mp4"} for i in range(30)]
        rows += [{"path": f"real_videos/camera{i}_01.mp4"} for i in range(30)]
        splits = make_splits(rows)
        ids = [{source_id(row["path"]) for row in split} for split in splits]
        self.assertFalse(ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])

    def test_windows_do_not_leak_impact_into_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "real_videos").mkdir()
            (root / "real_videos" / "clip.mp4").touch()
            records = windows([{"path": "real_videos/clip.mp4",
                                "accident_time": "6.0", "duration": "12.0"}], root)
            self.assertEqual(sum(y == 0 for _, _, y in records), 2)
            self.assertTrue(all(end < 5.5 for _, end, y in records if y == 0))
            self.assertTrue(all(end > 6.0 for _, end, y in records if y == 1))

    def test_causal_monitor_warmup_and_cooldown(self):
        monitor = CausalImpactMonitor(AlwaysPositive(), "cpu", cooldown=5)
        frame = np.zeros((100, 100, 3), np.uint8)
        alerts = [monitor.update(frame, index / 10, index) for index in range(120)]
        triggered = [alert for alert in alerts if alert]
        self.assertTrue(triggered)
        self.assertGreaterEqual(triggered[0]["time_s"], WINDOW_SECONDS)
        self.assertTrue(all(b["time_s"] - a["time_s"] >= 5 for a, b in zip(triggered, triggered[1:])))

    def test_samples_use_timestamps_despite_missing_frame_indexes(self):
        monitor = CausalImpactMonitor(AlwaysPositive(), "cpu")
        frame = np.zeros((96, 96, 3), np.uint8)
        indexes = [1 + step * 6 for step in range(36)]
        alerts = [monitor.update(frame, index / 30, index) for index in indexes]
        first = next(alert for alert in alerts if alert)
        self.assertLess(first["time_s"], 2.8)

    def test_gap_does_not_combine_frames_or_streak_across_outage(self):
        monitor = CausalImpactMonitor(AlwaysPositive(), "cpu")
        frame = np.zeros((96, 96, 3), np.uint8)
        for index in range(8):
            monitor.update(frame, index / 4, index)
        self.assertEqual(monitor.streak, 1)
        self.assertIsNone(monitor.update(frame, 4.0, 16))
        self.assertEqual(len(monitor.samples), 1)
        self.assertEqual(monitor.streak, 0)

    def test_checkpoint_and_tensor_shape(self):
        frame = np.zeros((96, 96, 3), np.uint8)
        self.assertEqual(tuple(clip_tensor([frame] * FRAMES).shape), (3, 8, 96, 96))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save({"architecture": "ImpactNet-v1", "state_dict": ImpactNet().state_dict()}, path)
            model, threshold = load_checkpoint(path, "cpu")
            self.assertEqual(threshold, 0.8)
            self.assertEqual(tuple(model(torch.zeros(1, 3, 8, 96, 96)).shape), (1,))

    def test_window_metrics(self):
        self.assertEqual(metrics([0.9, 0.2, 0.8], [1, 0, 0], 0.5)["fp"], 1)


if __name__ == "__main__":
    unittest.main()
