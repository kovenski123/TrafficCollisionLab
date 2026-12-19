"""Regressions for sampling, leakage checks, and actor-aware event scoring."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from src.ring_buffer import FrameRingBuffer
from src.streaming.actor_bench_data import MANIFEST_FIELDS, load_manifest, write_csv
from src.streaming.actor_bench_score import score_clip
from src.streaming import edge_cctv_ingestion as edge
from src.streaming.replay_timing import MediaClock, TimestampSampler


class TimeSamplingTests(unittest.TestCase):
    def test_cadence_from_25_fps(self):
        for target in (10, 15, 20, 25):
            with self.subTest(target=target):
                sampler = TimestampSampler(target)
                selected = [i for i in range(250) if sampler.select(i / 25)]
                self.assertEqual(len(selected), 10 * target)
                self.assertEqual(0, selected[0])
                self.assertLessEqual(max(b - a for a, b in zip(selected, selected[1:])), 3)

    def test_burst_and_missing_decoder_timestamps(self):
        sampler = TimestampSampler(10)
        self.assertTrue(sampler.select(0.0))
        self.assertFalse(sampler.select(0.04))
        self.assertTrue(sampler.select(0.08, 25))
        clock = MediaClock(25)
        self.assertEqual((0.0, "decoder_pts"), clock.read(0.0))
        self.assertEqual((0.04, "nominal_fps"), clock.read(0.0))
        self.assertEqual((0.09, "decoder_pts"), clock.read(90.0))

    def test_verifier_keeps_wall_time_context_across_sampling_rates(self):
        for fps in (10, 25):
            buffer = FrameRingBuffer(max_seconds=2, fps=fps)
            for i in range(fps):
                buffer.append(100 + i / fps, i)
            self.assertEqual([], buffer.sample_past_window(1.2, 16))
            for i in range(fps, 2 * fps + 1):
                buffer.append(100 + i / fps, i)
            window = buffer.sample_past_window(1.2, 16)
            self.assertEqual(16, len(window))
            self.assertAlmostEqual(1.2, window[-1][0] - window[0][0], places=6)
            self.assertEqual(102, window[-1][0])

    def test_cnn_window_does_not_bridge_an_outage(self):
        buffer = FrameRingBuffer(max_seconds=3, fps=15)
        for timestamp in (0.0, 0.08, 0.16, 1.0, 1.08, 1.16, 1.24):
            buffer.append(timestamp, timestamp)
        self.assertEqual([], buffer.sample_past_window(1.2, 16))


class ActorScoringTests(unittest.TestCase):
    def test_wrong_pair_is_false_even_at_same_time_and_new_track_can_still_alert_correctly(self):
        clip = {"clip_id": "road", "camera_group": "cam", "event_kind": "impact", "duration_s": "3"}
        event = {"event_id": "E", "t0": 1.0, "ids": {"A", "B"}}
        actors = []
        frames = []
        for index, pts in enumerate((0.7, 0.9, 1.0, 1.1)):
            boxes = []
            for actor, tid, x in (("A", 1 if index < 2 else 4, 0), ("B", 2, 20), ("C", 3, 40)):
                bbox = [x, 1, x + 10, 11]
                actors.append({
                    "actor_id": actor, "frame_idx": index, "pts": pts, "bbox": bbox,
                    "cls_id": 2, "visibility": "visible",
                })
                boxes.append({"track_id": tid, "bbox": bbox, "cls_id": 2})
            frames.append({"video_time_s": pts, "frame_idx": index, "status": "tracked",
                           "proposals": boxes, "boxes": boxes, "involved_track_ids": [2, 3],
                           "kinematic_candidates": [{"track_ids": [1 if index < 2 else 4, 2]}]})
        wrong = {"impact_time_s": 1.0, "involved_track_ids": [2, 3]}
        correct = {"impact_time_s": 1.1, "involved_track_ids": [4, 2]}
        result = score_clip(clip, frames, [wrong, correct], [event], {"E": actors})
        self.assertEqual(1, result["true_positive_0.5s"])
        self.assertEqual(1, result["false_alerts_0.5s"])
        scored = result["events"][0]
        self.assertTrue(scored["correct_candidate"])
        self.assertFalse(scored["correct_selection"])
        self.assertEqual(1, scored["counts"]["id_switches"])

    def test_single_vehicle_can_score_without_two_track_ids(self):
        clip = {"clip_id": "road", "camera_group": "cam", "event_kind": "impact", "duration_s": "3"}
        actor = {"actor_id": "A", "frame_idx": 10, "pts": 1.0, "bbox": [0, 0, 16, 16],
                 "cls_id": 3, "visibility": "partial"}
        box = {"track_id": 5, "bbox": actor["bbox"], "cls_id": 3}
        trace = [{"frame_idx": 10, "video_time_s": 1.0, "status": "verified_hit", "boxes": [box],
                  "proposals": [box], "involved_track_ids": [5], "kinematic_trigger": True}]
        event = {"event_id": "E", "t0": 1.0, "ids": {"A"}}
        result = score_clip(clip, trace, [{"impact_time_s": 1.0, "involved_track_ids": [5]}], [event], {"E": [actor]})
        self.assertEqual(1, result["true_positive_0.5s"])

    def test_cannot_split_same_camera(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.csv"
            write_csv(path, MANIFEST_FIELDS, [
                {"clip_id": "a", "sha256": "1", "camera_group": "north", "camera_verified": "yes", "split": "dev",
                 "split_source": "eligible_train"},
                {"clip_id": "b", "sha256": "2", "camera_group": "north", "camera_verified": "yes",
                 "split": "validation", "split_source": "eligible_train"},
            ])
            with self.assertRaisesRegex(ValueError, "Camera group crosses splits"):
                load_manifest(path)


class RoiTests(unittest.TestCase):
    def test_crop_maps_and_deduplicates_before_tracker(self):
        full = [{"bbox": [94, 94, 110, 110], "conf": 0.5, "cls_id": 2}]
        crop_boxes = [
            {"bbox": [18, 18, 34, 34], "conf": 0.42, "cls_id": 2},
            {"bbox": [40, 36, 58, 55], "conf": 0.45, "cls_id": 3},
        ]
        model = SimpleNamespace(predict=lambda *_args, **_kwargs: [SimpleNamespace(boxes=object())])
        worker = object.__new__(edge.EdgeCCTVIngestionWorker)
        with patch.object(worker, "_pretracker_boxes", return_value=crop_boxes):
            added = worker._zoom_boxes(model, np.zeros((400, 400, 3), dtype=np.uint8), [(100, 100, 140, 140)], full)
        self.assertEqual([{"bbox": [116, 112, 134, 131], "conf": 0.45, "cls_id": 3, "origin": "roi_frame_box"}],
                         added)


if __name__ == "__main__":
    unittest.main()
