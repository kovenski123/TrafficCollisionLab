"""Deterministic dry-run integration checks without model weights or training."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.streaming import edge_cctv_ingestion as edge


class EdgeTraceTests(unittest.TestCase):
    def test_trace_distinguishes_sampling_motion_and_verifier_result(self):
        class Capture:
            def __init__(self):
                self.frames_left = 5

            def isOpened(self):
                return True

            def get(self, _):
                return 20

            def read(self):
                if not self.frames_left:
                    return False, None
                self.frames_left -= 1
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                pass

        with TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            trace_path = temp / "trace.jsonl"
            model = SimpleNamespace(
                mode="r2plus1d_trained", num_frames=1, alert_threshold=0.55,
                verify=lambda **_: {"verifier_prob": 0.48},
            )
            with patch.object(edge, "SpatioTemporalCrashVerifier", return_value=model), patch.object(
                cv2, "VideoCapture", return_value=Capture()
            ):
                worker = edge.EdgeCCTVIngestionWorker(
                    dry_run=True, evidence_dir=temp, frame_trace_jsonl=trace_path,
                    detector_conf=0.08, target_fps=10.0,
                )
                # Only the first sampled frame is skipped by the motion gate.
                motion_rows = iter(
                    {"is_active": active, "motion_rois": [], "motion_energy": 0.01, "bg_global_flow_median": 0.0}
                    for active in [False, True, True]
                )
                worker._motion_filters["demo-camera"] = SimpleNamespace(update=lambda *_: next(motion_rows))
                tracks = [
                    {"origin": "full_frame_track", "track_id": 7, "bbox": [0, 0, 5, 5], "conf": 0.4},
                    {"origin": "roi_frame_box", "bbox": [6, 6, 10, 10], "conf": 0.7},
                ]
                with patch.object(worker, "_detect_and_track", return_value=tracks), patch.object(
                    worker.kinematics, "update",
                    side_effect=[
                        {"should_trigger_verifier": False, "kinematic_anomaly_score": 0.1},
                        {"should_trigger_verifier": True, "kinematic_anomaly_score": 0.8},
                    ],
                ) as update:
                    self.assertEqual([], worker.run_source("dev.mp4", camera_id="demo-camera"))
                    self.assertEqual([tracks[0]], update.call_args.kwargs["detections"])
            rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
            self.assertEqual([r["status"] for r in rows], [
                "motion_gate_skip", "sampling_skip", "kinematic_gate_skip",
                "sampling_skip", "verified_below_threshold",
            ])
            self.assertEqual([r["video_time_s"] for r in rows], [0, 0.05, 0.1, 0.15, 0.2])
            self.assertIsNone(rows[2]["verifier_score"])
            self.assertIsNone(rows[4]["boxes"][1]["track_id"])
            self.assertEqual(rows[4]["verifier_score"], 0.48)
            self.assertEqual(rows[4]["verifier_threshold"], 0.55)
            self.assertEqual(rows[4]["detector_conf"], 0.08)
            self.assertNotIn("dev.mp4", trace_path.read_text())

    def test_trace_refuses_to_mix_with_incident_jsonl(self):
        with TemporaryDirectory() as temp_dir:
            p = Path(temp_dir) / "same.jsonl"
            with self.assertRaisesRegex(ValueError, "different files"):
                edge.EdgeCCTVIngestionWorker(dry_run=True, evidence_dir=Path(temp_dir),
                                             output_jsonl=p, frame_trace_jsonl=p)


if __name__ == "__main__":
    unittest.main()
