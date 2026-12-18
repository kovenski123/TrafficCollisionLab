"""Automated verification suite for Big Data Traffic Accident Detection components & notebooks."""

from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from zipfile import ZipFile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    AccidentAlertEvent,
    DEFAULT_CAMERAS,
    TelemetryEvent,
    pack_frame_message,
    unpack_frame_message,
    utc_now_iso,
)
from src.crash_verifier import (
    SpatioTemporalCrashVerifier,
    compute_binary_classification_metrics,
    discover_cctv_splits,
    evaluate_temporal_ttd_simulation,
    train_crash_verifier,
)
from src.hybrid_ai_consumer import HybridAIAccidentWorker
from src.kafka_producer import prepare_real_cctv_sources
from src.kinematics_tracker import KinematicAnomalyDetector
from src.ring_buffer import AlertCooldownManager, FrameRingBuffer, bbox_iou
from src import so_tad_dataset
from src.tad_dataset import TAD_DIRECT_URL, discover_tad_splits, prepare_tad_dataset
from src.vlm_narrator import BLIPIncidentNarrator


class TestConfigAndSchemas(unittest.TestCase):
    def test_binary_frame_codec_roundtrip(self) -> None:
        header = {
            "camera_id": "CAM_GOV_01",
            "location_name": "Nga tu Nguyen Hue - Le Loi",
            "frame_idx": 42,
            "timestamp": 1733880000.125,
        }
        jpeg_bytes = b"\xff\xd8\xff\xe0MOCK_JPEG_PAYLOAD\xff\xd9"
        packed = pack_frame_message(header, jpeg_bytes)
        out_header, out_jpeg = unpack_frame_message(packed)
        self.assertEqual(out_header, header)
        self.assertEqual(out_jpeg, jpeg_bytes)

    def test_telemetry_and_alert_json_schemas(self) -> None:
        tel = TelemetryEvent(
            event_time=utc_now_iso(),
            camera_id="CAM_GOV_01",
            location_name="Nga tu Nguyen Hue - Le Loi",
            frame_idx=10,
            fps_processing=12.4,
            vehicle_count=8,
            car_count=3,
            motorcycle_count=4,
            heavy_vehicle_count=1,
            avg_speed_px_s=75.2,
            min_ttc_sec=2.1,
            max_iou_overlap=0.12,
            kinematic_anomaly_score=0.22,
            verifier_triggered=False,
            crash_probability=0.09,
            congestion_level="MODERATE",
        )
        parsed_tel = json.loads(tel.to_json())
        self.assertEqual(parsed_tel["camera_id"], "CAM_GOV_01")
        self.assertFalse(parsed_tel["verifier_triggered"])

        alert = AccidentAlertEvent(
            alert_id="ALT-20261211-084500-CAM_GOV_01",
            event_time=utc_now_iso(),
            camera_id="CAM_GOV_01",
            location_name="Nga tu Nguyen Hue - Le Loi",
            severity="CRITICAL",
            crash_probability=0.89,
            kinematic_score=0.81,
            trigger_reason="Collision candidate IDs #1 & #2",
            involved_track_ids=[1, 2],
            bbox_roi=[100, 100, 240, 220],
            snapshot_path="/tmp/snap.jpg",
            video_clip_path="/tmp/clip.mp4",
            detection_latency_ms=112.5,
            vlm_caption="[BLIP-VLM] a car and motorcycle collided at an intersection",
        )
        parsed_alert = json.loads(alert.to_json())
        self.assertEqual(parsed_alert["involved_track_ids"], [1, 2])
        self.assertEqual(parsed_alert["severity"], "CRITICAL")
        self.assertIn("BLIP-VLM", parsed_alert["vlm_caption"])

        # Verify every TelemetryEvent & AccidentAlertEvent field exists in spark_analytics_job.py
        spark_src = (ROOT / "src" / "spark_analytics_job.py").read_text(encoding="utf-8")
        for field_name in parsed_tel.keys():
            self.assertIn(f'"{field_name}"', spark_src, f"Missing telemetry field in Spark schema: {field_name}")
        for field_name in parsed_alert.keys():
            self.assertIn(f'"{field_name}"', spark_src, f"Missing alert field in Spark schema: {field_name}")


class TestRingBufferAndCooldown(unittest.TestCase):
    def test_ring_buffer_window_slicing(self) -> None:
        buf = FrameRingBuffer(max_seconds=5.0, fps=10.0)
        for i in range(60):
            ts = 1000.0 + i * 0.1
            buf.append(ts, f"frame_{i}")
        # Old frames (>5s before 1005.9) should have been pruned
        self.assertLessEqual(len(buf), 52)
        recent = buf.get_recent_frames(16)
        self.assertEqual(len(recent), 16)
        self.assertEqual(recent[-1], "frame_59")
        win = buf.get_window(1003.0, 1004.0)
        self.assertGreaterEqual(len(win), 9)

    def test_cooldown_hysteresis_and_deduplication(self) -> None:
        mgr = AlertCooldownManager(window_size=4, min_hits=2, cooldown_sec=20.0)
        roi = [100, 100, 220, 200]
        # 1st hit should NOT fire yet (M=2 of N=4)
        self.assertFalse(mgr.record_and_check("CAM_01", 100.0, True, roi, [1, 2]))
        # 2nd hit within window fires alert
        self.assertTrue(mgr.record_and_check("CAM_01", 100.2, True, roi, [1, 2]))
        # Subsequent hits during 20s cooldown for same ROI/tracks must be suppressed
        self.assertFalse(mgr.record_and_check("CAM_01", 101.0, True, roi, [1, 2]))
        self.assertFalse(mgr.record_and_check("CAM_01", 105.0, True, [105, 105, 225, 205], [1, 2]))
        # After cooldown expires (>20s), two hits can fire a new alert
        self.assertFalse(mgr.record_and_check("CAM_01", 125.0, True, roi, [1, 2]))
        self.assertTrue(mgr.record_and_check("CAM_01", 125.2, True, roi, [1, 2]))

    def test_bbox_iou(self) -> None:
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertGreater(bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]), 0.3)


class TestKinematicAnomalyDetector(unittest.TestCase):
    def test_parallel_lane_2d_overlap_does_not_trigger_false_positive(self) -> None:
        det = KinematicAnomalyDetector(trigger_threshold=0.45)
        # Two cars cruising steadily in parallel lanes at constant speed, overlapping in 2D projection
        last_summary = None
        for step in range(8):
            ts = 10.0 + step * 0.1
            x_a = 100.0 + step * 12.0
            x_b = 115.0 + step * 11.5  # Slightly offset in parallel lane, overlapping bbox!
            detections = [
                {"track_id": 1, "cls_id": 2, "conf": 0.9, "bbox": [x_a, 150.0, x_a + 60.0, 195.0]},
                {"track_id": 2, "cls_id": 2, "conf": 0.9, "bbox": [x_b, 165.0, x_b + 60.0, 210.0]},
            ]
            last_summary = det.update("CAM_01", detections, ts, (360, 640))
        assert last_summary is not None
        self.assertGreater(last_summary["max_iou_overlap"], 0.25)
        self.assertFalse(last_summary["should_trigger_verifier"])
        self.assertLess(last_summary["kinematic_anomaly_score"], 0.45)

    def test_converging_crash_and_motorcycle_fall_triggers_stage2(self) -> None:
        det = KinematicAnomalyDetector(trigger_threshold=0.45)
        # Frames 0..5: car moves right, motorcycle moves down toward intersection
        for step in range(6):
            ts = 20.0 + step * 0.1
            car_x = 180.0 + step * 20.0
            moto_y = 60.0 + step * 20.0
            detections = [
                {"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": [car_x, 170.0, car_x + 56.0, 204.0]},
                {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": [300.0, moto_y, 318.0, moto_y + 36.0]},
            ]
            det.update("CAM_02", detections, ts, (360, 640))

        # Frame 6: Impact! Car stops abruptly right next to motorcycle, motorcycle tilts wide (falls)
        impact_dets = [
            {"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": [282.0, 170.0, 338.0, 204.0]},
            {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": [310.0, 182.0, 354.0, 198.0]},
        ]
        summary = det.update("CAM_02", impact_dets, 20.6, (360, 640))
        self.assertTrue(summary["should_trigger_verifier"])
        self.assertGreaterEqual(summary["kinematic_anomaly_score"], 0.45)
        self.assertTrue(set(summary["involved_track_ids"]).intersection({10, 11}))
        self.assertEqual(len(summary["candidate_roi"]), 4)


class TestStreamingVerification(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_loads_validation_threshold_from_checkpoint(self) -> None:
        import torch

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "verifier.pt"
            model = torch.nn.Linear(2, 2)
            torch.save({"model_state_dict": model.state_dict(), "optimal_threshold": 0.73}, path)
            with patch("src.crash_verifier.build_r2plus1d_verifier", return_value=model):
                verifier = SpatioTemporalCrashVerifier(path, device="cpu")
        self.assertEqual(verifier.mode, "r2plus1d_trained")
        self.assertEqual(verifier.alert_threshold, 0.73)

    def test_only_uses_trained_model_for_real_alerts(self) -> None:
        worker = HybridAIAccidentWorker.__new__(HybridAIAccidentWorker)
        worker.verifier = SimpleNamespace(
            mode="kinematic_motion_fallback", num_frames=16, alert_threshold=0.73,
            verify=Mock(return_value={"crash_probability": 0.95, "verifier_prob": 0.72}),
        )
        frames = FrameRingBuffer()
        for index in range(16):
            frames.append(index / 12, index)
        candidate = {"should_trigger_verifier": True, "kinematic_anomaly_score": 0.8}
        self.assertFalse(worker._verify_candidate(frames, candidate, "video")[2])
        worker.verifier.verify.assert_not_called()
        self.assertTrue(worker._verify_candidate(frames, candidate, "demo")[2])

        worker.verifier.mode = "r2plus1d_trained"
        self.assertEqual(worker._verify_candidate(frames, candidate, "video"), (True, 0.72, False))
        worker.verifier.verify.return_value["verifier_prob"] = 0.73
        self.assertEqual(worker._verify_candidate(frames, candidate, "video"), (True, 0.73, True))
        self.assertFalse(worker._verify_candidate(FrameRingBuffer(), candidate, "video")[0])


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
class TestTrainingResume(unittest.TestCase):
    metrics = {
        "accuracy": 0.8, "f1": 0.8, "macro_f1": 0.8, "pr_auc": 0.8, "mcc": 0.6,
        "far": 0.2, "mean_confidence": 0.8, "optimal_f1_threshold": 0.5, "ece": 0.1,
    }

    def test_interrupted_run_restores_last_epoch_and_keeps_best_model(self) -> None:
        import torch

        clips = [(torch.tensor([1.0, 0.0]), 0), (torch.tensor([0.0, 1.0]), 1)]
        samples = [("frames", (), label) for _, label in clips]
        training_args = {
            "epochs": 3, "input_size": 16, "pretrained": False, "mine_hard_negatives": False,
            "batch_size": 2, "num_workers": 0,
        }
        with tempfile.TemporaryDirectory() as directory, \
             patch("torch.cuda.is_available", return_value=False), \
             patch("src.crash_verifier.CCTVAccidentClipDataset", return_value=clips), \
             patch("src.crash_verifier.build_r2plus1d_verifier", side_effect=lambda **_: torch.nn.Linear(2, 2)), \
             patch("src.crash_verifier.evaluate_crash_verifier", return_value=self.metrics) as evaluate:
            root = Path(directory)
            reference_last = root / "reference_last.pt"
            last = root / "last.pt"
            best = root / "best.pt"
            torch.manual_seed(7)
            train_crash_verifier(
                samples, samples, root / "reference.pt", resume_save_path=reference_last, **training_args,
            )
            torch.manual_seed(7)
            evaluate.side_effect = [self.metrics, self.metrics, RuntimeError("interrupted")]
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                train_crash_verifier(samples, samples, best, resume_save_path=last, **training_args)
            self.assertEqual(torch.load(last, weights_only=True)["epoch"], 2)
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 1)

            evaluate.side_effect = None
            result = train_crash_verifier(samples, samples, best, resume_from=last, resume_save_path=last, **training_args)
            expected = torch.load(reference_last, weights_only=True)
            resumed = torch.load(last, weights_only=True)
            self.assertEqual([row["epoch"] for row in result["history"]], [1, 2, 3])
            self.assertEqual(resumed["scheduler_state_dict"], expected["scheduler_state_dict"])
            for name in expected["model_state_dict"]:
                torch.testing.assert_close(resumed["model_state_dict"][name], expected["model_state_dict"][name])
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 1)

    def test_legacy_best_model_from_epoch_four_restarts_at_five(self) -> None:
        import torch

        clips = [(torch.tensor([1.0, 0.0]), 0), (torch.tensor([0.0, 1.0]), 1)]
        samples = [("frames", (), label) for _, label in clips]
        with tempfile.TemporaryDirectory() as directory, \
             patch("torch.cuda.is_available", return_value=False), \
             patch("src.crash_verifier.CCTVAccidentClipDataset", return_value=clips), \
             patch("src.crash_verifier.build_r2plus1d_verifier", return_value=torch.nn.Linear(2, 2)) as build, \
             patch("src.crash_verifier.evaluate_crash_verifier", return_value=self.metrics):
            root = Path(directory)
            best = root / "best.pt"
            torch.save({
                "model_arch": "r2plus1d_18", "model_state_dict": torch.nn.Linear(2, 2).state_dict(),
                "epoch": 4, "input_size": 16, "best_f1": 0.8, "val_metrics": self.metrics,
            }, best)
            result = train_crash_verifier(
                samples, samples, best, epochs=5, input_size=16, num_workers=0, mine_hard_negatives=False,
                resume_from=best, resume_save_path=root / "last.pt",
            )
            build.assert_called_once_with(num_classes=2, pretrained=False)
            self.assertEqual([(row["epoch"], row["phase"]) for row in result["history"]], [(5, "Phase2b_FullFineTune")])
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 4)


class TestTADBench(unittest.TestCase):
    def test_download_extracts_direct_zip_and_reuses_cache(self) -> None:
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as zipped:
            for split in ("train", "test"):
                for label in ("normal", "accident"):
                    zipped.writestr(f"TAD-benchmark/{split}/{label}/clip.mp4", b"video")
        data = buffer.getvalue()
        response = io.BytesIO(data)
        response.headers = {"Content-Length": str(len(data))}

        with tempfile.TemporaryDirectory() as directory, \
             patch("src.tad_dataset.urlopen", return_value=response) as download:
            cache = Path(directory)
            extracted = prepare_tad_dataset(cache)
            self.assertEqual(prepare_tad_dataset(cache), extracted)
            self.assertTrue((extracted / "test/accident/clip.mp4").is_file())
            download.assert_called_once_with(TAD_DIRECT_URL, timeout=60)

    def test_download_limit_page_does_not_leave_a_zip_in_cache(self) -> None:
        response = io.BytesIO(b"<!DOCTYPE html><p>Too many downloads</p>")
        with tempfile.TemporaryDirectory() as directory, \
             patch("src.tad_dataset.urlopen", return_value=response):
            cache = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "Google Drive returned a page.*DATASET_OVERRIDE"):
                prepare_tad_dataset(cache)
            self.assertEqual(list(cache.iterdir()), [])

    def test_missing_explicit_archive_does_not_download(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
             patch("src.tad_dataset.urlopen") as download:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, r"TADBench ZIP not found: .*DATASET_OVERRIDE"):
                prepare_tad_dataset(root / "cache", root / "missing.zip")
            download.assert_not_called()

    def test_official_layout_and_video_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "TAD-benchmark.zip"
            with ZipFile(archive, "w") as zipped:
                for category in ("accident_小于1M", "normal"):
                    for index in range(6):
                        zipped.writestr(f"TAD-benchmark/train/{category}/train_{index}.mp4", b"video")
                for category in ("accident", "normal"):
                    zipped.writestr(f"TAD-benchmark/test/{category}/test_{category}.mp4", b"video")
                zipped.writestr("TAD-benchmark/test/normal/not_a_clip.jpg", b"image")
                zipped.writestr("TAD-benchmark/test/unlabeled/unlabeled.mp4", b"video")

            extracted = prepare_tad_dataset(root / "cache", archive)
            self.assertEqual(prepare_tad_dataset(root / "cache"), extracted)
            splits = discover_tad_splits(extracted)
            self.assertEqual(splits, discover_tad_splits(extracted))
            self.assertEqual([len(splits[name]) for name in ("train", "val", "test")], [10, 2, 2])
            self.assertFalse({p for _, p, _ in splits["train"]} & {p for _, p, _ in splits["val"]})
            self.assertEqual({p.parent.name: label for _, p, label in splits["test"]},
                             {"normal": 0, "accident": 1})

            with patch("src.kafka_producer.ensure_directories"), \
                 patch("src.kafka_producer.load_cameras_config", return_value=DEFAULT_CAMERAS), \
                 patch("src.kafka_producer.save_cameras_config"):
                cameras = prepare_real_cctv_sources(extracted, use_live_dot=False)
            self.assertEqual(Path(cameras[0]["source"]).parent.name, "accident")
            self.assertEqual(Path(cameras[2]["source"]).parent.name, "normal")
            self.assertEqual([camera["source_type"] for camera in cameras], ["video", "demo", "video", "demo"])

    def test_missing_negative_test_class_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split, category in (("train", "normal"), ("train", "accident"), ("test", "accident")):
                folder = root / split / category
                folder.mkdir(parents=True)
                for index in range(2):
                    (folder / f"{index}.mp4").touch()
            with self.assertRaisesRegex(ValueError, r"test.*normal"):
                discover_tad_splits(root)


class TestSOTADReplay(unittest.TestCase):
    def test_range_crosses_split_zip_boundary(self) -> None:
        first = io.BytesIO(b"ab")
        first.status = 206
        first.headers = {"Content-Range": "bytes 8-9/10"}
        second = io.BytesIO(b"cd")
        second.status = 206
        second.headers = {"Content-Range": "bytes 0-1/10"}
        with patch.object(so_tad_dataset, "_PART_SIZE", 10), \
             patch.object(so_tad_dataset, "urlopen", side_effect=[first, second]) as download:
            self.assertEqual(so_tad_dataset._read_span(0, 8, 4), b"abcd")
        requests = [call.args[0] for call in download.call_args_list]
        self.assertTrue(requests[0].full_url.endswith("/so_tad.z01"))
        self.assertTrue(requests[1].full_url.endswith("/so_tad.z02"))

    def test_replay_only_fetches_night_pair_and_configures_cameras(self) -> None:
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(so_tad_dataset, "_download_clip") as download:
            samples = so_tad_dataset.prepare_so_tad_samples(directory, replay_only=True)
            self.assertEqual(download.call_count, 2)
            clips = {label: path for _, path, label in samples}
            self.assertEqual((clips[1].name, clips[0].name), ("167.mp4", "1109.mp4"))
            with patch("src.kafka_producer.ensure_directories"), \
                 patch("src.kafka_producer.load_cameras_config", return_value=DEFAULT_CAMERAS), \
                 patch("src.kafka_producer.save_cameras_config"):
                cameras = prepare_real_cctv_sources(
                    use_live_dot=False, replay_clips=(clips[1], clips[0]), replay_name="SO-TAD",
                )
        self.assertEqual(cameras[0]["location_name"], "SO-TAD test replay - Accident")
        self.assertEqual(cameras[2]["location_name"], "SO-TAD test replay - Normal")
        self.assertEqual([camera["source_type"] for camera in cameras], ["video", "demo", "video", "demo"])


class TestDemoVideoGeneratorOptional(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None,
        "OpenCV/NumPy not installed in local Python environment",
    )
    def test_generate_demo_cctv_videos(self) -> None:
        import cv2  # type: ignore
        from src.kafka_producer import generate_demo_cctv_videos

        with tempfile.TemporaryDirectory() as tmpdir:
            created = generate_demo_cctv_videos(tmpdir, duration_sec=2, fps=5.0)
            self.assertEqual(len(created), 4)
            cap = cv2.VideoCapture(str(created["cam01"]))
            ok, frame = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertIsNotNone(frame)


class TestNotebooksAndSourceSyntax(unittest.TestCase):
    def test_vlm_narrator_structured_fallback(self) -> None:
        narrator = BLIPIncidentNarrator(enabled=False)
        caption = narrator.describe_incident(
            frame_bgr=None,
            trigger_reason="abrupt decel(80%), motorbike fall",
            camera_id="CAM_GOV_01",
            location_name="Nga tu Hang Xanh",
        )
        self.assertIn("Nga tu Hang Xanh", caption)
        self.assertIn("abrupt decel", caption)

    def test_all_src_and_dag_python_files_parse_cleanly(self) -> None:
        for folder in (ROOT / "src", ROOT / "dags"):
            for py_file in sorted(folder.glob("*.py")):
                source = py_file.read_text(encoding="utf-8")
                ast.parse(source, filename=str(py_file))

    def test_generated_notebooks_valid_json_and_python_syntax(self) -> None:
        nb_paths = [
            ROOT / "notebooks" / "01_ColabPro_Train_CrashVerifier.ipynb",
            ROOT / "notebooks" / "02_ColabPro_BigData_Streaming_System.ipynb",
        ]
        for nb_path in nb_paths:
            self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(code_cells), 5)
            for idx, cell in enumerate(code_cells):
                raw = "".join(cell.get("source", []))
                # Strip IPython shell/magic lines starting with '!' or '%' before AST parse
                cleaned_lines = [
                    line
                    for line in raw.splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                cleaned = "\n".join(cleaned_lines)
                ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}")

    def test_pyspark_and_fastapi_no_future_annotations_pitfall(self) -> None:
        from src.spark_analytics_job import resolve_spark_kafka_package

        for rel in ("spark_embedded_vs_served.py", "served_ai_api.py"):
            txt = (ROOT / "src" / rel).read_text(encoding="utf-8")
            self.assertNotIn(
                "from __future__ import annotations",
                txt,
                f"{rel} must not use future annotations with nested decorated functions",
            )

        spark_job_txt = (ROOT / "src" / "spark_analytics_job.py").read_text(encoding="utf-8")
        self.assertNotIn("batch_df.rdd.isEmpty()", spark_job_txt)
        self.assertIn("batch_df.isEmpty()", spark_job_txt)

        pkg = resolve_spark_kafka_package()
        self.assertTrue(pkg.startswith("org.apache.spark:spark-sql-kafka-0-10_"))

        nb2_txt = (ROOT / "notebooks" / "02_ColabPro_BigData_Streaming_System.ipynb").read_text(encoding="utf-8")
        self.assertIn("importlib.invalidate_caches()", nb2_txt)
        self.assertIn("pkill", nb2_txt)

    def test_progressive_finetune_phase_schedule(self) -> None:
        from types import SimpleNamespace
        from src.crash_verifier import _configure_finetune_phase

        params = [
            ("stem.weight", SimpleNamespace(requires_grad=True)),
            ("layer1.weight", SimpleNamespace(requires_grad=True)),
            ("layer3.weight", SimpleNamespace(requires_grad=True)),
            ("layer4.weight", SimpleNamespace(requires_grad=True)),
            ("fc.1.weight", SimpleNamespace(requires_grad=True)),
        ]
        mock_model = SimpleNamespace(named_parameters=lambda: params)

        p1 = _configure_finetune_phase(mock_model, epoch=1, warmup_epochs=2)
        self.assertEqual(p1, "Phase1_HeadWarmup")
        self.assertFalse(params[0][1].requires_grad)
        self.assertFalse(params[2][1].requires_grad)
        self.assertTrue(params[4][1].requires_grad)

        p2a = _configure_finetune_phase(mock_model, epoch=3, warmup_epochs=2)
        self.assertEqual(p2a, "Phase2a_UnfreezeL3L4")
        self.assertFalse(params[0][1].requires_grad)
        self.assertTrue(params[2][1].requires_grad)
        self.assertTrue(params[3][1].requires_grad)
        self.assertTrue(params[4][1].requires_grad)

        p2b = _configure_finetune_phase(mock_model, epoch=5, warmup_epochs=2)
        self.assertEqual(p2b, "Phase2b_FullFineTune")
        self.assertTrue(all(p.requires_grad for _, p in params))


class TestEvaluationMetricsAndSplits(unittest.TestCase):
    def test_perfect_binary_metrics(self) -> None:
        y_true = [0, 0, 0, 0, 1, 1, 1, 1]
        y_prob = [0.05, 0.08, 0.12, 0.15, 0.88, 0.91, 0.94, 0.97]
        m = compute_binary_classification_metrics(y_true, y_prob, threshold=0.5, find_optimal_threshold=False)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["f1"], 1.0)
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertAlmostEqual(m["mcc"], 1.0)
        self.assertAlmostEqual(m["roc_auc"], 1.0)
        self.assertAlmostEqual(m["pr_auc"], 1.0)
        self.assertAlmostEqual(m["far"], 0.0)
        self.assertAlmostEqual(m["recall_at_far_5pct"], 1.0)
        self.assertLess(m["brier_score"], 0.05)
        self.assertLess(m["ece"], 0.15)

    def test_imbalanced_noisy_metrics_and_threshold_tuning(self) -> None:
        y_true = [0] * 18 + [1] * 4
        y_prob = [
            0.04, 0.07, 0.10, 0.12, 0.15, 0.18, 0.21, 0.25, 0.29,
            0.31, 0.34, 0.38, 0.42, 0.46, 0.48, 0.51, 0.55, 0.62,
            0.59, 0.74, 0.83, 0.92,
        ]
        m = compute_binary_classification_metrics(y_true, y_prob, find_optimal_threshold=True)
        self.assertGreaterEqual(m["optimal_f1_threshold"], 0.55)
        self.assertGreater(m["pr_auc"], 0.7)
        self.assertGreater(m["roc_auc"], 0.9)
        self.assertGreater(m["mcc"], 0.5)
        self.assertGreaterEqual(m["recall_at_far_10pct"], 0.75)
        self.assertGreater(len(m["roc_curve"]["fpr"]), 2)
        self.assertGreater(len(m["pr_curve"]["recall"]), 2)

    def test_temporal_ttd_and_tiou(self) -> None:
        seqs = [
            [0.05, 0.10, 0.12, 0.70, 0.85, 0.90, 0.82],  # onset at 3 -> confirmed at 4 (TTD=0.1s @10fps)
            [0.08, 0.09, 0.14, 0.11, 0.07, 0.12, 0.06],  # normal stream
        ]
        res = evaluate_temporal_ttd_simulation(seqs, [3, None], fps=10.0, threshold=0.5, min_hits=2)
        self.assertAlmostEqual(res["event_detection_rate"], 1.0)
        self.assertAlmostEqual(res["false_alarm_sequences_rate"], 0.0)
        self.assertAlmostEqual(res["mean_ttd_sec"], 0.1)
        self.assertGreater(res["mean_temporal_iou"], 0.9)

    def test_discover_cctv_splits_explicit_and_stratified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for split in ("train", "val", "test"):
                for cls in ("Accident", "Non Accident"):
                    d = root / split / cls
                    d.mkdir(parents=True, exist_ok=True)
                    for i in range(2):
                        (d / f"clip_{i}.mp4").write_bytes(b"00")
            splits = discover_cctv_splits(root, clip_len=16)
            self.assertEqual(len(splits["train"]), 4)
            self.assertEqual(len(splits["val"]), 4)
            self.assertEqual(len(splits["test"]), 4)

    def test_temperature_scaling_confidence_calibration_and_ci95(self) -> None:
        from src.crash_verifier import calibrate_confidence_score, fit_temperature_scaling

        # Overconfident logits should yield T* > 1.0 to improve calibration
        raw_logits = [[-6.0, 6.0], [-5.0, 5.0], [5.0, -5.0], [6.0, -6.0], [-4.0, 4.0], [4.0, -4.0]]
        y_true = [1, 0, 0, 0, 1, 1]
        t_opt = fit_temperature_scaling(raw_logits, y_true)
        self.assertGreater(t_opt, 1.0)
        self.assertAlmostEqual(calibrate_confidence_score(0.25, threshold=0.25), 0.5, places=3)
        self.assertGreater(calibrate_confidence_score(0.80, threshold=0.25), 0.9)

        m = compute_binary_classification_metrics(
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0.05, 0.12, 0.18, 0.40, 0.72, 0.85, 0.91, 0.96],
            threshold=0.5,
        )
        self.assertIn("mean_confidence", m)
        self.assertIn("mean_tp_confidence", m)
        self.assertIn("ci95_f1", m)
        self.assertEqual(len(m["ci95_f1"]), 2)
        self.assertGreater(len(m["calibration_curve"]["bin_confidence"]), 0)

    def test_forensic_incident_report_and_3keyframe_storyboard(self) -> None:
        import numpy as np  # type: ignore
        from src.vlm_narrator import build_forensic_incident_report, render_3keyframe_storyboard

        rep = build_forensic_incident_report(
            report_id="INC-TEST01",
            conclusion_code="ACCIDENT_DETECTED",
            involved_vehicles="Ô tô #7 ↔ Xe máy #21",
            collision_type="Va chạm vuông góc (T-Bone)",
            impact_time_s=6.06,
            yolo_conf_pct=90.5,
            kinematic_conf_pct=82.0,
            stage2_conf_pct=83.8,
            calibrated_conf_pct=87.4,
            min_distance_norm=0.096,
            max_iou=0.156,
            speed_drop_pct=76.0,
            heading_deflection_deg=64.0,
            box_deformation_pct=41.0,
            post_speed_retention_pct=22.0,
            storyboard_file="storyboard_001.jpg",
        )
        self.assertIn("Ô tô #7 ↔ Xe máy #21", rep["vietnamese_narrative"])
        self.assertIn("BIÊN BẢN PHÂN TÍCH HIỆN TRƯỜNG", rep["markdown_report"])
        self.assertEqual(rep["confidence_breakdown"]["confidence_tier"], "CAO")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_sb = Path(tmpdir) / "storyboard_001.jpg"
            fr = np.zeros((180, 320, 3), dtype=np.uint8)
            ok = render_3keyframe_storyboard(fr, fr, fr, roi_xyxy=[40, 40, 200, 150], out_path=out_sb)
            self.assertTrue(ok)
            self.assertTrue(out_sb.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
