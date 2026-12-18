"""Comprehensive unit & integration tests for the Real-Time CCTV Streaming Big Data Platform."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.streaming.embedded_ai import classify_camera_type_embedded, score_cctv_incident_embedded
from src.streaming.ollama_vlm_client import OllamaVLMClient
from src.streaming.postgres_store import IncidentStore
from src.streaming.schemas import (
    CCTVIncidentFact,
    extract_roi_zoom_crop,
    make_incident_id,
    mask_privacy_strips,
    normalize_collision_type,
    utc_iso_from_epoch,
)
from src.streaming.spark_cctv_job import VLMBackgroundQueue, process_incident_microbatch
from src.streaming.vlm_validator import build_deterministic_template_report, validate_vlm_text


class TestSchemasAndPrivacyHelpers(unittest.TestCase):
    def test_incident_fact_roundtrip_and_collision_normalization(self) -> None:
        inc_id = make_incident_id("CAM_CCTV_01", 1734200000.5)
        self.assertEqual(inc_id, "CCTV-CAM_CCTV_01-1734200000500")

        self.assertEqual(normalize_collision_type("Va chạm vuông góc (T-Bone)")[0], "t-bone")
        self.assertEqual(normalize_collision_type("Đấu đầu ngược chiều (Head-on)")[0], "head-on")
        self.assertEqual(normalize_collision_type("Tông đuôi / Cùng chiều (Rear-end)")[0], "rear-end")
        self.assertEqual(normalize_collision_type("Tạt đầu / Va chạm chéo hông (Sideswipe)")[0], "sideswipe")
        self.assertEqual(normalize_collision_type("Ngã xe máy / Mất lái")[0], "single")
        self.assertEqual(normalize_collision_type("")[0], "unknown")

        fact = CCTVIncidentFact(
            incident_id=inc_id,
            event_ts=utc_iso_from_epoch(1734200000.5),
            ingest_ms=1734200000500,
            camera_id="CAM_CCTV_01",
            location_name="Nga tu Hang Xanh",
            collision_type="t-bone",
            collision_type_vi="va chạm vuông góc (T-Bone)",
            involved_vehicles="Ô tô #1 ↔ Xe máy #2",
            involved_track_ids=[1, 2],
            bbox_roi=[100, 120, 220, 210],
            bbox_norm=[0.15, 0.33, 0.34, 0.58],
            roi_area_ratio=0.0475,
            kinematic_score=0.78,
            stage2_prob=0.84,
            calibrated_confidence=0.86,
            bg_global_flow_median=0.04,
            post_impact_state="stopped_both",
        )
        restored = CCTVIncidentFact.from_json(fact.to_json())
        self.assertEqual(restored.incident_id, fact.incident_id)
        self.assertEqual(restored.involved_track_ids, [1, 2])
        self.assertEqual(restored.collision_type, "t-bone")

    def test_privacy_mask_and_roi_zoom_crop(self) -> None:
        import numpy as np  # type: ignore

        frame = np.full((720, 1280, 3), 180, dtype=np.uint8)
        masked = mask_privacy_strips(frame, top_ratio=0.10, bottom_ratio=0.10, max_width=640)
        self.assertEqual(masked.shape[1], 640)
        self.assertEqual(masked.shape[0], 360)
        # Top and bottom 10% bands must be blacked out (0)
        self.assertEqual(int(masked[:30, :].max()), 0)
        self.assertEqual(int(masked[-30:, :].max()), 0)
        # Middle band remains intact
        self.assertGreater(int(masked[180, 320, 0]), 100)

        crop = extract_roi_zoom_crop(frame, [500, 300, 530, 325], pad_ratio=0.35, min_size=160)
        self.assertGreaterEqual(min(crop.shape[0], crop.shape[1]), 160)


class TestStaticMotionFilter(unittest.TestCase):
    def test_static_frames_skipped_and_moving_object_wakes_with_hold(self) -> None:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        from src.streaming.edge_cctv_ingestion import CCTVStaticMotionFilter

        mf = CCTVStaticMotionFilter(warmup_frames=3, energy_threshold=0.003, active_hold_sec=2.0)
        static_frame = np.full((360, 640, 3), 60, dtype=np.uint8)
        # Feed quiet static frames
        for i in range(6):
            res = mf.update(static_frame, timestamp=10.0 + i * 0.2)
        self.assertFalse(res["is_active"])
        self.assertLess(res["bg_global_flow_median"], 0.2)

        # Feed frames with a moving vehicle rectangle
        active_res = None
        for i in range(4):
            fr = static_frame.copy()
            x = 120 + i * 45
            cv2.rectangle(fr, (x, 150), (x + 70, 210), (230, 220, 40), -1)
            active_res = mf.update(fr, timestamp=12.0 + i * 0.2)
        assert active_res is not None
        self.assertTrue(active_res["is_active"])
        self.assertGreater(len(active_res["motion_rois"]), 0)

        # Immediately after vehicle stops, active_hold keeps Stage 1 awake
        hold_res = mf.update(static_frame, timestamp=13.0)
        self.assertTrue(hold_res["is_active"])
        self.assertEqual(hold_res["reason"], "active_hold")

        # After hold window expires, static scene is skipped again
        idle_res = mf.update(static_frame, timestamp=16.0)
        self.assertFalse(idle_res["is_active"])
        self.assertEqual(idle_res["reason"], "idle_skipped")


class TestEmbeddedAI(unittest.TestCase):
    def test_camera_router_and_incident_scoring_and_fallback(self) -> None:
        cam_cctv, p_cctv = classify_camera_type_embedded(bg_global_flow_median=0.05, roi_area_ratio=0.03, camera_type_hint="cctv")
        self.assertEqual(cam_cctv, "cctv")
        self.assertGreater(p_cctv, 0.85)

        cam_dash, p_dash = classify_camera_type_embedded(bg_global_flow_median=2.5, roi_area_ratio=0.35, camera_type_hint="dashcam")
        self.assertEqual(cam_dash, "dashcam")
        self.assertLess(p_dash, 0.2)

        # High-risk incident with tiny ROI triggers severe + needs_review
        emb = score_cctv_incident_embedded(
            {
                "camera_type": "cctv",
                "bg_global_flow_median": 0.05,
                "roi_area_ratio": 0.005,
                "stage2_prob": 0.86,
                "kinematic_score": 0.80,
                "collision_type": "t-bone",
                "post_impact_state": "stopped_both",
                "evidence_frames": {"pre_m1s": "a.jpg", "impact_0s": "b.jpg", "post_p1s": "c.jpg"},
            },
            enabled=True,
        )
        self.assertEqual(emb["embedded_ai_mode"], "embedded_udf")
        self.assertEqual(emb["severity"], "nặng")
        self.assertTrue(emb["needs_review"])
        self.assertTrue(any("rất nhỏ" in r for r in emb["review_reasons"]))
        self.assertGreaterEqual(len(emb["action_recommendations"]), 2)

        # EMBEDDED_AI=0 graceful fallback
        fb = score_cctv_incident_embedded({"camera_type": "cctv", "collision_type": "rear-end"}, enabled=False)
        self.assertEqual(fb["embedded_ai_mode"], "fallback_default")
        self.assertTrue(fb["needs_review"])


class TestVLMValidatorAndOllamaClient(unittest.TestCase):
    def setUp(self) -> None:
        self.facts = {
            "incident_id": "CCTV-CAM01-1000",
            "camera_id": "CAM_CCTV_01",
            "location_name": "Nga tu Hang Xanh",
            "camera_type": "cctv",
            "collision_type": "t-bone",
            "collision_type_vi": "va chạm vuông góc (T-Bone)",
            "involved_vehicles": "Ô tô #1 ↔ Xe máy #2",
            "severity": "nặng",
            "impact_time_s": 7.2,
            "post_impact_state": "stopped_both",
            "needs_review": False,
        }

    def test_validator_catches_all_forbidden_claims_and_accepts_clean_text(self) -> None:
        clean = (
            "Camera cố định tại Nga tu Hang Xanh ghi nhận một tình huống va chạm vuông góc giữa ô tô và xe máy. "
            "Sau điểm tiếp xúc, cả hai phương tiện đều giảm tốc rõ rệt và dừng lại trong khung hình."
        )
        res_ok = validate_vlm_text(clean, self.facts)
        self.assertTrue(res_ok.ok)
        self.assertEqual(res_ok.violations, [])

        bad = (
            "Xe ô tô biển số 51F-123.45 chạy với tốc độ 70 km/h do vượt đèn đỏ và là lỗi của tài xế. "
            "Vụ va chạm khiến người đi xe máy bị thương nặng. "
            "Camera hành trình phía trước xe quay ghi lại rõ diễn biến. "
            "Cả hai phương tiện dừng lại ngay giữa giao lộ sau va chạm."
        )
        res_bad = validate_vlm_text(bad, self.facts)
        self.assertFalse(res_bad.ok)
        self.assertIn("forbidden_license_plate", res_bad.violations)
        self.assertIn("forbidden_numeric_speed", res_bad.violations)
        self.assertIn("forbidden_fault_claim", res_bad.violations)
        self.assertIn("forbidden_casualty_claim", res_bad.violations)
        self.assertIn("camera_type_contradiction_dashcam_on_cctv", res_bad.violations)
        self.assertIn("dừng lại ngay giữa giao lộ", res_bad.clean_text)

        tmpl = build_deterministic_template_report(self.facts)
        self.assertIn("Nga tu Hang Xanh", tmpl)
        self.assertTrue(validate_vlm_text(tmpl, self.facts).ok)

    def test_ollama_client_happy_retry_strip_and_network_fallback(self) -> None:
        client = OllamaVLMClient(base_url="http://localhost:11434", model="qwen3-vl:8b", mode="ollama")

        # 1) Happy path on 1st try
        good_resp = "Camera cố định ghi nhận va chạm vuông góc giữa ô tô và xe máy, sau đó phương tiện dừng lại."
        with patch.object(client, "_call_ollama_chat", return_value=good_resp):
            out = client.generate_validated_report(self.facts)
        self.assertEqual(out["vlm_source"], "vlm")
        self.assertEqual(out["retries"], 0)

        # 2) Violation on 1st try -> retry succeeds on 2nd try
        bad_resp = "Xe biển số 51A-999.99 chạy 80 km/h gây tai nạn."
        with patch.object(client, "_call_ollama_chat", side_effect=[bad_resp, good_resp]) as mocked:
            out2 = client.generate_validated_report(self.facts)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(out2["vlm_source"], "vlm")
        self.assertEqual(out2["retries"], 1)

        # 3) Persistent violation -> deterministic template fallback
        with patch.object(client, "_call_ollama_chat", side_effect=[bad_resp, bad_resp]):
            out3 = client.generate_validated_report(self.facts)
        self.assertEqual(out3["vlm_source"], "template(ValidationFailed)")
        self.assertIn("Nga tu Hang Xanh", out3["description"])

        # 4) URLError -> template(URLError) fallback
        with patch.object(client, "_call_ollama_chat", side_effect=urllib.error.URLError("connection refused")):
            out4 = client.generate_validated_report(self.facts)
        self.assertEqual(out4["vlm_source"], "template(URLError)")
        self.assertIn("Nga tu Hang Xanh", out4["description"])


class TestStoreMicrobatchAndDAGs(unittest.TestCase):
    def test_idempotent_store_and_two_stage_microbatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "incidents.db"
            store = IncidentStore(sqlite_path=db_path)
            store.ensure_schema()

            fact = CCTVIncidentFact(
                incident_id="CCTV-CAM01-1734200000000",
                event_ts="2026-12-15T10:00:00.000Z",
                ingest_ms=1734200000000,
                camera_id="CAM01",
                location_name="Nga tu Hang Xanh",
                collision_type="t-bone",
                collision_type_vi="va chạm vuông góc (T-Bone)",
                involved_vehicles="Ô tô #1 ↔ Xe máy #2",
                roi_area_ratio=0.03,
                kinematic_score=0.75,
                stage2_prob=0.82,
                post_impact_state="stopped_both",
            ).to_dict()

            vlm_client = OllamaVLMClient(mode="mock")
            q = VLMBackgroundQueue(store=store, vlm_client=vlm_client, max_workers=1)
            try:
                res = process_incident_microbatch([fact], store=store, vlm_queue=q, batch_id=1)
                self.assertEqual(res["processed"], 1)
                q.wait_all(timeout=10.0)
            finally:
                q.shutdown(wait=True)

            rep = store.get_report(fact["incident_id"])
            assert rep is not None
            self.assertEqual(rep["stage"], "final")
            self.assertEqual(rep["vlm_source"], "vlm")
            self.assertGreater(len(rep["vlm_description"]), 20)

            # Replaying same incident_id must NOT duplicate rows and must NOT clobber stage='final'
            embedded = score_cctv_incident_embedded(fact)
            store.upsert_alert(fact, embedded)
            all_rows = store.list_reports(limit=10)
            self.assertEqual(len(all_rows), 1)
            self.assertEqual(all_rows[0]["stage"], "final")
            self.assertEqual(all_rows[0]["vlm_source"], "vlm")

            # Window stats upsert + latency summary + Airflow DAG tasks
            store.upsert_window_stat(
                {
                    "window_start": "2026-12-15T10:00:00Z",
                    "window_end": "2026-12-15T10:05:00Z",
                    "camera_id": "CAM01",
                    "location_name": "Nga tu Hang Xanh",
                    "incident_count": 1,
                    "severe_count": 1,
                    "review_count": 0,
                    "avg_stage2_prob": 0.82,
                    "avg_roi_area_ratio": 0.03,
                }
            )
            self.assertEqual(len(store.list_window_stats()), 1)
            lat = store.compute_latency_summary()
            self.assertEqual(lat["total_reports"], 1)
            self.assertEqual(lat["vlm_count"], 1)

            from dags.cctv_incident_pipeline import task_compute_daily_metrics, task_export_silver_and_gold

            lake_dir = Path(tmpdir) / "lake"
            m_res = task_compute_daily_metrics(sqlite_path=db_path, local_lake_dir=lake_dir, dt_str="2026-12-15")
            self.assertTrue(Path(m_res["review_csv"]).is_file())

            l_res = task_export_silver_and_gold(
                sqlite_path=db_path, local_lake_dir=lake_dir, webhdfs_url="", dt_str="2026-12-15"
            )
            self.assertEqual(l_res["silver"]["count"], 1)
            self.assertTrue(Path(l_res["silver"]["local_path"]).is_file())
            self.assertEqual(l_res["gold"]["rows"], 1)
            self.assertTrue(Path(l_res["gold"]["gold_path"]).is_file())


class TestEdgeIngestionDryRunAndSyntax(unittest.TestCase):
    def test_edge_ingestion_dry_run_emits_fact_and_masked_evidence(self) -> None:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        from types import SimpleNamespace
        from unittest.mock import Mock
        from src.streaming.edge_cctv_ingestion import EdgeCCTVIngestionWorker

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ev_dir = tmp / "evidence"
            jsonl_path = tmp / "incidents.jsonl"
            worker = EdgeCCTVIngestionWorker(
                evidence_dir=ev_dir,
                dry_run=True,
                output_jsonl=jsonl_path,
                enable_motion_gate=True,
                target_fps=10.0,
            )
            worker.verifier = SimpleNamespace(
                mode="r2plus1d_trained",
                num_frames=8,
                alert_threshold=0.58,
                verify=Mock(return_value={"verifier_prob": 0.88, "crash_probability": 0.88}),
            )

            static_frame = np.full((360, 640, 3), 55, dtype=np.uint8)
            emitted = []
            step_idx = 0

            # 1) 6 quiet static frames -> Stage-0 motion gate skips them
            for _ in range(6):
                emitted.extend(
                    worker.process_frame(
                        camera_id="CAM_TEST_01",
                        location_name="Nga tu Test",
                        source_uri="rtsp://test/cam1",
                        source_type="video",
                        frame_bgr=static_frame,
                        frame_epoch_s=1000.0 + step_idx * 0.1,
                        impact_time_s=step_idx * 0.1,
                        fps_source=10.0,
                    )
                )
                step_idx += 1
            self.assertGreaterEqual(worker.stats["frames_skipped_motion"], 4)

            # 2) Converging car + falling motorcycle sequence with motion rectangles
            det_seq = []
            for k in range(8):
                car_x = 160.0 + k * 20.0
                moto_y = 40.0 + k * 20.0
                det_seq.append(
                    [
                        {"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": [car_x, 170.0, car_x + 56.0, 204.0]},
                        {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": [300.0, moto_y, 318.0, moto_y + 36.0]},
                    ]
                )
            # Post-impact abrupt stop + fallen motorcycle for 4 frames (triggers hysteresis min_hits=2)
            for _ in range(4):
                det_seq.append(
                    [
                        {"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": [282.0, 170.0, 338.0, 204.0]},
                        {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": [310.0, 182.0, 354.0, 198.0]},
                    ]
                )
            # 12 post-impact frames so +1.0s post evidence flushes cleanly
            for _ in range(12):
                det_seq.append(
                    [
                        {"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": [282.0, 170.0, 338.0, 204.0]},
                        {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": [310.0, 182.0, 354.0, 198.0]},
                    ]
                )

            with patch.object(worker, "_detect_and_track", side_effect=det_seq):
                for k, dets in enumerate(det_seq):
                    fr = static_frame.copy()
                    for d in dets:
                        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
                        cv2.rectangle(fr, (x1, y1), (x2, y2), (50, 180, 240), -1)
                    emitted.extend(
                        worker.process_frame(
                            camera_id="CAM_TEST_01",
                            location_name="Nga tu Test",
                            source_uri="rtsp://test/cam1",
                            source_type="video",
                            frame_bgr=fr,
                            frame_epoch_s=1000.0 + step_idx * 0.1,
                            impact_time_s=step_idx * 0.1,
                            fps_source=10.0,
                        )
                    )
                    step_idx += 1

            self.assertGreaterEqual(len(emitted), 1)
            self.assertTrue(jsonl_path.is_file())
            first = emitted[0]
            self.assertTrue(first.privacy_masked)
            restored = CCTVIncidentFact.from_json(jsonl_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(restored.incident_id, first.incident_id)
            for key in ("pre_m1s", "impact_0s", "post_p1s", "roi_crop", "storyboard"):
                self.assertTrue(Path(first.evidence_frames[key]).is_file(), f"Missing evidence frame: {key}")

    def test_all_streaming_python_files_parse_cleanly_and_no_spark_annotations_pitfall(self) -> None:
        streaming_dir = ROOT / "src" / "streaming"
        py_files = sorted(streaming_dir.glob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)
        for p in py_files:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

        for name in ("spark_cctv_job.py", "batch_lake_stats.py"):
            txt = (streaming_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("from __future__ import annotations", txt)
            self.assertNotIn(".rdd.isEmpty()", txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
