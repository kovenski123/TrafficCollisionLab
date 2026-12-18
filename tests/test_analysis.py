import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from analysis import CandidateFinder, EvidenceClipBuffer, UploadedVideoVerifier, _iou, _rank_candidates, _refine_pair_contact
from app import app


def vehicle(ident, x, y=100):
    return {"id": ident, "box": (x - 20, y - 30, x + 20, y),
            "foot": (x, y), "height": 30}


class CandidateTests(unittest.TestCase):
    def test_overlap_is_not_proof_of_collision(self):
        finder = CandidateFinder(fps=10)
        incidents = []
        for frame in range(12):
            incidents.extend(finder.examine([vehicle(1, 100), vehicle(2, 115)], frame))
        self.assertGreater(_iou(vehicle(1, 100)["box"], vehicle(2, 115)["box"]), 0)
        self.assertEqual(incidents, [])

    def test_approach_only_creates_review_candidate(self):
        finder = CandidateFinder(fps=10)
        incidents = []
        for frame in range(16):
            incidents.extend(finder.examine([vehicle(1, 100), vehicle(2, 205 - frame * 7)], frame))
        self.assertTrue(incidents)
        self.assertIn("không phải kết luận tai nạn", incidents[0]["status"])

    def test_trajectory_window_is_bounded_to_one_second(self):
        finder = CandidateFinder(fps=30, window_seconds=1.0)
        for frame in range(60):  # 2.0 seconds at 30 FPS
            finder.examine([vehicle(1, 50 + frame * 3)], frame)
        trail = finder.get_trail(1)
        self.assertLessEqual(len(trail), 32)
        self.assertGreaterEqual(len(trail), 28)

    def test_parallel_lane_overtaking_does_not_false_alarm(self):
        finder = CandidateFinder(fps=10, window_seconds=1.0)
        incidents = []
        for frame in range(20):
            # Car 1 cruising steadily, Car 2 overtaking steadily in adjacent lane (same direction, no shock)
            v1 = vehicle(1, 100 + frame * 8, y=100)
            v2 = vehicle(2, 70 + frame * 11, y=112)
            incidents.extend(finder.examine([v1, v2], frame))
        self.assertEqual(incidents, [])

    def test_abrupt_heading_deflection_within_one_second_triggers_candidate(self):
        finder = CandidateFinder(fps=10, window_seconds=1.0)
        incidents = []
        for frame in range(12):
            v1 = vehicle(1, 160, y=100)
            if frame < 6:
                v2 = vehicle(2, 100 + frame * 10, y=100)
            else:
                # Sharp 90-degree deflection right next to vehicle 1
                v2 = vehicle(2, 155, y=100 + (frame - 5) * 8)
            incidents.extend(finder.examine([v1, v2], frame))
        self.assertTrue(incidents)

    def test_evidence_clip_buffer_slices_pre_and_post_window(self):
        buf = EvidenceClipBuffer(fps=10, pre_seconds=2.5, post_seconds=2.5)
        for f in range(80):  # 8.0 seconds
            buf.append(f / 10.0, f"frame_{f}")
        seg = buf.slice_window(3.0, 7.5)
        self.assertGreaterEqual(len(seg), 44)
        self.assertEqual(seg[0], "frame_30")

    def test_local_web_ui(self):
        client = app.test_client()
        self.assertEqual(client.get("/").status_code, 200)
        self.assertEqual(client.post("/api/start", data={"source": "upload"}).status_code, 400)

    def test_candidate_includes_vietnamese_vehicle_names_and_mechanism(self):
        finder = CandidateFinder(fps=10, window_seconds=1.0)
        incidents = []
        for frame in range(12):
            v1 = {**vehicle(1, 160, y=100), "cls": "car", "conf": 0.92}
            if frame < 6:
                v2 = {**vehicle(2, 100 + frame * 10, y=100), "cls": "motorcycle", "conf": 0.88}
            else:
                v2 = {**vehicle(2, 155, y=100 + (frame - 5) * 8), "cls": "motorcycle", "conf": 0.86}
            incidents.extend(finder.examine([v1, v2], frame, frame_shape=(360, 640)))
        self.assertTrue(incidents)
        self.assertIn("Ô tô #1", incidents[0]["pair_label"])
        self.assertIn("Xe máy #2", incidents[0]["pair_label"])
        self.assertTrue(incidents[0]["collision_type"])
        self.assertEqual(len(incidents[0]["union_roi"]), 4)

    def test_post_impact_reports_a_stop_without_confirming_contact(self):
        from analysis import evaluate_post_impact_kinematics

        # Mild side graze: both vehicles keep moving steadily after t=3.0s
        tf_mild = {1: {}, 2: {}}
        for f in range(50):
            ts = f / 10.0
            tf_mild[1][f] = (ts, 100, 100, 140, 130, 0.2 + ts * 0.05, 0.4, 80.0)
            tf_mild[2][f] = (ts, 105, 110, 145, 140, 0.2 + ts * 0.05, 0.42, 78.0)
        cand_mild = {"time_s": 3.0, "vehicle_a": 1, "vehicle_b": 2, "iou": 0.08, "has_strong_impulse": False}
        res_mild = evaluate_post_impact_kinematics(cand_mild, tf_mild, fps=10.0)
        self.assertEqual(res_mild["interaction_level"], "MINOR_CONTACT")
        self.assertFalse(res_mild["is_high_impulse"])

        # High-impulse crash: vehicle 2 stalls abruptly after t=3.0s
        tf_crash = {1: {}, 2: {}}
        for f in range(50):
            ts = f / 10.0
            v2_spd = 85.0 if ts < 3.0 else 4.0
            tf_crash[1][f] = (ts, 100, 100, 140, 130, 0.4, 0.4, 10.0)
            tf_crash[2][f] = (ts, 105, 100, 145, 130, 0.2 + min(ts, 3.0) * 0.06, 0.4, v2_spd)
        cand_crash = {"time_s": 3.0, "vehicle_a": 1, "vehicle_b": 2, "iou": 0.28, "has_strong_impulse": True}
        res_crash = evaluate_post_impact_kinematics(cand_crash, tf_crash, fps=10.0)
        self.assertFalse(res_crash["is_high_impulse"])
        self.assertTrue(res_crash["post_stall"])

    def test_active_learning_feedback_endpoint(self):
        from app import JOBS

        JOBS["testjobfb"] = {
            "id": "testjobfb", "status": "done", "label": "sample.mp4",
            "verdict": {"code": "ACCIDENT_DETECTED", "involved_vehicles": "Ô tô #1 ↔ Xe máy #2", "impact_time_s": 5.2, "confidence_pct": 88.5},
        }
        client = app.test_client()
        with TemporaryDirectory() as folder, patch("app.RUNS", Path(folder)):
            resp = client.post("/api/jobs/testjobfb/feedback", json={"label": "true_accident", "note": "verified"})
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["saved_count"], 1)
        JOBS.pop("testjobfb", None)

    def test_overtaking_with_occlusion_jitter_is_not_accident(self):
        from analysis import evaluate_post_impact_kinematics

        # Car 2 overtakes Car 1 in adjacent lane with temporary occlusion flicker at t=3.0s,
        # then both keep cruising smoothly and separate cleanly.
        tf = {1: {}, 2: {}}
        for f in range(55):
            ts = f / 10.0
            x1 = 100 + ts * 60.0
            x2 = 60 + ts * 90.0
            tf[1][f] = (ts, x1 - 20, 100, x1 + 20, 130, x1 / 960.0, 115 / 540.0, 60.0)
            tf[2][f] = (ts, x2 - 20, 116, x2 + 20, 146, x2 / 960.0, 131 / 540.0, 90.0)
        cand = {
            "time_s": 3.0, "vehicle_a": 1, "vehicle_b": 2,
            "iou": 0.14, "has_strong_impulse": True,
            "pre_cos_dir": 0.99, "closing_in_vehicle_heights": 0.25,
        }
        res = evaluate_post_impact_kinematics(cand, tf, fps=10.0)
        self.assertFalse(res["is_high_impulse"])
        self.assertTrue(res["is_clean_overtake"])
        self.assertEqual(res["interaction_level"], "MINOR_CONTACT")

    def test_distant_horizon_specks_do_not_false_alarm(self):
        finder = CandidateFinder(fps=25, window_seconds=1.0)
        incidents = []
        for frame in range(25):
            # Two tiny 10px-tall cars at the horizon wobbling by 1-2px on a 540p frame
            dx = 1 if frame % 2 == 0 else -1
            v1 = {"id": 1, "box": (370 + dx, 255, 381 + dx, 265), "foot": (375 + dx, 265), "height": 10.0}
            v2 = {"id": 2, "box": (374 - dx, 256, 385 - dx, 266), "foot": (379 - dx, 266), "height": 10.0}
            incidents.extend(finder.examine([v1, v2], frame, frame_shape=(540, 960)))
        self.assertEqual(incidents, [])

    def test_v3_duplicate_track_id_suppression(self):
        from src.collision_v3 import TrackingSanitizer

        san = TrackingSanitizer(duplicate_iou_thresh=0.72)
        # Track #167 observed for 6 frames, then duplicate #175 appears with IoU ~ 0.93
        for f in range(6):
            san.update_track(167, f * 0.04, (200, 200, 300, 260), (540, 960))
        dets = [
            {"id": 167, "box": (200, 200, 300, 260), "conf": 0.85},
            {"id": 175, "box": (202, 201, 301, 261), "conf": 0.82},
            {"id": 200, "box": (420, 220, 490, 270), "conf": 0.90},
        ]
        cleaned = san.suppress_duplicate_tracks(dets)
        kept_ids = [d["id"] for d in cleaned]
        self.assertEqual(len(cleaned), 2)
        self.assertIn(167, kept_ids)
        self.assertNotIn(175, kept_ids)

    def test_established_vehicles_are_not_merged_at_contact(self):
        finder = CandidateFinder(fps=25)
        for i in range(6):
            finder.examine([vehicle(1, 100), vehicle(2, 180 - i * 4)], i)
        overlapping = [vehicle(1, 110), vehicle(2, 112), vehicle(3, 111)]
        self.assertEqual({obj["id"] for obj in finder.sanitizer.suppress_duplicate_tracks(overlapping)}, {1, 2})

    def test_v3_container_overtake_high_overlap_vetoed_when_continuing_normally(self):
        from src.collision_v3 import evaluate_post_impact_v3

        # Reproduces container #256 vs car #282 overtake: high 2D overlap (IoU=0.35) & 62% box deform,
        # yet both vehicles continue driving smoothly in their lanes afterwards -> MUST be vetoed!
        tf = {256: {}, 282: {}}
        for f in range(90):  # 9.0 seconds at 10 fps
            ts = f / 10.0
            x_truck = 120.0 + ts * 55.0
            x_car = 80.0 + ts * 82.0
            tf[256][f] = (ts, x_truck - 40, 140, x_truck + 40, 200, x_truck / 960.0, 170 / 540.0, 55.0)
            tf[282][f] = (ts, x_car - 22, 162, x_car + 22, 208, x_car / 960.0, 185 / 540.0, 82.0)
        cand = {
            "time_s": 3.0, "vehicle_a": 256, "vehicle_b": 282,
            "iou": 0.35, "has_strong_impulse": True, "box_deformation_pct": 62.8,
            "pre_cos_dir": 0.99, "closing_in_vehicle_heights": 0.30,
        }
        res = evaluate_post_impact_v3(cand, tf, fps=10.0)
        self.assertTrue(res["continued_normally"])
        self.assertFalse(res["is_high_impulse"])
        self.assertEqual(res["event_state"], "NORMAL")

    def test_delayed_stop_is_supporting_evidence(self):
        from src.collision_v3 import evaluate_post_impact_v3

        # Car 2 gets struck at t=2.5s, rolls/coasts for ~1.0s, then stops completely in [3.8s .. 5.2s]
        tf = {1: {}, 2: {}}
        for f in range(60):  # 6.0s at 10 fps
            ts = f / 10.0
            x1 = 150.0 + ts * 45.0
            if ts <= 2.5:
                spd2 = 80.0
                x2 = 100.0 + ts * 80.0
            elif ts <= 3.6:
                spd2 = 52.0
                x2 = 300.0 + (ts - 2.5) * 52.0
            else:
                spd2 = 3.0
                x2 = 357.2
            tf[1][f] = (ts, x1 - 20, 180, x1 + 20, 210, x1 / 960.0, 195 / 540.0, 45.0)
            tf[2][f] = (ts, x2 - 20, 182, x2 + 20, 212, x2 / 960.0, 197 / 540.0, spd2)
        cand = {"time_s": 2.5, "vehicle_a": 1, "vehicle_b": 2, "iou": 0.18, "pre_cos_dir": 0.2}
        res = evaluate_post_impact_v3(cand, tf, fps=10.0)
        self.assertTrue(res["post_roll_then_stop"])
        self.assertFalse(res["is_high_impulse"])
        self.assertEqual(res["event_state"], "CONTACT_SUSPECTED")

    def test_stops_are_observed_per_track_and_slow_creep_is_not_a_long_stop(self):
        from src.collision_v3 import evaluate_post_impact_v3

        tracks = {1: {}, 2: {}}
        for frame in range(90):
            ts = frame / 10.0
            x = 80 + min(ts, 1.8) * 64 + min(2.4, max(0, ts - 1.8)) * 13
            x += 0.15 * (-1) ** frame
            tracks[1][frame] = (ts, x - 20, 160, x + 20, 195, x / 640, 0.4,
                                64 if ts < 1.8 else 13 if ts < 4.2 else 3)
            if ts <= 1.7 or frame in {22, 29, 36, 43}:
                tracks[2][frame] = (ts, 200, 160, 240, 195, 0.34, 0.4, 45 if ts <= 1.7 else 0)
        event = {"time_s": 1.8, "vehicle_a": 1, "vehicle_b": 2}
        result = evaluate_post_impact_v3(event, tracks, fps=10, frame_shape=(480, 640), observed_until=8.9)
        self.assertEqual(result["post_stopped_ids"], [1])
        self.assertEqual(result["post_tracks"][1]["state"], "rolled_then_stopped")
        self.assertGreaterEqual(result["post_tracks"][1]["stop_start_s"], 4.0)
        self.assertIsNone(result["post_tracks"][2]["stop_start_s"])

    def test_sustained_deflection_supports_an_existing_contact_hypothesis(self):
        from src.collision_v3 import evaluate_post_impact_v3

        # Car 6 travels down-left before t=3.0s, gets violently whipped upwards then downwards at impact
        tf = {6: {}, 14: {}}
        pts6 = []
        x, y = 400.0, 180.0
        for f in range(55):
            ts = f / 10.0
            if ts < 3.0:
                x -= 8.0
                y += 6.0
                spd = 100.0
            elif ts < 3.25:
                x -= 4.0
                y -= 14.0  # knocked backwards/upwards (> 90 deg whip!)
                spd = 260.0
            else:
                x -= 8.0
                y += 18.0  # whipped back down onto shoulder
                spd = 240.0
            tf[6][f] = (ts, x - 35, y - 50, x + 35, y, x / 960.0, (y - 25) / 540.0, spd)
            x14 = 100.0 + ts * 140.0
            tf[14][f] = (ts, x14 - 35, 220, x14 + 35, 270, x14 / 960.0, 245 / 540.0, 140.0)
        cand = {"time_s": 3.0, "vehicle_a": 6, "vehicle_b": 14, "iou": 0.16, "pre_cos_dir": -0.6,
                "contact_evidence": True}
        res = evaluate_post_impact_v3(cand, tf, fps=10.0)
        self.assertTrue(res["post_violent_oscillation"])
        self.assertTrue(res["is_high_impulse"])
        self.assertEqual(res["event_state"], "CONTACT_SUSPECTED")

    def test_v3_dcpa_tcpa_and_contact_zones(self):
        from src.collision_v3 import classify_contact_zone, compute_dcpa_tcpa

        # Parallel fast overtake with 1.8-unit lateral lane gap -> DCPA stays >= 1.8 (safe!)
        cpa_pass = compute_dcpa_tcpa((0.0, 0.0), (5.0, 0.0), (-3.0, 1.8), (8.0, 0.0), combined_radius=1.0)
        self.assertGreaterEqual(cpa_pass["dcpa_norm"], 1.7)

        # Direct rear-end convergence -> DCPA ~ 0, TCPA ~ 1.0s
        cpa_rear = compute_dcpa_tcpa((3.0, 0.0), (5.0, 0.0), (0.0, 0.0), (8.0, 0.0), combined_radius=1.0)
        self.assertLess(cpa_rear["dcpa_norm"], 0.1)
        self.assertAlmostEqual(cpa_rear["tcpa_sec"], 1.0, places=2)

        # Contact zone classification
        cz_rear = classify_contact_zone((0.0, 0.0), (8.0, 0.0), (3.0, 0.0), (5.0, 0.0))
        self.assertEqual(cz_rear["contact_zone"], "FRONT → REAR")
        cz_head = classify_contact_zone((0.0, 0.0), (8.0, 0.0), (5.0, 0.0), (-8.0, 0.0))
        self.assertEqual(cz_head["contact_zone"], "FRONT → FRONT")
        cz_tbone = classify_contact_zone((0.0, 0.0), (8.0, 0.0), (3.0, 0.0), (0.0, 8.0))
        self.assertIn("FRONT", cz_tbone["contact_zone"])
        self.assertTrue("LEFT" in cz_tbone["contact_zone"] or "RIGHT" in cz_tbone["contact_zone"])

    def test_loss_of_track_inside_frame_does_not_confirm_accident(self):
        from src.collision_v3 import evaluate_post_impact_v3

        # Reproduces 19.mp4: 40-ton dump truck #3 crushes sedan #1 mid-intersection at t=3.20s.
        # Truck keeps rolling left; sedan vanishes deep inside frame (x=200..252, y=125..177 in 640x480).
        tf = {1: {}, 3: {}}
        for f in range(105):
            ts = f / 25.0
            if f <= 80:
                tf[1][f] = (ts, 200.0, 125.0, 252.0, 177.0, 226.0 / 640.0, 151.0 / 480.0, 26.0)
            tx = 540.0 - max(0, f - 55) * 11.0
            if f >= 55:
                tf[3][f] = (ts, tx - 100.0, 55.0, tx + 100.0, 185.0, tx / 640.0, 120.0 / 480.0, 275.0)
        cand = {
            "time_s": 3.20, "vehicle_a": 1, "vehicle_b": 3,
            "iou": 0.022, "pre_cos_dir": -0.35, "closing_in_vehicle_heights": 2.1,
        }
        res = evaluate_post_impact_v3(cand, tf, fps=25.0, frame_shape=(480, 640))
        self.assertTrue(res["vanished_mid_frame"])
        self.assertFalse(res["is_high_impulse"])
        self.assertEqual(res["event_state"], "UNCERTAIN")


class UploadedVideoVerificationTests(unittest.TestCase):
    def test_refines_early_proposal_using_sustained_overlap_of_the_same_pair(self):
        fps = 10
        frames = {1: {}, 2: {}, 3: {}}
        for f in range(14):
            for tid, x in ((1, 140), (2, min(136, 50 + f * 10)), (3, 140 if f == 7 else 210)):
                frames[tid][f] = (f / fps, x - 20, 80, x + 20, 120, x / 640, 0.2, 0)
        proposal = {"frame": 0, "time_s": 0.0, "vehicle_a": 1, "vehicle_b": 2,
                    "impact_geometry": False, "closing_in_vehicle_heights": 0.4}
        contact = _refine_pair_contact(proposal, frames, fps, (480, 640))
        self.assertIsNotNone(contact)
        self.assertEqual(contact["proposal_time_s"], 0.0)
        self.assertGreaterEqual(contact["frame"], 6)
        self.assertLessEqual(contact["frame"], 9)
        self.assertTrue(contact["tight_contact_sequence"])
        self.assertIsNone(_refine_pair_contact({**proposal, "vehicle_b": 3}, frames, fps, (480, 640)))

    def test_refined_window_uses_new_contact_time_and_deduplicates_at_eof(self):
        verifier = Mock(num_frames=16)
        verifier.verify.return_value = {"verifier_prob": 0.93}
        adapter = UploadedVideoVerifier(SimpleNamespace(verifier=verifier, threshold=0.3), 1.25)
        cap = Mock()
        cap.read.return_value = (True, np.zeros((16, 16, 3), dtype=np.uint8))
        event = {"frame": 41, "time_s": 1.64, "proposal_time_s": 0.8,
                 "stage2_roi": [1, 1, 14, 14], "kinematic_score": 0.5,
                 "visual_windows": [{"prob": 0.05}]}
        adapter.rescore_pair(cap, event, fps=25, size=(16, 16), last_frame=43)
        self.assertEqual(len(event["visual_windows"]), 1)
        self.assertEqual(event["visual_windows"][0]["end_s"], 43 / 25)
        self.assertGreater(event["visual_windows"][0]["prob"], 0.9)
        self.assertEqual(verifier.verify.call_args.kwargs["roi_xyxy"], event["stage2_roi"])

    def test_ranks_all_candidates_by_own_visual_evidence(self):
        common = {
            "contact_evidence": True, "impact_geometry": True, "is_clean_overtake": False, "has_strong_impulse": True,
            "is_high_impulse": False, "post_stall": False, "heading_deflection_deg": 55.0,
        }
        wrong_pair = {**common, "kinematic_score": 0.95, "visual_windows": [{"prob": 0.06}, {"prob": 0.10}]}
        right_pair = {**common, "kinematic_score": 0.60, "visual_windows": [{"prob": 0.72}, {"prob": 0.65}]}
        self.assertIs(_rank_candidates([wrong_pair, right_pair], 0.30), right_pair)
        self.assertFalse(wrong_pair["confirmed"])
        self.assertTrue(right_pair["confirmed"])

    def test_stop_alone_cannot_confirm_an_accident(self):
        event = {"contact_evidence": False, "impact_geometry": False, "is_clean_overtake": False, "post_stall": True,
                 "has_strong_impulse": True, "is_high_impulse": False,
                 "kinematic_score": 0.8, "visual_windows": [{"prob": 0.98}, {"prob": 0.96}]}
        self.assertIsNone(_rank_candidates([event], 0.30))
        self.assertFalse(event["confirmed"])

    def test_observed_pair_stops_and_contact_outrank_unrelated_high_cnn_score(self):
        common = {"is_clean_overtake": False, "has_strong_impulse": True, "is_high_impulse": False,
                  "contact_evidence": False, "impact_geometry": False, "post_stall": True,
                  "heading_deflection_deg": 60.0, "kinematic_score": 0.8, "time_s": 2.0}
        true_pair = {**common, "contact_sequence": True,
                     "post_stopped_ids": [1, 2], "post_tracks": {
                         1: {"stop_start_s": 2.6, "stop_duration_s": 0.8},
                         2: {"stop_start_s": 4.4, "stop_duration_s": 1.0}},
                     "visual_windows": [{"prob": 0.91}, {"prob": 0.93}]}
        other_pair = {**common, "post_stopped_ids": [2], "post_tracks": true_pair["post_tracks"],
                      "visual_windows": [{"prob": 0.99}, {"prob": 0.99}]}
        self.assertIs(_rank_candidates([other_pair, true_pair], 0.30), true_pair)
        self.assertTrue(true_pair["confirmed"])
        self.assertFalse(other_pair["confirmed"])
        self.assertEqual(true_pair["confirmation_reason"], "contact_and_observed_stop")
        late_stop = {**true_pair, "time_s": 1.0}
        _rank_candidates([late_stop], 0.30)
        self.assertFalse(late_stop["confirmed"])

    def test_projected_crossing_and_visual_score_alone_are_not_enough(self):
        event = {"is_clean_overtake": False, "has_strong_impulse": True, "is_high_impulse": False,
                 "impact_geometry": True, "contact_evidence": True, "crossing_contact": True,
                 "contact_sequence": True,
                 "post_stall": False, "kinematic_score": 0.8,
                 "visual_windows": [{"prob": 0.66}, {"prob": 0.62}]}
        self.assertIs(_rank_candidates([event], 0.30), event)
        self.assertFalse(event["confirmed"])

    def test_pair_windows_keep_their_own_roi_and_last_frames_at_eof(self):
        verifier = Mock(num_frames=16)
        verifier.verify.side_effect = lambda **args: {"verifier_prob": args["roi_xyxy"][0] / 10}
        adapter = UploadedVideoVerifier(SimpleNamespace(verifier=verifier, threshold=0.3), 1.25)
        buffer = EvidenceClipBuffer(fps=25)
        for i in range(26):
            buffer.append(i / 25, i)
        first = {"time_s": 0.65, "stage2_roi": [1, 0, 20, 20], "kinematic_score": 0.8}
        second = {"time_s": 0.90, "stage2_roi": [8, 0, 25, 20], "kinematic_score": 0.5}
        adapter.update_pairs(buffer, 0.90, [first, second])
        adapter.update_pairs(buffer, 1.0, final=True)
        self.assertEqual([p["prob"] for p in first["visual_windows"]], [0.1])
        self.assertEqual([p["prob"] for p in second["visual_windows"]], [0.8])
        self.assertEqual(second["visual_windows"][0]["end_s"], 1.0)

    def test_scene_scores_short_windows_before_16_source_frames(self):
        verifier = Mock(num_frames=16)
        verifier.verify.return_value = {"verifier_prob": 0.91}
        adapter = UploadedVideoVerifier(SimpleNamespace(verifier=verifier, threshold=0.3), 1.25)
        buffer = EvidenceClipBuffer(fps=10)
        for i in range(5):
            buffer.append(i / 10, np.zeros((72, 96, 3), dtype=np.uint8))
        score = adapter.update_scene(buffer, 0.4, final=True)
        self.assertEqual(score["start_s"], 0.0)
        self.assertEqual(adapter.scene_review, score)

    def test_web_rejects_unknown_verifier_window(self):
        response = app.test_client().post("/api/start", data={"source": "sample", "verifier_window": "2"})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
