import unittest

from src.kinematics_tracker import KinematicAnomalyDetector, TrackHistory, _compute_pairwise_ttc


def box(x, y, h=12.0, w=10.0):
    return [x - w / 2.0, y - h, x + w / 2.0, y]


class TestSmallBoxMotionFilter(unittest.TestCase):
    def test_pixel_jitter_suppresses_motion_spikes_without_moving_box(self):
        baseline = KinematicAnomalyDetector()
        candidate = KinematicAnomalyDetector(enable_small_box_motion_filter=True)
        legacy_speeds = []
        new_speeds = []
        for idx in range(12):
            x, y = 110.0 + (-1.0)**idx, 125.0 - (-1.0)**idx
            bbox = box(x, y)
            detection = [{"track_id": 7, "cls_id": 2, "conf": 0.85, "bbox": bbox}]
            ts = 1.0 + idx / 30.0
            old = baseline.update("cam", detection, ts, (360, 640))
            new = candidate.update("cam", detection, ts, (360, 640))
            legacy_speeds.append(old["track_vectors"][7]["speed"])
            new_speeds.append(new["track_vectors"][7]["speed"])
            self.assertEqual(candidate._tracks_by_cam["cam"][7].latest.bbox, tuple(bbox))
            self.assertFalse(new["should_trigger_verifier"])
        self.assertGreater(max(legacy_speeds), 25.0)
        self.assertEqual(max(new_speeds), 0.0)
        self.assertTrue(candidate._tracks_by_cam["cam"][7].latest.motion_observed)

    def test_slow_sustained_travel_is_not_per_frame_deadbanded(self):
        history = TrackHistory(track_id=7, cls_id=2, small_box_height_px=16.0)
        for idx in range(20):
            last = history.update(5.0 + idx * 0.05, box(100.0 + idx * 1.0, 130.0))
        self.assertAlmostEqual(last.speed, 20.0, places=6)
        self.assertEqual(history.heading_deflection_deg(), 0.0)

    def test_sustained_direction_change_can_still_be_observed(self):
        history = TrackHistory(track_id=7, cls_id=2, small_box_height_px=16.0)
        for idx in range(7):
            history.update(1.0 + idx * 0.10, box(90.0 + idx * 11, 100.0))
        for idx in range(1, 4):
            history.update(1.6 + idx * 0.10, box(156.0, 100.0 + idx * 11))
        self.assertGreater(history.heading_deflection_deg(), 60.0)

    def test_reacquisition_is_not_a_stop_or_convergence(self):
        history = TrackHistory(track_id=7, cls_id=2, small_box_height_px=16.0)
        for idx in range(6):
            history.update(1.0 + idx * 0.10, box(90.0 + idx * 11, 100.0))
        last = history.update(2.2, box(165.0, 108.0))
        good_track = TrackHistory(track_id=8, cls_id=2)
        good_track.update(2.1, box(185.0, 108.0, 40.0))
        nearby = good_track.update(2.2, box(165.0, 108.0, 40.0))
        self.assertFalse(last.motion_observed)
        self.assertEqual(history.peak_recent_speed, 0.0)
        self.assertEqual(history.deceleration_ratio(), 0.0)
        self.assertEqual(history.heading_deflection_deg(), 0.0)
        self.assertEqual(_compute_pairwise_ttc(last, nearby), (0.0, 99.0))

    def test_timestamp_repeats_do_not_create_velocity_spikes(self):
        history = TrackHistory(track_id=7, cls_id=2, small_box_height_px=16.0)
        prev = history.update(1.0, box(90.0, 100.0))
        self.assertIs(history.update(1.0, box(135.0, 100.0)), prev)
        self.assertIs(history.update(0.9, box(150.0, 100.0)), prev)
        self.assertEqual(len(history.observations), 1)

    def test_near_crash_candidate_is_preserved_with_opt_in(self):
        baseline = KinematicAnomalyDetector(trigger_threshold=0.45)
        candidate = KinematicAnomalyDetector(trigger_threshold=0.45, enable_small_box_motion_filter=True)
        for step in range(7):
            car = [180.0 + step * 20.0, 170.0, 236.0 + step * 20.0, 204.0]
            moto = [300.0, 60.0 + step * 20.0, 318.0, 96.0 + step * 20.0]
            if step == 6:
                car = [282.0, 170.0, 338.0, 204.0]
                moto = [310.0, 182.0, 354.0, 198.0]
            detections = [{"track_id": 10, "cls_id": 2, "conf": 0.9, "bbox": car},
                          {"track_id": 11, "cls_id": 3, "conf": 0.9, "bbox": moto}]
            old = baseline.update("cam", detections, 20.0 + step * 0.1, (360, 640))
            new = candidate.update("cam", detections, 20.0 + step * 0.1, (360, 640))
            self.assertEqual(old, new)
        self.assertTrue(new["should_trigger_verifier"])


if __name__ == "__main__":
    unittest.main()
