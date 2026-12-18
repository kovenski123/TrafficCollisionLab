"""Unit tests for Set-of-Mark VLM Auto-Labeling, Event-Aligned Builder, Caption Retrieval & Notebook 03."""

from __future__ import annotations

import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.crash_verifier import generate_synthetic_training_clips
from src.vlm_autolabel import (
    CaptionRetrievalIndex,
    QwenVLAutoLabeler,
    autolabel_video_corpus,
    build_event_aligned_samples_from_autolabels,
    build_som_vlm_prompt,
    extract_som_candidate_storyboard,
    parse_vlm_autolabel_json,
)

ROOT = Path(__file__).resolve().parent.parent


class TestVLMAutoLabelAndRetrieval(unittest.TestCase):
    def test_parse_vlm_json_two_vehicle_single_vehicle_and_pull_over(self) -> None:
        boxes = {1: [100.0, 120.0, 180.0, 170.0], 2: [165.0, 125.0, 240.0, 175.0]}
        shape = (360, 640)

        # 1. Fenced JSON with 2 vehicles
        raw_two = (
            "```json\n"
            '{"is_accident": true, "event_type": "two_vehicle_collision", "involved_ids": ["#1", 2], '
            '"impact_panel": "impact", "stopped_after_impact": true, '
            '"motion_caption": "Car #1 and van #2 collide in the intersection and stop."}\n```'
        )
        res_two = parse_vlm_autolabel_json(raw_two, boxes, shape)
        self.assertTrue(res_two["parse_ok"])
        self.assertTrue(res_two["is_accident"])
        self.assertEqual(res_two["involved_ids"], [1, 2])
        self.assertEqual(len(res_two["roi_xyxy"]), 4)
        self.assertGreater(res_two["roi_xyxy"][2], res_two["roi_xyxy"][0])

        # 2. Single-vehicle crash
        raw_single = (
            '{"is_accident": true, "event_type": "single_vehicle_crash", "involved_ids": [1], '
            '"impact_panel": "post", "stopped_after_impact": true, '
            '"motion_caption": "Motorcycle #1 skids and falls alone near the curb."}'
        )
        res_single = parse_vlm_autolabel_json(raw_single, boxes, shape)
        self.assertTrue(res_single["is_accident"])
        self.assertEqual(res_single["event_type"], "single_vehicle_crash")
        self.assertEqual(res_single["involved_ids"], [1])
        self.assertEqual(res_single["impact_panel"], "post")

        # 3. Pull-over normal forces is_accident=False
        raw_pull = (
            '{"is_accident": false, "event_type": "pull_over_normal", "involved_ids": [], '
            '"impact_panel": "none", "stopped_after_impact": true, '
            '"motion_caption": "Vehicle smoothly pulls over to the shoulder and parks."}'
        )
        res_pull = parse_vlm_autolabel_json(raw_pull, boxes, shape)
        self.assertFalse(res_pull["is_accident"])
        self.assertEqual(res_pull["event_type"], "pull_over_normal")

        # 4. Prompt contains IDs
        prompt = build_som_vlm_prompt([1, 2])
        self.assertIn("#1", prompt)
        self.assertIn("pull_over_normal", prompt)

    def test_caption_retrieval_index_query_and_roundtrip(self) -> None:
        recs = [
            {
                "video_path": "a.mp4",
                "event_type": "impact_into_stopped",
                "is_accident": True,
                "impact_time_s": 4.2,
                "involved_ids": [1, 2],
                "roi_xyxy": [10, 10, 200, 200],
                "motion_caption": "Approaching sedan rear-ends a stopped car waiting at a red light.",
            },
            {
                "video_path": "b.mp4",
                "event_type": "single_vehicle_crash",
                "is_accident": True,
                "impact_time_s": 2.5,
                "involved_ids": [3],
                "roi_xyxy": [20, 20, 180, 180],
                "motion_caption": "Motorcycle loses control and slides alone into the roadside barrier.",
            },
            {
                "video_path": "c.mp4",
                "event_type": "pull_over_normal",
                "is_accident": False,
                "impact_time_s": 0.0,
                "involved_ids": [],
                "roi_xyxy": [0, 0, 300, 200],
                "motion_caption": "White van smoothly pulls over to the shoulder without contact.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            idx_path = Path(tmpdir) / "index.json"
            idx = CaptionRetrievalIndex(recs)
            idx.save(idx_path)
            loaded = CaptionRetrievalIndex.load(idx_path)
            hits = loaded.query("rear-ends stopped car red light", top_k=2)
            self.assertEqual(hits[0]["video_path"], "a.mp4")
            hits_single = loaded.query("motorcycle slides alone barrier", top_k=2)
            self.assertEqual(hits_single[0]["video_path"], "b.mp4")

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None,
        "OpenCV and NumPy are required",
    )
    def test_som_storyboard_resumable_autolabel_and_event_aligned_builder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds = generate_synthetic_training_clips(root / "sim", num_per_class=2, num_frames=24)
            pos = sorted((ds / "accident").glob("*.mp4"))
            neg = sorted((ds / "non_accident").glob("*.mp4"))
            samples = [("video", pos[0], 1), ("video", neg[0], 0)]

            som = extract_som_candidate_storyboard(pos[0], yolo_model=None, panel_width=240)
            self.assertIsNotNone(som)
            assert som is not None
            self.assertEqual(som["storyboard_bgr"].shape[1], 240 * 3)

            out_jsonl = root / "auto_labels_v4.jsonl"
            labeler = QwenVLAutoLabeler(mock_mode=True)
            recs1 = autolabel_video_corpus(samples, out_jsonl, labeler, yolo_model=None)
            self.assertEqual(len(recs1), 2)
            lines_before = len(out_jsonl.read_text(encoding="utf-8").splitlines())
            # Second call must resume and not duplicate existing rows
            recs2 = autolabel_video_corpus(samples, out_jsonl, labeler, yolo_model=None)
            self.assertEqual(len(recs2), 2)
            self.assertEqual(len(out_jsonl.read_text(encoding="utf-8").splitlines()), lines_before)

            aligned = build_event_aligned_samples_from_autolabels(out_jsonl, window_sec=1.6)
            self.assertGreaterEqual(len(aligned), 2)
            self.assertIn(1, [lbl for _, _, lbl in aligned])
            self.assertIn(0, [lbl for _, _, lbl in aligned])

    def test_kaggle_v4_notebook_valid_json_and_python_syntax(self) -> None:
        nb_path = ROOT / "notebooks" / "03_Kaggle_VLM_AutoLabel_And_Train_V4.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing generated Kaggle notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for idx, cell in enumerate(code_cells):
            raw = "".join(cell.get("source", []))
            cleaned = "\n".join(l for l in raw.splitlines() if not l.lstrip().startswith(("!", "%")))
            ast.parse(cleaned, filename=f"{nb_path.name}:cell_{idx}")


if __name__ == "__main__":
    unittest.main()
