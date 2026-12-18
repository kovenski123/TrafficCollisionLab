"""Unit & integration tests for the v3 multi-dataset CCTV training pipeline."""

from __future__ import annotations

import importlib.util
import io
import struct
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest.mock import patch

from src import cctv_datasets, so_tad_dataset
from src.crash_verifier import (
    compute_binary_classification_metrics,
    generate_synthetic_training_clips,
    mine_pair_roi_hard_negatives,
    select_far_constrained_threshold,
    train_crash_verifier,
)


def _make_zip_entry_bytes(name: str, payload: bytes, method: int = 8) -> tuple[bytes, bytes, int, int, int]:
    """Return (local_header_and_data, cd_entry_placeholder_parts, crc, comp_size, uncomp_size)."""
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    if method == 8:
        comp = zlib.compress(payload)[2:-4]
    else:
        comp = payload
    name_b = name.encode("utf-8")
    local = struct.pack(
        "<4s5H3I2H",
        b"PK\x03\x04",
        20,
        0,
        method,
        0,
        0,
        crc,
        len(comp),
        len(payload),
        len(name_b),
        0,
    ) + name_b + comp
    return local, name_b, crc, len(comp), len(payload)


def _build_synthetic_zip(entries_spec: list[tuple[str, bytes, int]], *, force_zip64: bool = False) -> bytes:
    """Build a valid ZIP32 or ZIP64 archive in memory for testing Central Directory parsing."""
    buf = io.BytesIO()
    cd_records: list[bytes] = []
    for name, payload, method in entries_spec:
        offset = buf.tell()
        local, name_b, crc, comp_len, uncomp_len = _make_zip_entry_bytes(name, payload, method=method)
        buf.write(local)
        if force_zip64:
            extra = struct.pack("<HHQQQI", 0x0001, 28, uncomp_len, comp_len, offset, 0)
            cd = struct.pack(
                "<4sHHHHHHIIIHHHHHII",
                b"PK\x01\x02",
                45,
                45,
                0,
                method,
                0,
                0,
                crc,
                0xFFFFFFFF,
                0xFFFFFFFF,
                len(name_b),
                len(extra),
                0,
                0xFFFF,
                0,
                0,
                0xFFFFFFFF,
            ) + name_b + extra
        else:
            cd = struct.pack(
                "<4sHHHHHHIIIHHHHHII",
                b"PK\x01\x02",
                20,
                20,
                0,
                method,
                0,
                0,
                crc,
                comp_len,
                uncomp_len,
                len(name_b),
                0,
                0,
                0,
                0,
                0,
                offset,
            ) + name_b
        cd_records.append(cd)

    cd_offset = buf.tell()
    cd_blob = b"".join(cd_records)
    buf.write(cd_blob)
    cd_size = len(cd_blob)
    n = len(cd_records)

    if force_zip64:
        z64_offset = buf.tell()
        z64_eocd = struct.pack(
            "<4sQHHIIQQQQ",
            b"PK\x06\x06",
            44,
            45,
            45,
            0,
            0,
            n,
            n,
            cd_size,
            cd_offset,
        )
        buf.write(z64_eocd)
        z64_loc = struct.pack("<4sIQI", b"PK\x06\x07", 0, z64_offset, 1)
        buf.write(z64_loc)
        eocd = struct.pack(
            "<4sHHHHIIH",
            b"PK\x05\x06",
            0,
            0xFFFF,
            n,
            n,
            0xFFFFFFFF,
            0xFFFFFFFF,
            0,
        )
        buf.write(eocd)
    else:
        eocd = struct.pack(
            "<4sHHHHIIH",
            b"PK\x05\x06",
            0,
            0,
            n,
            n,
            cd_size,
            cd_offset,
            0,
        )
        buf.write(eocd)
    return buf.getvalue()


class TestSOTADTrainLoader(unittest.TestCase):
    def test_zip32_and_zip64_cd_parsing_and_test_exclusion(self) -> None:
        # Include valid train accident (<400), valid train normal (>=400),
        # held-out test ID (75, 1991), duplicate ID (106), and explicit test/ path.
        specs = [
            ("so-tad/train/12.mp4", b"excluded-test-12", 8),      # 12 is in _CLIPS -> MUST exclude
            ("so-tad/train/106.mp4", b"excluded-dup-106", 8),     # 106 duplicates test/47 -> MUST exclude
            ("so-tad/test/55.mp4", b"excluded-test-dir", 8),      # test/ dir -> MUST exclude
            ("so-tad/train/101.mp4", b"valid-acc-deflated", 8),   # valid accident (DEFLATED)
            ("so-tad/train/505.mp4", b"valid-norm-stored", 0),    # valid normal (STORED)
            ("so-tad/train/1991.mp4", b"excluded-test-1991", 8),  # 1991 is in _CLIPS -> MUST exclude
            ("so-tad/train/readme.txt", b"not-a-video", 0),       # non-mp4 -> ignore
        ]
        for force_z64 in (False, True):
            archive = _build_synthetic_zip(specs, force_zip64=force_z64)

            def fake_read_span(disk: int, offset: int, length: int, data: bytes = archive) -> bytes:
                self.assertEqual(disk, 0)
                return data[offset : offset + length]

            with tempfile.TemporaryDirectory() as tmpdir, \
                 patch.object(so_tad_dataset, "_LAST_PART", 0), \
                 patch.object(so_tad_dataset, "_LAST_SIZE", len(archive)), \
                 patch.object(so_tad_dataset, "_PART_SIZE", len(archive)), \
                 patch.object(so_tad_dataset, "_read_span", side_effect=fake_read_span):
                samples = so_tad_dataset.prepare_so_tad_train_samples(
                    tmpdir, max_pos=10, max_neg=10, seed=42, max_workers=1
                )
                by_name = {path.name: (label, path.read_bytes()) for _, path, label in samples}
                self.assertEqual(set(by_name.keys()), {"101.mp4", "505.mp4"})
                self.assertEqual(by_name["101.mp4"], (1, b"valid-acc-deflated"))
                self.assertEqual(by_name["505.mp4"], (0, b"valid-norm-stored"))

    def test_local_source_directory_excludes_test_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for rel in ("train/101.mp4", "train/12.mp4", "train/106.mp4", "train/600.mp4", "test/200.mp4"):
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"mp4bytes")
            samples = so_tad_dataset.prepare_so_tad_train_samples(root / "cache", source=root, max_pos=10, max_neg=10)
            found = {path.name: label for _, path, label in samples}
            self.assertEqual(found, {"101.mp4": 1, "600.mp4": 0})


class TestCCTVDatasetsMerger(unittest.TestCase):
    def test_cadp_and_ua_detrac_loaders_dir_zip_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache = root / "cache"
            # Missing sources return [] cleanly
            self.assertEqual(cctv_datasets.load_cadp_samples(None, cache), [])
            self.assertEqual(cctv_datasets.load_cadp_samples(root / "missing.zip", cache), [])
            self.assertEqual(cctv_datasets.load_normal_cctv_samples(root / "missing_dir", cache), [])

            # CADP ZIP with unlabeled videos (default to accident=1)
            cadp_zip = root / "CADP.zip"
            with zipfile.ZipFile(cadp_zip, "w") as zf:
                for i in range(4):
                    zf.writestr(f"CADP/clip_{i}.mp4", f"cadp-{i}".encode())
            cadp = cctv_datasets.load_cadp_samples(cadp_zip, cache, max_pos=3, seed=7)
            self.assertEqual(len(cadp), 3)
            self.assertTrue(all(lbl == 1 for _, _, lbl in cadp))

            # UA-DETRAC sequential image folders
            ua_dir = root / "UA-DETRAC"
            for seq in ("MVI_20011", "MVI_20012"):
                seq_dir = ua_dir / seq
                seq_dir.mkdir(parents=True)
                for f in range(24):
                    (seq_dir / f"img{f:05d}.jpg").write_bytes(f"{seq}-{f}".encode())
            ua = cctv_datasets.load_normal_cctv_samples(
                ua_dir, cache, source_name="ua_detrac", clip_len=8, max_clips=10, max_clips_per_sequence=2, seed=7
            )
            self.assertEqual(len(ua), 4)
            self.assertTrue(all(kind == "images" and lbl == 0 and len(ref) == 8 for kind, ref, lbl in ua))

    def test_dedup_and_balanced_group_disjoint_v3_splits(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            def _make_clip(rel: str, content: bytes) -> Path:
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(content)
                return p

            tad_test = [
                ("video", _make_clip("tad/test/acc/t1.mp4", b"test-acc-1"), 1),
                ("video", _make_clip("tad/test/norm/n1.mp4", b"test-norm-1"), 0),
            ]
            # Skewed train pool (10 pos, 4 neg) + extra normal CCTV + 1 exact duplicate of test clip
            tad_train = [
                ("video", _make_clip(f"tad/train/acc/a{i}.mp4", f"tad-acc-{i}".encode()), 1) for i in range(10)
            ] + [
                ("video", _make_clip(f"tad/train/norm/n{i}.mp4", f"tad-norm-{i}".encode()), 0) for i in range(4)
            ]
            cadp_extra = [
                ("video", _make_clip("cadp/dup_of_test.mp4", b"test-acc-1"), 1),  # duplicate of tad_test!
                ("video", _make_clip("cadp/c1.mp4", b"cadp-unique-1"), 1),
            ]
            ua_extra = [
                ("video", _make_clip(f"ua/cam{i}_clip1.mp4", f"ua-cam-{i}-1".encode()), 0) for i in range(8)
            ] + [
                ("video", _make_clip("ua/cam0_clip2.mp4", b"ua-cam-0-2"), 0),  # same camera group as cam0_clip1!
            ]

            splits = cctv_datasets.build_v3_cctv_splits(
                {"train": tad_train, "val": [], "test": tad_test},
                extra_sources={"cadp": cadp_extra, "ua_detrac": ua_extra},
                heldout_reference_samples=(),
                val_ratio=0.25,
                balance_val=True,
                max_neg_to_pos_ratio=1.6,
                seed=42,
            )
            self.assertEqual(splits["dedup_removed"], 1)
            self.assertEqual(splits["test"], tad_test)
            self.assertEqual(splits["stats"]["group_overlap"], 0)
            val_pos = sum(1 for _, _, lbl in splits["val"] if lbl == 1)
            val_neg = sum(1 for _, _, lbl in splits["val"] if lbl == 0)
            self.assertGreater(val_pos, 0)
            self.assertEqual(val_pos, val_neg)
            # Ensure zero overlap with held-out test
            tr_refs = {str(r) for _, r, _ in splits["train"]}
            va_refs = {str(r) for _, r, _ in splits["val"]}
            te_refs = {str(r) for _, r, _ in splits["test"]}
            self.assertFalse(tr_refs & va_refs)
            self.assertFalse(tr_refs & te_refs)
            self.assertFalse(va_refs & te_refs)


class TestV3CrashVerifierUpgrades(unittest.TestCase):
    def test_far_constrained_threshold_prevents_low_threshold_collapse(self) -> None:
        # Skewed validation scores where raw F1 could prefer ~0.25, but FAR<=10% forces >= 0.45.
        y_true = [0] * 10 + [1] * 25
        y_prob = (
            [0.05, 0.12, 0.18, 0.24, 0.28, 0.31, 0.36, 0.41, 0.44, 0.62]
            + [0.30, 0.35, 0.46, 0.50, 0.55] + [0.75 + 0.01 * i for i in range(20)]
        )
        thr = select_far_constrained_threshold(y_true, y_prob, max_far=0.10, min_threshold=0.35)
        self.assertGreaterEqual(thr, 0.44)
        m = compute_binary_classification_metrics(y_true, y_prob, threshold=thr, find_optimal_threshold=False)
        self.assertLessEqual(m["far"], 0.10 + 1e-6)
        self.assertIn("optimal_far_threshold", m)
        self.assertGreaterEqual(m["optimal_far_threshold"], 0.35)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2") is not None
        and importlib.util.find_spec("numpy") is not None
        and importlib.util.find_spec("torch") is not None,
        "OpenCV, NumPy, and PyTorch are required",
    )
    def test_pair_roi_hard_negative_mining_and_v3_train_smoke(self) -> None:
        import torch  # type: ignore

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ds_dir = generate_synthetic_training_clips(root / "sim", num_per_class=4, num_frames=16)
            pos = sorted((ds_dir / "accident").glob("*.mp4"))
            neg = sorted((ds_dir / "non_accident").glob("*.mp4"))
            train_samples = [("video", p, 1) for p in pos[:3]] + [("video", n, 0) for n in neg[:3]]
            val_samples = [("video", pos[3], 1), ("video", neg[3], 0)]

            mined = mine_pair_roi_hard_negatives(train_samples, num_frames=16, max_ratio=1.0, seed=42)
            self.assertEqual(len(mined), 3)
            for kind, ref, lbl in mined:
                self.assertEqual(kind, "video_window")
                self.assertEqual(lbl, 0)
                vpath, sf, ef, roi = ref
                self.assertTrue(Path(vpath).is_file())
                self.assertGreaterEqual(ef, sf)
                self.assertEqual(len(roi), 4)
                self.assertGreater(roi[2], roi[0])
                self.assertGreater(roi[3], roi[1])

            ckpt_path = root / "v3_smoke.pt"
            res = train_crash_verifier(
                train_samples=train_samples,
                val_samples=val_samples,
                save_path=ckpt_path,
                epochs=1,
                batch_size=2,
                pretrained=False,
                num_workers=0,
                input_size=64,
                use_motion_roi=False,
                mine_hard_negatives=False,
                mine_pair_hard_negatives=True,
                max_val_far=0.10,
                min_calibrated_threshold=0.35,
            )
            self.assertTrue(ckpt_path.is_file())
            self.assertGreaterEqual(res["optimal_threshold"], 0.35)
            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            self.assertAlmostEqual(payload["optimal_threshold"], res["optimal_threshold"], places=4)


if __name__ == "__main__":
    unittest.main()
