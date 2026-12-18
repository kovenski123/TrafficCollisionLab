"""Multi-dataset CCTV loaders (CADP, UA-DETRAC / Normal CCTV), cross-dataset deduplication, and balanced v3 splits."""

from __future__ import annotations

import hashlib
import random
import re
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.crash_verifier import IMAGE_EXTS, VIDEO_EXTS, _infer_label_from_path


def _extract_zip_if_needed(source: Path, cache_dir: Path, name: str) -> Path:
    """Return directory directly, or atomically extract a .zip archive into cache_dir/name."""
    if source.is_dir():
        return source
    if not source.is_file() or source.suffix.lower() != ".zip":
        raise ValueError(f"Unsupported dataset source (expected directory or .zip): {source}")

    target = Path(cache_dir) / name
    if target.is_dir() and any(target.iterdir()):
        return target

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{name}-extract-", dir=cache_dir) as tmp:
        staging = Path(tmp) / name
        staging.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as zf:
            zf.extractall(staging)
        staging.replace(target)
    return target


def load_cadp_samples(
    source: str | Path | None,
    cache_dir: str | Path,
    *,
    max_pos: int = 250,
    max_neg: int = 250,
    seed: int = 42,
) -> List[Tuple[str, Path, int]]:
    """
    Load optional CADP CCTV videos from a local/Drive folder or .zip archive.
    Unlabeled videos default to label=1 (accident) because CADP is an accident-centric CCTV corpus.
    Returns [] cleanly if `source` is None or does not exist.
    """
    if source is None or not str(source).strip():
        return []
    src = Path(source)
    if not src.exists():
        return []

    root = _extract_zip_if_needed(src, Path(cache_dir), "cadp")
    pos: List[Path] = []
    neg: List[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            continue
        inferred = _infer_label_from_path(path)
        label = 1 if inferred is None else int(inferred)
        (pos if label == 1 else neg).append(path)

    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    samples: List[Tuple[str, Path, int]] = [
        ("video", p, 1) for p in pos[: max(0, int(max_pos))]
    ] + [
        ("video", p, 0) for p in neg[: max(0, int(max_neg))]
    ]
    rng.shuffle(samples)
    return samples


def load_normal_cctv_samples(
    source: str | Path | None,
    cache_dir: str | Path,
    *,
    source_name: str = "ua_detrac",
    clip_len: int = 16,
    max_clips: int = 250,
    max_clips_per_sequence: int = 3,
    seed: int = 42,
) -> List[Tuple[str, Any, int]]:
    """
    Load optional normal-traffic CCTV datasets (UA-DETRAC, AI City, custom normal folders/ZIPs).
    Supports both video files (.mp4/.avi/...) and sequential frame folders (e.g., UA-DETRAC MVI_xxxxx/*.jpg).
    All returned samples carry label=0 (Normal). Returns [] if `source` is None or missing.
    """
    if source is None or not str(source).strip():
        return []
    src = Path(source)
    if not src.exists():
        return []

    root = _extract_zip_if_needed(src, Path(cache_dir), source_name)
    rng = random.Random(seed)

    videos = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if videos:
        rng.shuffle(videos)
        return [("video", p, 0) for p in videos[: max(0, int(max_clips))]]

    # Sequential CCTV image folders (e.g., UA-DETRAC MVI_20011/img00001.jpg)
    by_dir: Dict[Path, List[Path]] = defaultdict(list)
    for img in sorted(root.rglob("*")):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            by_dir[img.parent].append(img)

    folders = sorted(by_dir.keys())
    rng.shuffle(folders)
    samples: List[Tuple[str, Any, int]] = []
    per_seq = max(1, int(max_clips_per_sequence))
    c_len = max(4, int(clip_len))

    for folder in folders:
        if len(samples) >= max_clips:
            break
        imgs = by_dir[folder]
        if len(imgs) < c_len:
            samples.append(("images", tuple(imgs), 0))
            continue
        max_start = len(imgs) - c_len
        if per_seq == 1 or max_start == 0:
            starts = [max_start // 2]
        else:
            step = max(1, max_start // max(1, per_seq - 1))
            starts = sorted(set(min(max_start, i * step) for i in range(per_seq)))[:per_seq]
        for st in starts:
            if len(samples) >= max_clips:
                break
            samples.append(("images", tuple(imgs[st : st + c_len]), 0))
    return samples


def _dhash_64(frame_bgr: Any) -> int:
    """Compute a 64-bit horizontal difference hash (9x8 grayscale) for fast perceptual deduplication."""
    import cv2  # type: ignore

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return int(bits)


def _hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def compute_sample_fingerprint(kind: str, ref: Any) -> Dict[str, Any]:
    """Compute exact SHA-256 (when file-backed) and 3-frame 64-bit dHash (at 20%/50%/80%)."""
    sha256: Optional[str] = None
    hashes: List[int] = []

    if kind == "video":
        path = Path(ref)
        if path.is_file():
            try:
                h = hashlib.sha256()
                with path.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                sha256 = h.hexdigest()
            except OSError:
                sha256 = None
            try:
                import cv2  # type: ignore

                cap = cv2.VideoCapture(str(path))
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total > 0:
                    targets = [
                        max(0, min(total - 1, int(round(total * frac))))
                        for frac in (0.20, 0.50, 0.80)
                    ]
                    for idx in targets:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            hashes.append(_dhash_64(frame))
                cap.release()
            except Exception:
                hashes = []
    elif kind == "images":
        paths = [Path(p) for p in ref]
        if paths:
            try:
                h = hashlib.sha256()
                for p in (paths[0], paths[len(paths) // 2], paths[-1]):
                    if p.is_file():
                        h.update(p.read_bytes())
                sha256 = h.hexdigest()
            except OSError:
                sha256 = None
            try:
                import cv2  # type: ignore

                idxs = [
                    max(0, min(len(paths) - 1, int(round((len(paths) - 1) * frac))))
                    for frac in (0.20, 0.50, 0.80)
                ]
                for idx in idxs:
                    img = cv2.imread(str(paths[idx]))
                    if img is not None:
                        hashes.append(_dhash_64(img))
            except Exception:
                hashes = []

    return {"sha256": sha256, "dhashes": hashes}


def _fingerprints_match(fp_a: Dict[str, Any], fp_b: Dict[str, Any], max_hamming_dist: int) -> bool:
    sha_a, sha_b = fp_a.get("sha256"), fp_b.get("sha256")
    if sha_a and sha_b and sha_a == sha_b:
        return True
    ha = fp_a.get("dhashes") or []
    hb = fp_b.get("dhashes") or []
    if len(ha) == 3 and len(hb) == 3:
        mean_dist = sum(_hamming_distance(x, y) for x, y in zip(ha, hb)) / 3.0
        if mean_dist <= float(max_hamming_dist):
            return True
    return False


def deduplicate_video_samples(
    samples: Sequence[Tuple[str, Any, int]],
    reference_samples: Sequence[Tuple[str, Any, int]] = (),
    *,
    max_hamming_dist: int = 6,
) -> Tuple[List[Tuple[str, Any, int]], int]:
    """
    Remove exact or perceptually near-duplicate clips against `reference_samples` (e.g., held-out tests)
    and within `samples` itself. Returns (kept_samples, removed_count).
    """
    seen_shas: set[str] = set()
    seen_dhashes: List[List[int]] = []

    for kind, ref, _ in reference_samples:
        fp = compute_sample_fingerprint(kind, ref)
        if fp["sha256"]:
            seen_shas.add(fp["sha256"])
        if len(fp["dhashes"]) == 3:
            seen_dhashes.append(fp["dhashes"])

    kept: List[Tuple[str, Any, int]] = []
    removed = 0
    for sample in samples:
        kind, ref, _ = sample
        fp = compute_sample_fingerprint(kind, ref)
        is_dup = False
        if fp["sha256"] and fp["sha256"] in seen_shas:
            is_dup = True
        elif len(fp["dhashes"]) == 3:
            for prev_h in seen_dhashes:
                mean_dist = sum(_hamming_distance(x, y) for x, y in zip(fp["dhashes"], prev_h)) / 3.0
                if mean_dist <= float(max_hamming_dist):
                    is_dup = True
                    break
        if is_dup:
            removed += 1
            continue
        if fp["sha256"]:
            seen_shas.add(fp["sha256"])
        if len(fp["dhashes"]) == 3:
            seen_dhashes.append(fp["dhashes"])
        kept.append(sample)
    return kept, removed


def _infer_group_key(kind: str, ref: Any, source_tag: str) -> str:
    """Group clips by camera/sequence identifier so the same camera never spans train and val."""
    if kind == "images" and ref:
        first = Path(ref[0])
        return f"{source_tag}:{first.parent.name.lower()}"
    if kind == "video_window":
        path = Path(ref[0])
    else:
        path = Path(ref)
    stem = path.stem.lower()
    # Normalize trailing clip/part suffixes like cam01_001 -> cam01, MVI_20011_part2 -> mvi_20011
    m = re.match(r"^([a-z]+[_-]?\d+)[_-](?:clip|seg|part|v)?\d+$", stem)
    base = m.group(1) if m else stem
    return f"{source_tag}:{base}"


def build_v3_cctv_splits(
    tad_splits: Dict[str, List[Tuple[str, Any, int]]],
    *,
    extra_sources: Optional[Dict[str, Sequence[Tuple[str, Any, int]]]] = None,
    heldout_reference_samples: Sequence[Tuple[str, Any, int]] = (),
    val_ratio: float = 0.15,
    balance_val: bool = True,
    max_neg_to_pos_ratio: float = 1.6,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Merge TADBench (train+val pool) with optional extra CCTV datasets (SO-TAD train, CADP, UA-DETRAC/normal)
    while keeping `tad_splits['test']` and `heldout_reference_samples` strictly held-out.
    Produces camera/group-disjoint Train and balanced 50/50 Validation splits.
    """
    rng = random.Random(seed)
    test_samples = list(tad_splits.get("test", []))
    ref_pool = list(test_samples) + list(heldout_reference_samples)

    # Tag every pooled sample with its origin source before deduplicating.
    tagged_pool: List[Tuple[str, Tuple[str, Any, int]]] = []
    for sample in list(tad_splits.get("train", [])) + list(tad_splits.get("val", [])):
        tagged_pool.append(("tadbench", sample))
    for src_name, items in (extra_sources or {}).items():
        for sample in items:
            tagged_pool.append((str(src_name), sample))

    raw_samples = [item for _, item in tagged_pool]
    dedup_kept, removed = deduplicate_video_samples(raw_samples, reference_samples=ref_pool)

    # Re-attach source tags to kept samples (preserving order).
    kept_set_counts: Dict[Tuple[str, Any, int], int] = defaultdict(int)
    for item in dedup_kept:
        kept_set_counts[item] += 1

    tagged_kept: List[Tuple[str, Tuple[str, Any, int]]] = []
    for src_name, item in tagged_pool:
        if kept_set_counts[item] > 0:
            tagged_kept.append((src_name, item))
            kept_set_counts[item] -= 1

    # Group by (label, group_key) so clips from the same camera/sequence stay together.
    groups_by_label: Dict[int, Dict[str, List[Tuple[str, Tuple[str, Any, int]]]]] = {
        0: defaultdict(list),
        1: defaultdict(list),
    }
    for src_name, sample in tagged_kept:
        kind, ref, label = sample
        gkey = _infer_group_key(kind, ref, src_name)
        groups_by_label[int(label)][gkey].append((src_name, sample))

    def _split_class_groups(
        group_map: Dict[str, List[Tuple[str, Tuple[str, Any, int]]]],
    ) -> Tuple[List[Tuple[str, str, Tuple[str, Any, int]]], List[Tuple[str, str, Tuple[str, Any, int]]]]:
        keys = sorted(group_map.keys())
        rng.shuffle(keys)
        total_items = sum(len(group_map[k]) for k in keys)
        target_val = max(1, int(round(total_items * val_ratio))) if len(keys) >= 2 else 0
        val_entries: List[Tuple[str, str, Tuple[str, Any, int]]] = []
        train_entries: List[Tuple[str, str, Tuple[str, Any, int]]] = []
        for idx, k in enumerate(keys):
            items = [(k, src, s) for src, s in group_map[k]]
            remaining_groups = len(keys) - idx - 1
            if len(val_entries) < target_val and remaining_groups >= 1:
                val_entries.extend(items)
            else:
                train_entries.extend(items)
        return train_entries, val_entries

    tr_pos, va_pos = _split_class_groups(groups_by_label[1])
    tr_neg, va_neg = _split_class_groups(groups_by_label[0])

    # Balance Validation to 50/50 while maintaining strict group disjointness.
    if balance_val and va_pos and va_neg:
        def _trim_val_to_target(
            val_list: List[Tuple[str, str, Tuple[str, Any, int]]],
            train_list: List[Tuple[str, str, Tuple[str, Any, int]]],
            target: int,
        ) -> Tuple[List[Tuple[str, str, Tuple[str, Any, int]]], List[Tuple[str, str, Tuple[str, Any, int]]]]:
            if len(val_list) <= target:
                return val_list, train_list
            by_g: Dict[str, List[Tuple[str, str, Tuple[str, Any, int]]]] = defaultdict(list)
            for entry in val_list:
                by_g[entry[0]].append(entry)
            g_keys = sorted(by_g.keys())
            rng.shuffle(g_keys)
            kept_val: List[Tuple[str, str, Tuple[str, Any, int]]] = []
            moved_train: List[Tuple[str, str, Tuple[str, Any, int]]] = list(train_list)
            # First select whole groups up to target without exceeding it; surplus whole groups move to train.
            for gk in g_keys:
                g_items = by_g[gk]
                if len(kept_val) + len(g_items) <= target:
                    kept_val.extend(g_items)
                else:
                    moved_train.extend(g_items)
            # If target was not reached due to a multi-item group, drop extra items from that group rather than leaking to train.
            if len(kept_val) < target:
                val_gkeys = {e[0] for e in kept_val}
                for gk in g_keys:
                    if gk in val_gkeys:
                        continue
                    need = target - len(kept_val)
                    if need <= 0:
                        break
                    g_items = by_g[gk]
                    kept_val.extend(g_items[:need])
                    # Remove this group from moved_train so train and val remain strictly group-disjoint.
                    moved_train = [e for e in moved_train if e[0] != gk]
            return kept_val, moved_train

        target_n = min(len(va_pos), len(va_neg))
        if len(va_pos) > target_n:
            va_pos, tr_pos = _trim_val_to_target(va_pos, tr_pos, target_n)
        if len(va_neg) > target_n:
            va_neg, tr_neg = _trim_val_to_target(va_neg, tr_neg, target_n)

    # Cap excess negatives in train (stratified across negative sources so each contributes).
    if max_neg_to_pos_ratio > 0 and tr_pos and len(tr_neg) > int(round(len(tr_pos) * max_neg_to_pos_ratio)):
        max_neg = max(len(tr_pos), int(round(len(tr_pos) * max_neg_to_pos_ratio)))
        by_src: Dict[str, List[Tuple[str, str, Tuple[str, Any, int]]]] = defaultdict(list)
        for entry in tr_neg:
            by_src[entry[1]].append(entry)
        for lst in by_src.values():
            rng.shuffle(lst)
        capped_neg: List[Tuple[str, str, Tuple[str, Any, int]]] = []
        src_names = sorted(by_src.keys())
        idx_map = {s: 0 for s in src_names}
        while len(capped_neg) < max_neg:
            progressed = False
            for s in src_names:
                i = idx_map[s]
                if i < len(by_src[s]) and len(capped_neg) < max_neg:
                    capped_neg.append(by_src[s][i])
                    idx_map[s] = i + 1
                    progressed = True
            if not progressed:
                break
        tr_neg = capped_neg

    train_entries = tr_pos + tr_neg
    val_entries = va_pos + va_neg
    rng.shuffle(train_entries)
    rng.shuffle(val_entries)

    train_samples = [entry[2] for entry in train_entries]
    val_samples = [entry[2] for entry in val_entries]

    # Collect per-source stats for transparent reporting.
    per_source: Dict[str, Dict[str, int]] = defaultdict(lambda: {"train_pos": 0, "train_neg": 0, "val_pos": 0, "val_neg": 0})
    for _, src, (_, _, lbl) in train_entries:
        per_source[src]["train_pos" if lbl == 1 else "train_neg"] += 1
    for _, src, (_, _, lbl) in val_entries:
        per_source[src]["val_pos" if lbl == 1 else "val_neg"] += 1

    return {
        "train": train_samples,
        "val": val_samples,
        "test": test_samples,
        "dedup_removed": int(removed),
        "stats": {
            "per_source": dict(per_source),
            "train_groups": len({e[0] for e in train_entries}),
            "val_groups": len({e[0] for e in val_entries}),
            "group_overlap": len({e[0] for e in train_entries} & {e[0] for e in val_entries}),
        },
    }
