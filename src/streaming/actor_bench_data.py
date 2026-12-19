"""Inventory and review files for the CCTV actor benchmark."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path


MANIFEST_FIELDS = (
    "clip_id", "source", "path", "sha256", "camera_group", "camera_verified", "split", "event_kind",
    "t0_s", "t0_source", "time_uncertainty_s", "impact_roi", "actor_label_status",
    "fps", "width", "height", "duration_s", "timestamp_source", "split_source", "potential_duplicate_of",
)
ACTOR_FIELDS = (
    "clip_id", "event_id", "frame_idx", "pts_s", "actor_id", "role", "class",
    "x1", "y1", "x2", "y2", "visibility", "reviewed",
)
EVENT_FIELDS = ("clip_id", "event_id", "t0_s", "kind", "actor_ids", "impact_roi", "reviewed")


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    partial.replace(path)


def probe_video(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        ok, frame = cap.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot establish video format: {path}")
        h, w = frame.shape[:2]
        first = cap.get(cv2.CAP_PROP_POS_MSEC)
        ok, _ = cap.read()
        second = cap.get(cv2.CAP_PROP_POS_MSEC)
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        return fps, w, h, duration, "decoder_pts" if ok and second > first >= 0 else "nominal_fps"
    finally:
        cap.release()


def inventory(accident, accident_root, sample_root, so_tad=None, extra=None, check_near_duplicates=False):
    """Unknown camera provenance stays candidate; benchmarks cannot silently tune on it."""
    rows = []
    seen = {}

    def add(path, clip_id, source, group, split, kind, time_hint="", time_source="", roi=""):
        if not path.is_file():
            return
        digest = sha256(path)
        existing = seen.get(digest)
        if existing is not None and not (split == "reference" and rows[existing]["split"] == "candidate"):
            return
        fps, w, h, duration, clock = probe_video(path)
        t0 = time_hint(fps) if callable(time_hint) else time_hint
        row = dict(zip(MANIFEST_FIELDS, (
            clip_id, source, str(path.resolve()), digest, group, "no", split, kind, t0, time_source,
            "", roi, "unreviewed", fps, w, h, duration, clock,
            "eligible_train" if split == "candidate" else "reference_only", "",
        )))
        if existing is None:
            seen[digest] = len(rows)
            rows.append(row)
        else:
            rows[existing] = row

    for item in read_csv(accident):
        path = Path(item["path"])
        allowed = item["split_in_distribution"] == item["split_geo_aware"] == "train"
        split = "candidate" if allowed else "reference"
        source_group = f"accident:{re.sub(r'(?:_[0-9]+){1,2}$', '', path.stem)}"
        path_on_disk = accident_root / path
        if not path_on_disk.is_file():
            path_on_disk = sample_root / path
        roi = json.dumps([float(item[k]) for k in ("x1", "y1", "x2", "y2")])
        add(path_on_disk, f"accident-{path.stem}", "ACCIDENT", source_group, split, "impact",
            item["accident_time"], "official_metadata", roi)

    if so_tad:
        for item in read_csv(so_tad / "manifest.csv"):
            path = Path(item["video"])
            positive = item["label"] == "accident"
            key = item["accident_keyframe"]
            hint = (lambda fps, frame=int(key): round(frame / fps, 6)) if positive and key else ""
            add(so_tad / path, f"so-tad-{path.parent.name}-{path.stem}", "SO-TAD", f"so-tad:{path.stem}",
                "reference", "impact" if positive else "normal", hint, "nominal_keyframe_verify_index" if hint else "")
    if extra:
        for item in read_csv(extra / "manifest.csv"):
            path = Path(item["video"])
            positive = item["label"] == "accident"
            source = item["source"]
            add(extra / path, f"extra-{path.stem}", source, f"extra:{path.stem}", "reference",
                "impact" if positive else "normal", item.get("impact_time_s", ""),
                "source_manifest" if item.get("impact_time_s") else "")
    if check_near_duplicates:
        from src.cctv_datasets import compute_sample_fingerprint

        fingerprints = [
            compute_sample_fingerprint("video", row["path"])["dhashes"] for row in rows
        ]
        for i, (row, hashes) in enumerate(zip(rows, fingerprints)):
            if row["split"] != "candidate" or len(hashes) != 3:
                continue
            hits = [
                other["clip_id"]
                for j, (other, hashes_other) in enumerate(zip(rows, fingerprints))
                if i != j and len(hashes_other) == 3
                and sum((a ^ b).bit_count() for a, b in zip(hashes, hashes_other)) / 3 <= 6
            ]
            row["potential_duplicate_of"] = " ".join(hits)
    return rows


def load_manifest(path):
    clips = {}
    groups = {}
    digests = set()
    for row in read_csv(path):
        clip_id = row["clip_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", clip_id) or clip_id in clips:
            raise ValueError(f"Invalid or duplicate clip_id: {clip_id}")
        if row["sha256"] in digests:
            raise ValueError(f"Duplicate video hash: {clip_id}")
        digests.add(row["sha256"])
        split = row["split"]
        if split in {"dev", "validation", "independent"}:
            if row.get("split_source") not in {"eligible_train", "operator_verified_local"}:
                raise ValueError(f"Source split does not permit using {clip_id} as {split}")
            if row.get("potential_duplicate_of"):
                raise ValueError(f"Resolve the possible near-duplicate before assigning {clip_id} to {split}")
            if row["camera_verified"] != "yes" or not row["camera_group"]:
                raise ValueError(f"Verify the camera grouping before assigning {clip_id} to {split}")
            old_split = groups.setdefault(row["camera_group"], split)
            if split != old_split:
                raise ValueError(f"Camera group crosses splits: {row['camera_group']}")
        elif split not in {"candidate", "reference"}:
            raise ValueError(f"Unknown split: {split}")
        clips[clip_id] = row
    reference_groups = {row["camera_group"] for row in clips.values() if row["split"] == "reference"}
    if reference_groups.intersection(groups):
        raise ValueError("Camera group overlaps a reference clip")
    return clips


def review_clip(clip, trace, output, reviewed_labels=()):
    """Create overlays and separate suggestions. Blank templates are never ground truth."""
    import cv2

    from src.streaming.replay_timing import MediaClock

    output.mkdir(parents=True, exist_ok=False)
    frames = {row["frame_idx"]: row for row in trace if row.get("frame_idx") is not None}
    ground_truth = {}
    for row in reviewed_labels:
        if row["bbox"] is not None:
            ground_truth.setdefault(row["frame_idx"], []).append(row)
    fps = float(clip["fps"])
    t0 = float(clip["t0_s"]) if clip["t0_s"] else None
    cap = cv2.VideoCapture(clip["path"])
    writer = cv2.VideoWriter(str(output / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (int(clip["width"]), int(clip["height"])))
    clock = MediaClock(fps)
    frame_rows, suggestions = [], []
    last_outer = -float("inf")
    try:
        if not cap.isOpened() or not writer.isOpened():
            raise ValueError(f"Could not open review input/output for {clip['clip_id']}")
        from itertools import count

        for i in count():
            ok, image = cap.read()
            if not ok:
                break
            pts, _ = clock.read(cap.get(cv2.CAP_PROP_POS_MSEC))
            if t0 is not None and pts < t0 - 2.0:
                continue
            if t0 is not None and pts > t0 + 2.0:
                break
            trace_frame = frames.get(i, {})
            all_boxes = trace_frame.get("boxes", [])
            raw = trace_frame.get("proposals", [])
            for box in raw:
                _draw_box(image, box["bbox"], f'{box["conf"]:.2f}', (130, 130, 130))
            for box in all_boxes:
                _draw_box(image, box["bbox"], f'ID {box["track_id"]}', (55, 230, 55))
            for label in ground_truth.get(i, []):
                _draw_box(image, label["bbox"], f'GT {label["actor_id"]}', (255, 215, 45))
            roi = trace_frame.get("candidate_roi")
            if roi:
                _draw_box(image, roi, "Edge ROI", (50, 120, 255))
            if clip["impact_roi"]:
                w, h = int(clip["width"]), int(clip["height"])
                reference = [v * scale for v, scale in zip(json.loads(clip["impact_roi"]), [w, h, w, h])]
                _draw_box(image, reference, "Metadata ROI", (230, 70, 220))
            cv2.putText(image, f'{clip["clip_id"]} | frame {i} | {pts:.3f}s', (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            writer.write(image)
            if last_outer + 0.2 - 1e-6 <= pts or (t0 is not None and abs(pts - t0) <= 0.5):
                last_outer = pts
                frame_rows.append({"frame_idx": i, "pts_s": round(pts, 6), "status": trace_frame.get("status", "")})
                for box in all_boxes:
                    if box["track_id"] is None:
                        continue
                    suggestions.append(dict(zip(ACTOR_FIELDS, (
                        clip["clip_id"], "", i, round(pts, 6), f'T{box["track_id"]}', "unassigned",
                        box["cls_id"], *box["bbox"], "visible", "no",
                    ))))
    finally:
        writer.release()
        cap.release()
    write_csv(output / "frames.csv", ("frame_idx", "pts_s", "status"), frame_rows)
    write_csv(output / "suggested_actors.csv", ACTOR_FIELDS, suggestions)
    write_csv(output / "actors.csv", ACTOR_FIELDS, [])
    seed = {"clip_id": clip["clip_id"], "event_id": "E1", "t0_s": clip["t0_s"], "kind": clip["event_kind"],
            "actor_ids": "", "impact_roi": clip["impact_roi"], "reviewed": "no"}
    write_csv(output / "events.csv", EVENT_FIELDS, [seed] if clip["event_kind"] != "normal" else [])


def _draw_box(image, bbox, text, color):
    import cv2

    x1, y1, x2, y2 = (round(v) for v in bbox)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, text, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
