"""Score reviewed actors and alert events independently of the inference path."""

import math
from collections import Counter, defaultdict
from statistics import median

from src.ring_buffer import bbox_iou
from src.streaming.actor_bench_data import read_csv


VISIBLE = {"visible", "partial"}
UNSCORED = {"occluded", "out_of_view", "uncertain"}
SKIPPED = {"sampling_skip", "motion_gate_skip"}


def labels_for(clips, actors_file, events_file):
    events = defaultdict(list)
    actors = defaultdict(lambda: defaultdict(list))
    event_ids = set()
    for row in read_csv(events_file):
        if row["reviewed"] != "yes":
            continue
        clip_id, event_id = row["clip_id"], row["event_id"]
        if clip_id not in clips or not event_id or (clip_id, event_id) in event_ids:
            raise ValueError(f"Unknown clip or duplicate event: {clip_id}/{event_id}")
        t0 = float(row["t0_s"])
        ids = row["actor_ids"].split()
        if not 0 <= t0 <= float(clips[clip_id]["duration_s"]) or not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid event time or actors: {clip_id}/{event_id}")
        if row["kind"] not in {"impact", "single"} or (row["kind"] == "single" and len(ids) != 1):
            raise ValueError(f"Invalid reviewed event kind: {clip_id}/{event_id}")
        if clips[clip_id]["event_kind"] != "impact":
            raise ValueError(f"Reviewed impact event belongs to a non-impact clip: {clip_id}")
        event_ids.add((clip_id, event_id))
        events[clip_id].append({**row, "t0": t0, "ids": set(ids)})
    seen = set()
    for row in read_csv(actors_file):
        if row["reviewed"] != "yes":
            continue
        clip_id, event_id = row["clip_id"], row["event_id"]
        key = (clip_id, event_id, int(row["frame_idx"]), row["actor_id"])
        clip = clips.get(clip_id)
        if clip is None or (clip_id, event_id) not in event_ids or key in seen or key[2] < 0 or not key[3]:
            raise ValueError(f"Invalid actor label: {key}")
        event = next(item for item in events[clip_id] if item["event_id"] == event_id)
        role = "involved" if key[3] in event["ids"] else "distractor"
        pts = float(row["pts_s"])
        if row["role"] != role or not 0 <= pts <= float(clip["duration_s"]) + 0.1:
            raise ValueError(f"Invalid actor role or timestamp: {key}")
        state = row["visibility"]
        if state not in VISIBLE | UNSCORED:
            raise ValueError(f"Invalid visibility: {key}")
        bbox = None
        if state in VISIBLE:
            bbox = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            x1, y1, x2, y2 = bbox
            if not (0 <= x1 < x2 <= int(clip["width"]) and 0 <= y1 < y2 <= int(clip["height"])):
                raise ValueError(f"Invalid box: {key}")
        seen.add(key)
        actors[clip_id][event_id].append({
            **row, "frame_idx": key[2], "pts": pts, "bbox": bbox,
            "cls_id": int(row["class"]) if row["class"] else None,
        })
    for clip_id, items in events.items():
        for event in items:
            annotated_near = {
                row["actor_id"] for row in actors[clip_id][event["event_id"]]
                if row["bbox"] and abs(row["pts"] - event["t0"]) <= 0.5
            }
            if not event["ids"] <= annotated_near:
                raise ValueError(f"Missing visible actor boxes within 0.5 s: {clip_id}/{event['event_id']}")
    return events, actors


def _assignment(scores):
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if not scores or not scores[0]:
        return []
    matrix = np.asarray(scores, dtype=float)
    left, right = linear_sum_assignment(matrix, maximize=True)
    return [(i, j) for i, j in zip(left, right) if matrix[i, j] > 0]


def match_boxes(labels, boxes, iou_min):
    ious = [[bbox_iou(label["bbox"], box["bbox"]) for box in boxes] for label in labels]
    # Prioritize number of valid matches before total IoU.
    weight = len(labels) + 1
    return {
        labels[i]["actor_id"]: boxes[j]
        for i, j in _assignment([[weight + iou if iou >= iou_min else 0 for iou in row] for row in ious])
    }


def _tracks_to_actors(votes):
    tracks = sorted({track for track, _ in votes})
    actors = sorted({actor for _, actor in votes})
    return {tracks[i]: actors[j] for i, j in _assignment([
        [votes[track, actor] for actor in actors] for track in tracks
    ])}


def _matches_actors(track_ids, expected, mapping):
    return len(track_ids) == len(expected) and {mapping.get(tid) for tid in track_ids} == expected


def _local_actor_map(observations, timestamp):
    """Identify the currently displayed actors even if their earlier tracks broke."""
    votes = defaultdict(Counter)
    for pts, actor, track_id in observations:
        if abs(pts - timestamp) <= 0.25:
            votes[track_id][actor] += 1
    mapping = {}
    for tid, counts in votes.items():
        winners = counts.most_common(2)
        if len(winners) == 1 or winners[0][1] > winners[1][1]:
            mapping[tid] = winners[0][0]
    return mapping


def _score_event(event, labels, frames, iou_min):
    by_frame = defaultdict(list)
    for row in labels:
        by_frame[row["frame_idx"]].append(row)
    counts = Counter()
    strata = defaultdict(Counter)
    votes = Counter()
    seen_actors = {}
    missed_since = {}
    last_id = {}
    track_actors = defaultdict(set)
    track_matches = []
    confidence_bands = defaultdict(list)
    coverage_gap = 0.0
    ids = event["ids"]
    t0 = event["t0"]
    first_pts = min(row["pts"] for row in labels)
    last_pts = max(row["pts"] for row in labels)
    for index, group in sorted(by_frame.items()):
        row = frames.get(index, {})
        active = bool(row) and row["status"] not in SKIPPED
        pts = group[0]["pts"]
        visible = [label for label in group if label["bbox"] is not None]
        raw_matches = match_boxes(visible, row.get("proposals", []), iou_min)
        track_boxes = [box for box in row.get("boxes", []) if box.get("track_id") is not None]
        tracks = match_boxes(visible, track_boxes, iou_min)
        track_matches.extend((pts, actor, box["track_id"]) for actor, box in tracks.items())
        for actor, box in tracks.items():
            track_actors[box["track_id"]].add(actor)
            votes[box["track_id"], actor] += 1
        for label in visible:
            actor = label["actor_id"]
            detected_box = raw_matches.get(actor)
            if detected_box is not None:
                phase = "before" if pts < t0 - 0.15 else "after" if pts > t0 + 0.15 else "impact"
                confidence = detected_box.get("conf")
                if confidence is not None:
                    role = "involved" if actor in ids else "distractor"
                    confidence_bands[f"{role}:{phase}"].append(confidence)
            if actor not in ids:
                continue
            bbox = label["bbox"]
            width = bbox[2] - bbox[0]
            side = math.sqrt(width * (bbox[3] - bbox[1]))
            size = "small" if side < 32 else "medium" if side < 96 else "large"
            speed = "unknown"
            previous = seen_actors.get(actor)
            if previous and pts > previous["pts"]:
                old = previous["bbox"]
                movement = math.hypot(bbox[0] + bbox[2] - old[0] - old[2], bbox[1] + bbox[3] - old[1] - old[3]) / 2
                speed = "fast_image" if movement / (pts - previous["pts"]) / width >= 2 else "slow_image"
            seen_actors[actor] = label
            counts["visible_labeled"] += 1
            counts["sampling_keep"] += bool(row) and row["status"] != "sampling_skip"
            counts["gate_skip"] += row.get("status") == "motion_gate_skip"
            if not active:
                continue
            counts["detector_exposures"] += 1
            counts["detected"] += actor in raw_matches
            counts["tracked"] += actor in tracks
            if detected_box and label["cls_id"] is not None:
                counts["detector_class_errors"] += detected_box["cls_id"] != label["cls_id"]
            for key in (f"size:{size}", f"visibility:{label['visibility']}", f"motion:{speed}"):
                strata[key]["exposures"] += 1
                strata[key]["detected"] += actor in raw_matches
                strata[key]["tracked"] += actor in tracks
            if actor not in tracks:
                missed_since.setdefault(actor, pts)
                coverage_gap = max(coverage_gap, pts - missed_since[actor])
                continue
            if actor in missed_since:
                if actor in last_id:
                    counts["fragmentations"] += 1
                coverage_gap = max(coverage_gap, pts - missed_since.pop(actor))
            tid = tracks[actor]["track_id"]
            if actor in last_id:
                counts["id_switches"] += last_id[actor] != tid
            last_id[actor] = tid
        if abs(pts - t0) <= 0.5 and ids <= {label["actor_id"] for label in visible}:
            counts["co_visible"] += 1
            counts["co_sampled"] += active
            counts["co_detected"] += ids <= raw_matches.keys()
            counts["co_tracked"] += ids <= tracks.keys()
    mapping = _tracks_to_actors(votes)
    counts["merged_track_ids"] = sum(len(values) > 1 and bool(values & ids) for values in track_actors.values())
    counts["stable_matches"] = sum(mapping.get(tid) == actor for _, actor, tid in track_matches if actor in ids)
    before = {(actor, tid) for pts, actor, tid in track_matches if pts < t0}
    after = {(actor, tid) for pts, actor, tid in track_matches if pts > t0}
    counts["bridged_actors"] = len({actor for actor, _ in before & after if actor in ids})
    near = [row for row in frames.values() if first_pts <= row["video_time_s"] <= last_pts
            and abs(row["video_time_s"] - t0) <= 0.5]
    local_maps = [(row, _local_actor_map(track_matches, row["video_time_s"])) for row in near]
    candidate = any(_matches_actors(c["track_ids"], ids, local)
                    for row, local in local_maps for c in row.get("kinematic_candidates", []))
    selected_rows = [row for row, local in local_maps if _matches_actors(row.get("involved_track_ids", []), ids, local)]
    triggered = any(row.get("kinematic_trigger") for row in selected_rows)
    queued = any(row.get("alert_queued") for row in selected_rows)
    if not counts["co_visible"]:
        blocked_at = "no_co_visible_ground_truth"
    elif not counts["co_sampled"]:
        blocked_at = "sampling_or_motion"
    elif not counts["co_detected"]:
        blocked_at = "detector"
    elif not counts["co_tracked"]:
        blocked_at = "tracker"
    elif not triggered:
        blocked_at = "kinematic_selection_or_gate"
    elif not queued:
        blocked_at = "check_verifier_context_score_and_cooldown"
    else:
        blocked_at = None
    confidence_stats = {
        key: {"count": len(values), "min": min(values), "median": median(values), "max": max(values)}
        for key, values in confidence_bands.items()
    }
    return {
        "event_id": event["event_id"], "t0_s": t0, "actor_count": len(ids), "counts": dict(counts),
        "strata": {key: dict(value) for key, value in strata.items()}, "confidence": confidence_stats,
        "max_visible_track_gap_s": coverage_gap,
        "track_to_actor": mapping, "correct_candidate": candidate, "correct_selection": bool(selected_rows),
        "correct_trigger": triggered,
        "correct_queue": queued, "first_blocking_stage": blocked_at,
    }, track_matches


def score_clip(clip, trace, incidents, events, labels, iou_min=0.5, scored_duration_s=None):
    frames = {row["frame_idx"]: row for row in trace if row.get("frame_idx") is not None}
    scored = [_score_event(event, labels[event["event_id"]], frames, iou_min) for event in events]
    results = [result for result, _ in scored]
    summary = {"clip_id": clip["clip_id"], "camera_group": clip["camera_group"], "events": results}
    if incidents is None:
        return summary
    for tolerance in (0.5, 1.0):
        scores = []
        for event, (_, observations) in zip(events, scored):
            row = []
            for alert in incidents:
                timestamp = float(alert["impact_time_s"])
                delta = abs(timestamp - event["t0"])
                correct = _matches_actors(alert["involved_track_ids"], event["ids"], _local_actor_map(observations, timestamp))
                row.append(len(incidents) + 1 - delta if correct and delta <= tolerance else 0.0)
            scores.append(row)
        matches = _assignment(scores)
        summary[f"true_positive_{tolerance:g}s"] = len(matches)
        summary[f"time_errors_{tolerance:g}s"] = [
            float(incidents[j]["impact_time_s"]) - events[i]["t0"] for i, j in matches
        ]
        if results or clip["event_kind"] == "normal":
            summary[f"false_alerts_{tolerance:g}s"] = len(incidents) - len(matches)
    summary["negative_hours"] = (
        (scored_duration_s if scored_duration_s is not None else float(clip["duration_s"])) / 3600
        if clip["event_kind"] == "normal" else 0.0
    )
    return summary
