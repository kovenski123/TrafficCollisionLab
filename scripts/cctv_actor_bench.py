"""Run with `python -m scripts.cctv_actor_bench --help` from the repository root."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from collections import Counter

from src.streaming.actor_bench_data import (
    MANIFEST_FIELDS, inventory, load_manifest, read_jsonl, review_clip, sha256, write_csv, write_jsonl,
)
from src.streaming.actor_bench_replay import (
    baseline_config, cache_file, cache_proposals, candidate_configs, replay, schedule,
)
from src.streaming.actor_bench_score import labels_for, score_clip


def _select(args):
    clips = load_manifest(args.manifest)
    if not clips:
        raise ValueError("Manifest contains no clips")
    ids = getattr(args, "clip", None)
    if ids:
        return {clip_id: clips[clip_id] for clip_id in dict.fromkeys(ids)}
    return clips


def make_inventory(args):
    rows = inventory(args.accident_metadata, args.accident_root, args.sample_root, args.so_tad, args.extra,
                     args.check_near_duplicates)
    if args.output.exists():
        raise ValueError("Inventory output already exists; use a new file to preserve reviewed fields")
    write_csv(args.output, MANIFEST_FIELDS, rows)
    print(dict(Counter(row["split"] for row in rows)))


def make_cache(args):
    for clip_id, clip in _select(args).items():
        path = cache_file(args.output, clip_id, args.imgsz)
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                recorded = json.loads(stream.readline())
            if (
                recorded.get("sha256") != clip["sha256"] or sha256(clip["path"]) != clip["sha256"]
                or recorded.get("weights_sha256") != sha256(args.weights) or recorded.get("conf_floor") != args.floor
                or recorded.get("device") != args.device or recorded.get("imgsz") != args.imgsz
                or recorded.get("ultralytics") != importlib.metadata.version("ultralytics")
            ):
                raise ValueError(f"Cache provenance mismatch: {path}; choose a different output directory")
            print(f"Reuse {path}", flush=True)
            continue
        write_jsonl(path, cache_proposals(clip, args.weights, args.imgsz, args.floor, args.device))
        print(f"Cached {clip_id} ({args.imgsz})", flush=True)


def _load_cache(args, clip):
    header, *rows = read_jsonl(cache_file(args.cache, clip["clip_id"], args.imgsz))
    if (
        header["kind"] != "cache" or header["schema"] != 1 or header["imgsz"] != args.imgsz
        or header["clip_id"] != clip["clip_id"] or header["sha256"] != clip["sha256"]
        or header["ultralytics"] != importlib.metadata.version("ultralytics")
        or float(clip["fps"]) != header["fps"] or not rows
        or [row["frame_idx"] for row in rows] != list(range(len(rows)))
    ):
        raise ValueError(f'Incompatible cache: {clip["clip_id"]}')
    return header, rows


def make_review(args):
    labels = {}
    if args.actors and args.events:
        _, labels = labels_for(load_manifest(args.manifest), args.actors, args.events)
    for clip_id, clip in _select(args).items():
        folder = args.output / clip_id
        if (folder / "review.mp4").is_file() and (folder / "actors.csv").is_file():
            print(f"Reuse {folder}", flush=True)
            continue
        if args.edge_trace:
            trace = read_jsonl(args.edge_trace / clip_id / args.variant / "trace.jsonl")
        else:
            header, rows = _load_cache(args, clip)
            if args.conf < header["conf_floor"]:
                raise ValueError("Review confidence is below cache floor")
            trace = replay(clip, schedule(clip, rows, float(clip["fps"])), baseline_config(args.tracker), args.conf)
        review_clip(clip, trace, folder, (row for group in labels.get(clip_id, {}).values() for row in group))
        print(f"Review: {folder}", flush=True)


def _validate(args):
    clips = _select(args)
    events, _ = labels_for(clips, args.actors, args.events)
    print(f"{sum(map(len, events.values()))} reviewed events across {len(events)} clips")


def _check_sweep(args, clips, events):
    if args.diagnostic:
        if any(row["split"] == "independent" for row in clips.values()):
            raise ValueError("Independent clips are scored only on locked Edge traces")
        if (args.count or args.yaml) and any(row["split"] == "reference" for row in clips.values()):
            raise ValueError("Reference clips permit only the stock tracker sanity check (--count 0)")
        return
    if not clips or any(row["split"] != args.split for row in clips.values()):
        raise ValueError(f"Select only clips in the {args.split} split")
    missing = [clip_id for clip_id, row in clips.items() if row["event_kind"] == "impact" and not events[clip_id]]
    if missing or not any(events.values()):
        raise ValueError(f"Sweep needs reviewed actor/event labels. Missing: {', '.join(missing)}")
    if args.split == "validation" and not args.yaml:
        raise ValueError("Validation requires a shortlist of explicit --yaml configurations")


def sweep(args):
    from ultralytics.utils import YAML

    clips = _select(args)
    events, actors = labels_for(load_manifest(args.manifest), args.actors, args.events)
    _check_sweep(args, clips, events)
    schedules = {}
    headers = {}
    for clip_id, clip in clips.items():
        header, rows = _load_cache(args, clip)
        headers[clip_id] = header
        schedules[clip_id] = list(schedule(clip, rows, args.fps, args.legacy_stride, args.motion_gate))
    floor = max(header["conf_floor"] for header in headers.values())
    if args.conf is not None and args.conf < floor:
        raise ValueError("Detection confidence is below cache floor")
    cadences = [
        sum(row["status"] == "sampled" for row in rows) / max(0.01, float(clips[key]["duration_s"]))
        for key, rows in schedules.items()
    ]
    proposed_cadence = max(1.0, statistics.median(cadences))
    configs = (
        [(path.stem, YAML.load(path)) for path in args.yaml] if args.yaml else
        [(f"{name}-baseline" if tag == "baseline" else tag, cfg)
         for name in ("botsort", "bytetrack")
         for tag, cfg in candidate_configs(name, proposed_cadence, args.count, args.seed)]
    )
    if len({tag for tag, _ in configs}) != len(configs):
        raise ValueError("Tracker configuration names must be unique")
    versions = {
        "argv": sys.argv, "seed": args.seed, "source_revision": _revision(),
        "nominal_tracker_cadence_for_buffer": proposed_cadence, "cache": headers,
        "manifest_sha256": sha256(args.manifest), "actors_sha256": sha256(args.actors),
        "events_sha256": sha256(args.events), "code_sha256": _code_hashes(),
        "tracker_yaml_sha256": {str(path): sha256(path) for path in args.yaml or []},
    }
    run_file = args.output / "run.json"
    if run_file.exists():
        old = json.loads(run_file.read_text(encoding="utf-8"))
        if any(old.get(key) != versions[key] for key in versions if key != "source_revision"):
            raise ValueError("Sweep inputs have changed; use a fresh output directory")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        run_file.write_text(json.dumps(versions, indent=2), encoding="utf-8")
    totals, detail = [], []
    for tag, cfg in configs:
        conf = args.conf
        if conf is None:
            conf = 0.25 if tag.endswith("-baseline") else min(0.08, cfg["track_low_thresh"])
        if conf < floor:
            raise ValueError(f"Confidence for {tag} is below cache floor")
        YAML.save(args.output / f"{tag}.yaml", cfg)
        per_config_path = args.output / "per_config" / f"{tag}.jsonl"
        if per_config_path.exists():
            per_config = read_jsonl(per_config_path)
        else:
            per_config = []
            for clip_id, clip in clips.items():
                trace = list(replay(clip, schedules[clip_id], cfg, conf, args.small_box_filter))
                if args.save_traces:
                    write_jsonl(args.output / "tracks" / tag / f"{clip_id}.jsonl", trace)
                score = score_clip(clip, trace, None, events[clip_id], actors[clip_id], args.iou)
                counts = Counter(row["status"] for row in trace)
                per_config.append({"config": tag, "detector_conf": conf, "status_counts": counts, **score})
            write_jsonl(per_config_path, per_config)
        detail.extend(per_config)
        scores = [event for score in per_config for event in score["events"]]
        summed = Counter()
        for item in scores:
            summed.update(item["counts"])
        totals.append({
            "config": tag, "detector_conf": conf, "reviewed_events": len(scores),
            "correct_candidate_events": sum(row["correct_candidate"] for row in scores) if scores else None,
            "correct_trigger_events": sum(row["correct_trigger"] for row in scores) if scores else None,
            "id_switches": summed["id_switches"] if scores else None,
            "fragmentations": summed["fragmentations"] if scores else None,
            "merged_track_ids": summed["merged_track_ids"] if scores else None,
            "actor_recall_given_detection_exposure": (
                summed["detected"] / summed["detector_exposures"] if summed["detector_exposures"] else None
            ),
            "stable_track_recall_given_detection_exposure": (
                summed["stable_matches"] / summed["detector_exposures"] if summed["detector_exposures"] else None
            ),
        })
    if not args.diagnostic:
        totals.sort(key=lambda row: (
            -row["correct_trigger_events"], row["merged_track_ids"], row["id_switches"],
            -(row["stable_track_recall_given_detection_exposure"] or 0),
        ))
    write_csv(args.output / "summary.csv", tuple(totals[0]), totals)
    write_jsonl(args.output / "per_clip.jsonl", detail)
    print(f"{len(configs)} tracker configurations × {len(clips)} clips; "
          f"{sum(len(events[key]) for key in clips)} reviewed events")


def _revision():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def _code_hashes():
    files = [
        Path(__file__), Path("src/kinematics_tracker.py"), Path("src/ring_buffer.py"),
        *sorted(Path("src/streaming").glob("actor_bench_*.py")),
        Path("src/streaming/edge_cctv_ingestion.py"), Path("src/streaming/replay_timing.py"),
        Path("models/botsort_cctv.yaml"), Path("models/bytetrack_cctv.yaml"),
    ]
    return {path.name: sha256(path) for path in files}


def edge_variants():
    fixed = ["--verifier-window-s", "1.4"]
    timestamp = ["--timestamp-sampling", *fixed]
    control = ["--disable-motion-gate", "--disable-small-roi-zoom"]
    return {
        "baseline": [],
        "legacy-weak": ["--detector-conf", ".08"],
        "legacy-dense": ["--target-fps", "120", "--detector-conf", ".08"],
        "native": ["--target-fps", "120", *timestamp],
        "native-weak": ["--target-fps", "120", "--detector-conf", ".08", *timestamp],
        "native-raw": ["--target-fps", "120", *timestamp, *control],
        "fps10": ["--target-fps", "10", *timestamp, *control],
        "fps15": ["--target-fps", "15", *timestamp, *control],
        "fps20": ["--target-fps", "20", *timestamp, *control],
        "img640": ["--detector-imgsz", "640", *timestamp, *control],
        "img1280": ["--detector-imgsz", "1280", *timestamp, *control],
        "conf15": ["--detector-conf", ".15", *timestamp, *control],
        "conf05": ["--detector-conf", ".05", *timestamp, *control],
        "bytetrack": ["--tracker", "bytetrack", *timestamp],
        "zoom-off": ["--disable-small-roi-zoom", *timestamp],
        "time-control": timestamp,
        "merge-roi": ["--merge-roi-tracks", *timestamp],
        "adaptive": ["--burst-fps", "25", *timestamp],
        "small-box-filter": ["--enable-small-box-motion-filter", *timestamp],
    }


def _edge_stats(trace, elapsed):
    from numpy import percentile

    frames = [row for row in trace if row.get("frame_idx") is not None]
    active = [row for row in frames if row["status"] not in {"sampling_skip", "motion_gate_skip"}]
    processed = [row for row in frames if row["status"] != "sampling_skip"]
    duration = frames[-1]["video_time_s"] - frames[0]["video_time_s"] if frames else 0
    proposals = [box for row in active for box in row.get("proposals", [])]
    processing = [row["processing_ms"] for row in processed if row.get("processing_ms") is not None]
    lag = [row["replay_lag_ms"] for row in processed if row.get("replay_lag_ms") is not None]
    emissions = [row for row in trace if row["status"] == "incident_emitted"]
    queue_wait = [row["queue_to_emit_ms"] for row in emissions if "queue_to_emit_ms" in row]
    return {
        "decoded": len(frames), "processed": len(processed), "yolo_updates": len(active),
        "yolo_fps": round(max(0, len(active) - 1) / duration, 3) if duration > 0 else None,
        "motion_skips": len(processed) - len(active), "proposals": len(proposals),
        "stage2_scores": sum(row.get("verifier_score") is not None for row in active),
        "alerts": len(emissions), "alert_times_s": json.dumps([row["video_time_s"] for row in emissions]),
        "p95_queue_to_emit_ms": round(float(percentile(queue_wait, 95)), 2) if queue_wait else None,
        "p50_process_ms": round(float(percentile(processing, 50)), 2) if processing else None,
        "p95_process_ms": round(float(percentile(processing, 95)), 2) if processing else None,
        "p95_replay_lag_ms": round(float(percentile(lag, 95)), 2) if lag else None,
        "last_replay_lag_ms": round(lag[-1], 2) if lag else None,
        "observed_max_update_gap_s": round(max(
            (b["video_time_s"] - a["video_time_s"] for a, b in zip(active, active[1:])), default=0.0
        ), 3) if len(active) > 1 else None,
        "wall_s_including_startup": round(elapsed, 3),
    }


def run_edge(args):
    clips = _select(args)
    variants = edge_variants()
    if args.extra:
        variants = {"custom": args.extra}
    summary = []
    for clip_id, clip in clips.items():
        if sha256(clip["path"]) != clip["sha256"]:
            raise ValueError(f"Video has changed: {clip_id}")
        selected = args.variant or list(variants)
        if clip["split"] == "independent" and (len(selected) != 1 or not args.locked):
            raise ValueError("Independent evaluation requires a single locked configuration (--locked)")
        for name in selected:
            folder = args.output / clip_id / name
            done = folder / "result.json"
            trace = folder / "trace.jsonl"
            incidents = folder / "incidents.jsonl"
            cmd = [
                sys.executable, "-m", "src.streaming.edge_cctv_ingestion", "--source", clip["path"],
                "--camera-id", clip_id, "--weights", str(args.weights), "--verifier-ckpt", str(args.verifier),
                "--dry-run", "--frame-trace-jsonl", str(trace), "--output-jsonl", str(incidents), *variants[name],
            ]
            if args.paced:
                cmd.append("--replay")
            custom_yaml = next(
                (token.partition("=")[2] if "=" in token else cmd[i + 1]
                 for i, token in enumerate(cmd[:-1]) if token.partition("=")[0] == "--tracker-yaml"), None
            )
            if cmd[-1].startswith("--tracker-yaml="):
                custom_yaml = cmd[-1].partition("=")[2]
            provenance = {
                "command": cmd, "source_revision": _revision(), "video_sha256": clip["sha256"],
                "weights_sha256": sha256(args.weights), "verifier_sha256": sha256(args.verifier),
                "ultralytics": importlib.metadata.version("ultralytics"), "paced": args.paced,
                "code_sha256": _code_hashes(), "custom_tracker_sha256": sha256(custom_yaml) if custom_yaml else None,
            }
            if done.exists():
                old = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                if any(old.get(key) != provenance[key] for key in provenance if key != "source_revision"):
                    raise ValueError(f"Replay parameters have changed: {folder}; use a fresh output directory")
                summary.append(json.loads(done.read_text(encoding="utf-8")))
                continue
            folder.mkdir(parents=True, exist_ok=False)
            (folder / "run.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
            t0 = time.monotonic()
            env = {**os.environ, "CCTV_EVIDENCE_DIR": str(folder / "evidence"), "PYTHONUTF8": "1"}
            with (folder / "edge.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            row = {"clip_id": clip_id, "variant": name, **_edge_stats(read_jsonl(trace), time.monotonic() - t0)}
            footer = next((line for line in (folder / "edge.log").read_text(encoding="utf-8").splitlines()
                           if line.startswith("[EdgeCCTV] Done. stats=")), "")
            row["gpu_peak_torch_mib"] = (
                json.loads(footer.split("stats=", 1)[1].rsplit(" emitted=", 1)[0]).get("gpu_peak_torch_mib")
                if footer else None
            )
            done.write_text(json.dumps(row), encoding="utf-8")
            summary.append(row)
            print(f'{clip_id} / {name}: {row["yolo_updates"]} YOLO updates; {row["alerts"]} alerts', flush=True)
    fields = tuple(dict.fromkeys(key for row in summary for key in row))
    write_csv(args.output / "summary.csv", fields, summary)


def parity(args):
    from src.streaming.actor_bench_score import match_boxes

    clip = _select(args)[args.clip[0]]
    header, raw = _load_cache(args, clip)
    if header["conf_floor"] > 0.25:
        raise ValueError("Baseline parity requires a cache floor at or below 0.25")
    native = {row["frame_idx"]: row for row in read_jsonl(args.trace) if row.get("frame_idx") is not None}
    cached = replay(clip, schedule(clip, raw, 10, legacy=True, gate=True), baseline_config("botsort"), 0.25)
    counters = Counter(dict.fromkeys((
        "compared", "missing_direct", "extra_direct", "schedule_differences", "proposals_differences",
        "boxes_differences", "track_id_mapping_differences", "kinematic_selection_differences",
    ), 0))
    track_map = {}
    inverse = {}
    for row in cached:
        i = row["frame_idx"]
        direct = native.pop(i, None)
        if direct is None:
            counters["missing_direct"] += 1
            continue
        counters["compared"] += 1
        for name in ("sampling_skip", "motion_gate_skip"):
            counters["schedule_differences"] += (row["status"] == name) != (direct["status"] == name)
        for field in ("proposals", "boxes"):
            left = [box for box in row.get(field, []) if box.get("origin") != "roi_frame_box"]
            right = [box for box in direct.get(field, []) if box.get("origin") != "roi_frame_box"]
            match = match_boxes([{**box, "actor_id": j} for j, box in enumerate(left)], right, 0.999)
            if len(match) != len(left) or len(match) != len(right):
                counters[f"{field}_differences"] += 1
            if field == "boxes":
                for j, box in match.items():
                    tid, direct_tid = left[j]["track_id"], box["track_id"]
                    if track_map.setdefault(tid, direct_tid) != direct_tid or inverse.setdefault(direct_tid, tid) != tid:
                        counters["track_id_mapping_differences"] += 1
        expected = {track_map.get(tid) for tid in row.get("involved_track_ids", [])}
        counters["kinematic_selection_differences"] += expected != set(direct.get("involved_track_ids", []))
    counters["extra_direct"] = len(native)
    print(json.dumps(counters, indent=2))


def evaluate_edge(args):
    clips = _select(args)
    events, actors = labels_for(load_manifest(args.manifest), args.actors, args.events)
    rows = []
    for clip_id, clip in clips.items():
        folder = args.edge_trace / clip_id / args.variant
        provenance = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if provenance["video_sha256"] != clip["sha256"]:
            raise ValueError(f"Trace belongs to a different video: {clip_id}")
        trace = read_jsonl(folder / "trace.jsonl")
        incidents = folder / "incidents.jsonl"
        alerts = read_jsonl(incidents) if incidents.exists() else []
        times = [row["video_time_s"] for row in trace if row.get("frame_idx") is not None]
        duration = times[-1] - times[0] + 1 / float(clip["fps"]) if times else 0
        rows.append(score_clip(clip, trace, alerts, events[clip_id], actors[clip_id], args.iou, duration))
    write_jsonl(args.output, rows)
    hours = sum(row["negative_hours"] for row in rows)
    neg_alerts = sum(row.get("false_alerts_0.5s", 0) for row in rows if row["negative_hours"])
    pos = sum(len(row["events"]) for row in rows)
    correct = sum(row["true_positive_0.5s"] for row in rows)
    by_camera = {}
    for row in rows:
        group = by_camera.setdefault(row["camera_group"], Counter())
        group["reviewed_events"] += len(row["events"])
        group["true_positive"] += row["true_positive_0.5s"]
    verified = all(clip["camera_verified"] == "yes" for clip in clips.values() if clip["clip_id"] in events)
    groups = [group for group in by_camera.values() if group["reviewed_events"]]
    interval = None
    if verified and len(groups) >= 5:
        from numpy import percentile

        rng = random.Random(363)
        samples = [rng.choices(groups, k=len(groups)) for _ in range(2000)]
        rates = [sum(g["true_positive"] for g in sample) / sum(g["reviewed_events"] for g in sample)
                 for sample in samples]
        interval = percentile(rates, [2.5, 97.5]).tolist()
    print(json.dumps({
        "reviewed_events": pos, "correct_actor_and_time_0.5s": correct if pos else None,
        "event_recall_0.5s": correct / pos if pos else None, "camera_bootstrap_95pct": interval,
        "negative_hours": hours, "false_alerts_on_negative": neg_alerts,
        "false_alerts_per_hour": neg_alerts / hours if hours else None, "by_camera": by_camera,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inv = commands.add_parser("inventory")
    inv.add_argument("--accident-metadata", type=Path, default=Path("samples/metadata-real.csv"))
    inv.add_argument("--accident-root", type=Path, default=Path("runtime_data/actor-bench/accident-train"))
    inv.add_argument("--sample-root", type=Path, default=Path("samples"))
    inv.add_argument("--so-tad", type=Path)
    inv.add_argument("--extra", type=Path)
    inv.add_argument("--check-near-duplicates", action="store_true", help="Flag perceptually similar local clips")
    inv.add_argument("--output", type=Path, required=True)
    inv.set_defaults(action=make_inventory)
    cache = commands.add_parser("cache")
    review = commands.add_parser("review")
    validate = commands.add_parser("validate")
    tune = commands.add_parser("sweep")
    edge = commands.add_parser("edge")
    score = commands.add_parser("score")
    compare = commands.add_parser("parity", help="Compare cached and direct baseline Edge inputs and tracks")
    for command in (cache, review, validate, tune, edge, score, compare):
        command.add_argument("--manifest", type=Path, required=True)
    for command in (cache, review, tune, edge, score):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--clip", action="append", help="Select a clip ID; can be repeated")
    for command in (validate, tune, score):
        command.add_argument("--actors", type=Path, required=True)
        command.add_argument("--events", type=Path, required=True)
    for command in (cache, edge):
        command.add_argument("--weights", type=Path, default=Path("models/yolo26s.pt"))
    for command in (cache, review, tune):
        command.add_argument("--imgsz", type=int, default=960)
    for command in (review, tune):
        command.add_argument("--cache", type=Path)
    for command in (tune, score):
        command.add_argument("--iou", type=float, default=0.5)
    cache.add_argument("--floor", type=float, default=0.03)
    cache.add_argument("--device", default="0", help="0 for first GPU, or cpu")
    cache.set_defaults(action=make_cache)
    review.add_argument("--tracker", choices=("botsort", "bytetrack"), default="botsort")
    review.add_argument("--conf", type=float, default=0.08)
    review.add_argument("--edge-trace", type=Path)
    review.add_argument("--variant", default="baseline")
    review.add_argument("--actors", type=Path)
    review.add_argument("--events", type=Path)
    review.set_defaults(action=make_review)
    validate.set_defaults(action=_validate)
    tune.add_argument("--split", choices=("dev", "validation"), default="dev")
    tune.add_argument("--fps", type=float, default=15)
    tune.add_argument("--legacy-stride", action="store_true")
    tune.add_argument("--motion-gate", action="store_true")
    tune.add_argument("--small-box-filter", action="store_true")
    tune.add_argument("--conf", type=float)
    tune.add_argument("--count", type=int, default=40)
    tune.add_argument("--seed", type=int, default=363)
    tune.add_argument("--yaml", action="append", type=Path)
    tune.add_argument("--save-traces", action="store_true")
    tune.add_argument("--diagnostic", action="store_true", help="Smoke test only; do not rank results")
    tune.set_defaults(action=sweep)
    edge.add_argument("--variant", action="append", choices=tuple(edge_variants()))
    edge.add_argument("--verifier", type=Path, default=Path("models/r2plus1d_crash_verifier.pt"))
    edge.add_argument("--paced", action="store_true")
    edge.add_argument("--locked", action="store_true", help="Evaluate one frozen configuration on independent clips")
    edge.add_argument("--extra", nargs=argparse.REMAINDER, help="Options for a custom Edge replay (must be last)")
    edge.set_defaults(action=run_edge)
    score.add_argument("--edge-trace", type=Path, required=True)
    score.add_argument("--variant", default="baseline")
    score.set_defaults(action=evaluate_edge)
    compare.add_argument("--clip", action="append", required=True)
    compare.add_argument("--cache", type=Path, required=True)
    compare.add_argument("--imgsz", type=int, default=960)
    compare.add_argument("--trace", type=Path, required=True)
    compare.set_defaults(action=parity)
    args = parser.parse_args()
    if (args.command == "sweep" or (args.command == "review" and not args.edge_trace)) and not args.cache:
        parser.error("--cache is required")
    if args.command == "edge" and args.extra and args.variant:
        parser.error("--extra and --variant cannot be combined")
    if args.command == "edge" and args.extra:
        allowed = {
            flag for options in edge_variants().values() for flag in options if flag.startswith("--")
        } | {"--tracker-yaml"}
        if any(option.startswith("--") and option.partition("=")[0] not in allowed for option in args.extra):
            parser.error("--extra accepts experimental detector, tracker and timing options only")
    if args.command == "review" and bool(args.actors) != bool(args.events):
        parser.error("--actors and --events must be passed together")
    if args.command == "parity" and len(args.clip) != 1:
        parser.error("parity compares one clip at a time")
    if hasattr(args, "fps") and (not math.isfinite(args.fps) or args.fps <= 0 or args.count < 0):
        parser.error("FPS must be positive and count nonnegative")
    if hasattr(args, "iou") and not 0 < args.iou <= 1:
        parser.error("IoU must be in (0, 1]")
    if hasattr(args, "floor") and not 0 < args.floor <= 1:
        parser.error("Cache floor must be in (0, 1]")
    if getattr(args, "conf", None) is not None and not 0 < args.conf <= 1:
        parser.error("Detection confidence must be in (0, 1]")
    try:
        args.action(args)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
