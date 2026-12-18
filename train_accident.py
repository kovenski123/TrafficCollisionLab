"""Train a causal impact-window baseline on ACCIDENT (Kaggle picekl/accident).

Usage (Colab/Kaggle GPU):
  python train_accident.py --data /path/to/accident --out models/impactnet.pt
"""

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from temporal import FRAMES, WINDOW_SECONDS, ImpactNet, clip_tensor, resize_rgb


def source_id(path):
    """Keep adjacent excerpts of the same source video in a single split."""
    stem = Path(path).stem
    prefix, sep, suffix = stem.rpartition("_")
    return prefix if sep and suffix.isdigit() else stem


def make_splits(rows, seed=42):
    ids = sorted({source_id(row["path"]) for row in rows})
    random.Random(seed).shuffle(ids)
    train_end = max(1, int(len(ids) * 0.7))
    val_end = max(train_end + 1, int(len(ids) * 0.85))
    groups = [set(ids[:train_end]), set(ids[train_end:val_end]), set(ids[val_end:])]
    return [[row for row in rows if source_id(row["path"]) in group] for group in groups]


def windows(rows, root):
    records = []
    for row in rows:
        path = root / row["path"]
        if not path.is_file():
            continue
        try:
            impact = float(row["accident_time"])
            duration = float(row["duration"])
        except (ValueError, KeyError):
            continue
        # A negative is a window ending BEFORE impact, not an unrelated
        # negative video. This proxy cannot certify the absence of all crashes.
        for end in (impact - 1.2, impact - 0.6):
            if WINDOW_SECONDS <= end < impact - 0.5:
                records.append((path, end, 0))
        for end in (impact + 0.4, impact + 1.0):
            if WINDOW_SECONDS <= end <= duration - 0.05:
                records.append((path, end, 1))
    return records


class AccidentWindows(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, end, label = self.records[index]
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not 1 <= fps <= 120:
                raise ValueError(f"Invalid FPS for {path}: {fps}")
            frames = []
            # Timestamps match the online monitor's sampling interval.
            for t in np.linspace(end - WINDOW_SECONDS, end, FRAMES):
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(t * fps)))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {path} at {t:.2f}s")
                frames.append(resize_rgb(frame))
            return clip_tensor(frames), torch.tensor(label, dtype=torch.float32)
        finally:
            cap.release()


def score(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    with torch.inference_mode():
        for clips, truth in loader:
            probabilities.extend(torch.sigmoid(model(clips.to(device))).cpu().tolist())
            labels.extend(truth.tolist())
    return probabilities, labels


def metrics(probabilities, labels, threshold):
    tp = sum(p >= threshold and y == 1 for p, y in zip(probabilities, labels))
    fp = sum(p >= threshold and y == 0 for p, y in zip(probabilities, labels))
    fn = sum(p < threshold and y == 1 for p, y in zip(probabilities, labels))
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {"precision": round(precision, 3), "recall": round(recall, 3),
            "f1": round(2 * precision * recall / (precision + recall), 3)
            if precision + recall else 0, "tp": tp, "fp": fp, "fn": fn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with metadata-real.csv and real_videos/")
    parser.add_argument("--out", type=Path, default=Path("models/impactnet.pt"))
    parser.add_argument("--max-videos", type=int, default=300, help="Limit subset for GPU/Colab; 0 uses all")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_videos < 0:
        parser.error("epochs/batch-size must be positive; max-videos must be nonnegative")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with (args.data / "metadata-real.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = [row for row in csv.DictReader(file) if (args.data / row["path"]).is_file()]
    # Subselect entire source groups, not independent excerpts.
    groups = sorted({source_id(row["path"]) for row in rows})
    random.Random(args.seed).shuffle(groups)
    if args.max_videos:
        selected, count = set(), 0
        for group in groups:
            selected.add(group)
            count += sum(source_id(row["path"]) == group for row in rows)
            if count >= args.max_videos:
                break
        rows = [row for row in rows if source_id(row["path"]) in selected]
    splits = make_splits(rows, args.seed)
    records = [windows(split, args.data) for split in splits]
    for name, split, items in zip(("train", "val", "test"), splits, records):
        print(f"{name}: {len(split)} clips, {len(items)} windows, "
              f"{sum(y for _, _, y in items)} positive")
        if not items or len({y for _, _, y in items}) < 2:
            raise ValueError(f"{name} lacks both pre-impact and post-impact windows. "
                             "Use more clips (--max-videos 0).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    loaders = [DataLoader(AccidentWindows(items), batch_size=args.batch_size,
                          shuffle=(i == 0), num_workers=0) for i, items in enumerate(records)]
    model = ImpactNet().to(device)
    positive = sum(y for _, _, y in records[0])
    negative = len(records[0]) - positive
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative / positive], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1, best_state, chosen_threshold = -1, None, 0.8
    for epoch in range(args.epochs):
        model.train()
        running = 0
        for clips, truth in loaders[0]:
            optimizer.zero_grad()
            loss = loss_fn(model(clips.to(device)), truth.to(device))
            loss.backward()
            optimizer.step()
            running += loss.item()
        probabilities, labels = score(model, loaders[1], device)
        choices = [(metrics(probabilities, labels, threshold)["f1"], threshold)
                   for threshold in (0.5, 0.6, 0.7, 0.8, 0.9)]
        f1, threshold = max(choices)
        print(f"epoch {epoch+1}: train_loss={running/len(loaders[0]):.4f} "
              f"val={metrics(probabilities, labels, threshold)} threshold={threshold}")
        if f1 > best_f1:
            best_f1, chosen_threshold = f1, threshold
            best_state = {key: tensor.cpu().clone() for key, tensor in model.state_dict().items()}
    model.load_state_dict(best_state)
    probabilities, labels = score(model, loaders[2], device)
    result = metrics(probabilities, labels, chosen_threshold)
    print("Held-out window test (NOT event-level or live-stream evaluation):", result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": "ImpactNet-v1", "state_dict": best_state,
                "threshold": chosen_threshold, "window_seconds": WINDOW_SECONDS,
                "frames": FRAMES, "seed": args.seed, "test_window_metrics": result}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(
        {"dataset": "ACCIDENT real subset", "max_videos": args.max_videos,
         "split_clips": [len(split) for split in splits],
         "split_windows": [len(items) for items in records],
         "threshold_from_validation": chosen_threshold, "test_window_metrics": result,
         "warning": "Pre-impact windows are proxy negatives. No continuous-stream false-alarm rate measured."},
        indent=2), encoding="utf-8")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
