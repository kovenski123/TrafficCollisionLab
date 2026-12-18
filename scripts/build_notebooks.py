"""Build self-contained Google Colab Pro notebooks from modular src/*.py files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
NB_DIR = ROOT / "notebooks"


def _md_cell(text: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def _code_cell(code: str) -> Dict[str, Any]:
    lines = [line + "\n" for line in code.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _make_notebook(cells: List[Dict[str, Any]], gpu: bool = True) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "colab": {"provenance": [], "gpuType": "L4" if gpu else "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": meta,
        "cells": cells,
    }


def _embed_src_files_code(file_names: List[str], target_base: str = "/content/traffic_bigdata") -> str:
    """Return a clean Python cell that materializes src/*.py into target_base/src/ on Colab."""
    payload = {}
    for name in file_names:
        payload[name] = (SRC_DIR / name).read_text(encoding="utf-8")
    encoded_json = json.dumps(payload, ensure_ascii=False)
    return f"""import importlib
import json
import linecache
import os
import sys
from pathlib import Path

BASE_DIR = Path("{target_base}")
SRC_DIR = BASE_DIR / "src"
SRC_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDED_SOURCES = json.loads({encoded_json!r})
for fname, content in EMBEDDED_SOURCES.items():
    (SRC_DIR / fname).write_text(content, encoding="utf-8")

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
os.environ["PYTHONPATH"] = str(BASE_DIR)

# Purge cached src.* modules so re-running cells without kernel restart always loads fresh code
for _mod in [k for k in list(sys.modules) if k == "src" or k.startswith("src.")]:
    del sys.modules[_mod]
importlib.invalidate_caches()
linecache.clearcache()

print(f"Da khoi tao {{len(EMBEDDED_SOURCES)}} module trong {{SRC_DIR}}")
"""


def build_notebook_01() -> Path:
    cells = [
        _md_cell(
            """# Notebook 01: Huan luyen Mo hinh Xac thuc Tai nan 3D CNN `R(2+1)D-18` (Colab Pro - 200 Compute Units)

Notebook nay huan luyen **Tang 2 (Spatio-Temporal Crash Verifier)** cho he thong Big Data phat hien tai nan giao thong thoi gian thuc.

### Chien luoc tiet kiem 200 diem tin dung Colab Pro:
1. **Buoc 1 (Smoke Test tren CPU ~0.1 CU/gio):** De `SMOKE_TEST_CPU = True`, chay thu toan bo pipeline trong ~45 giay de chac chan khong loi truoc khi bat GPU.
2. **Buoc 2 (Train chinh thuc tren GPU L4 ~4.5 CU/gio):** Chuyen Runtime sang **L4 GPU (24GB VRAM)**, doi `SMOKE_TEST_CPU = False` -> tu dong dung `bfloat16` mixed precision.
3. **TADBench:** Gan Google Drive o o 2 de doc ZIP va luu checkpoint. Notebook giai nen du lieu vao `/content/datasets`.
4. **Tu dong ngat GPU (`AUTO_DISCONNECT_AFTER_TRAIN = True`):** Chi ngat khi da train du lieu that va checkpoint nam tren Drive."""
        ),
        _code_cell(
            """# 1. Kiem tra phan cung & uoc tinh muc tieu hao Compute Units (Colab Pro)
import os
import torch

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = torch.cuda.is_bf16_supported()
    est_cu = "~4.5 CU/h (Toi uu nhat!)" if "L4" in gpu_name else ("~1.5 CU/h" if "T4" in gpu_name else "~13-15 CU/h (Can nhac ha xuong L4)")
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {bf16_ok} | Uoc tinh: {est_cu}")
else:
    print("Runtime: CPU (~0.1 CU/h - Phu hop de chay Smoke Test truoc khi bat GPU L4)")

!df -h /content | tail -n 1"""
        ),
        _code_cell(
            """# 2. Gan Google Drive va cai dat thu vien
from pathlib import Path

SMOKE_TEST_CPU = not torch.cuda.is_available()  # Tu dong train TADBench that khi bat GPU L4, smoke test khi chay CPU!
DRIVE_MYDRIVE = Path("/content/drive/MyDrive")
DRIVE_PROJECT_DIR = DRIVE_MYDRIVE / "TrafficAccidentBigData"
DRIVE_MOUNTED = False
DRIVE_MODELS_DIR = (
    Path("/content/traffic_bigdata/smoke_models") if SMOKE_TEST_CPU else DRIVE_PROJECT_DIR / "models" / "tad"
)

def require_training_drive():
    if not DRIVE_MOUNTED or not DRIVE_MYDRIVE.is_dir():
        raise RuntimeError("Chua gan Google Drive. Chay lai o 2 va cap quyen bang tai khoan co du lieu.")

if not SMOKE_TEST_CPU:
    from google.colab import drive

    try:
        drive.mount(str(DRIVE_MYDRIVE.parent))
    except Exception as exc:
        raise RuntimeError(f"Khong gan duoc Google Drive: {exc}. Chay lai o 2 va chap nhan yeu cau cap quyen.") from exc
    if not DRIVE_MYDRIVE.is_dir():
        raise RuntimeError(f"Google Drive chua co {DRIVE_MYDRIVE}. Kiem tra cap quyen va chay lai o 2.")

DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MOUNTED = not SMOKE_TEST_CPU
!pip install -q opencv-python-headless scikit-learn matplotlib
print("Thu muc luu trong so ben vung:", DRIVE_MODELS_DIR)"""
        ),
        _code_cell(
            _embed_src_files_code(
                ["__init__.py", "config.py", "crash_verifier.py", "tad_dataset.py", "so_tad_dataset.py", "cctv_datasets.py"]
            )
        ),
        _md_cell(
            """### 3. Tai & Gop Da-bo Du lieu CCTV v3 (TADBench + SO-TAD train + CADP + UA-DETRAC)
- Dat `SMOKE_TEST_CPU = True` de test nhanh 45s bang du lieu mo phong.
- Khi train GPU:
  - Tu dong doc **TADBench** tu `MyDrive/TrafficAccidentBigData/datasets/TAD-benchmark.zip`.
  - Tu dong tai chọn loc **SO-TAD train** qua HTTP range-request tu HuggingFace (khoa cung 30 clip SO-TAD Test, khong bao gio lot vao train/val).
  - Neu ban de san **CADP** hoac **UA-DETRAC** (thu muc hoac `.zip`) trong `MyDrive/TrafficAccidentBigData/datasets/`, notebook tu dong nap va gop; khong co thi bo qua an toan.
- Tu dong khu trung (SHA-256 + 3-frame dHash) voi ca **TADBench Test (32)** va **SO-TAD Test (30)**, chia **Validation can bang 50/50** tach theo camera."""
        ),
        _code_cell(
            """from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from src.cctv_datasets import build_v3_cctv_splits, load_cadp_samples, load_normal_cctv_samples
from src.crash_verifier import discover_cctv_splits, generate_synthetic_training_clips
from src.so_tad_dataset import prepare_so_tad_samples, prepare_so_tad_train_samples
from src.tad_dataset import discover_tad_splits, prepare_tad_dataset

LOCAL_DATA_DIR = Path("/content/datasets")
DATASET_OVERRIDE = ""          # Tuy chon: TAD-benchmark.zip hoac thu muc da giai nen.
SO_TAD_OVERRIDE = ""           # Tuy chon: thu muc SO-TAD_test (30 clip test mu).
ENABLE_SOTAD_TRAIN = True      # Tu dong tai SO-TAD train qua HF range-request (loai tru 30 clip test).
SOTAD_TRAIN_MAX_POS = 180
SOTAD_TRAIN_MAX_NEG = 240
SOTAD_TRAIN_OVERRIDE = ""      # Tuy chon: thu muc SO-TAD train da tai san.
CADP_SOURCE = ""               # Tuy chon: thu muc hoac CADP.zip tren Drive.
UA_DETRAC_SOURCE = ""          # Tuy chon: thu muc hoac UA-DETRAC.zip tren Drive.
EXTRA_NORMAL_CCTV_SOURCE = ""  # Tuy chon: AI City hoac CCTV binh thuong bo sung.

def _resolve_optional_drive_source(override: str, names: tuple[str, ...]):
    if override and str(override).strip():
        return Path(override)
    ds_dir = DRIVE_PROJECT_DIR / "datasets"
    for name in names:
        cand = ds_dir / name
        if cand.exists():
            return cand
    return None

so_tad_test_samples = []
if SMOKE_TEST_CPU:
    print("[Smoke Test] Dang tao 40 video CCTV mo phong de test nhanh...")
    dataset_root = generate_synthetic_training_clips(LOCAL_DATA_DIR / "smoke", num_per_class=20)
    splits = discover_cctv_splits(dataset_root, clip_len=16, seed=42)
else:
    if not torch.cuda.is_available():
        raise RuntimeError("Hay chon GPU cho Colab truoc khi tai va train du lieu that.")
    require_training_drive()
    drive_archive = DRIVE_PROJECT_DIR / "datasets" / "TAD-benchmark.zip"
    dataset_source = DATASET_OVERRIDE or drive_archive
    dataset_root = prepare_tad_dataset(LOCAL_DATA_DIR, dataset_source)
    print("Du lieu TADBench:", dataset_root)
    tad_splits = discover_tad_splits(dataset_root, seed=42)

    # Tai 30 clip SO-TAD Test lam tap tham chieu chong ro ri (khong dua vao train/val).
    so_tad_test_samples = prepare_so_tad_samples(LOCAL_DATA_DIR, SO_TAD_OVERRIDE or None)

    extra_sources = {}
    if ENABLE_SOTAD_TRAIN:
        sotad_train = prepare_so_tad_train_samples(
            LOCAL_DATA_DIR,
            SOTAD_TRAIN_OVERRIDE or None,
            max_pos=SOTAD_TRAIN_MAX_POS,
            max_neg=SOTAD_TRAIN_MAX_NEG,
            seed=42,
        )
        extra_sources["so_tad_train"] = sotad_train
        print(f"  + SO-TAD train: {len(sotad_train)} clips")

    cadp_path = _resolve_optional_drive_source(CADP_SOURCE, ("CADP", "CADP.zip", "cadp", "cadp.zip"))
    cadp_samples = load_cadp_samples(cadp_path, LOCAL_DATA_DIR, seed=42)
    if cadp_samples:
        extra_sources["cadp"] = cadp_samples
        print(f"  + CADP ({cadp_path}): {len(cadp_samples)} clips")

    ua_path = _resolve_optional_drive_source(UA_DETRAC_SOURCE, ("UA-DETRAC", "UA-DETRAC.zip", "ua_detrac", "ua_detrac.zip"))
    ua_samples = load_normal_cctv_samples(ua_path, LOCAL_DATA_DIR, source_name="ua_detrac", seed=42)
    if ua_samples:
        extra_sources["ua_detrac"] = ua_samples
        print(f"  + UA-DETRAC ({ua_path}): {len(ua_samples)} clips")

    extra_norm_path = _resolve_optional_drive_source(EXTRA_NORMAL_CCTV_SOURCE, ("extra_normal", "extra_normal.zip"))
    extra_norm = load_normal_cctv_samples(extra_norm_path, LOCAL_DATA_DIR, source_name="extra_normal", seed=42)
    if extra_norm:
        extra_sources["extra_normal"] = extra_norm
        print(f"  + Extra Normal CCTV ({extra_norm_path}): {len(extra_norm)} clips")

    splits = build_v3_cctv_splits(
        tad_splits,
        extra_sources=extra_sources,
        heldout_reference_samples=so_tad_test_samples,
        val_ratio=0.15,
        balance_val=True,
        max_neg_to_pos_ratio=1.6,
        seed=42,
    )
    print(f"  [Dedup] Da loai bo {splits['dedup_removed']} clip trung/gan trung (chong ro ri voi Test).")
    print("  [Nguon du lieu]:", splits["stats"]["per_source"])
    assert splits["stats"]["group_overlap"] == 0, "Phat hien cung camera/sequence nam o ca Train va Val!"

train_samples = splits["train"]
val_samples = splits["val"]
test_samples = splits["test"]

for name, s in [("Train", train_samples), ("Validation", val_samples), ("Held-out Test", test_samples)]:
    pos_c = sum(1 for _, _, lbl in s if lbl == 1)
    neg_c = len(s) - pos_c
    print(f"  {name:14s}: {len(s):4d} clips (Accident: {pos_c:4d} | Normal: {neg_c:4d})")
    if not pos_c or not neg_c:
        raise ValueError(f"{name} can ca hai lop Accident va Normal. Kiem tra lai dataset.")

# Kiem tra chong ro ri du lieu (0 video trung giua Train / Val / TADBench Test / SO-TAD Test)
_tr_ids = {str(ref) for _, ref, _ in train_samples}
_va_ids = {str(ref) for _, ref, _ in val_samples}
_te_ids = {str(ref) for _, ref, _ in test_samples}
_so_ids = {str(ref) for _, ref, _ in so_tad_test_samples}
assert not (_tr_ids & _va_ids) and not (_tr_ids & _te_ids) and not (_va_ids & _te_ids), "Phat hien ro ri du lieu giua cac tap!"
assert not (_tr_ids & _so_ids) and not (_va_ids & _so_ids), "Phat hien ro ri voi SO-TAD Test!"
print("  [OK] Xac minh 0% ro ri du lieu (Train / Val 50-50 / TADBench Test / SO-TAD Test doc lap).")

# Hien thi truc quan 8 mau CCTV that (4 Tai nan + 4 Binh thuong) truoc khi Train
pos_preview = [s for s in train_samples if s[2] == 1][:4]
neg_preview = [s for s in train_samples if s[2] == 0][:4]
preview = pos_preview + neg_preview
fig, axes = plt.subplots(2, 4, figsize=(14, 6), facecolor="#0f172a")
for ax, (kind, ref, lbl) in zip(axes.flat, preview):
    if kind == "video":
        cap = cv2.VideoCapture(str(ref))
        ok, img = cap.read()
        cap.release()
    else:
        img = cv2.imread(str(ref[len(ref) // 2]))
    if img is not None:
        ax.imshow(cv2.cvtColor(cv2.resize(img, (224, 140)), cv2.COLOR_BGR2RGB))
    ax.set_title("ACCIDENT" if lbl == 1 else "NORMAL", color="#f87171" if lbl == 1 else "#34d399", fontsize=10)
    ax.axis("off")
plt.suptitle("CCTV mo phong" if SMOKE_TEST_CPU else "Mau video CCTV v3 (da gop)",
             color="#f8fafc", fontsize=13)
plt.tight_layout()
plt.show()"""
        ),
        _md_cell(
            """### 4. Huan luyen `R(2+1)D-18` Pretrained Kinetics-400 (Progressive Unfreezing 3 giai doan + BF16 + Flip-TTA)
- **Giai doan 1 (Epoch 1–2):** Khoa backbone Kinetics-400 pretrained, chi train lop `fc` head de khong lam hong bo loc chuyen dong 3D goc.
- **Giai doan 2a (Epoch 3–4):** Mo khoa `layer3 + layer4 + fc` hoc dac trung va cham giao thong.
- **Giai doan 2b (Epoch 5–14):** Mo khoa toan mang voi Learning Rate phan tang 3 muc + `CosineAnnealingLR` + `Gradient Clipping` + **Flip-TTA** tren tap Val/Test.
- **Tiep tuc khi Colab ngat:** Chay 3 o code dau va muc 3, roi chay lai o nay voi `RESUME_TRAINING = True`. Notebook uu tien file `_last.pt` (epoch gan nhat da luu). Neu chi co checkpoint cu, no tiep tuc tu epoch tiep theo cua model tot nhat da luu, voi optimizer moi. Vi du: checkpoint cu ghi epoch 4 thi notebook chay lai epoch 5. Dat `RESUME_TRAINING = False` de train tu dau."""
        ),
        _code_cell(
            """import json
from src.crash_verifier import train_crash_verifier

TRAINING_COMPLETED = False
if not SMOKE_TEST_CPU:
    require_training_drive()

RESUME_TRAINING = True
EPOCHS = 2 if SMOKE_TEST_CPU else 16
BATCH_SIZE = 4 if SMOKE_TEST_CPU else 12
LEARNING_RATE = 2e-4
WARMUP_EPOCHS = 2
INPUT_SIZE = 112 if SMOKE_TEST_CPU else 160
MAX_VAL_FAR = 0.10  # Khoa nguong tau* sao cho FAR <= 10% tren Val can bang 50/50.
SAVE_CKPT_PATH = DRIVE_MODELS_DIR / "r2plus1d_crash_verifier_v3.pt"
LAST_CKPT_PATH = SAVE_CKPT_PATH.with_name("r2plus1d_crash_verifier_v3_last.pt")
resume_from = None
if RESUME_TRAINING and not SMOKE_TEST_CPU:
    if LAST_CKPT_PATH.is_file():
        resume_from = LAST_CKPT_PATH
    elif SAVE_CKPT_PATH.is_file():
        resume_from = SAVE_CKPT_PATH

result = train_crash_verifier(
    train_samples=train_samples,
    val_samples=val_samples,
    test_samples=test_samples,
    save_path=SAVE_CKPT_PATH,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    lr=LEARNING_RATE,
    pretrained=not SMOKE_TEST_CPU,
    num_workers=2,
    warmup_epochs=WARMUP_EPOCHS,
    input_size=INPUT_SIZE,
    use_motion_roi=not SMOKE_TEST_CPU,
    mine_hard_negatives=not SMOKE_TEST_CPU,
    mine_pair_hard_negatives=not SMOKE_TEST_CPU,
    max_val_far=None if SMOKE_TEST_CPU else MAX_VAL_FAR,
    sliding_window_test=not SMOKE_TEST_CPU,
    resume_from=resume_from,
    resume_save_path=None if SMOKE_TEST_CPU else LAST_CKPT_PATH,
)

history_path = DRIVE_MODELS_DIR / "training_history_v3.json"
history_path.write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
report_v3_path = DRIVE_MODELS_DIR / "training_report_v3.json"
if (DRIVE_MODELS_DIR / "training_report.json").is_file():
    report_v3_path.write_text((DRIVE_MODELS_DIR / "training_report.json").read_text(encoding="utf-8"), encoding="utf-8")
TRAINING_COMPLETED = True
print(
    f"Hoan tat v3! Best Val F1: {result['best_f1']:.4f} | "
    f"Temperature T*: {result['temperature']:.4f} | "
    f"Calibrated Threshold (tau*, FAR<=10%): {result['optimal_threshold']:.4f}"
)
print("Checkpoint v3, training_report_v3.json & training_console.log da luu tai:", DRIVE_MODELS_DIR)"""
        ),
        _md_cell(
            """### 5. Danh gia Toan dien tren Tap `Held-out Test` (15+ Thang do Chuan Nghien cuu Tai nan Giao thong)
Ngoai **Accuracy** va **F1-Score**, bao cao bo sung cac thang do manh hon chuyen biet cho bai toan phat hien tai nan CCTV mat can bang:
- **PR-AUC (Average Precision):** Chinh xac hon Accuracy & ROC-AUC khi tai nan hiem gap.
- **MCC (Matthews Correlation Coefficient):** Thang do can bang toan dien nhat ca 4 o `TP/TN/FP/FN`.
- **FAR (False Alarm Rate) & Recall @ FAR <= 5% / 10%:** Tieu chuan van hanh trung tam giam sat giao thong SOC.
- **Brier Score & ECE (Expected Calibration Error):** Do tin cay cua xac suat canh bao `crash_probability`.
- **MTTD (Mean Time-To-Detect) & Temporal IoU (`tIoU`):** Do tre phat hien theo thoi gian thuc."""
        ),
        _code_cell(
            """import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from src.crash_verifier import evaluate_temporal_ttd_simulation

hist = result["history"]
val_m = result["val_final"]
test_m = result["test_final"] or val_m

epochs_x = [h["epoch"] for h in hist]
losses = [h["train_loss"] for h in hist]
val_f1s = [h["f1"] for h in hist]
val_praucs = [h["pr_auc"] for h in hist]

# 6-Panel Dark-Theme Publication Evaluation Figure (v2: + Reliability Diagram & Confidence Breakdown)
fig, axes = plt.subplots(2, 3, figsize=(19, 10), facecolor="#0f172a")
for ax in axes.flat:
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#334155")

# Panel 1: Learning Curves (Loss, Val F1, Val PR-AUC)
ax0 = axes[0, 0]
ax0.plot(epochs_x, losses, marker="o", color="#fb7185", linewidth=2, label="Train Loss")
ax0.plot(epochs_x, val_f1s, marker="s", color="#22d3ee", linewidth=2, label="Val F1")
ax0.plot(epochs_x, val_praucs, marker="^", color="#34d399", linewidth=2, label="Val PR-AUC")
ax0.set_title("1. Learning Curves (Loss / Val F1 / Val PR-AUC)", color="#f8fafc", fontsize=11)
ax0.set_xlabel("Epoch", color="#94a3b8")
ax0.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
ax0.grid(color="#334155", alpha=0.35, linestyle="--")

# Panel 2: ROC Curve + FAR=5% Reference Line
ax1 = axes[0, 1]
roc = test_m.get("roc_curve", {"fpr": [0, 1], "tpr": [0, 1]})
ax1.plot(roc["fpr"], roc["tpr"], color="#22d3ee", linewidth=2.4, label=f"ROC-AUC = {test_m['roc_auc']:.4f}")
ax1.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1)
ax1.axvline(0.05, color="#f59e0b", linestyle=":", linewidth=1.8, label=f"FAR=5% (Recall={test_m['recall_at_far_5pct']:.2%})")
ax1.set_title("2. ROC Curve on Held-out Test Set", color="#f8fafc", fontsize=11)
ax1.set_xlabel("False Alarm Rate (FAR / FPR)", color="#94a3b8")
ax1.set_ylabel("True Positive Rate (Recall)", color="#94a3b8")
ax1.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
ax1.grid(color="#334155", alpha=0.35, linestyle="--")

# Panel 3: Precision-Recall Curve (PR-AUC / AP)
ax2 = axes[0, 2]
pr = test_m.get("pr_curve", {"recall": [0, 1], "precision": [1, 0]})
ax2.plot(pr["recall"], pr["precision"], color="#34d399", linewidth=2.4, label=f"PR-AUC (AP) = {test_m['pr_auc']:.4f}")
ax2.scatter([test_m["recall"]], [test_m["precision"]], color="#fb7185", s=90, zorder=5, label=f"tau*={test_m['threshold']:.2f} (F1={test_m['f1']:.3f})")
ax2.set_title("3. Precision-Recall Curve (Imbalanced Accident Benchmark)", color="#f8fafc", fontsize=11)
ax2.set_xlabel("Recall", color="#94a3b8")
ax2.set_ylabel("Precision", color="#94a3b8")
ax2.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
ax2.grid(color="#334155", alpha=0.35, linestyle="--")

# Panel 4: Held-out Test Confusion Matrix (Counts + Row %)
ax3 = axes[1, 0]
cm = np.array(test_m["confusion_matrix"])
ax3.imshow(cm, cmap="Blues")
ax3.set_title(f"4. Held-out Test Confusion Matrix (MCC={test_m['mcc']:.3f})", color="#f8fafc", fontsize=11)
ax3.set_xticks([0, 1])
ax3.set_yticks([0, 1])
ax3.set_xticklabels(["Pred Normal", "Pred Accident"], color="#e2e8f0")
ax3.set_yticklabels(["True Normal", "True Accident"], color="#e2e8f0")
row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
for i in range(2):
    for j in range(2):
        pct = 100.0 * cm[i, j] / row_sums[i, 0]
        ax3.text(j, i, f"{cm[i, j]}\\n({pct:.1f}%)", ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.5 else "black", fontsize=12, fontweight="bold")

# Panel 5: Reliability Diagram (Confidence Calibration Curve)
ax4 = axes[1, 1]
cal = test_m.get("calibration_curve", {"bin_confidence": [], "bin_accuracy": []})
ax4.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.2, label="Perfect Calibration")
if cal.get("bin_confidence"):
    ax4.plot(cal["bin_confidence"], cal["bin_accuracy"], marker="o", color="#a78bfa", linewidth=2.2, label=f"ECE = {test_m['ece']:.4f} (T*={test_m.get('temperature', 1.0):.2f})")
ax4.set_title("5. Confidence Reliability Diagram", color="#f8fafc", fontsize=11)
ax4.set_xlabel("Mean Predicted Confidence", color="#94a3b8")
ax4.set_ylabel("Empirical Accuracy", color="#94a3b8")
ax4.legend(loc="upper left", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
ax4.grid(color="#334155", alpha=0.35, linestyle="--")

# Panel 6: Prediction Confidence Breakdown (Overall / TP / FP)
ax5 = axes[1, 2]
bars_x = ["Mean Conf", "TP Conf", "FP Conf"]
bars_v = [test_m.get("mean_confidence", 0.0), test_m.get("mean_tp_confidence", 0.0), test_m.get("mean_fp_confidence", 0.0)]
bars_c = ["#22d3ee", "#34d399", "#fb7185"]
ax5.bar(bars_x, bars_v, color=bars_c, width=0.52)
for bi, bv in enumerate(bars_v):
    ax5.text(bi, bv + 0.02, f"{bv:.1%}", ha="center", color="#f8fafc", fontsize=10, fontweight="bold")
ax5.set_ylim(0, 1.12)
ax5.set_title(f"6. Prediction Confidence & 95% CI F1={test_m.get('ci95_f1')}", color="#f8fafc", fontsize=11)
ax5.set_ylabel("Confidence", color="#94a3b8")
ax5.grid(color="#334155", alpha=0.35, linestyle="--", axis="y")

plt.tight_layout()
plot_path = DRIVE_MODELS_DIR / "evaluation_summary.png"
plt.savefig(plot_path, dpi=160, facecolor="#0f172a")
plt.show()

# Bang so sanh Validation vs Held-out Test day du 15 thang do
metric_rows = [
    ("Accuracy", val_m["accuracy"], test_m["accuracy"], "Ty le du doan dung tong the"),
    ("F1-Score (Accident)", val_m["f1"], test_m["f1"], "Can bang Precision & Recall lop Tai nan"),
    ("Macro-F1", val_m["macro_f1"], test_m["macro_f1"], "F1 trung binh deu ca 2 lop"),
    ("Precision (Accident)", val_m["precision"], test_m["precision"], "Do chinh xac khi phat canh bao"),
    ("Recall / Sensitivity", val_m["recall"], test_m["recall"], "Ty le bat trung tai nan (khong bo sot)"),
    ("Specificity", val_m["specificity"], test_m["specificity"], "Ty le nhan dung giao thong binh thuong"),
    ("PR-AUC (Average Precision)", val_m["pr_auc"], test_m["pr_auc"], "Thang do TOT NHAT cho du lieu mat can bang"),
    ("ROC-AUC", val_m["roc_auc"], test_m["roc_auc"], "Chuan benchmark UCF-Crime / CADP / TAD"),
    ("MCC (Matthews Corr.)", val_m["mcc"], test_m["mcc"], "Tuong quan doi xung toan dien 4 o [-1, +1]"),
    ("FAR (False Alarm Rate)", val_m["far"], test_m["far"], "Ty le bao gia (cang thap cang tot)"),
    ("Recall @ FAR <= 5%", val_m["recall_at_far_5pct"], test_m["recall_at_far_5pct"], "Bat tai nan khi khoa bao gia <= 5%"),
    ("Recall @ FAR <= 10%", val_m["recall_at_far_10pct"], test_m["recall_at_far_10pct"], "Bat tai nan khi khoa bao gia <= 10%"),
    ("Brier Score (lower better)", val_m["brier_score"], test_m["brier_score"], "Sai so xac suat binh phuong (0.0 tot nhat)"),
    ("ECE (Calibration Error)", val_m["ece"], test_m["ece"], "Do lech hieu chuan xac suat 10-bin"),
    ("Mean Prediction Confidence", val_m.get("mean_confidence", 0.0), test_m.get("mean_confidence", 0.0), "Do tu tin trung binh toan tap"),
    ("TP vs FP Confidence", f"{val_m.get('mean_tp_confidence', 0.0):.3f} vs {val_m.get('mean_fp_confidence', 0.0):.3f}", f"{test_m.get('mean_tp_confidence', 0.0):.3f} vs {test_m.get('mean_fp_confidence', 0.0):.3f}", "Do tu tin khi bat dung vs khi bao nham"),
    ("Bootstrap 95% CI (F1)", str(val_m.get("ci95_f1", [])), str(test_m.get("ci95_f1", [])), "Khoang tin cay thong ke 95% cua F1"),
    ("Temperature T* (Calibration)", val_m.get("temperature", 1.0), test_m.get("temperature", 1.0), "Nhiet do hieu chuan xac suat Temperature Scaling"),
    ("Mean / P95 Latency (ms)", f"{val_m['avg_clip_latency_ms']} / {val_m['p95_clip_latency_ms']}", f"{test_m['avg_clip_latency_ms']} / {test_m['p95_clip_latency_ms']}", "Do tre suy luan 1 clip 16 frames (ms)"),
]
summary_df = pd.DataFrame(metric_rows, columns=["Thang do", "Validation", "Held-out Test", "Y nghia"])
display(summary_df)

# Mo phong thang do thoi gian thuc MTTD (Mean Time-To-Detect) & Temporal IoU (tIoU)
ttd_demo = evaluate_temporal_ttd_simulation(
    prob_sequences=[
        [0.08, 0.11, 0.14, 0.19, 0.72, 0.86, 0.91, 0.88, 0.82],  # Crash onset at frame 4
        [0.05, 0.09, 0.12, 0.68, 0.81, 0.85, 0.79, 0.75, 0.70],  # Crash onset at frame 3
        [0.06, 0.10, 0.15, 0.12, 0.09, 0.14, 0.11, 0.08, 0.07],  # Normal traffic stream
    ],
    gt_onset_frames=[4, 3, None],
    fps=10.0,
    threshold=test_m["threshold"],
    min_hits=2,
)
print("\\n=== VI DU MO PHONG MTTD / TEMPORAL IOU (khong phai ket qua TADBench) ===")
for k, v in ttd_demo.items():
    print(f"  {k:28s}: {v}")"""
        ),
        _md_cell(
            """### 5.5. Danh gia bo phan loai clip tren tap test bang PySpark MLlib"""
        ),
        _code_cell(
            """!python3 -c "import pyspark" >/dev/null 2>&1 || pip install -q pyspark pyarrow

import os, shutil
import torch
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from torch.utils.data import DataLoader
from src.crash_verifier import CCTVAccidentClipDataset, SpatioTemporalCrashVerifier

java_bin = shutil.which("java")
if java_bin:
    os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)

spark = SparkSession.builder.appName("SE363-MLlib-Test-Eval").master("local[2]").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# Chay danh gia mu tren tap HELD-OUT TEST bang nguong tau* toi uu tu tap Val
verifier = SpatioTemporalCrashVerifier(checkpoint_path=SAVE_CKPT_PATH)
eval_samples = test_samples if len(test_samples) > 0 else val_samples
test_ds = CCTVAccidentClipDataset(
    eval_samples,
    num_frames=verifier.num_frames,
    input_size=verifier.input_size,
    augment=False,
    use_motion_roi=not SMOKE_TEST_CPU,
)
test_loader = DataLoader(test_ds, batch_size=8, shuffle=False)
tau_star = float(result["optimal_threshold"])
temp_scale = max(0.1, float(getattr(verifier, "temperature", 1.0) or 1.0))

rows_eval = []
verifier.model.eval()
with torch.no_grad():
    for clips, labels in test_loader:
        logits = verifier.model(clips.to(verifier.device))
        probs = torch.softmax(logits.float() / temp_scale, dim=1)[:, 1].cpu().numpy().tolist()
        for y_t, p in zip(labels.numpy().tolist(), probs):
            rows_eval.append((float(y_t), 1.0 if p >= tau_star else 0.0, float(p)))

eval_df = spark.createDataFrame(rows_eval, ["label", "prediction", "rawProb"])
mc_ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
bin_ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawProb")
mllib_metrics = {
    "accuracy": round(mc_ev.setMetricName("accuracy").evaluate(eval_df), 4),
    "f1": round(mc_ev.setMetricName("f1").evaluate(eval_df), 4),
    "weightedPrecision": round(mc_ev.setMetricName("weightedPrecision").evaluate(eval_df), 4),
    "weightedRecall": round(mc_ev.setMetricName("weightedRecall").evaluate(eval_df), 4),
    "areaUnderROC (Spark)": round(bin_ev.setMetricName("areaUnderROC").evaluate(eval_df), 4),
    "areaUnderPR (Spark)": round(bin_ev.setMetricName("areaUnderPR").evaluate(eval_df), 4),
}
print("=== PYSPARK MLLIB EVALUATION ON HELD-OUT TEST (CHUAN SLIDE 7 SE363) ===")
for k, v in mllib_metrics.items():
    print(f"  {k:24s}: {v}")

spark.stop()"""
        ),
        _md_cell(
            """### 5.6. Kiem thu bo sung tren [SO-TAD](https://huggingface.co/datasets/cccccxy/so-tad)
Dung checkpoint TADBench de kiem tra **30 clip CCTV SO-TAD** (15 tai nan + 15 binh thuong). Giu nguyen nguong da luu; khong huan luyen hay chon nguong tu SO-TAD. Day la danh gia theo clip, chua phai ket qua canh bao Kafka.

Neu da co checkpoint tren Drive, chi can chay 3 o code dau (kiem tra GPU, gan Drive, bung ma nguon) roi chay o ben duoi; khong can train lai. Notebook chi tai 30 MP4 (~212 MB)."""
        ),
        _code_cell(
            """import json
from pathlib import Path
from src.crash_verifier import SpatioTemporalCrashVerifier, evaluate_video_sliding_windows
from src.so_tad_dataset import prepare_so_tad_samples

RUN_SO_TAD_EVALUATION = not SMOKE_TEST_CPU
SO_TAD_OVERRIDE = ""  # Tuy chon: thu muc SO-TAD_test co accident/ va normal/.
CHECKPOINT_OVERRIDE = ""  # Tuy chon: duong dan file .pt neu khong dung checkpoint mac dinh.

if RUN_SO_TAD_EVALUATION:
    if not CHECKPOINT_OVERRIDE:
        require_training_drive()
    checkpoint = (
        Path(CHECKPOINT_OVERRIDE)
        if CHECKPOINT_OVERRIDE
        else globals().get("SAVE_CKPT_PATH", DRIVE_MODELS_DIR / "r2plus1d_crash_verifier_v3.pt")
    )
    verifier = SpatioTemporalCrashVerifier(checkpoint_path=checkpoint)
    if verifier.model is None:
        raise RuntimeError(f"Khong nap duoc checkpoint tai {checkpoint}. Gan Drive hoac dien CHECKPOINT_OVERRIDE.")
    so_tad_samples = prepare_so_tad_samples("/content/datasets", SO_TAD_OVERRIDE or None)
    so_tad_metrics = evaluate_video_sliding_windows(
        verifier.model, so_tad_samples, verifier.device,
        threshold=verifier.alert_threshold, temperature=verifier.temperature,
        input_size=verifier.input_size, num_frames=verifier.num_frames,
    )
    tn, fp = so_tad_metrics["confusion_matrix"][0]
    fn, tp = so_tad_metrics["confusion_matrix"][1]
    print(
        f"SO-TAD Test (30 clips mu) | ROC-AUC={so_tad_metrics['roc_auc']:.4f} | PR-AUC={so_tad_metrics['pr_auc']:.4f} | "
        f"F1={so_tad_metrics['f1']:.4f} | FAR={so_tad_metrics['far']:.4f} | Recall@FAR<=5%={so_tad_metrics['recall_at_far_5pct']:.4f}"
    )
    print(f"Nhan dung tai nan: {tp}/{tp + fn} | Bao nham tren clip binh thuong: {fp}/{tn + fp} (tau*={verifier.alert_threshold:.4f})")
    so_tad_report = checkpoint.with_name("so_tad_test_report_v3.json")
    so_tad_report.write_text(json.dumps({
        "dataset": "SO-TAD test sample", "num_clips": len(so_tad_samples), "checkpoint": str(checkpoint),
        "threshold": verifier.alert_threshold, "temperature": verifier.temperature, "metrics": so_tad_metrics,
    }, indent=2), encoding="utf-8")
    print("Bao cao SO-TAD v3:", so_tad_report)
else:
    print("Bo qua SO-TAD trong smoke test. Co the chay rieng o nay voi checkpoint TADBench.")"""
        ),
        _md_cell(
            """### 6. Bao ve 200 Diem tin dung: Tu dong ngat GPU sau khi Train xong"""
        ),
        _code_cell(
            """AUTO_DISCONNECT_AFTER_TRAIN = True  # Dat False neu ban muon o lai xem ket qua

if AUTO_DISCONNECT_AFTER_TRAIN and globals().get("TRAINING_COMPLETED", False) and DRIVE_MOUNTED and SAVE_CKPT_PATH.exists() and not SMOKE_TEST_CPU:
    import time
    print("Checkpoint & training_console.log da an toan tren Google Drive. Cho 5s dong bo log roi ngat Runtime...", flush=True)
    time.sleep(5)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print("Khong the tu dong ngat (co the dang chay ngoai Colab):", exc)
else:
    print("Giu nguyen Runtime (nho ngat thu cong khi dung xong de tranh ton diem Colab Pro).")"""
        ),
    ]

    nb = _make_notebook(cells, gpu=True)
    out = NB_DIR / "01_ColabPro_Train_CrashVerifier.ipynb"
    NB_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_notebook_02() -> Path:
    all_src_files = [
        "__init__.py",
        "config.py",
        "tad_dataset.py",
        "so_tad_dataset.py",
        "ring_buffer.py",
        "collision_v3.py",
        "kinematics_tracker.py",
        "crash_verifier.py",
        "vlm_narrator.py",
        "kafka_setup.py",
        "kafka_lag_monitor.py",
        "kafka_producer.py",
        "hybrid_ai_consumer.py",
        "served_ai_api.py",
        "spark_analytics_job.py",
        "spark_embedded_vs_served.py",
        "dashboard_app.py",
    ]
    cells = [
        _md_cell(
            """# Notebook 02: He thong Big Data Phat hien Tai nan Giao thong Thoi gian thuc (Google Colab Pro)

Notebook **doc lap hoan toan (chi can upload 1 file `.ipynb` nay len Colab Pro)**, khoi chay day du kien truc **Kappa + Lakehouse Big Data 5 tang**:

1. **Multi-Camera CCTV Ingestion (`confluent-kafka`)**: Doc dong thoi 4 luong camera (`CAM_GOV_01..04` — ho tro replay SO-TAD, TADBench, luong `.m3u8` HLS va video mo phong).
2. **Message Broker (`Apache Kafka 3.8.0` che do KRaft khong can ZooKeeper)**: 3 topic phan vung (`cctv-raw-frames`, `traffic-telemetry`, `accident-alerts`).
3. **GPU Hybrid 2-Stage AI Worker**: `YOLO26s + ByteTrack` + `KinematicAnomalyDetector` (Tang 1) -> kich hoat co dieu kien `R(2+1)D-18` (Tang 2) -> Xuat Snapshot & Video bang chung **H.264 `.mp4` 8 giay** tu RAM Ring Buffer.
4. **Distributed Stream Processing (`PySpark Structured Streaming 3.5.3`)**: Watermarking 30s + Sliding Window 60s/15s ghi lien tuc ra **Apache Parquet Data Lake**.
5. **Command Center Dashboard (`Gradio` + `DuckDB` OLAP)**: Xem 4 camera truc tiep, phat video bang chung tai nan, bieu do Big Data va chay truy van SQL tren Parquet."""
        ),
        _code_cell(
            """# Buoc 1: Kiem tra phan cung & (Tuy chon) Mount Google Drive
import torch
from pathlib import Path

MOUNT_GOOGLE_DRIVE = True  # <-- Mac dinh True de tu dong nap checkpoint R(2+1)D-18 da train tu Google Drive

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

if MOUNT_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[CANH BAO] Chua gan duoc /content/drive ({exc}) -> Worker se chay che do fallback thay vi checkpoint R(2+1)D-18 v2 tren Drive!")
    if not Path("/content/drive/MyDrive").is_dir():
        print("[CANH BAO] /content/drive/MyDrive chua ton tai -> hay bam bieu tuong Mount Drive ben trai roi chay lai Buoc 1.")
else:
    print("Dang chay che do demo nhanh (luu bang chung tai /content/traffic_bigdata).")"""
        ),
        _code_cell(
            """# Buoc 2: Cai dat ha tang Big Data & AI (Java, FFmpeg, Kafka, PySpark, YOLO26, BLIP VLM, FastAPI, DuckDB, Gradio)
!command -v java >/dev/null 2>&1 && command -v ffmpeg >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless ffmpeg)
!pip install -q -U ultralytics lapx
!pip install -q confluent-kafka pyarrow transformers pillow fastapi uvicorn requests duckdb gradio matplotlib pandas opencv-python-headless
!python3 -c "import pyspark" >/dev/null 2>&1 || pip install -q pyspark pyarrow

import importlib.metadata
import os
import shutil
import sys
from pathlib import Path

if "pyspark" in sys.modules:
    _ram_ver = getattr(sys.modules["pyspark"], "__version__", "")
    _disk_ver = importlib.metadata.version("pyspark")
    if _ram_ver and _ram_ver != _disk_ver:
        print(f"[WARNING] PySpark trong RAM ({_ram_ver}) khac ban tren o dia ({_disk_ver}). Hay chon Runtime -> Restart session and run all!")

java_bin = shutil.which("java")
if java_bin:
    os.environ["JAVA_HOME"] = str(Path(java_bin).resolve().parent.parent)
print("JAVA_HOME =", os.environ.get("JAVA_HOME"))
print("PySpark version =", importlib.metadata.version("pyspark"))
!java -version"""
        ),
        _md_cell(
            """### Buoc 3: Khoi tao bo ma nguon Modular Microservices vao `/content/traffic_bigdata/src/`"""
        ),
        _code_cell(_embed_src_files_code(all_src_files)),
        _md_cell(
            """### Buoc 4: Khoi dong cum Apache Kafka 3.8.0 (KRaft Mode) & Tao Multi-Partition Topics"""
        ),
        _code_cell(
            """from src.config import ensure_directories
from src.kafka_setup import start_kraft_kafka

ensure_directories()
kafka_home = start_kraft_kafka("/content/kafka")
print("Kafka KRaft san sang tai:", kafka_home)"""
        ),
        _md_cell(
            """### Buoc 5: Replay SO-TAD / TADBench va chay Kafka Producer
Mac dinh phat **2 clip CCTV ban dem SO-TAD**: `167.mp4` (tai nan) va `1109.mp4` (binh thuong). Chi tai hai clip nay (~20 MB). Chon `REPLAY_DATASET = "TADBench"` de doi bo replay hoac `"demo"` de chay khong tai du lieu. Hai kenh con lai dung Caltrans neu bat `USE_LIVE_DOT`, neu khong thi dung demo."""
        ),
        _code_cell(
            """import os
import signal
import subprocess
import time
from src.config import BASE_DIR, DRIVE_DIR, LOGS_DIR, PIDS_DIR, save_cameras_config
from src.kafka_producer import prepare_real_cctv_sources
from src.so_tad_dataset import prepare_so_tad_samples
from src.tad_dataset import prepare_tad_dataset

REPLAY_DATASET = "SO-TAD"  # "SO-TAD", "TADBench" hoac "demo".
USE_LIVE_DOT = False
SO_TAD_OVERRIDE = ""  # Tuy chon: thu muc SO-TAD_test co accident/ va normal/.
DATASET_OVERRIDE = ""  # Tuy chon: duong dan TAD-benchmark.zip hoac thu muc da giai nen.

tad_root = None
replay_clips = None
if REPLAY_DATASET == "SO-TAD":
    replay_samples = prepare_so_tad_samples("/content/datasets", SO_TAD_OVERRIDE or None, replay_only=True)
    by_label = {label: path for _, path, label in replay_samples}
    replay_clips = (by_label[1], by_label[0])
elif REPLAY_DATASET == "TADBench":
    drive_archive = DRIVE_DIR / "datasets" / "TAD-benchmark.zip"
    dataset_source = DATASET_OVERRIDE or (drive_archive if drive_archive.is_file() else None)
    tad_root = prepare_tad_dataset("/content/datasets", dataset_source)
elif REPLAY_DATASET != "demo":
    raise ValueError('REPLAY_DATASET phai la "SO-TAD", "TADBench" hoac "demo".')

cams = prepare_real_cctv_sources(
    tad_root=tad_root, use_live_dot=USE_LIVE_DOT,
    replay_clips=replay_clips, replay_name=REPLAY_DATASET,
)

# (Tuy chon) Dan them URL .m3u8 hoac duong dan .mp4 rieng vao day neu muon ghi de kenh 4:
CUSTOM_LIVE_HLS_URL = ""
if CUSTOM_LIVE_HLS_URL.strip():
    cams[3]["source"] = CUSTOM_LIVE_HLS_URL.strip()
    cams[3]["source_type"] = "live" if CUSTOM_LIVE_HLS_URL.strip().startswith(("http", "rtsp")) else "video"
    cams[3]["location_name"] = "Custom Live CCTV"
    save_cameras_config(cams)

for c in cams:
    print(f"  - {c['camera_id']} [{c['source_type']:5s}] | {c['location_name']} -> {c['source']}")

env = os.environ.copy()
env["PYTHONPATH"] = str(BASE_DIR)

def launch_daemon(name: str, module: str, extra_args=None):
    extra_args = extra_args or []
    # Clean up any previous/orphan daemon instances before starting a fresh one
    pid_file = PIDS_DIR / f"{name}.pid"
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text(encoding="utf-8").strip()), signal.SIGTERM)
        except Exception:
            pass
    subprocess.run(["pkill", "-f", f"python3 -m {module}"], check=False)
    time.sleep(0.6)
    log_file = open(LOGS_DIR / f"{name}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        ["python3", "-m", module, *extra_args],
        cwd=str(BASE_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    print(f"[Daemon] Started {name} (PID={proc.pid}) -> log: {LOGS_DIR / f'{name}.log'}")
    return proc

proc_producer = launch_daemon("kafka_producer", "src.kafka_producer")
time.sleep(3)
print("Producer alive:", proc_producer.poll() is None)"""
        ),
        _md_cell(
            """### Buoc 6: Khoi chay GPU Hybrid 3-Stage AI Worker (`YOLO26s + ByteTrack + R(2+1)D-18 + BLIP VLM`) & `Served AI` FastAPI Service
Khoi chay song song:
1. **`hybrid_ai_consumer`** (Decoupled AI Worker): `YOLO26s + ByteTrack` + `R(2+1)D-18` + `BLIP VLM` sinh mo ta hien truong.
2. **`served_ai_api`** (Served AI FastAPI tren cong `8000`): Phuc vu benchmark so sanh **Embedded AI vs Served AI** (chuan Slide 7 SE363)."""
        ),
        _code_cell(
            """import requests

proc_ai = launch_daemon("hybrid_ai_consumer", "src.hybrid_ai_consumer")
proc_served_api = launch_daemon("served_ai_api", "src.served_ai_api", ["--host", "127.0.0.1", "--port", "8000"])
api_ready = False
for _ in range(12):
    time.sleep(1)
    try:
        r = requests.get("http://127.0.0.1:8000/v1/health", timeout=1.5)
        if r.status_code == 200:
            api_ready = True
            print("Served AI FastAPI health:", r.json())
            break
    except Exception:
        pass
print("Hybrid AI Worker alive:", proc_ai.poll() is None)
print("Served AI FastAPI alive:", proc_served_api.poll() is None, "| ready:", api_ready)"""
        ),
        _md_cell(
            """### Buoc 7: Khoi chay PySpark Structured Streaming Analytics (`Kafka -> Watermarked Sliding Windows -> Parquet Lakehouse`)"""
        ),
        _code_cell(
            """import glob
from src.config import TELEMETRY_RAW_PARQUET, WINDOWED_KPIS_PARQUET

proc_spark = launch_daemon("spark_analytics", "src.spark_analytics_job")
print("Dang cho PySpark tai connector spark-sql-kafka va ghi lo Parquet dau tien (toi da 90 giay)...")
for elapsed in range(0, 90, 3):
    time.sleep(3)
    if proc_spark.poll() is not None:
        print("[ERROR] spark_analytics da dung som! 20 dong log cuoi:")
        print("\\n".join((LOGS_DIR / "spark_analytics.log").read_text(encoding="utf-8").splitlines()[-20:]))
        break
    raw_pq = glob.glob(str(TELEMETRY_RAW_PARQUET / "**" / "*.parquet"), recursive=True)
    win_pq = glob.glob(str(WINDOWED_KPIS_PARQUET / "**" / "*.parquet"), recursive=True)
    if raw_pq and win_pq:
        print(f"PySpark da ghi du lieu Parquet sau ~{elapsed + 3}s (Raw={len(raw_pq)}, Windowed={len(win_pq)})!")
        break
print("PySpark Streaming alive:", proc_spark.poll() is None)"""
        ),
        _md_cell(
            """### Buoc 8: Kiem tra Suc khoe He thong, Kafka Lag, DuckDB Parquet & Benchmark `Embedded AI vs Served AI` (Chuan Slide 8 SE363)"""
        ),
        _code_cell(
            """import glob
import importlib
import json
import duckdb
import pandas as pd
import src.config as _cfg_mod
import src.kafka_lag_monitor as _lag_mod
import src.spark_embedded_vs_served as _bench_mod

importlib.reload(_cfg_mod)
importlib.reload(_lag_mod)
importlib.reload(_bench_mod)

from src.config import ALERTS_PARQUET, LOGS_DIR, RUNTIME_DIR, TELEMETRY_RAW_PARQUET, WINDOWED_KPIS_PARQUET
from src.kafka_lag_monitor import get_kafka_consumer_lag
from src.spark_embedded_vs_served import run_embedded_vs_served_benchmark

stats_file = RUNTIME_DIR / "worker_stats.json"
if stats_file.exists():
    print("=== WORKER STATS ===")
    print(stats_file.read_text(encoding="utf-8"))

print("\\n=== KAFKA CONSUMER GROUP OFFSET LAG (SE363 SLIDE 8) ===")
display(pd.DataFrame(get_kafka_consumer_lag()))

for name, folder in [
    ("Telemetry Raw Parquet", TELEMETRY_RAW_PARQUET),
    ("Windowed KPIs Parquet", WINDOWED_KPIS_PARQUET),
    ("Alerts Parquet", ALERTS_PARQUET),
]:
    files = glob.glob(str(folder / "**" / "*.parquet"), recursive=True)
    print(f"{name:24s}: {len(files)} file(s)")

if glob.glob(str(TELEMETRY_RAW_PARQUET / "**" / "*.parquet"), recursive=True):
    con = duckdb.connect(":memory:")
    df_check = con.execute(
        f\"\"\"
        SELECT camera_id, COUNT(*) AS events, ROUND(AVG(vehicle_count), 2) AS avg_veh,
               ROUND(AVG(avg_speed_px_s), 1) AS avg_speed,
               ROUND(MAX(crash_probability), 3) AS max_crash_p
        FROM read_parquet('{TELEMETRY_RAW_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
        GROUP BY camera_id ORDER BY camera_id
        \"\"\"
    ).df()
    con.close()
    display(df_check)
else:
    print("Chua co Parquet — xem 15 dong log cuoi cua Spark:")
    print("\\n".join((LOGS_DIR / "spark_analytics.log").read_text(encoding="utf-8").splitlines()[-15:]))

print("\\n=== SE363 BENCHMARK: EMBEDDED AI (SPARK PANDAS UDF) vs SERVED AI (FASTAPI) ===")
bench_report = run_embedded_vs_served_benchmark(num_clips=16)
display(pd.DataFrame(bench_report["results"]))"""
        ),
        _md_cell(
            """### Buoc 9: Mo Trung tam Giam sat Thoi gian thuc (`Gradio Command Center` + `DuckDB SQL`)
Chay cell nay de mo giao dien truc tiep ngay trong Colab va nhan duong link cong khai `https://xxxx.gradio.live` de trinh dien/bao cao."""
        ),
        _code_cell(
            """from src.dashboard_app import launch_dashboard

launch_dashboard(share=True, server_port=7860)"""
        ),
        _md_cell(
            """### Buoc 10: Tat toan bo Daemons & Ngat Runtime bao ve 200 Diem tin dung Colab Pro
*(Khi xem xong Dashboard, bam Stop o cell Buoc 9 roi chay cell nay de don sach tien trinh va ngat GPU an toan.)*"""
        ),
        _code_cell(
            """import os
import signal
from src.config import PIDS_DIR

for pid_file in PIDS_DIR.glob("*.pid"):
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, signal.SIGTERM)
        print(f"Stopped {pid_file.stem} (PID={pid})")
    except Exception as exc:
        print(f"Skip {pid_file.stem}: {exc}")

AUTO_DISCONNECT = False  # <-- Doi thanh True de tu dong tra GPU/Runtime Colab Pro ngay lap tuc
if AUTO_DISCONNECT:
    from google.colab import runtime
    runtime.unassign()"""
        ),
    ]

    nb = _make_notebook(cells, gpu=True)
    out = NB_DIR / "02_ColabPro_BigData_Streaming_System.ipynb"
    NB_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def build_notebook_03() -> Path:
    """Build self-contained Kaggle GPU (30h/week free T4/P100) VLM Auto-Label + Retrieval + Event-Aligned R(2+1)D-18 v4 notebook."""
    cells = [
        _md_cell(
            """# Notebook 03 (Kaggle 30h GPU Free): Trajectory Set-of-Mark VLM Auto-Labeling + Caption Retrieval + Event-Aligned `Swin3D-T v4`

Notebook nay chay tron ven tren **Kaggle GPU (T4 x2 / P100 16GB — 30 gio mien phi/tuan)** khong can Google Drive hay API tra phi:
1. **Stage A (Trajectory Set-of-Mark Auto-Labeling + Motion Captioning):**
   - `YOLO26x (57.5% COCO mAP, STAL small-object head, imgsz=960) + ByteTrack` theo doi lien tuc `[-1s .. +1s]`, ve khung danh so `#ID` co dinh + **duong quy dao 1.0s** tren 3 khung hinh `PRE (-1s) | IMPACT (0s) | POST (+1s)` kem tom tat van toc / dung han / ngoat huong.
   - **Qwen2.5-VL-7B (4-bit NF4, ~6GB VRAM)** (hoac `Qwen3-VL-8B`) doc anh quy dao va xuat JSON: `is_accident`, `event_type` (gom ca `single_vehicle_crash`, `impact_into_stopped`, `pull_over_normal`, `traffic_jam_normal`), `involved_ids`, `impact_panel`, va `motion_caption`.
   - Luu tung dong vao `auto_labels_v4.jsonl` (co **tu dong noi tiep / resume** neu phien Kaggle 12h het gio).
2. **Caption Retrieval Index:**
   - Xay chi muc `captions_retrieval_index.json` de truy van su co bang ngon ngu tu nhien (VD: *"rear-end collision at stopped traffic"*, *"single vehicle crash"*, *"pull over normal"*).
3. **Stage B (Train Event-Aligned `Swin3D-T v4` — 3D Shifted-Window Self-Attention `224x224`):**
   - Dung backbone **`swin3d_t` (Kinetics-400 pretrained, 224x224)** hoc tuong tac quy dao giua cac xe tot hon `R(2+1)D-18` (160x160).
   - Cat dung cua so `1.6s` quanh moc va cham VLM xac nhan + dung YOLO ROI (loai bo nhieu nhan `frame-diff`), kem hard-negative pre-crash + pull-over + pair-ROI.
   - Khoa `min_temperature=1.0` (chong lam sac qua muc) va `max_val_far=0.10` tren Validation can bang 50/50.
   - Danh gia mu doc lap tren **TADBench Test (32 clip)** va **SO-TAD Test (30 clip)**."""
        ),
        _code_cell(
            """# 1. Kiem tra Kaggle GPU & thu muc lam viec
import os
from pathlib import Path
import torch

IS_KAGGLE = Path("/kaggle/working").is_dir()
WORK_DIR = Path("/kaggle/working/v4_outputs") if IS_KAGGLE else Path("/content/v4_outputs")
DATA_DIR = Path("/kaggle/working/datasets") if IS_KAGGLE else Path("/content/datasets")
WORK_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SMOKE_TEST_CPU = not torch.cuda.is_available()
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("Runtime: CPU (tu dong bat SMOKE_TEST_CPU=True de test nhanh luong code)")
print("WORK_DIR:", WORK_DIR)"""
        ),
        _code_cell(
            """# 2. Cai dat thu vien can thiet tren Kaggle (cap nhat ultralytics>=8.4 de dung YOLO26x)
!pip install -q -U ultralytics opencv-python-headless accelerate bitsandbytes qwen-vl-utils
!pip install -q "transformers>=4.49.0" """
        ),
        _code_cell(
            _embed_src_files_code(
                [
                    "__init__.py",
                    "config.py",
                    "crash_verifier.py",
                    "tad_dataset.py",
                    "so_tad_dataset.py",
                    "cctv_datasets.py",
                    "vlm_autolabel.py",
                ],
                target_base="/kaggle/working/traffic_bigdata",
            )
        ),
        _md_cell(
            """### 3. Nap du lieu CCTV (Tu dong quet `/kaggle/input` hoac tai tu dong TADBench + SO-TAD train)
- Neu ban da add dataset `TAD-benchmark`, `CADP`, hoac `UA-DETRAC` vao Kaggle **Input**, notebook tu dong phat hien.
- Neu chua add, notebook tu dong tai **TADBench** + **SO-TAD train** (range-request HF) va **30 clip SO-TAD Test** lam tap doi chung mu."""
        ),
        _code_cell(
            """from pathlib import Path
from src.cctv_datasets import build_v3_cctv_splits, load_cadp_samples, load_normal_cctv_samples
from src.crash_verifier import discover_cctv_splits, generate_synthetic_training_clips
from src.so_tad_dataset import prepare_so_tad_samples, prepare_so_tad_train_samples
from src.tad_dataset import discover_tad_splits, prepare_tad_dataset

# Cau hinh co the chinh nhanh:
TAD_OVERRIDE = ""              # Tuy chon: duong dan /kaggle/input/.../TAD-benchmark(.zip)
CADP_OVERRIDE = ""             # Tuy chon: /kaggle/input/.../CADP
UA_DETRAC_OVERRIDE = ""        # Tuy chon: /kaggle/input/.../UA-DETRAC
ENABLE_SOTAD_TRAIN = True
SOTAD_TRAIN_MAX_POS = 180
SOTAD_TRAIN_MAX_NEG = 240

def _find_kaggle_input(keywords: tuple[str, ...]):
    inp = Path("/kaggle/input")
    if not inp.is_dir():
        return None
    for child in sorted(inp.iterdir()):
        low = child.name.lower()
        if any(k in low for k in keywords):
            return child
    return None

so_tad_test_samples = []
if SMOKE_TEST_CPU:
    print("[Smoke Test] Tao 24 video mo phong...")
    sim_root = generate_synthetic_training_clips(DATA_DIR / "smoke", num_per_class=12)
    splits = discover_cctv_splits(sim_root, clip_len=16, seed=42)
else:
    tad_src = Path(TAD_OVERRIDE) if TAD_OVERRIDE else _find_kaggle_input(("tad-benchmark", "tadbench", "tad_benchmark"))
    tad_root = prepare_tad_dataset(DATA_DIR, tad_src)
    tad_splits = discover_tad_splits(tad_root, seed=42)
    so_tad_test_samples = prepare_so_tad_samples(DATA_DIR)

    extra_sources = {}
    if ENABLE_SOTAD_TRAIN:
        sotad_train = prepare_so_tad_train_samples(
            DATA_DIR, max_pos=SOTAD_TRAIN_MAX_POS, max_neg=SOTAD_TRAIN_MAX_NEG, seed=42
        )
        extra_sources["so_tad_train"] = sotad_train
        print(f"  + SO-TAD train: {len(sotad_train)} clips")

    cadp_src = Path(CADP_OVERRIDE) if CADP_OVERRIDE else _find_kaggle_input(("cadp",))
    cadp_samples = load_cadp_samples(cadp_src, DATA_DIR, seed=42)
    if cadp_samples:
        extra_sources["cadp"] = cadp_samples
        print(f"  + CADP: {len(cadp_samples)} clips")

    ua_src = Path(UA_DETRAC_OVERRIDE) if UA_DETRAC_OVERRIDE else _find_kaggle_input(("detrac", "ua-detrac", "aicity"))
    ua_samples = load_normal_cctv_samples(ua_src, DATA_DIR, source_name="ua_detrac", seed=42)
    if ua_samples:
        extra_sources["ua_detrac"] = ua_samples
        print(f"  + Normal CCTV ({ua_src}): {len(ua_samples)} clips")

    splits = build_v3_cctv_splits(
        tad_splits,
        extra_sources=extra_sources,
        heldout_reference_samples=so_tad_test_samples,
        val_ratio=0.15,
        balance_val=True,
        max_neg_to_pos_ratio=1.6,
        seed=42,
    )
    print(f"  [Dedup] Loai bo {splits['dedup_removed']} clip trung voi Test | Stats:", splits["stats"]["per_source"])

raw_train_samples = splits["train"]
val_samples = splits["val"]
test_samples = splits["test"]
print(f"Pool ban dau | Train={len(raw_train_samples)} | Val={len(val_samples)} | TADBench Test={len(test_samples)} | SO-TAD Test={len(so_tad_test_samples)}")"""
        ),
        _md_cell(
            """### 4. Stage A — Set-of-Mark Auto-Labeling (`YOLO` + `Qwen2.5-VL-7B 4-bit`) & Xay kho Caption Retrieval
- Chay 4-bit NF4 (~6 GB VRAM, vua gon tren Kaggle T4 16GB).
- Tu dong luu tien do vao `auto_labels_v4.jsonl` (neu ngat giua chung, chay lai se bo qua cac video da gan nhan).
- Sau do xay luon `captions_retrieval_index.json` va thu truy van tim kiem bang ngon ngu tu nhien."""
        ),
        _code_cell(
            """import gc
import torch
from ultralytics import YOLO
from src.vlm_autolabel import (
    CaptionRetrievalIndex,
    QwenVLAutoLabeler,
    autolabel_video_corpus,
    build_event_aligned_samples_from_autolabels,
)

VLM_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"  # Co the doi sang "Qwen/Qwen3-VL-8B-Instruct" neu muon
AUTOLABEL_JSONL = WORK_DIR / "auto_labels_v4.jsonl"
RETRIEVAL_INDEX_PATH = WORK_DIR / "captions_retrieval_index.json"

def _load_kaggle_yolo():
    for w_name in ("yolo26x.pt", "yolo26l.pt", "yolo26s.pt"):
        try:
            m = YOLO(w_name)
            print(f"Da nap detector Stage A: {w_name}", flush=True)
            return m
        except Exception as exc:
            print(f"Khong nap duoc {w_name} ({exc}), thu fallback...", flush=True)
    return None

yolo_model = None if SMOKE_TEST_CPU else _load_kaggle_yolo()
labeler = QwenVLAutoLabeler(model_id=VLM_MODEL_ID, load_in_4bit=not SMOKE_TEST_CPU, mock_mode=SMOKE_TEST_CPU)

def _on_progress(done: int, total: int) -> None:
    if done % 20 == 0 or done == total:
        print(f"  [AutoLabel] {done}/{total} videos labeled -> {AUTOLABEL_JSONL.name}", flush=True)

records = autolabel_video_corpus(
    raw_train_samples,
    output_jsonl=AUTOLABEL_JSONL,
    labeler=labeler,
    yolo_model=yolo_model,
    progress_cb=_on_progress,
)
print(f"Tong so ban ghi VLM auto-label: {len(records)}")

# Giai phong VRAM VLM truoc khi sang buoc train R(2+1)D-18
del labeler, yolo_model
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Xay chi muc Caption Retrieval va thu truy van mau
ret_index = CaptionRetrievalIndex(records)
ret_index.save(RETRIEVAL_INDEX_PATH)
print("Da luu Caption Retrieval Index:", RETRIEVAL_INDEX_PATH)
for q in ["two vehicle collision intersection stopped", "single vehicle crash", "pull over normal"]:
    hits = ret_index.query(q, top_k=2)
    print(f"  Query '{q}' -> {[(Path(h['video_path']).name, h['event_type'], h['score']) for h in hits]}")"""
        ),
        _md_cell(
            """### 5. Stage B — Train Event-Aligned `Swin3D-T v4` (`224x224`, 3D Self-Attention hoc quy dao xe)
- Dung chinh cua so `t_impact ± 0.8s` + `roi_xyxy` do VLM + YOLO/ByteTrack gan nhan (thay vi doan mo `frame-diff`).
- Backbone **`swin3d_t`** (Kinetics-400 pretrained, `224x224`) nam bat tuong tac quy dao toan cuc tot hon `R(2+1)D-18`.
- Giu `min_temperature=1.0` (khong lam sac qua muc nhu v3) va khoa `max_val_far=0.10` tren Val 50/50."""
        ),
        _code_cell(
            """import json
from src.crash_verifier import SpatioTemporalCrashVerifier, evaluate_video_sliding_windows, train_crash_verifier
from src.vlm_autolabel import build_event_aligned_samples_from_autolabels

aligned_train = build_event_aligned_samples_from_autolabels(
    AUTOLABEL_JSONL, window_sec=1.6, add_pre_crash_negatives=True
)
# Neu so mau aligned qua it (VD smoke test), giu them mau goc de khong bao gio thieu lop
pos_a = sum(1 for _, _, l in aligned_train if l == 1)
neg_a = len(aligned_train) - pos_a
print(f"Event-Aligned Train samples: {len(aligned_train)} (Accident={pos_a}, Normal={neg_a})")
train_for_v4 = aligned_train if (pos_a >= 10 and neg_a >= 10) else raw_train_samples

MODEL_ARCH = "r2plus1d_18" if SMOKE_TEST_CPU else "swin3d_t"  # Swin3D-T 224x224 (Kinetics-400) hoc quy dao tot hon!
SAVE_CKPT_PATH = WORK_DIR / "swin3d_crash_verifier_v4.pt"
LAST_CKPT_PATH = WORK_DIR / "swin3d_crash_verifier_v4_last.pt"
RESUME_TRAINING = True
resume_from = LAST_CKPT_PATH if (RESUME_TRAINING and LAST_CKPT_PATH.is_file() and not SMOKE_TEST_CPU) else None

result = train_crash_verifier(
    train_samples=train_for_v4,
    val_samples=val_samples,
    test_samples=test_samples,
    save_path=SAVE_CKPT_PATH,
    epochs=2 if SMOKE_TEST_CPU else 16,
    batch_size=4 if SMOKE_TEST_CPU else 8,
    lr=1.5e-4,
    pretrained=not SMOKE_TEST_CPU,
    num_workers=2,
    warmup_epochs=2,
    input_size=112 if SMOKE_TEST_CPU else 224,
    use_motion_roi=not SMOKE_TEST_CPU,
    mine_hard_negatives=False,  # Da co pre-crash sach tu moc thoi gian VLM!
    mine_pair_hard_negatives=not SMOKE_TEST_CPU,
    max_val_far=None if SMOKE_TEST_CPU else 0.10,
    min_temperature=1.0,
    model_arch=MODEL_ARCH,
    sliding_window_test=not SMOKE_TEST_CPU,
    resume_from=resume_from,
    resume_save_path=None if SMOKE_TEST_CPU else LAST_CKPT_PATH,
)

(WORK_DIR / "training_history_v4.json").write_text(json.dumps(result["history"], indent=2), encoding="utf-8")
if (WORK_DIR / "training_report.json").is_file():
    (WORK_DIR / "training_report_v4.json").write_text(
        (WORK_DIR / "training_report.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
print(
    f"[v4 DONE] Best Val F1={result['best_f1']:.4f} | T*={result['temperature']:.4f} | "
    f"tau*={result['optimal_threshold']:.4f}"
)

# Danh gia mu tren 30 clip SO-TAD Test
if so_tad_test_samples and not SMOKE_TEST_CPU:
    verifier = SpatioTemporalCrashVerifier(checkpoint_path=SAVE_CKPT_PATH)
    so_m = evaluate_video_sliding_windows(
        verifier.model, so_tad_test_samples, verifier.device,
        threshold=verifier.alert_threshold, temperature=verifier.temperature,
        input_size=verifier.input_size, num_frames=verifier.num_frames,
    )
    (WORK_DIR / "so_tad_test_report_v4.json").write_text(
        json.dumps({"dataset": "SO-TAD test sample", "num_clips": len(so_tad_test_samples), "metrics": so_m}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[SO-TAD Test 30 clips] ROC-AUC={so_m['roc_auc']:.4f} | PR-AUC={so_m['pr_auc']:.4f} | "
        f"F1={so_m['f1']:.4f} | FAR={so_m['far']:.4f} | Recall@FAR<=5%={so_m['recall_at_far_5pct']:.4f}"
    )
print("Tat ca file output nam tai:", WORK_DIR)"""
        ),
    ]

    nb = _make_notebook(cells, gpu=True)
    out = NB_DIR / "03_Kaggle_VLM_AutoLabel_And_Train_V4.ipynb"
    NB_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    p1 = build_notebook_01()
    p2 = build_notebook_02()
    p3 = build_notebook_03()
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")
    print(f"Generated: {p3}")


if __name__ == "__main__":
    main()
