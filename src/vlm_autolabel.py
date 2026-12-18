"""Set-of-Mark (YOLO + Qwen-VL) Auto-Labeling, Event-Aligned Dataset Builder & Caption Retrieval Index for Kaggle GPU."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.crash_verifier import _expand_pair_context_box, _sample_indices

VALID_EVENT_TYPES = (
    "two_vehicle_collision",
    "single_vehicle_crash",
    "impact_into_stopped",
    "pull_over_normal",
    "traffic_jam_normal",
    "normal_flow",
)

ACCIDENT_EVENT_TYPES = frozenset(
    {"two_vehicle_collision", "single_vehicle_crash", "impact_into_stopped"}
)


_TRACK_COLORS = (
    (0, 215, 255),
    (76, 225, 192),
    (48, 120, 255),
    (255, 180, 70),
    (210, 120, 255),
    (90, 255, 120),
)


def _draw_som_panel(
    frame_bgr: Any,
    boxes_by_id: Dict[int, List[float]],
    banner_text: str,
    panel_width: int = 448,
    trails_by_id: Optional[Dict[int, List[Tuple[float, float]]]] = None,
) -> Any:
    """Draw Set-of-Mark persistent ID boxes, 1.0s trajectory trails, and a clean top label banner."""
    import cv2  # type: ignore

    img = frame_bgr.copy()
    oh, ow = img.shape[:2]
    trails = trails_by_id or {}
    for tid, box in sorted(boxes_by_id.items()):
        color = _TRACK_COLORS[int(tid) % len(_TRACK_COLORS)]
        pts = trails.get(tid) or []
        for k in range(1, len(pts)):
            p1 = (int(round(pts[k - 1][0])), int(round(pts[k - 1][1])))
            p2 = (int(round(pts[k][0])), int(round(pts[k][1])))
            cv2.line(img, p1, p2, color, 2, cv2.LINE_AA)
        if pts:
            cv2.circle(img, (int(round(pts[-1][0])), int(round(pts[-1][1]))), 4, color, -1)
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(ow - 1, x2), min(oh - 1, y2)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tag = f"#{tid}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 6, y1)
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty), color, -1)
        cv2.putText(img, tag, (x1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)

    scale = float(panel_width) / float(max(1, ow))
    panel_h = max(120, int(round(oh * scale)))
    resized = cv2.resize(img, (panel_width, panel_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (panel_width, 28), (18, 24, 38), -1)
    cv2.putText(resized, banner_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 248, 255), 2)
    return resized


def _resolve_yolo_imgsz() -> int:
    try:
        import torch  # type: ignore

        return 960 if torch.cuda.is_available() else 640
    except Exception:
        return 640


def _detect_boxes_on_frame(frame_bgr: Any, prev_gray: Any, yolo_model: Any = None) -> Dict[int, List[float]]:
    """Detect numbered vehicle/road-user boxes using YOLO (preferred) or OpenCV moving contours fallback."""
    import cv2  # type: ignore

    oh, ow = frame_bgr.shape[:2]
    boxes_by_id: Dict[int, List[float]] = {}
    if yolo_model is not None:
        try:
            res = yolo_model.predict(
                frame_bgr, classes=[0, 1, 2, 3, 5, 7], conf=0.20, imgsz=_resolve_yolo_imgsz(), verbose=False
            )
            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                xyxy = res[0].boxes.xyxy.cpu().numpy().tolist()
                confs = res[0].boxes.conf.cpu().numpy().tolist()
                ranked = sorted(zip(confs, xyxy), key=lambda x: x[0], reverse=True)[:10]
                for idx, (_, box) in enumerate(ranked, start=1):
                    boxes_by_id[idx] = [round(float(v), 1) for v in box]
                return boxes_by_id
        except Exception:
            pass

    if prev_gray is not None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, prev_gray)
        _, mask = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(36.0, oh * ow * 0.0015)
        kept = [c for c in sorted(contours, key=cv2.contourArea, reverse=True) if cv2.contourArea(c) >= min_area][:6]
        for idx, cnt in enumerate(kept, start=1):
            x, y, w, h = cv2.boundingRect(cnt)
            boxes_by_id[idx] = [float(x), float(y), float(x + w), float(y + h)]
    return boxes_by_id


def _summarize_track_kinematics(
    track_hist: Dict[int, List[Tuple[int, float, float, List[float]]]],
    imp_frame: int,
    fps: float,
) -> str:
    """Summarize pre- vs post-impact speed, stops, and heading deflection per track ID for VLM."""
    lines: List[str] = []
    for tid, obs in sorted(track_hist.items()):
        if len(obs) < 3:
            continue
        pre = [o for o in obs if o[0] <= imp_frame]
        post = [o for o in obs if o[0] >= imp_frame]

        def _vel(seg: List[Tuple[int, float, float, List[float]]]) -> Tuple[float, float, float]:
            if len(seg) < 2:
                return 0.0, 0.0, 0.0
            dt = max(1e-3, (seg[-1][0] - seg[0][0]) / max(1.0, fps))
            vx = (seg[-1][1] - seg[0][1]) / dt
            vy = (seg[-1][2] - seg[0][2]) / dt
            return vx, vy, math.hypot(vx, vy)

        vx1, vy1, sp1 = _vel(pre)
        vx2, vy2, sp2 = _vel(post)
        defl = 0.0
        if sp1 > 3.0 and sp2 > 3.0:
            cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (sp1 * sp2)))
            defl = math.degrees(math.acos(cos_a))
        status = "STOPPED" if (sp1 > 8.0 and sp2 < 4.0) else ("ALREADY_STOPPED" if (sp1 < 4.0 and sp2 < 4.0) else "MOVING")
        lines.append(f"#{tid}: {sp1:.0f}->{sp2:.0f}px/s ({status}, turn={defl:.0f}deg)")
    return " | ".join(lines[:8])


def extract_som_candidate_storyboard(
    video_path: str | Path,
    *,
    yolo_model: Any = None,
    panel_width: int = 448,
) -> Optional[Dict[str, Any]]:
    """
    Locate the highest motion-shock moment in a CCTV video, track vehicles with YOLO+ByteTrack across
    [-1s .. +1s] to build persistent track IDs + 1.0s trajectory trails, and render a 3-panel Set-of-Mark storyboard.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    vpath = Path(video_path)
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if not (1.0 <= fps <= 120.0):
            fps = 25.0
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        if total < 4:
            return None

        probe_idxs = _sample_indices(total, min(total, 48))
        prev_small = None
        energies: List[Tuple[int, float]] = []
        for idx in probe_idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            sm = cv2.cvtColor(cv2.resize(fr, (96, 72), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            if prev_small is not None:
                energies.append((idx, float(np.mean(cv2.absdiff(sm, prev_small)))))
            prev_small = sm

        peak_frame = max(energies, key=lambda x: x[1])[0] if energies else (total // 2)
        offset_1s = max(1, int(round(fps)))
        pre_f = max(0, peak_frame - offset_1s)
        imp_f = max(0, min(total - 1, peak_frame))
        post_f = min(total - 1, peak_frame + offset_1s)

        def _read_f(fidx: int) -> Any:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, fr = cap.read()
            return fr if ok else None

        fr_pre = _read_f(pre_f)
        fr_imp = _read_f(imp_f)
        fr_post = _read_f(post_f)
        if fr_imp is None:
            return None
        fr_pre = fr_pre if fr_pre is not None else fr_imp
        fr_post = fr_post if fr_post is not None else fr_imp

        boxes_pre: Dict[int, List[float]] = {}
        boxes_imp: Dict[int, List[float]] = {}
        boxes_post: Dict[int, List[float]] = {}
        trails_pre: Dict[int, List[Tuple[float, float]]] = {}
        trails_imp: Dict[int, List[Tuple[float, float]]] = {}
        trails_post: Dict[int, List[Tuple[float, float]]] = {}
        kin_summary = ""

        if yolo_model is not None:
            # Run persistent ByteTrack across [pre_f .. post_f] (~8-10 FPS) for real trajectory trails!
            track_hist: Dict[int, List[Tuple[int, float, float, List[float]]]] = {}
            stride = max(1, int(round(fps / 8.0)))
            seq_frames = sorted(set(list(range(pre_f, post_f + 1, stride)) + [pre_f, imp_f, post_f]))
            try:
                if hasattr(yolo_model, "predictor") and yolo_model.predictor is not None:
                    yolo_model.predictor.trackers = None
            except Exception:
                pass
            for fidx in seq_frames:
                fr = _read_f(fidx)
                if fr is None:
                    continue
                try:
                    res = yolo_model.track(
                        fr, persist=True, tracker="bytetrack.yaml",
                        classes=[0, 1, 2, 3, 5, 7], conf=0.20, imgsz=_resolve_yolo_imgsz(), verbose=False,
                    )
                    b_obj = res[0].boxes if (res and res[0].boxes is not None) else None
                    if b_obj is not None and b_obj.id is not None:
                        for box, tid in zip(b_obj.xyxy.cpu().numpy().tolist(), b_obj.id.int().cpu().tolist()):
                            bx = [round(float(v), 1) for v in box]
                            foot_x = 0.5 * (bx[0] + bx[2])
                            foot_y = bx[3]
                            track_hist.setdefault(int(tid), []).append((fidx, foot_x, foot_y, bx))
                except Exception:
                    continue

            def _snapshot_at(target_f: int) -> Tuple[Dict[int, List[float]], Dict[int, List[Tuple[float, float]]]]:
                b_map: Dict[int, List[float]] = {}
                t_map: Dict[int, List[Tuple[float, float]]] = {}
                for tid, obs in track_hist.items():
                    upto = [o for o in obs if o[0] <= target_f]
                    if not upto:
                        continue
                    # Include track if seen within 0.35s of target_f
                    if target_f - upto[-1][0] <= max(2, int(round(0.35 * fps))):
                        b_map[tid] = upto[-1][3]
                        t_map[tid] = [(o[1], o[2]) for o in upto[-12:]]
                return b_map, t_map

            boxes_pre, trails_pre = _snapshot_at(pre_f)
            boxes_imp, trails_imp = _snapshot_at(imp_f)
            boxes_post, trails_post = _snapshot_at(post_f)
            kin_summary = _summarize_track_kinematics(track_hist, imp_f, fps)

        if not boxes_imp:
            pre_gray = cv2.cvtColor(fr_pre, cv2.COLOR_BGR2GRAY)
            imp_gray = cv2.cvtColor(fr_imp, cv2.COLOR_BGR2GRAY)
            boxes_pre = _detect_boxes_on_frame(fr_pre, None, yolo_model=yolo_model)
            boxes_imp = _detect_boxes_on_frame(fr_imp, pre_gray, yolo_model=yolo_model)
            boxes_post = _detect_boxes_on_frame(fr_post, imp_gray, yolo_model=yolo_model)

        p1 = _draw_som_panel(fr_pre, boxes_pre, f"PRE (-1s | {pre_f / fps:.1f}s)", panel_width=panel_width, trails_by_id=trails_pre)
        p2 = _draw_som_panel(fr_imp, boxes_imp, f"IMPACT (0s | {imp_f / fps:.1f}s)", panel_width=panel_width, trails_by_id=trails_imp)
        p3 = _draw_som_panel(fr_post, boxes_post, f"POST (+1s | {post_f / fps:.1f}s)", panel_width=panel_width, trails_by_id=trails_post)
        storyboard = np.concatenate([p1, p2, p3], axis=1)

        return {
            "video_path": str(vpath),
            "fps": round(fps, 2),
            "total_frames": int(total),
            "frame_shape": [int(oh), int(ow)],
            "pre_frame": int(pre_f),
            "impact_frame": int(imp_f),
            "post_frame": int(post_f),
            "impact_time_s": round(imp_f / fps, 2),
            "boxes_impact": boxes_imp,
            "trajectory_summary": kin_summary,
            "storyboard_bgr": storyboard,
        }
    finally:
        cap.release()


def build_som_vlm_prompt(available_ids: Sequence[int], trajectory_summary: str = "") -> str:
    """Build a strict JSON Set-of-Mark + trajectory prompt for Qwen-VL CCTV auto-labeling and motion captioning."""
    id_str = ", ".join(f"#{i}" for i in available_ids) if available_ids else "none"
    traj_line = (
        f"Tracked vehicle kinematics across PRE->POST: {trajectory_summary}.\n"
        if trajectory_summary
        else ""
    )
    return (
        "You are a forensic fixed-CCTV traffic analyst inspecting a 3-panel chronological storyboard: "
        "LEFT = PRE (-1s), MIDDLE = IMPACT (0s), RIGHT = POST (+1s). "
        "Colored polylines show each vehicle's 1.0s trajectory trail with persistent track IDs.\n"
        f"Detected road users in the MIDDLE panel are labeled with IDs: [{id_str}].\n"
        f"{traj_line}"
        "Carefully judge whether a real traffic accident/collision occurs (including single-vehicle crashes "
        "such as a motorcycle falling or a car hitting a barrier/curb, or impact into a stopped vehicle at a red light, "
        "or abrupt mid-intersection stop while surrounding traffic keeps moving) vs normal traffic "
        "(normal driving, overtaking, waiting at red light without contact, traffic jam, or smoothly pulling over to the shoulder).\n"
        "Respond with ONLY valid JSON (no markdown, no extra text) using this exact schema:\n"
        "{\n"
        '  "is_accident": true or false,\n'
        '  "event_type": "two_vehicle_collision" | "single_vehicle_crash" | "impact_into_stopped" | '
        '"pull_over_normal" | "traffic_jam_normal" | "normal_flow",\n'
        '  "involved_ids": [list of integer IDs from the MIDDLE panel involved in the crash, or [] if normal],\n'
        '  "impact_panel": "pre" | "impact" | "post" | "none",\n'
        '  "stopped_after_impact": true or false,\n'
        '  "motion_caption": "Concise 1-2 sentence factual description of vehicle trajectories and motion across PRE -> IMPACT -> POST. '
        'Do NOT invent license plates, numeric speeds, casualties, or fault."\n'
        "}"
    )


def parse_vlm_autolabel_json(
    raw_text: str,
    available_boxes: Dict[int, List[float]],
    frame_shape: Sequence[int],
) -> Dict[str, Any]:
    """Parse VLM JSON response safely and map involved_ids back to exact YOLO pixel ROI."""
    oh, ow = int(frame_shape[0]), int(frame_shape[1])
    cleaned = str(raw_text or "").strip()
    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: Dict[str, Any] = {}
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                parsed = obj
        except ValueError:
            parsed = {}

    event_type = str(parsed.get("event_type", "normal_flow")).strip().lower()
    if event_type not in VALID_EVENT_TYPES:
        event_type = "two_vehicle_collision" if bool(parsed.get("is_accident", False)) else "normal_flow"

    is_accident = bool(parsed.get("is_accident", event_type in ACCIDENT_EVENT_TYPES))
    if event_type in ACCIDENT_EVENT_TYPES:
        is_accident = True
    elif event_type in ("pull_over_normal", "traffic_jam_normal", "normal_flow"):
        is_accident = False

    raw_ids = parsed.get("involved_ids") or []
    involved_ids: List[int] = []
    if isinstance(raw_ids, list):
        for item in raw_ids:
            try:
                tid = int(str(item).lstrip("#").strip())
                if tid in available_boxes and tid not in involved_ids:
                    involved_ids.append(tid)
            except (TypeError, ValueError):
                continue

    selected_boxes = [available_boxes[tid] for tid in involved_ids if tid in available_boxes]
    if not selected_boxes and available_boxes:
        selected_boxes = list(available_boxes.values())[:2]
    if selected_boxes:
        roi_xyxy = _expand_pair_context_box(selected_boxes, ow, oh, min_frac=0.45, margin_ratio=0.40)
    else:
        roi_xyxy = [0, 0, ow, oh]

    impact_panel = str(parsed.get("impact_panel", "impact" if is_accident else "none")).strip().lower()
    if impact_panel not in ("pre", "impact", "post", "none"):
        impact_panel = "impact" if is_accident else "none"

    caption = str(parsed.get("motion_caption") or "").strip()
    if not caption:
        caption = (
            f"Observed {event_type.replace('_', ' ')} in fixed CCTV footage."
            if is_accident
            else f"Observed normal CCTV traffic ({event_type.replace('_', ' ')})."
        )

    return {
        "is_accident": is_accident,
        "event_type": event_type,
        "involved_ids": involved_ids,
        "involved_boxes": selected_boxes,
        "roi_xyxy": roi_xyxy,
        "impact_panel": impact_panel,
        "stopped_after_impact": bool(parsed.get("stopped_after_impact", False)),
        "motion_caption": caption,
        "parse_ok": bool(parsed),
    }


class QwenVLAutoLabeler:
    """4-bit NF4 Qwen2.5-VL / Qwen3-VL auto-labeler optimized for Kaggle T4/P100 (16GB VRAM)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        *,
        load_in_4bit: bool = True,
        mock_mode: bool = False,
        max_new_tokens: int = 220,
    ) -> None:
        self.model_id = str(model_id)
        self.load_in_4bit = bool(load_in_4bit)
        self.mock_mode = bool(mock_mode)
        self.max_new_tokens = int(max_new_tokens)
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self.mock_mode or self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoProcessor  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText as VLMCls  # type: ignore
        except ImportError:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLMCls  # type: ignore

        kwargs: Dict[str, Any] = {"device_map": "auto"}
        if self.load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig  # type: ignore

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = VLMCls.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def label_storyboard(
        self,
        storyboard_bgr: Any,
        available_boxes: Dict[int, List[float]],
        frame_shape: Sequence[int],
        *,
        hint_label: Optional[int] = None,
        trajectory_summary: str = "",
    ) -> Dict[str, Any]:
        if self.mock_mode:
            ids = sorted(available_boxes.keys())[:2]
            is_acc = bool(hint_label == 1)
            raw = json.dumps(
                {
                    "is_accident": is_acc,
                    "event_type": "two_vehicle_collision" if is_acc else "normal_flow",
                    "involved_ids": ids if is_acc else [],
                    "impact_panel": "impact" if is_acc else "none",
                    "stopped_after_impact": is_acc,
                    "motion_caption": (
                        "Two tracked vehicles converge and collide at the intersection, then come to a stop."
                        if is_acc
                        else "Vehicles move smoothly along lanes with no collision or abrupt impact."
                    ),
                }
            )
            return parse_vlm_autolabel_json(raw, available_boxes, frame_shape)

        import cv2  # type: ignore
        import torch  # type: ignore
        from PIL import Image  # type: ignore

        self._ensure_loaded()
        prompt = build_som_vlm_prompt(sorted(available_boxes.keys()), trajectory_summary=trajectory_summary)
        pil_img = Image.fromarray(cv2.cvtColor(storyboard_bgr, cv2.COLOR_BGR2RGB))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=[text_prompt], images=[pil_img], return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out_ids = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        raw_text = self._processor.batch_decode(out_ids[:, prompt_len:], skip_special_tokens=True)[0]
        return parse_vlm_autolabel_json(raw_text, available_boxes, frame_shape)


def autolabel_video_corpus(
    samples: Sequence[Tuple[str, Any, int]],
    output_jsonl: str | Path,
    labeler: QwenVLAutoLabeler,
    *,
    yolo_model: Any = None,
    max_videos: Optional[int] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Run resumable Set-of-Mark VLM auto-labeling over video samples.
    Already-labeled video paths in `output_jsonl` are reused immediately on resume.
    """
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing: Dict[str, Dict[str, Any]] = {}
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and rec.get("video_path"):
                    existing[str(rec["video_path"])] = rec
            except ValueError:
                continue

    video_samples = [(k, Path(ref), int(lbl)) for k, ref, lbl in samples if k == "video"]
    if max_videos is not None and max_videos > 0:
        video_samples = video_samples[: int(max_videos)]

    total = len(video_samples)
    done = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for _, vpath, orig_label in video_samples:
            key = str(vpath)
            if key in existing:
                done += 1
                continue
            som = extract_som_candidate_storyboard(vpath, yolo_model=yolo_model)
            if som is None:
                done += 1
                continue
            vlm_res = labeler.label_storyboard(
                som["storyboard_bgr"],
                som["boxes_impact"],
                som["frame_shape"],
                hint_label=orig_label,
                trajectory_summary=som.get("trajectory_summary", ""),
            )
            record = {
                "video_path": key,
                "orig_label": orig_label,
                "fps": som["fps"],
                "total_frames": som["total_frames"],
                "frame_shape": som["frame_shape"],
                "pre_frame": som["pre_frame"],
                "impact_frame": som["impact_frame"],
                "post_frame": som["post_frame"],
                "impact_time_s": som["impact_time_s"],
                "trajectory_summary": som.get("trajectory_summary", ""),
                **vlm_res,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            existing[key] = record
            done += 1
            if progress_cb is not None:
                progress_cb(done, total)
    return list(existing.values())


def build_event_aligned_samples_from_autolabels(
    autolabel_jsonl: str | Path,
    *,
    window_sec: float = 1.6,
    add_pre_crash_negatives: bool = True,
) -> List[Tuple[str, Any, int]]:
    """
    Convert Set-of-Mark VLM auto-labels into clean event-aligned `video_window` training samples:
      - Verified accidents -> dense `window_sec` clip centered on VLM-confirmed impact panel + YOLO ROI.
      - Long verified accidents -> clean pre-crash negative window strictly before impact.
      - Normal / pull-over / traffic-jam clips -> tight ROI negative window (label=0).
    """
    path = Path(autolabel_jsonl)
    if not path.is_file():
        return []

    samples: List[Tuple[str, Any, int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue

        vpath = str(rec.get("video_path") or "")
        if not vpath or not Path(vpath).is_file():
            continue
        fps = float(rec.get("fps") or 25.0)
        total = int(rec.get("total_frames") or 0)
        if total < 4:
            continue
        roi = rec.get("roi_xyxy") or None
        panel = str(rec.get("impact_panel") or "impact")
        if panel == "pre":
            center_f = int(rec.get("pre_frame", rec.get("impact_frame", total // 2)))
        elif panel == "post":
            center_f = int(rec.get("post_frame", rec.get("impact_frame", total // 2)))
        else:
            center_f = int(rec.get("impact_frame", total // 2))

        win_span = max(16, int(round(float(window_sec) * fps)))
        start_f = max(0, center_f - win_span // 2)
        end_f = min(total - 1, start_f + win_span)
        start_f = max(0, end_f - win_span)

        orig_label = int(rec.get("orig_label", 0))
        vlm_acc = bool(rec.get("is_accident", False))

        # High-precision consensus: accident if original clip is labeled accident and VLM confirms it
        # (or single-vehicle crash detected with high specificity).
        if orig_label == 1 and vlm_acc:
            samples.append(("video_window", (vpath, start_f, end_f, roi), 1))
            if add_pre_crash_negatives and start_f >= max(20, int(round(1.0 * fps))):
                pre_end = max(16, start_f - max(6, int(round(0.3 * fps))))
                samples.append(("video_window", (vpath, 0, pre_end, roi), 0))
        elif orig_label == 0:
            samples.append(("video_window", (vpath, start_f, end_f, roi), 0))
    return samples


def _tokenize_text(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_\u00C0-\u1EF9]+", str(text or "").lower())


class CaptionRetrievalIndex:
    """Lightweight TF-IDF cosine-similarity retrieval index over VLM motion captions."""

    def __init__(self, records: Optional[Sequence[Dict[str, Any]]] = None) -> None:
        self.records: List[Dict[str, Any]] = []
        self._idf: Dict[str, float] = {}
        self._doc_vecs: List[Dict[str, float]] = []
        if records:
            self.build(records)

    def build(self, records: Sequence[Dict[str, Any]]) -> None:
        self.records = [
            {
                "video_path": str(r.get("video_path", "")),
                "event_type": str(r.get("event_type", "normal_flow")),
                "is_accident": bool(r.get("is_accident", False)),
                "impact_time_s": float(r.get("impact_time_s", 0.0)),
                "involved_ids": list(r.get("involved_ids", [])),
                "roi_xyxy": list(r.get("roi_xyxy", [])),
                "motion_caption": str(r.get("motion_caption", "")),
            }
            for r in records
        ]
        n_docs = len(self.records)
        if n_docs == 0:
            self._idf = {}
            self._doc_vecs = []
            return

        df: Counter[str] = Counter()
        doc_tokens: List[List[str]] = []
        for rec in self.records:
            text = f"{rec['motion_caption']} {rec['event_type'].replace('_', ' ')}"
            toks = _tokenize_text(text)
            doc_tokens.append(toks)
            for tok in set(toks):
                df[tok] += 1

        self._idf = {tok: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df.items()}
        self._doc_vecs = [self._to_tfidf(toks) for toks in doc_tokens]

    def _to_tfidf(self, tokens: Iterable[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        if not counts:
            return {}
        vec = {tok: (1.0 + math.log(cnt)) * self._idf.get(tok, 1.0) for tok, cnt in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0.0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec

    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.records:
            return []
        qvec = self._to_tfidf(_tokenize_text(query_text))
        if not qvec:
            return []
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for rec, dvec in zip(self.records, self._doc_vecs):
            sim = sum(val * dvec.get(tok, 0.0) for tok, val in qvec.items())
            if sim > 0.0:
                scored.append((sim, rec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [{**rec, "score": round(float(sim), 4)} for sim, rec in scored[: max(1, int(top_k))]]

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"records": self.records}, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "CaptionRetrievalIndex":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(raw.get("records", []))
