"""Stage-3 Event-Triggered Vision-Language Model (BLIP) & Hybrid Forensic Incident Narrator for SE363."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


def render_3keyframe_storyboard(
    pre_frame: Any,
    impact_frame: Any,
    post_frame: Any,
    roi_xyxy: Optional[Sequence[int]] = None,
    title_text: str = "",
    out_path: Optional[str | Path] = None,
) -> bool:
    """
    Stitch a 3-panel forensic storyboard (Before -1.0s | Impact 0.0s | After +1.0s)
    with tactical red-orange ROI highlights around the colliding pair.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    frames = [pre_frame, impact_frame, post_frame]
    valid = [f for f in frames if f is not None and hasattr(f, "shape")]
    if not valid:
        return False
    fallback = valid[0]
    pw, ph = 320, 180
    labels = [
        ("1. TRUOC VA CHAM (-1.0s)", (102, 227, 196)),
        ("2. DIEM TIEP XUC (0.0s)", (72, 92, 255)),
        ("3. SAU VA CHAM (+1.0s)", (101, 183, 243)),
    ]
    panels = []
    for idx, (fr, (cap_txt, accent)) in enumerate(zip(frames, labels)):
        src = fr if (fr is not None and hasattr(fr, "shape")) else fallback
        oh, ow = src.shape[:2]
        tile = cv2.resize(src, (pw, ph), interpolation=cv2.INTER_AREA)
        if roi_xyxy and len(roi_xyxy) == 4 and ow > 0 and oh > 0:
            sx, sy = pw / float(ow), ph / float(oh)
            x1 = max(2, min(pw - 4, int(round(roi_xyxy[0] * sx))))
            y1 = max(22, min(ph - 4, int(round(roi_xyxy[1] * sy))))
            x2 = max(x1 + 8, min(pw - 2, int(round(roi_xyxy[2] * sx))))
            y2 = max(y1 + 8, min(ph - 2, int(round(roi_xyxy[3] * sy))))
            box_col = (55, 75, 255) if idx == 1 else accent
            cv2.rectangle(tile, (x1, y1), (x2, y2), box_col, 2 if idx == 1 else 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (pw, 24), (11, 18, 28), -1)
        cv2.putText(tile, cap_txt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, accent, 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (pw - 1, ph - 1), (42, 66, 78), 1)
        panels.append(tile)

    canvas = np.concatenate(panels, axis=1)
    footer = np.full((32, pw * 3, 3), (11, 18, 28), dtype=np.uint8)
    ftxt = title_text or "TRAFFICCOLLISIONLAB | 3-KEYFRAME FORENSIC STORYBOARD"
    cv2.putText(footer, ftxt[:118], (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 242, 245), 1, cv2.LINE_AA)
    final_img = np.concatenate([canvas, footer], axis=0)
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(out_p), final_img, [cv2.IMWRITE_JPEG_QUALITY, 90]))
    return True


def build_forensic_incident_report(
    report_id: str,
    conclusion_code: str,
    involved_vehicles: str,
    collision_type: str,
    impact_time_s: float,
    yolo_conf_pct: float,
    kinematic_conf_pct: float,
    stage2_conf_pct: float | None,
    calibrated_conf_pct: float | None,
    min_distance_norm: float = 0.0,
    max_iou: float = 0.0,
    speed_drop_pct: float = 0.0,
    heading_deflection_deg: float = 0.0,
    box_deformation_pct: float = 0.0,
    post_speed_retention_pct: float = 100.0,
    location_name: str = "Camera Local",
    clip_file: str = "",
    storyboard_file: str = "",
    vlm_caption: str = "",
    contact_zone: str = "",
    dcpa_norm: float = -1.0,
    tcpa_sec: float = -1.0,
    post_behavior_summary: str = "",
    event_state: str = "",
) -> Dict[str, Any]:
    """Generate a structured Vietnamese forensic incident scene report + Markdown export."""
    conf_val = round(calibrated_conf_pct, 1) if calibrated_conf_pct is not None else None
    if conf_val is None:
        conf_tier = "CHƯA HIỆU CHUẨN"
    elif conf_val >= 80.0:
        conf_tier = "CAO"
    elif conf_val >= 60.0:
        conf_tier = "TRUNG BÌNH"
    else:
        conf_tier = "CẦN XÁC MINH"

    vehicles_txt = involved_vehicles or "Các phương tiện trong vùng quan tâm"
    mech_txt = collision_type or "Va chạm giao thông"
    ts_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    visual_text = f"{stage2_conf_pct:.1f}%" if stage2_conf_pct is not None else "chưa có điểm"
    conf_text = f"{conf_val:.1f}% (Mức: {conf_tier})" if conf_val is not None else "chưa hiệu chuẩn"

    if conclusion_code == "ACCIDENT_DETECTED":
        conclusion_label = f"PHÁT HIỆN TAI NẠN GIAO THÔNG — {vehicles_txt}"
        post_desc = (
            f"sau tiếp xúc tốc độ phương tiện suy giảm mạnh (còn khoảng {post_speed_retention_pct:.0f}% vận tốc trước va chạm)"
            if post_speed_retention_pct < 65.0
            else f"quỹ đạo biến đổi mạnh (góc ngoặt {heading_deflection_deg:.0f}°, biến dạng khung box {box_deformation_pct:.0f}%)"
        )
        narrative = (
            f"Tại giây {impact_time_s:.2f}s (nguồn: {location_name}), hệ thống ghi nhận tình huống {mech_txt} "
            f"liên quan trực tiếp giữa {vehicles_txt} (độ tự tin phát hiện YOLO26s trung bình {yolo_conf_pct:.1f}%). "
            f"Trong cửa sổ quỹ đạo 1.0 giây quanh thời điểm tiếp xúc, khoảng cách tâm chuẩn hóa tụt xuống {min_distance_norm:.3f}, "
            f"độ chồng lấn khung xe IoU đạt {max_iou:.3f}, độ giảm tốc đột ngột {speed_drop_pct:.0f}% và {post_desc}. "
            f"Điểm 3D CNN: {visual_text}. Độ tự tin tổng hợp: {conf_text}."
        )
    elif conclusion_code == "MINOR_CONTACT":
        conclusion_label = f"VA QUỆT NHẸ / ÁP SÁT HÔNG — {vehicles_txt}"
        narrative = (
            f"Tại giây {impact_time_s:.2f}s (nguồn: {location_name}), ghi nhận tương tác áp sát / va quệt nhẹ ({mech_txt}) "
            f"giữa {vehicles_txt} (IoU cực đại {max_iou:.3f}, khoảng cách tâm {min_distance_norm:.3f}). "
            f"Tuy nhiên, sau thời điểm tiếp xúc cả hai phương tiện vẫn duy trì khoảng {post_speed_retention_pct:.0f}% vận tốc "
            f"và giữ hướng di chuyển ổn định (góc lệch {heading_deflection_deg:.0f}°), không có dấu hiệu dừng đột ngột hay biến dạng mạnh. "
            f"Hệ thống phân loại đây là Va quệt nhẹ / Suýt va chạm (Near-Miss), KHÔNG kết luận là tai nạn nghiêm trọng."
        )
    else:
        conclusion_label = f"NGHI NGỜ SỰ CỐ — {vehicles_txt}"
        narrative = (
            f"Tại giây {impact_time_s:.2f}s (nguồn: {location_name}), một tầng phân tích phát hiện dấu hiệu bất thường "
            f"({mech_txt}) liên quan đến {vehicles_txt}. Điểm model: {visual_text}. "
            f"Đề nghị kiểm tra video tại mốc nghi vấn để xác nhận."
        )

    if post_behavior_summary:
        narrative += f" {post_behavior_summary}"
    if vlm_caption:
        narrative += f" Mô tả thị giác bổ sung (VLM): {vlm_caption}"

    markdown_lines = [
        f"# BIÊN BẢN PHÂN TÍCH HIỆN TRƯỜNG GIAO THÔNG ({report_id})",
        "",
        f"- **Thời gian tạo báo cáo (UTC):** {ts_iso}",
        f"- **Nguồn / Vị trí:** {location_name}",
        f"- **Kết luận hệ thống:** **{conclusion_label}**",
        f"- **Thời điểm xảy ra sự kiện:** `{impact_time_s:.2f}s`",
        f"- **Phương tiện liên quan:** {vehicles_txt}",
        f"- **Cơ chế va chạm ước lượng:** {mech_txt}",
    ]
    if contact_zone:
        markdown_lines.append(f"- **Vùng tiếp xúc thân xe (Footprint):** `{contact_zone}`")
    if event_state:
        markdown_lines.append(f"- **Trạng thái hậu kiểm (State Machine V3):** `{event_state}`")
    markdown_lines.extend([
        "",
        "## 1. Chỉ số Độ tự tin (Confidence Breakdown)",
        f"- **Độ tự tin tổng hợp:** `{conf_text}`",
        f"- **Tầng 1 — Phát hiện phương tiện (YOLO26s):** `{yolo_conf_pct:.1f}%`",
        f"- **Tầng 1 — Xung lực động học (Quỹ đạo 1.0s):** `{kinematic_conf_pct:.1f}%`",
        f"- **Tầng 2 — Điểm model:** `{visual_text}`",
        "",
        "## 2. Thông số Pháp y Quỹ đạo",
        f"- Khoảng cách tâm chuẩn hóa nhỏ nhất: `{min_distance_norm:.4f}`",
        f"- Độ chồng lấn khung xe cực đại (BBox IoU): `{max_iou:.4f}`",
        f"- Mức giảm tốc đột ngột trong 1.0s: `{speed_drop_pct:.1f}%`",
        f"- Góc ngoặt quỹ đạo cực đại: `{heading_deflection_deg:.1f}°`",
        f"- Biến dạng tỷ lệ khung box (Δw/h): `{box_deformation_pct:.1f}%`",
        f"- Tỷ lệ duy trì vận tốc sau tiếp xúc: `{post_speed_retention_pct:.1f}%`",
    ])
    if dcpa_norm >= 0.0:
        markdown_lines.append(f"- DCPA chuẩn hóa / TCPA dự báo: `{dcpa_norm:.2f}` thân xe / `{max(0.0, tcpa_sec):.2f}s`")
    markdown_lines.extend([
        "",
        "## 3. Mô tả Diễn biến Hiện trường",
        narrative,
    ])
    if storyboard_file or clip_file:
        markdown_lines.extend([
            "",
            "## 4. Bằng chứng đính kèm",
            f"- Ảnh 3 khoảnh khắc (Trước / Trong / Sau): `{storyboard_file or 'N/A'}`",
            f"- Clip bằng chứng 5 giây (H.264): `{clip_file or 'N/A'}`",
        ])

    return {
        "report_id": report_id,
        "generated_at_utc": ts_iso,
        "location_name": location_name,
        "conclusion_code": conclusion_code,
        "conclusion_label": conclusion_label,
        "involved_vehicles": vehicles_txt,
        "collision_type": mech_txt,
        "impact_time_s": round(float(impact_time_s), 2),
        "confidence_breakdown": {
            "yolo_conf_pct": round(float(yolo_conf_pct), 1),
            "kinematic_conf_pct": round(float(kinematic_conf_pct), 1),
            "stage2_conf_pct": round(stage2_conf_pct, 1) if stage2_conf_pct is not None else None,
            "calibrated_conf_pct": conf_val,
            "confidence_tier": conf_tier,
        },
        "kinematic_telemetry": {
            "min_distance_norm": round(float(min_distance_norm), 4),
            "max_iou": round(float(max_iou), 4),
            "speed_drop_pct": round(float(speed_drop_pct), 1),
            "heading_deflection_deg": round(float(heading_deflection_deg), 1),
            "box_deformation_pct": round(float(box_deformation_pct), 1),
            "post_speed_retention_pct": round(float(post_speed_retention_pct), 1),
            "contact_zone": contact_zone,
            "dcpa_norm": round(float(dcpa_norm), 3) if dcpa_norm >= 0.0 else None,
            "tcpa_sec": round(float(tcpa_sec), 3) if tcpa_sec >= 0.0 else None,
            "event_state": event_state,
            "post_behavior_summary": post_behavior_summary,
        },
        "vietnamese_narrative": narrative,
        "vlm_visual_caption": vlm_caption,
        "storyboard_file": storyboard_file,
        "clip_file": clip_file,
        "markdown_report": "\n".join(markdown_lines),
    }


class BLIPIncidentNarrator:
    """
    Lazy-loaded BLIP Vision-Language Model (`Salesforce/blip-image-captioning-base`).
    Only loads onto GPU/CPU on the FIRST verified accident alert (zero FPS penalty on normal traffic).
    Produces a natural-language incident description for evidence vault & text-based retrieval.
    """

    def __init__(
        self,
        model_id: str = "Salesforce/blip-image-captioning-base",
        enabled: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.enabled = bool(enabled)
        self.device = device
        self._loaded = False
        self._failed = False
        self._processor = None
        self._model = None

    def _lazy_load(self) -> bool:
        if self._loaded:
            return True
        if not self.enabled or self._failed:
            return False
        try:
            import torch  # type: ignore
            from transformers import BlipForConditionalGeneration, BlipProcessor  # type: ignore

            self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            print(f"[VLM-BLIP] Lazy-loading {self.model_id} on {self.device} ({dtype})...")
            self._processor = BlipProcessor.from_pretrained(self.model_id)
            self._model = BlipForConditionalGeneration.from_pretrained(
                self.model_id, torch_dtype=dtype
            ).to(self.device)
            self._model.eval()
            self._loaded = True
            return True
        except Exception as exc:
            print(f"[VLM-BLIP] Unavailable ({exc}); using structured kinematic narrative fallback.")
            self._failed = True
            return False

    def describe_incident(
        self,
        frame_bgr: Any,
        roi_xyxy: Optional[Sequence[int]] = None,
        trigger_reason: str = "",
        camera_id: str = "",
        location_name: str = "",
    ) -> str:
        """Generate a natural-language VLM caption of the crash scene + structured context."""
        loc = location_name or camera_id or "traffic intersection"
        if frame_bgr is None or not self._lazy_load():
            return (
                f"[Structured Narrative] Potential traffic collision detected at {loc}. "
                f"Kinematic trigger: {trigger_reason or 'abrupt impact & velocity drop'}."
            )

        try:
            import cv2  # type: ignore
            import torch  # type: ignore
            from PIL import Image  # type: ignore

            t0 = time.perf_counter()
            h, w = frame_bgr.shape[:2]
            if roi_xyxy and len(roi_xyxy) == 4:
                x1 = max(0, int(roi_xyxy[0]))
                y1 = max(0, int(roi_xyxy[1]))
                x2 = min(w, int(roi_xyxy[2]))
                y2 = min(h, int(roi_xyxy[3]))
                crop = frame_bgr[y1:max(y1 + 32, y2), x1:max(x1 + 32, x2)]
            else:
                crop = frame_bgr

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            prompt = "a traffic surveillance camera view showing"
            inputs = self._processor(images=pil_img, text=prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out_ids = self._model.generate(**inputs, max_new_tokens=36)
            caption = self._processor.decode(out_ids[0], skip_special_tokens=True).strip()
            ms = (time.perf_counter() - t0) * 1000.0
            return f"[BLIP-VLM {ms:.0f}ms] {caption} | Location: {loc} | Signal: {trigger_reason}"
        except Exception as exc:
            return (
                f"[Narrative Fallback] Traffic incident at {loc} ({trigger_reason}). "
                f"VLM note: {exc}"
            )
