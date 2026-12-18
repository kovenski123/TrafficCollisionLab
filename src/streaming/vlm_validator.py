"""Fact-First VLM Output Validator & Deterministic Vietnamese Fallback Template."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class ValidationResult:
    ok: bool
    clean_text: str
    violations: List[str] = field(default_factory=list)
    stripped_sentences: List[str] = field(default_factory=list)
    used_fallback: bool = False


_PLATE_PATTERNS = [
    re.compile(r"\b\d{2}[a-zA-Z]{1,2}[-\s]?\d{3,5}(?:\.\d{2})?\b"),
    re.compile(r"\b(biển\s*số|bks)\b", re.IGNORECASE),
]

_SPEED_PATTERNS = [
    re.compile(r"\b\d+(?:[.,]\d+)?\s*(km/h|kmh|m/s|mph)\b", re.IGNORECASE),
    re.compile(r"\btốc\s*độ\s+\d+", re.IGNORECASE),
]

_CASUALTY_PATTERNS = [
    re.compile(
        r"\b(tử\s*vong|chết\s*người|thương\s*vong|bị\s*thương|nạn\s*nhân|chấn\s*thương|nhập\s*viện|tử\s*nạn)\b",
        re.IGNORECASE,
    ),
]

_FAULT_PATTERNS = [
    re.compile(
        r"\b(lỗi\s*của|lỗi\s*hoàn\s*toàn|vi\s*phạm\s*luật|vượt\s*đèn\s*đỏ|say\s*rượu|nồng\s*độ\s*cồn|chịu\s*trách\s*nhiệm|đi\s*sai\s*luật)\b",
        re.IGNORECASE,
    ),
]

_DASHCAM_CONTRADICTION_PATTERNS = [
    re.compile(
        r"\b(xe\s*gắn\s*camera|camera\s*hành\s*trình|xe\s*quay\s*bị\s*đâm|phía\s*trước\s*xe\s*quay|dashcam)\b",
        re.IGNORECASE,
    ),
]


def _split_sentences(text: str) -> List[str]:
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    if not normalized:
        return []
    parts = re.split(r"(?<=[.!?])\s+", normalized)
    return [p.strip() for p in parts if p.strip()]


def validate_vlm_text(text: str, facts: Dict[str, Any]) -> ValidationResult:
    """
    Validate VLM-generated Vietnamese incident prose against strict anti-hallucination rules:
    - Forbids license plates, numeric speeds, casualties/injuries, and legal fault attribution.
    - Rejects dashcam self-references when the source camera is a fixed CCTV camera.
    - Strips violating sentences and reports exact violation codes for retry/logging.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return ValidationResult(
            ok=False,
            clean_text="",
            violations=["empty_output"],
            stripped_sentences=[],
            used_fallback=False,
        )

    is_cctv = str(facts.get("camera_type") or "cctv").strip().lower() == "cctv"
    kept: List[str] = []
    stripped: List[str] = []
    violations: List[str] = []

    for sent in sentences:
        sent_violations: List[str] = []
        if any(p.search(sent) for p in _PLATE_PATTERNS):
            sent_violations.append("forbidden_license_plate")
        if any(p.search(sent) for p in _SPEED_PATTERNS):
            sent_violations.append("forbidden_numeric_speed")
        if any(p.search(sent) for p in _CASUALTY_PATTERNS):
            sent_violations.append("forbidden_casualty_claim")
        if any(p.search(sent) for p in _FAULT_PATTERNS):
            sent_violations.append("forbidden_fault_claim")
        if is_cctv and any(p.search(sent) for p in _DASHCAM_CONTRADICTION_PATTERNS):
            sent_violations.append("camera_type_contradiction_dashcam_on_cctv")

        if sent_violations:
            stripped.append(sent)
            for v in sent_violations:
                if v not in violations:
                    violations.append(v)
        else:
            kept.append(sent)

    clean_text = " ".join(kept).strip()
    if len(clean_text) < 20 and "too_short" not in violations:
        violations.append("too_short")

    return ValidationResult(
        ok=(len(violations) == 0),
        clean_text=clean_text,
        violations=violations,
        stripped_sentences=stripped,
        used_fallback=False,
    )


def build_deterministic_template_report(facts: Dict[str, Any]) -> str:
    """Build a strictly grounded Vietnamese fallback incident summary from deterministic facts."""
    cam = str(facts.get("location_name") or facts.get("camera_id") or "camera cố định CCTV")
    col_vi = str(facts.get("collision_type_vi") or facts.get("collision_type") or "va chạm giao thông")
    vehicles = str(facts.get("involved_vehicles") or "các phương tiện trong vùng quan tâm")
    severity = str(facts.get("severity") or "trung bình")
    impact_t = float(facts.get("impact_time_s") or 0.0)
    post_state = str(facts.get("post_impact_state") or "unobserved")
    needs_review = bool(facts.get("needs_review", False))

    post_map = {
        "stopped_both": "Sau thời điểm va chạm, cả hai phương tiện có dấu hiệu dừng lại trong khung hình.",
        "stopped_one": "Sau thời điểm va chạm, ghi nhận ít nhất một phương tiện giảm tốc mạnh hoặc dừng lại.",
        "rolling_stop": "Phương tiện trôi thêm một đoạn ngắn rồi dừng lại sau tiếp xúc.",
        "moving": "Các phương tiện vẫn tiếp tục di chuyển sau thời điểm nghi vấn.",
        "unobserved": "Chưa đủ dữ liệu hậu kiểm để xác nhận trạng thái dừng sau va chạm.",
    }
    post_text = post_map.get(post_state, post_map["unobserved"])

    parts = [
        f"Camera cố định tại {cam} ghi nhận sự cố {col_vi} ở mốc {impact_t:.1f}s liên quan đến {vehicles} (mức độ ước lượng: {severity}).",
        post_text,
    ]
    if needs_review:
        parts.append("Sự cố được gắn cờ cần người trực xác minh lại trên ảnh crop vùng va chạm.")
    return " ".join(parts)
