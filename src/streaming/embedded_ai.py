"""Lightweight Embedded AI for Spark Structured Streaming (zero GPU/torch dependency, <1ms/event)."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def classify_camera_type_embedded(
    bg_global_flow_median: float,
    roi_area_ratio: float,
    camera_type_hint: str = "cctv",
) -> Tuple[str, float]:
    """
    Lightweight logistic router separating fixed CCTV from moving dashcam.
    Fixes the 243/300 CCTV misrouting bottleneck by using static-background global flow
    (near 0 on fixed CCTV vs elevated on moving dashcam) and normalized ROI scale.
    Returns (predicted_camera_type, cctv_probability).
    """
    hint_bias = 0.85 if str(camera_type_hint or "").strip().lower() == "cctv" else -0.85
    # Static background (low bg_global_flow_median) and smaller ROI area strongly favor CCTV.
    logit = (
        2.10
        - 2.40 * max(0.0, float(bg_global_flow_median))
        - 3.20 * max(0.0, float(roi_area_ratio) - 0.12)
        + hint_bias
    )
    cctv_prob = round(_sigmoid(logit), 4)
    pred = "cctv" if cctv_prob >= 0.5 else "dashcam"
    return pred, cctv_prob


def build_rule_based_recommendations(
    severity: str,
    post_impact_state: str,
    needs_review: bool,
    collision_type: str,
) -> List[str]:
    """Deterministic Vietnamese operator action suggestions (strictly rule-based, never written by VLM)."""
    recs: List[str] = []
    if severity == "nặng":
        recs.append("Mức độ nặng: ưu tiên kiểm tra camera ngay và xác minh tình huống qua kênh trực hiện trường.")
    elif severity == "trung bình":
        recs.append("Mức độ trung bình: theo dõi tiếp luồng camera 1–2 phút để đánh giá diễn biến.")
    else:
        recs.append("Mức độ nhẹ: ghi nhận sự kiện và kiểm tra nhanh ảnh bằng chứng khi có thời gian.")

    if post_impact_state in ("stopped_both", "stopped_one", "rolling_stop"):
        recs.append("Phát hiện phương tiện dừng sau va chạm: kiểm tra nguy cơ ùn tắc hoặc chắn làn lưu thông.")
    if collision_type in ("head-on", "t-bone"):
        recs.append("Va chạm góc trực diện/vuông góc tại giao lộ: ưu tiên kiểm tra khả năng cần điều phối giao thông.")
    if needs_review:
        recs.append("Sự cố có cờ cần xác minh: người trực xem lại ảnh crop ROI và 3 khung hình (-1s/0s/+1s) trước khi chuyển xử lý.")
    return recs


def score_cctv_incident_embedded(
    fact: Dict[str, Any],
    enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Spark-embedded AI enrichment: camera-type routing, severity tiering, uncertainty review flags,
    and deterministic operator recommendations. Supports EMBEDDED_AI=0 graceful fallback.
    """
    if enabled is None:
        enabled = os.environ.get("EMBEDDED_AI", "1").strip() not in ("0", "false", "False", "no")

    camera_hint = str(fact.get("camera_type") or "cctv")
    collision_type = str(fact.get("collision_type") or "unknown")
    post_state = str(fact.get("post_impact_state") or "unobserved")

    if not enabled:
        return {
            "embedded_ai_mode": "fallback_default",
            "camera_type_pred": camera_hint,
            "cctv_prob": 1.0 if camera_hint == "cctv" else 0.0,
            "severity": "trung bình",
            "risk_score": 0.5,
            "needs_review": True,
            "review_reasons": ["EMBEDDED_AI=0: đang dùng cấu hình mặc định"],
            "action_recommendations": build_rule_based_recommendations(
                severity="trung bình",
                post_impact_state=post_state,
                needs_review=True,
                collision_type=collision_type,
            ),
        }

    bg_flow = float(fact.get("bg_global_flow_median") or 0.0)
    roi_ratio = float(fact.get("roi_area_ratio") or 0.0)
    stage2_prob = float(fact.get("stage2_prob") or 0.0)
    kin_score = float(fact.get("kinematic_score") or 0.0)
    ev_frames = fact.get("evidence_frames") or {}

    cam_pred, cctv_prob = classify_camera_type_embedded(bg_flow, roi_ratio, camera_hint)

    # Composite risk score combining Stage-2 visual verifier, kinematics, collision geometry, and post-impact stop
    type_bonus = {"head-on": 0.14, "t-bone": 0.12, "rear-end": 0.06, "sideswipe": 0.03, "single": 0.04}.get(
        collision_type, 0.0
    )
    stop_bonus = {"stopped_both": 0.14, "stopped_one": 0.08, "rolling_stop": 0.06}.get(post_state, 0.0)
    risk_score = min(1.0, max(0.0, 0.55 * stage2_prob + 0.30 * kin_score + type_bonus + stop_bonus))

    if risk_score >= 0.78:
        severity = "nặng"
    elif risk_score >= 0.52:
        severity = "trung bình"
    else:
        severity = "nhẹ"

    review_reasons: List[str] = []
    if 0.0 < roi_ratio < 0.01:
        review_reasons.append(f"Vùng va chạm CCTV rất nhỏ ({roi_ratio * 100:.2f}% khung hình)")
    if 0.40 <= stage2_prob <= 0.65:
        review_reasons.append(f"Điểm xác thực 3D CNN ở vùng ngưỡng ({stage2_prob:.2f})")
    if collision_type == "unknown":
        review_reasons.append("Chưa xác định rõ kiểu va chạm")
    if isinstance(ev_frames, dict) and not ev_frames.get("post_p1s"):
        review_reasons.append("Thiếu khung hình hậu kiểm (+1s)")
    if bg_flow > 1.5:
        review_reasons.append(f"Nền camera rung/dịch chuyển bất thường (flow={bg_flow:.2f})")

    needs_review = len(review_reasons) > 0
    recs = build_rule_based_recommendations(
        severity=severity,
        post_impact_state=post_state,
        needs_review=needs_review,
        collision_type=collision_type,
    )

    return {
        "embedded_ai_mode": "embedded_udf",
        "camera_type_pred": cam_pred,
        "cctv_prob": cctv_prob,
        "severity": severity,
        "risk_score": round(risk_score, 4),
        "needs_review": needs_review,
        "review_reasons": review_reasons,
        "action_recommendations": recs,
    }
