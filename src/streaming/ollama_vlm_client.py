"""Served AI HTTP Client for local Ollama Qwen3-VL-8B with Fact-First prompt, retry-1x, strip & fallback."""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.streaming.schemas import OLLAMA_MODEL, OLLAMA_NUM_CTX, OLLAMA_URL, VLM_MODE
from src.streaming.vlm_validator import build_deterministic_template_report, validate_vlm_text


class OllamaVLMClient:
    """
    Served AI VLM client running outside Spark over HTTP (e.g. Ollama on host GPU).
    Implements the 4-step control pipeline:
      1. Deterministic facts first -> build Vietnamese prompt + 3 masked frames + ROI zoom crop
      2. Call Ollama `/api/chat`
      3. Validate with `vlm_validator`; on violation, retry once with explicit violation feedback
      4. Strip remaining bad sentences or fall back to deterministic template with exact reason.
    """

    def __init__(
        self,
        base_url: str = OLLAMA_URL,
        model: str = OLLAMA_MODEL,
        num_ctx: int = OLLAMA_NUM_CTX,
        timeout_sec: float = 45.0,
        mode: Optional[str] = None,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.model = str(model)
        self.num_ctx = int(num_ctx)
        self.timeout_sec = float(timeout_sec)
        self.mode = str(mode or VLM_MODE).strip().lower()

    def build_fact_first_prompt(
        self,
        facts: Dict[str, Any],
        retry_violations: Optional[List[str]] = None,
    ) -> str:
        cam = str(facts.get("location_name") or facts.get("camera_id") or "CCTV cố định")
        col_vi = str(facts.get("collision_type_vi") or facts.get("collision_type") or "không xác định")
        vehicles = str(facts.get("involved_vehicles") or "phương tiện trong khung hình")
        severity = str(facts.get("severity") or "trung bình")
        post_state = str(facts.get("post_impact_state") or "unobserved")
        roi_pct = float(facts.get("roi_area_ratio") or 0.0) * 100.0

        lines = [
            "Bạn là trợ lý mô tả sự cố giao thông cho trung tâm giám sát camera cố định (CCTV).",
            "Ảnh đính kèm gồm 3 khung hình đã che dải trên/dưới (-1s trước va chạm, 0s lúc va chạm, +1s sau va chạm) và 1 ảnh crop phóng to vùng va chạm.",
            "",
            "DỮ KIỆN TẤT ĐỊNH TỪ HỆ THỐNG (KHÔNG ĐƯỢC MÂU THUẪN):",
            f"- Loại camera: CCTV cố định ({cam})",
            f"- Kiểu va chạm: {col_vi}",
            f"- Phương tiện liên quan: {vehicles}",
            f"- Mức độ ước lượng: {severity}",
            f"- Trạng thái sau va chạm: {post_state}",
            f"- Diện tích vùng va chạm: {roi_pct:.2f}% khung hình",
            "",
            "QUY TẮC BẮT BUỘC:",
            "1. Viết 2–3 câu tiếng Việt ngắn gọn, khách quan mô tả diễn biến cảnh trong ảnh.",
            "2. TUYỆT ĐỐI KHÔNG nêu biển số xe, KHÔNG đoán tốc độ (km/h), KHÔNG nêu thương vong/chết người, KHÔNG quy kết lỗi của ai.",
            "3. Đây là camera cố định (CCTV), KHÔNG nhắc tới camera hành trình hay xe quay.",
            "4. Nếu chi tiết nào nhỏ hoặc mờ chưa rõ, hãy nói rõ là chưa chắc chắn.",
        ]
        if retry_violations:
            lines.extend(
                [
                    "",
                    f"LẦN TRƯỚC BỊ TỪ CHỐI VÌ VI PHẠM: {', '.join(retry_violations)}.",
                    "Hãy viết lại hoàn toàn sạch các lỗi trên.",
                ]
            )
        return "\n".join(lines)

    def _collect_image_paths(self, facts: Dict[str, Any]) -> List[str]:
        ev = facts.get("evidence_frames") or {}
        if not isinstance(ev, dict):
            return []
        ordered_keys = ("pre_m1s", "impact_0s", "post_p1s", "roi_crop")
        paths: List[str] = []
        for k in ordered_keys:
            p = ev.get(k)
            if p and Path(str(p)).is_file():
                paths.append(str(p))
        return paths

    def _call_ollama_chat(self, prompt: str, image_paths: List[str]) -> str:
        images_b64: List[str] = []
        for p in image_paths:
            raw = Path(p).read_bytes()
            images_b64.append(base64.b64encode(raw).decode("ascii"))

        payload: Dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": 0.2,
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    **({"images": images_b64} if images_b64 else {}),
                }
            ],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = body.get("message") or {}
        return str(msg.get("content") or body.get("response") or "").strip()

    def generate_validated_report(self, facts: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.mode == "disabled":
            return {
                "description": build_deterministic_template_report(facts),
                "vlm_source": "template(Disabled)",
                "validation_warnings": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "retries": 0,
            }

        if self.mode == "mock":
            cam = str(facts.get("location_name") or facts.get("camera_id") or "nút giao CCTV")
            col_vi = str(facts.get("collision_type_vi") or "va chạm giao thông")
            vehicles = str(facts.get("involved_vehicles") or "các phương tiện")
            raw_text = (
                f"Tại khu vực {cam}, hình ảnh từ camera cố định cho thấy tình huống {col_vi} "
                f"giữa {vehicles} trong vùng được khoanh đỏ. "
                f"Sau điểm tiếp xúc, phương tiện giảm tốc rõ rệt và bối cảnh xung quanh vẫn quan sát được."
            )
            vres = validate_vlm_text(raw_text, facts)
            return {
                "description": vres.clean_text if vres.ok else build_deterministic_template_report(facts),
                "vlm_source": "vlm" if vres.ok else "template(MockValidationFailed)",
                "validation_warnings": vres.violations,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "retries": 0,
            }

        image_paths = self._collect_image_paths(facts)
        retries = 0
        last_violations: List[str] = []

        try:
            prompt = self.build_fact_first_prompt(facts)
            raw_text = self._call_ollama_chat(prompt, image_paths)
            vres = validate_vlm_text(raw_text, facts)
            if vres.ok:
                return {
                    "description": vres.clean_text,
                    "vlm_source": "vlm",
                    "validation_warnings": [],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "retries": 0,
                }

            # Step 3: Retry once with explicit violation feedback
            retries = 1
            last_violations = list(vres.violations)
            retry_prompt = self.build_fact_first_prompt(facts, retry_violations=last_violations)
            retry_text = self._call_ollama_chat(retry_prompt, image_paths)
            vres2 = validate_vlm_text(retry_text, facts)
            if vres2.ok:
                return {
                    "description": vres2.clean_text,
                    "vlm_source": "vlm",
                    "validation_warnings": [f"retry_fixed:{','.join(last_violations)}"],
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "retries": retries,
                }

            # Step 4: Strip bad sentences if enough clean prose remains, else deterministic template
            if len(vres2.clean_text) >= 25:
                return {
                    "description": vres2.clean_text,
                    "vlm_source": "vlm_stripped",
                    "validation_warnings": vres2.violations,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "retries": retries,
                }

            return {
                "description": build_deterministic_template_report(facts),
                "vlm_source": "template(ValidationFailed)",
                "validation_warnings": vres2.violations,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "retries": retries,
            }
        except Exception as exc:
            err_name = type(exc).__name__
            return {
                "description": build_deterministic_template_report(facts),
                "vlm_source": f"template({err_name})",
                "validation_warnings": [f"ollama_error:{err_name}"],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "retries": retries,
            }
