"""Canonical CCTV incident schemas, environment settings, and privacy/ROI evidence helpers."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Environment-aware streaming platform configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STREAMING_RUNTIME_DIR = Path(
    os.environ.get("CCTV_RUNTIME_DIR", str(PROJECT_ROOT / "runtime_data" / "cctv_streaming"))
)
EVIDENCE_DIR = Path(os.environ.get("CCTV_EVIDENCE_DIR", str(STREAMING_RUNTIME_DIR / "evidence")))
LOCAL_LAKE_DIR = Path(os.environ.get("CCTV_LAKE_DIR", str(STREAMING_RUNTIME_DIR / "datalake")))

TOPIC_INCIDENT_FACTS = os.environ.get("KAFKA_TOPIC_INCIDENTS", "incidents.facts")
TOPIC_CCTV_HEARTBEAT = os.environ.get("KAFKA_TOPIC_HEARTBEAT", "cctv.heartbeat")

KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092")
POSTGRES_DSN = os.environ.get(
    "POSTGRES_DSN",
    "postgresql://traffic:traffic@127.0.0.1:5432/traffic_incidents",
)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://host.docker.internal:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3-vl:8b")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "5120"))
VLM_MODE = os.environ.get("VLM_MODE", "ollama")  # ollama | mock | disabled
EMBEDDED_AI_ENABLED = os.environ.get("EMBEDDED_AI", "1").strip() not in ("0", "false", "False", "no")

HDFS_WEBHDFS_URL = os.environ.get("HDFS_WEBHDFS_URL", "")
LAKE_BASE_URI = os.environ.get("LAKE_BASE_URI", str(LOCAL_LAKE_DIR))


def utc_iso_from_epoch(epoch_s: Optional[float] = None) -> str:
    """Format epoch seconds as ISO-8601 UTC timestamp compatible with Spark & PostgreSQL."""
    ts = time.time() if epoch_s is None else float(epoch_s)
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def make_incident_id(camera_id: str, event_epoch_s: float) -> str:
    """Generate a deterministic, idempotent incident key per camera and impact epoch."""
    safe_cam = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(camera_id).strip())
    safe_cam = safe_cam or "CAM_CCTV"
    epoch_ms = int(round(float(event_epoch_s) * 1000.0))
    return f"CCTV-{safe_cam}-{epoch_ms}"


_COLLISION_CANONICAL_VI: Dict[str, str] = {
    "head-on": "va chạm đấu đầu ngược chiều",
    "rear-end": "va chạm tông đuôi / đâm phương tiện dừng",
    "sideswipe": "va chạm tạt đầu / quệt hông",
    "t-bone": "va chạm vuông góc (T-Bone)",
    "single": "tai nạn một phương tiện / tự ngã",
    "unknown": "không xác định",
}


def normalize_collision_type(raw_label: str) -> Tuple[str, str]:
    """Map free-form Vietnamese/English collision labels into canonical 5-class CCTV code + Vietnamese label."""
    text = str(raw_label or "").strip().lower()
    if not text:
        return "unknown", _COLLISION_CANONICAL_VI["unknown"]
    if any(k in text for k in ("head-on", "head_on", "đấu đầu", "ngược chiều")):
        return "head-on", _COLLISION_CANONICAL_VI["head-on"]
    if any(k in text for k in ("t-bone", "t_bone", "vuông góc", "giao cắt")):
        return "t-bone", _COLLISION_CANONICAL_VI["t-bone"]
    if any(k in text for k in ("rear-end", "rear_end", "tông đuôi", "cùng chiều", "đang dừng", "stationary")):
        return "rear-end", _COLLISION_CANONICAL_VI["rear-end"]
    if any(k in text for k in ("sideswipe", "tạt đầu", "chéo hông", "quệt hông", "áp sát")):
        return "sideswipe", _COLLISION_CANONICAL_VI["sideswipe"]
    if any(k in text for k in ("single", "một phương tiện", "ngã xe", "mất lái", "vật cố định")):
        return "single", _COLLISION_CANONICAL_VI["single"]
    return "unknown", _COLLISION_CANONICAL_VI["unknown"]


@dataclass
class CCTVIncidentFact:
    """Canonical JSON fact emitted by Edge CCTV Ingestion to Kafka `incidents.facts`."""

    incident_id: str
    event_ts: str
    ingest_ms: int
    camera_id: str
    location_name: str
    camera_type: str = "cctv"
    source_uri: str = ""
    impact_time_s: float = 0.0
    event_stage: str = "confirmed"  # suspect | confirmed
    collision_type: str = "unknown"
    collision_type_vi: str = "không xác định"
    involved_vehicles: str = ""
    involved_track_ids: List[int] = field(default_factory=list)
    bbox_roi: List[int] = field(default_factory=list)
    bbox_norm: List[float] = field(default_factory=list)
    roi_area_ratio: float = 0.0
    kinematic_score: float = 0.0
    stage2_prob: float = 0.0
    calibrated_confidence: float = 0.0
    motion_energy: float = 0.0
    bg_global_flow_median: float = 0.0
    fps_source: float = 10.0
    edge_latency_ms: float = 0.0
    post_impact_state: str = "unobserved"  # stopped_both | stopped_one | rolling_stop | moving | unobserved
    evidence_frames: Dict[str, str] = field(default_factory=dict)
    privacy_masked: bool = True
    trigger_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CCTVIncidentFact":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, raw: str) -> "CCTVIncidentFact":
        return cls.from_dict(json.loads(raw))


def mask_privacy_strips(
    frame_bgr: Any,
    top_ratio: float = 0.10,
    bottom_ratio: float = 0.10,
    max_width: int = 640,
) -> Any:
    """
    Mask top and bottom OSD strips (camera timestamps, logos, street labels) with black bars
    and resize width to <= max_width before sending evidence to a VLM.
    Prevents VLM from reading erroneous printed clock text or leaking camera metadata.
    """
    import cv2  # type: ignore

    if frame_bgr is None or not hasattr(frame_bgr, "shape"):
        raise ValueError("frame_bgr must be a valid BGR numpy array")

    img = frame_bgr.copy()
    h, w = img.shape[:2]
    if w > max_width and max_width > 0:
        scale = float(max_width) / float(w)
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (int(max_width), new_h), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]

    top_px = max(0, min(h // 3, int(round(h * float(top_ratio)))))
    bot_px = max(0, min(h // 3, int(round(h * float(bottom_ratio)))))
    if top_px > 0:
        img[:top_px, :] = 0
    if bot_px > 0:
        img[h - bot_px :, :] = 0
    return img


def extract_roi_zoom_crop(
    frame_bgr: Any,
    roi_xyxy: Optional[Sequence[float]],
    pad_ratio: float = 0.35,
    min_size: int = 160,
    draw_box: bool = True,
) -> Any:
    """
    Crop a padded region around a tiny CCTV collision ROI and upscale to >= min_size
    so VLM can inspect involved vehicles clearly without full-frame localization errors.
    """
    import cv2  # type: ignore

    if frame_bgr is None or not hasattr(frame_bgr, "shape"):
        raise ValueError("frame_bgr must be a valid BGR numpy array")

    h, w = frame_bgr.shape[:2]
    if not roi_xyxy or len(roi_xyxy) != 4:
        return mask_privacy_strips(frame_bgr, top_ratio=0.0, bottom_ratio=0.0, max_width=max(min_size, 320))

    rx1 = max(0, min(w - 1, int(round(float(roi_xyxy[0])))))
    ry1 = max(0, min(h - 1, int(round(float(roi_xyxy[1])))))
    rx2 = max(rx1 + 1, min(w, int(round(float(roi_xyxy[2])))))
    ry2 = max(ry1 + 1, min(h, int(round(float(roi_xyxy[3])))))

    rw = max(1, rx2 - rx1)
    rh = max(1, ry2 - ry1)
    pad_x = max(16, int(round(rw * float(pad_ratio))))
    pad_y = max(16, int(round(rh * float(pad_ratio))))

    cx1 = max(0, rx1 - pad_x)
    cy1 = max(0, ry1 - pad_y)
    cx2 = min(w, rx2 + pad_x)
    cy2 = min(h, ry2 + pad_y)

    crop = frame_bgr[cy1:cy2, cx1:cx2].copy()
    if draw_box:
        bx1 = max(0, rx1 - cx1)
        by1 = max(0, ry1 - cy1)
        bx2 = min(crop.shape[1] - 1, rx2 - cx1)
        by2 = min(crop.shape[0] - 1, ry2 - cy1)
        cv2.rectangle(crop, (bx1, by1), (bx2, by2), (48, 68, 255), 2, cv2.LINE_AA)

    ch, cw = crop.shape[:2]
    min_dim = min(ch, cw)
    if min_dim > 0 and min_dim < min_size:
        scale = float(min_size) / float(min_dim)
        new_w = max(min_size, int(round(cw * scale)))
        new_h = max(min_size, int(round(ch * scale)))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return crop
