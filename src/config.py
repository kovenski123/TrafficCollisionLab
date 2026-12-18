"""Unified configuration, paths, Kafka topics, binary frame codec, and JSON schemas."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Environment-aware directories (Colab /content vs local development)
# ---------------------------------------------------------------------------
IS_COLAB = Path("/content").exists()
BASE_DIR = Path(
    os.environ.get(
        "TRAFFIC_BIGDATA_BASE",
        "/content/traffic_bigdata" if IS_COLAB else str(Path.cwd() / "runtime_data"),
    )
)
DRIVE_DIR = Path(
    os.environ.get(
        "TRAFFIC_BIGDATA_DRIVE",
        "/content/drive/MyDrive/TrafficAccidentBigData"
        if Path("/content/drive/MyDrive").exists()
        else str(BASE_DIR / "drive_backup"),
    )
)

SRC_DIR = BASE_DIR / "src"
RUNTIME_DIR = BASE_DIR / "runtime"
LIVE_FRAMES_DIR = RUNTIME_DIR / "live_frames"
LOGS_DIR = RUNTIME_DIR / "logs"
PIDS_DIR = RUNTIME_DIR / "pids"
DEMO_VIDEOS_DIR = BASE_DIR / "demo_videos"
DATALAKE_DIR = BASE_DIR / "datalake"
TELEMETRY_RAW_PARQUET = DATALAKE_DIR / "telemetry_raw_parquet"
WINDOWED_KPIS_PARQUET = DATALAKE_DIR / "windowed_kpis"
ALERTS_PARQUET = DATALAKE_DIR / "alerts_parquet"
SPARK_CHECKPOINT_DIR = DATALAKE_DIR / "checkpoints"

EVIDENCE_DIR = BASE_DIR / "evidence"
SNAPSHOTS_DIR = EVIDENCE_DIR / "snapshots"
CLIPS_DIR = EVIDENCE_DIR / "clips"

MODELS_DIR = DRIVE_DIR / "models" / "tad"
DEFAULT_VERIFIER_CKPT = MODELS_DIR / "r2plus1d_crash_verifier.pt"
CAMERAS_CONFIG_PATH = RUNTIME_DIR / "cameras_config.json"


def ensure_directories() -> None:
    """Create all runtime, datalake, evidence, and backup directories."""
    for d in [
        BASE_DIR,
        RUNTIME_DIR,
        LIVE_FRAMES_DIR,
        LOGS_DIR,
        PIDS_DIR,
        DEMO_VIDEOS_DIR,
        DATALAKE_DIR,
        TELEMETRY_RAW_PARQUET,
        WINDOWED_KPIS_PARQUET,
        ALERTS_PARQUET,
        SPARK_CHECKPOINT_DIR,
        EVIDENCE_DIR,
        SNAPSHOTS_DIR,
        CLIPS_DIR,
        DRIVE_DIR,
        MODELS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Kafka configuration
# ---------------------------------------------------------------------------
KAFKA_BOOTSTRAP_SERVERS = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092")

TOPIC_RAW_FRAMES = "cctv-raw-frames"
TOPIC_TELEMETRY = "traffic-telemetry"
TOPIC_ALERTS = "accident-alerts"

KAFKA_TOPICS: Dict[str, int] = {
    TOPIC_RAW_FRAMES: 4,
    TOPIC_TELEMETRY: 4,
    TOPIC_ALERTS: 2,
}

# ---------------------------------------------------------------------------
# Hybrid 2-Stage AI thresholds
# ---------------------------------------------------------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 360
TARGET_STREAM_FPS = 10.0
JPEG_QUALITY = 78

STAGE1_TRIGGER_THRESHOLD = 0.45
STAGE2_CONFIRM_THRESHOLD = 0.58
HYSTERESIS_WINDOW = 4
HYSTERESIS_MIN_HITS = 2
ALERT_COOLDOWN_SEC = 20.0
RING_BUFFER_SECONDS = 10.0
CLIP_PRE_SECONDS = 5.0
CLIP_POST_SECONDS = 3.0


# ---------------------------------------------------------------------------
# Default Municipal CCTV Camera Registry
# ---------------------------------------------------------------------------
DEFAULT_CAMERAS: List[Dict[str, Any]] = [
    {
        "camera_id": "CAM_GOV_01",
        "location_name": "Nga tu Nguyen Hue - Le Loi",
        "source": "demo:cam01",
        "source_type": "demo",
        "fps": TARGET_STREAM_FPS,
        "enabled": True,
    },
    {
        "camera_id": "CAM_GOV_02",
        "location_name": "Vong xoay Dan Chu",
        "source": "demo:cam02",
        "source_type": "demo",
        "fps": TARGET_STREAM_FPS,
        "enabled": True,
    },
    {
        "camera_id": "CAM_GOV_03",
        "location_name": "Nga tu Hang Xanh",
        "source": "demo:cam03",
        "source_type": "demo",
        "fps": TARGET_STREAM_FPS,
        "enabled": True,
    },
    {
        "camera_id": "CAM_GOV_04",
        "location_name": "Cau Sai Gon - Vo Nguyen Giap",
        "source": "demo:cam04",
        "source_type": "demo",
        "fps": TARGET_STREAM_FPS,
        "enabled": True,
    },
]


def load_cameras_config(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load camera config JSON, initializing defaults if absent."""
    cfg_path = path or CAMERAS_CONFIG_PATH
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(DEFAULT_CAMERAS, indent=2, ensure_ascii=False), encoding="utf-8")
    return list(DEFAULT_CAMERAS)


def save_cameras_config(cameras: List[Dict[str, Any]], path: Optional[Path] = None) -> None:
    """Persist camera config JSON atomically."""
    cfg_path = path or CAMERAS_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cfg_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cameras, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(cfg_path)


# ---------------------------------------------------------------------------
# Binary Kafka Frame Envelope Codec (4-byte length + UTF-8 JSON + JPEG bytes)
# ---------------------------------------------------------------------------
def pack_frame_message(header: Dict[str, Any], jpeg_bytes: bytes) -> bytes:
    """Pack frame metadata JSON and raw JPEG bytes into a compact binary envelope."""
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg_bytes


def unpack_frame_message(payload: bytes) -> Tuple[Dict[str, Any], bytes]:
    """Unpack a binary frame envelope into (header_dict, jpeg_bytes)."""
    if len(payload) < 4:
        raise ValueError("Payload too short to contain header length prefix")
    (header_len,) = struct.unpack(">I", payload[:4])
    if len(payload) < 4 + header_len:
        raise ValueError(f"Truncated frame payload: expected {4 + header_len} bytes, got {len(payload)}")
    header_bytes = payload[4 : 4 + header_len]
    jpeg_bytes = payload[4 + header_len :]
    header = json.loads(header_bytes.decode("utf-8"))
    return header, jpeg_bytes


# ---------------------------------------------------------------------------
# ISO-8601 UTC helper & Structured Big Data Event Schemas
# ---------------------------------------------------------------------------
def utc_now_iso(ts: Optional[float] = None) -> str:
    """Return ISO-8601 UTC timestamp string compatible with Spark TimestampType."""
    dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts is not None else datetime.now(tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@dataclass
class TelemetryEvent:
    """High-velocity telemetry event published to Kafka `traffic-telemetry`."""

    event_time: str
    camera_id: str
    location_name: str
    frame_idx: int
    fps_processing: float
    vehicle_count: int
    car_count: int
    motorcycle_count: int
    heavy_vehicle_count: int
    avg_speed_px_s: float
    min_ttc_sec: float
    max_iou_overlap: float
    kinematic_anomaly_score: float
    verifier_triggered: bool
    crash_probability: float
    congestion_level: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


@dataclass
class AccidentAlertEvent:
    """Verified critical traffic accident event published to Kafka `accident-alerts`."""

    alert_id: str
    event_time: str
    camera_id: str
    location_name: str
    severity: str
    crash_probability: float
    kinematic_score: float
    trigger_reason: str
    involved_track_ids: List[int] = field(default_factory=list)
    bbox_roi: List[int] = field(default_factory=list)
    snapshot_path: str = ""
    video_clip_path: str = ""
    detection_latency_ms: float = 0.0
    vlm_caption: str = ""
    involved_vehicles: str = ""
    collision_type: str = ""
    incident_report_json: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)
