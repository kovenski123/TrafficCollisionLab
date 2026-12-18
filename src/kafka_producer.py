"""Multi-Camera Municipal CCTV Stream Producer publishing compressed frames into Kafka."""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import (
    DEFAULT_CAMERAS,
    DEMO_VIDEOS_DIR,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_QUALITY,
    KAFKA_BOOTSTRAP_SERVERS,
    TARGET_STREAM_FPS,
    TOPIC_RAW_FRAMES,
    ensure_directories,
    load_cameras_config,
    pack_frame_message,
    save_cameras_config,
)
from src.tad_dataset import discover_tad_splits


def fetch_live_caltrans_streams(
    districts: tuple[int, ...] = (7, 4, 11, 3, 12),
    limit: int = 4,
    timeout: float = 8.0,
) -> List[Dict[str, str]]:
    """
    Query California DOT (Caltrans CWWP2) official public CCTV JSON feeds
    and return real live state-operated highway `.m3u8` HLS streams.
    """
    import json
    import urllib.request

    results: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    for d in districts:
        if len(results) >= limit:
            break
        url = f"https://cwwp2.dot.ca.gov/data/d{d}/cctv/cctvStatusD{d:02d}.json"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SmartCityTrafficBigData/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            entries = data.get("data", []) if isinstance(data, dict) else []
            for item in entries:
                cctv = item.get("cctv", {}) if isinstance(item, dict) else {}
                if str(cctv.get("inService", "")).lower() != "true":
                    continue
                img_data = cctv.get("imageData", {})
                stream_url = str(img_data.get("streamingVideoURL", "")).strip()
                if not stream_url.endswith(".m3u8") or stream_url in seen_urls:
                    continue
                # Verify live HLS playlist returns HTTP 200 with valid #EXTM3U header
                try:
                    probe_req = urllib.request.Request(
                        stream_url, headers={"User-Agent": "SmartCityTrafficBigData/1.0"}
                    )
                    with urllib.request.urlopen(probe_req, timeout=2.5) as probe_resp:
                        if getattr(probe_resp, "status", 200) != 200:
                            continue
                        head_bytes = probe_resp.read(512)
                        if b"#EXTM3U" not in head_bytes:
                            continue
                except Exception:
                    continue
                loc = cctv.get("location", {})
                loc_name = str(loc.get("locationName") or loc.get("nearbyPlace") or f"Caltrans D{d} Highway").strip()
                seen_urls.add(stream_url)
                results.append(
                    {
                        "district": f"D{d:02d}",
                        "location_name": f"Caltrans {loc_name}",
                        "stream_url": stream_url,
                    }
                )
                if len(results) >= limit:
                    break
        except Exception:
            continue
    return results


def prepare_real_cctv_sources(
    tad_root: Path | None = None,
    use_live_dot: bool = True,
    *,
    replay_clips: tuple[Path, Path] | None = None,
    replay_name: str = "TAD",
) -> List[Dict[str, Any]]:
    """Pair an accident/normal replay with available Caltrans feeds."""
    ensure_directories()
    cameras = [dict(camera) for camera in load_cameras_config()]
    by_id = {camera["camera_id"]: camera for camera in cameras}
    # Restore demo sources for these automatically managed slots on reruns.
    for default in DEFAULT_CAMERAS:
        camera = by_id.setdefault(default["camera_id"], dict(default))
        camera.update({key: default[key] for key in ("source", "source_type", "location_name")})
    if replay_clips is None and tad_root is not None:
        test = discover_tad_splits(tad_root)["test"]
        accident = next(path for _, path, label in test if label == 1)
        normal = next(path for _, path, label in test if label == 0)
        replay_clips = (accident, normal)
    if replay_clips is not None:
        for clip, camera_id, name in zip(replay_clips, ("CAM_GOV_01", "CAM_GOV_03"), ("Accident", "Normal")):
            by_id[camera_id].update(
                source=str(clip.resolve()), source_type="video",
                location_name=f"{replay_name} test replay - {name}",
            )
    if use_live_dot:
        for camera_id, live in zip(("CAM_GOV_02", "CAM_GOV_04"), fetch_live_caltrans_streams(limit=2)):
            by_id[camera_id].update(source=live["stream_url"], source_type="live",
                                    location_name=live["location_name"])

    cameras = list(by_id.values())
    save_cameras_config(cameras)
    return cameras


def generate_demo_cctv_videos(
    output_dir: str | Path = DEMO_VIDEOS_DIR,
    duration_sec: int = 18,
    fps: float = TARGET_STREAM_FPS,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> Dict[str, Path]:
    """
    Generate realistic synthetic urban CCTV intersection videos (cars + motorbikes)
    with scheduled crash events on CAM_GOV_01 & CAM_GOV_03 and normal traffic on CAM_GOV_02 & CAM_GOV_04.
    Used for channels with neither TAD replay nor live video configured.
    """
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "cam01": {"crash_frame": int(fps * 7), "label": "CAM_GOV_01 | Nguyen Hue - Le Loi"},
        "cam02": {"crash_frame": -1, "label": "CAM_GOV_02 | Vong xoay Dan Chu"},
        "cam03": {"crash_frame": int(fps * 11), "label": "CAM_GOV_03 | Nga tu Hang Xanh"},
        "cam04": {"crash_frame": -1, "label": "CAM_GOV_04 | Cau Sai Gon"},
    }
    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    created: Dict[str, Path] = {}

    for key, spec in specs.items():
        vpath = out_dir / f"demo_{key}.mp4"
        created[key] = vpath
        if vpath.exists() and vpath.stat().st_size > 20_000:
            continue

        writer = cv2.VideoWriter(str(vpath), fourcc, float(fps), (width, height))
        crash_f = spec["crash_frame"]

        for f in range(total_frames):
            frame = np.full((height, width, 3), (42, 44, 48), dtype=np.uint8)
            # Asphalt crossroad
            cv2.rectangle(frame, (0, 120), (width, 260), (58, 60, 65), -1)
            cv2.rectangle(frame, (240, 0), (400, height), (58, 60, 65), -1)
            # Dashed lane dividers
            for x in range(0, width, 36):
                cv2.line(frame, (x, 190), (x + 18, 190), (210, 210, 210), 2)
            for y in range(0, height, 32):
                cv2.line(frame, (320, y), (320, y + 14), (210, 210, 210), 2)

            # Background normal cars moving smoothly on parallel lanes
            bg_x1 = int((f * 9) % (width + 80)) - 60
            cv2.rectangle(frame, (bg_x1, 132), (bg_x1 + 56, 162), (70, 190, 110), -1)
            bg_x2 = int(width - ((f * 8 + 180) % (width + 80)))
            cv2.rectangle(frame, (bg_x2, 218), (bg_x2 + 60, 248), (215, 165, 65), -1)

            if crash_f > 0:
                # Car moving right + motorcycle crossing intersection -> collision at crash_f
                if f < crash_f:
                    car_x = int(70 + (280 - 70) * (f / max(1, crash_f)))
                    car_y = 166
                    moto_x = 342
                    moto_y = int(20 + (166 - 20) * (f / max(1, crash_f)))
                    cv2.rectangle(frame, (car_x, car_y), (car_x + 58, car_y + 30), (45, 175, 245), -1)
                    cv2.rectangle(frame, (moto_x, moto_y), (moto_x + 18, moto_y + 34), (55, 90, 250), -1)
                else:
                    # Post-impact: car stops abruptly, motorcycle tilts horizontally beside it (aspect ratio jump!)
                    shake = int(3 * math.sin((f - crash_f) * 1.8)) if (f - crash_f) < 12 else 0
                    cv2.rectangle(frame, (276 + shake, 166), (334 + shake, 196), (45, 175, 245), -1)
                    # Fallen motorcycle (wider than tall, separated cleanly by 4px so tracker sees both!)
                    cv2.rectangle(frame, (342, 184), (384, 200), (35, 60, 255), -1)
                    if (f - crash_f) < 15:
                        cv2.circle(frame, (340, 184), 8 + (f - crash_f), (0, 60, 255), 2)
            else:
                # Normal smooth traffic on non-crash cameras
                moto_y = int((f * 10 + 40) % (height + 40)) - 30
                cv2.rectangle(frame, (265, moto_y), (283, moto_y + 32), (240, 200, 80), -1)

            cv2.putText(
                frame,
                f"{spec['label']} | SIM_CCTV F:{f:04d}",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
        writer.release()
    return created


class MultiCameraKafkaProducer:
    """Spawns one worker thread per enabled camera publishing JPEG frames to Kafka."""

    def __init__(self, bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS) -> None:
        from confluent_kafka import Producer  # type: ignore

        self.bootstrap_servers = bootstrap_servers
        self.producer = Producer(
            {
                "bootstrap.servers": bootstrap_servers,
                "compression.type": "lz4",
                "linger.ms": 5,
                "queue.buffering.max.messages": 2000,
                "message.max.bytes": 5242880,
            }
        )
        self._stop_event = threading.Event()
        self._threads: Dict[str, threading.Thread] = {}
        self._demo_map: Dict[str, Path] = {}

    def _resolve_source(self, cam: Dict[str, Any]) -> str:
        src = str(cam.get("source", ""))
        if src.startswith("demo:"):
            key = src.split(":", 1)[1]
            if not self._demo_map:
                self._demo_map = generate_demo_cctv_videos(DEMO_VIDEOS_DIR)
            return str(self._demo_map.get(key, next(iter(self._demo_map.values()))))
        return src

    def _stream_camera_loop(self, cam: Dict[str, Any], partition_id: int = 0) -> None:
        import cv2  # type: ignore

        camera_id = cam["camera_id"]
        location_name = cam.get("location_name", camera_id)
        target_fps = max(1.0, float(cam.get("fps", TARGET_STREAM_FPS)))
        source = self._resolve_source(cam)
        is_live = source.startswith(("http://", "https://", "rtsp://"))
        source_type = cam.get("source_type", "live" if is_live else "video")

        print(f"[Producer] Starting {camera_id} ({location_name}) -> {source} @ {target_fps:.1f} FPS")
        frame_idx = 0
        open_failures = 0

        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                cap.release()
                open_failures += 1
                print(
                    f"[Producer] Cannot open source for {camera_id} ({open_failures}/3): {source}. Retrying in 5s..."
                )
                if is_live and open_failures >= 3:
                    demo = next((camera for camera in DEFAULT_CAMERAS if camera["camera_id"] == camera_id),
                                DEFAULT_CAMERAS[partition_id % len(DEFAULT_CAMERAS)])
                    source = self._resolve_source(demo)
                    source_type = "demo"
                    location_name = demo["location_name"]
                    is_live = False
                    open_failures = 0
                    print(f"[Producer] Switched {camera_id} to local fallback clip -> {source}")
                    continue
                time.sleep(5.0)
                continue
            open_failures = 0
            native_fps = cap.get(cv2.CAP_PROP_FPS)
            if is_live or not math.isfinite(native_fps) or native_fps <= 0:
                native_fps = target_fps
            replay_fps = min(native_fps, target_fps)
            source_frame = 0
            replay_frame = 0

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                # Skip intervening source frames rather than playing a 30 FPS clip in slow motion.
                desired = round(replay_frame * native_fps / replay_fps)
                while source_frame < desired and cap.grab():
                    source_frame += 1
                if source_frame < desired:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_live:
                        print(f"[Producer] Live stream interrupted for {camera_id}, reconnecting...")
                        time.sleep(2.0)
                    break
                source_frame += 1
                replay_frame += 1

                resized = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
                encoded_ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                if not encoded_ok:
                    continue

                now_ts = time.time()
                header = {
                    "camera_id": camera_id,
                    "location_name": location_name,
                    "frame_idx": frame_idx,
                    "timestamp": now_ts,
                    "width": FRAME_WIDTH,
                    "height": FRAME_HEIGHT,
                    "source_type": source_type,
                }
                payload = pack_frame_message(header, buf.tobytes())
                try:
                    self.producer.produce(
                        topic=TOPIC_RAW_FRAMES,
                        partition=partition_id,
                        key=camera_id.encode("utf-8"),
                        value=payload,
                    )
                    self.producer.poll(0)
                except BufferError:
                    self.producer.poll(0.05)

                frame_idx += 1
                elapsed = time.perf_counter() - t0
                sleep_s = 1.0 / replay_fps - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)

            cap.release()

    def run_forever(self) -> None:
        ensure_directories()
        cameras = load_cameras_config()
        # Pre-generate demo videos once before spawning threads
        if any(str(c.get("source", "")).startswith("demo:") for c in cameras if c.get("enabled", True)):
            self._demo_map = generate_demo_cctv_videos(DEMO_VIDEOS_DIR)

        enabled_cams = [c for c in cameras if c.get("enabled", True)]
        for idx, cam in enumerate(enabled_cams):
            t = threading.Thread(target=self._stream_camera_loop, args=(cam, idx % 4), daemon=True)
            t.start()
            self._threads[cam["camera_id"]] = t

        print(f"[Producer] Streaming {len(self._threads)} camera feeds into Kafka topic '{TOPIC_RAW_FRAMES}'.")
        try:
            while not self._stop_event.is_set():
                time.sleep(1.0)
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self.producer.flush(timeout=5.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Camera CCTV Kafka Producer")
    parser.add_argument("--bootstrap-servers", default=KAFKA_BOOTSTRAP_SERVERS)
    args = parser.parse_args()

    worker = MultiCameraKafkaProducer(bootstrap_servers=args.bootstrap_servers)

    def _handle_sig(_sig: int, _frame: Any) -> None:
        worker.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)
    worker.run_forever()


if __name__ == "__main__":
    main()
