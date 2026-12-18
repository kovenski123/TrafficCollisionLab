"""Automated Apache Kafka 3.8.0 (KRaft mode - ZooKeeper-free) setup for Google Colab Pro."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict

from src.config import KAFKA_BOOTSTRAP_SERVERS, KAFKA_TOPICS

KAFKA_VERSION = "3.8.0"
SCALA_VERSION = "2.13"
KAFKA_DIRNAME = f"kafka_{SCALA_VERSION}-{KAFKA_VERSION}"
KAFKA_TGZ = f"{KAFKA_DIRNAME}.tgz"
KAFKA_URLS = [
    f"https://dlcdn.apache.org/kafka/{KAFKA_VERSION}/{KAFKA_TGZ}",
    f"https://archive.apache.org/dist/kafka/{KAFKA_VERSION}/{KAFKA_TGZ}",
]


def _is_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


def _download_kafka(install_root: Path) -> Path:
    install_root.mkdir(parents=True, exist_ok=True)
    kafka_home = install_root / KAFKA_DIRNAME
    if (kafka_home / "bin" / "kafka-server-start.sh").exists():
        print(f"[KafkaSetup] Found existing Kafka at {kafka_home}")
        return kafka_home

    tgz_path = install_root / KAFKA_TGZ
    if not tgz_path.exists():
        last_err = None
        for url in KAFKA_URLS:
            try:
                print(f"[KafkaSetup] Downloading {url} ...")
                urllib.request.urlretrieve(url, str(tgz_path))
                if tgz_path.exists() and tgz_path.stat().st_size > 10_000_000:
                    break
            except Exception as exc:
                last_err = exc
                print(f"[KafkaSetup] Mirror failed ({exc}), trying fallback...")
        else:
            raise RuntimeError(f"Failed to download Kafka from all mirrors: {last_err}")

    print(f"[KafkaSetup] Extracting {tgz_path} ...")
    subprocess.run(["tar", "-xzf", str(tgz_path), "-C", str(install_root)], check=True)
    return kafka_home


def _write_kraft_config(kafka_home: Path, data_dir: Path) -> Path:
    cfg_path = kafka_home / "config" / "kraft" / "colab-server.properties"
    cfg_text = f"""process.roles=broker,controller
node.id=1
controller.quorum.voters=1@127.0.0.1:9093
listeners=PLAINTEXT://127.0.0.1:9092,CONTROLLER://127.0.0.1:9093
inter.broker.listener.name=PLAINTEXT
advertised.listeners=PLAINTEXT://127.0.0.1:9092
controller.listener.names=CONTROLLER
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
num.network.threads=3
num.io.threads=4
log.dirs={data_dir}
num.partitions=4
offsets.topic.replication.factor=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
log.retention.minutes=10
log.segment.bytes=67108864
log.retention.check.interval.ms=60000
message.max.bytes=5242880
replica.fetch.max.bytes=5242880
"""
    cfg_path.write_text(cfg_text, encoding="utf-8")
    return cfg_path


def start_kraft_kafka(
    install_root: str | Path = "/content/kafka",
    topics: Dict[str, int] | None = None,
) -> Path:
    """Install (if needed), format, start Kafka KRaft broker, and create required topics."""
    root = Path(install_root)
    kafka_home = _download_kafka(root)
    data_dir = root / "kraft-combined-logs"
    cfg_path = _write_kraft_config(kafka_home, data_dir)

    host, port_s = KAFKA_BOOTSTRAP_SERVERS.split(":")
    port = int(port_s)

    if not _is_port_open(host, port):
        if data_dir.exists():
            shutil.rmtree(data_dir, ignore_errors=True)
        data_dir.mkdir(parents=True, exist_ok=True)

        uuid = subprocess.check_output(
            [str(kafka_home / "bin" / "kafka-storage.sh"), "random-uuid"],
            text=True,
        ).strip()
        subprocess.run(
            [
                str(kafka_home / "bin" / "kafka-storage.sh"),
                "format",
                "-t",
                uuid,
                "-c",
                str(cfg_path),
            ],
            check=True,
        )

        env = os.environ.copy()
        env.setdefault("KAFKA_HEAP_OPTS", "-Xmx512M -Xms256M")
        print("[KafkaSetup] Starting Kafka KRaft broker daemon on 127.0.0.1:9092 ...")
        subprocess.run(
            [str(kafka_home / "bin" / "kafka-server-start.sh"), "-daemon", str(cfg_path)],
            env=env,
            check=True,
        )

        for _ in range(45):
            if _is_port_open(host, port):
                break
            time.sleep(1.0)
        else:
            raise TimeoutError("Kafka broker did not open port 9092 within 45 seconds")
        print("[KafkaSetup] Kafka broker is ONLINE on 127.0.0.1:9092")
    else:
        print("[KafkaSetup] Kafka broker already running on 127.0.0.1:9092")

    # Idempotently create multi-partition topics
    topic_map = topics or KAFKA_TOPICS
    topics_sh = str(kafka_home / "bin" / "kafka-topics.sh")
    for topic_name, num_partitions in topic_map.items():
        subprocess.run(
            [
                topics_sh,
                "--bootstrap-server",
                KAFKA_BOOTSTRAP_SERVERS,
                "--create",
                "--if-not-exists",
                "--topic",
                topic_name,
                "--partitions",
                str(num_partitions),
                "--replication-factor",
                "1",
            ],
            check=True,
        )
    print(f"[KafkaSetup] Verified topics: {list(topic_map.keys())}")
    return kafka_home


if __name__ == "__main__":
    start_kraft_kafka()
