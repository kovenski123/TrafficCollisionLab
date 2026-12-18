"""Real-time Apache Kafka Consumer Group Offset & Partition Lag Monitor (SE363 Slide 8)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.config import KAFKA_BOOTSTRAP_SERVERS, TOPIC_RAW_FRAMES


def get_kafka_consumer_lag(
    bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
    group_id: str = "hybrid-ai-accident-workers",
    topic: str = TOPIC_RAW_FRAMES,
    timeout: float = 3.0,
) -> List[Dict[str, Any]]:
    """
    Query per-partition watermark offsets vs committed consumer group offsets
    to measure real-time Kafka consumer lag across partitions.
    """
    try:
        from confluent_kafka import Consumer, TopicPartition  # type: ignore

        c = Consumer(
            {
                "bootstrap.servers": bootstrap_servers,
                "group.id": group_id,
                "enable.auto.commit": False,
            }
        )
        try:
            md = c.list_topics(topic=topic, timeout=timeout)
            if topic not in md.topics:
                return []
            partitions = sorted(md.topics[topic].partitions.keys())
            tps = [TopicPartition(topic, p) for p in partitions]
            committed = c.committed(tps, timeout=timeout)

            rows: List[Dict[str, Any]] = []
            for tp in committed:
                low, high = c.get_watermark_offsets(tp, timeout=timeout)
                comm_off = tp.offset if tp.offset >= 0 else low
                lag = max(0, high - comm_off)
                rows.append(
                    {
                        "topic": topic,
                        "group_id": group_id,
                        "partition": int(tp.partition),
                        "low_offset": int(low),
                        "high_watermark": int(high),
                        "committed_offset": int(comm_off),
                        "lag": int(lag),
                    }
                )
            return rows
        finally:
            c.close()
    except Exception as exc:
        return [{"topic": topic, "group_id": group_id, "partition": -1, "lag": -1, "error": str(exc)}]
