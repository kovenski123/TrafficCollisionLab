"""Idempotent PostgreSQL (and SQLite test-backend) incident store for reports, window_stats & batch_log."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.streaming.schemas import POSTGRES_DSN, utc_iso_from_epoch


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return round(float(ordered[idx]), 2)


class IncidentStore:
    """
    Unified store backing PostgreSQL in Docker/production and SQLite in local unit tests.
    Guarantees idempotent upserts keyed by `incident_id` so Kafka replays or Spark restarts
    never create duplicate incident rows and never clobber an already-finalized VLM report.
    """

    def __init__(
        self,
        dsn: Optional[str] = None,
        sqlite_path: Optional[str | Path] = None,
    ) -> None:
        if sqlite_path is not None:
            self.backend = "sqlite"
            self.sqlite_path = Path(sqlite_path)
            self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            self.dsn = ""
        else:
            self.dsn = str(dsn or POSTGRES_DSN)
            if self.dsn.startswith("sqlite:///"):
                self.backend = "sqlite"
                self.sqlite_path = Path(self.dsn.replace("sqlite:///", "", 1))
                self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                self.backend = "postgres"
                self.sqlite_path = None

    def _connect(self) -> Any:
        if self.backend == "sqlite":
            assert self.sqlite_path is not None
            conn = sqlite3.connect(str(self.sqlite_path), timeout=15.0)
            conn.row_factory = sqlite3.Row
            return conn
        import psycopg2  # type: ignore
        import psycopg2.extras  # type: ignore

        return psycopg2.connect(self.dsn)

    def _ph(self, count: int) -> str:
        tok = "?" if self.backend == "sqlite" else "%s"
        return ", ".join([tok] * count)

    def _sql(self, query: str) -> str:
        if self.backend == "sqlite":
            return query.replace("%s", "?")
        return query

    def ensure_schema(self) -> None:
        stmts_sqlite = [
            """
            CREATE TABLE IF NOT EXISTS reports (
                incident_id TEXT PRIMARY KEY,
                stage TEXT NOT NULL DEFAULT 'alert',
                event_ts TEXT NOT NULL,
                ingest_ms INTEGER NOT NULL DEFAULT 0,
                alert_written_ms INTEGER NOT NULL DEFAULT 0,
                final_written_ms INTEGER NOT NULL DEFAULT 0,
                alert_latency_ms REAL NOT NULL DEFAULT 0.0,
                final_latency_ms REAL NOT NULL DEFAULT 0.0,
                camera_id TEXT NOT NULL,
                location_name TEXT NOT NULL DEFAULT '',
                camera_type TEXT NOT NULL DEFAULT 'cctv',
                collision_type TEXT NOT NULL DEFAULT 'unknown',
                collision_type_vi TEXT NOT NULL DEFAULT '',
                involved_vehicles TEXT NOT NULL DEFAULT '',
                severity TEXT NOT NULL DEFAULT 'trung bình',
                stage2_prob REAL NOT NULL DEFAULT 0.0,
                kinematic_score REAL NOT NULL DEFAULT 0.0,
                roi_area_ratio REAL NOT NULL DEFAULT 0.0,
                bbox_roi_json TEXT NOT NULL DEFAULT '[]',
                evidence_frames_json TEXT NOT NULL DEFAULT '{}',
                needs_review INTEGER NOT NULL DEFAULT 0,
                review_reasons_json TEXT NOT NULL DEFAULT '[]',
                action_recommendations_json TEXT NOT NULL DEFAULT '[]',
                vlm_description TEXT NOT NULL DEFAULT '',
                vlm_source TEXT NOT NULL DEFAULT 'pending',
                validation_warnings_json TEXT NOT NULL DEFAULT '[]',
                raw_fact_json TEXT NOT NULL DEFAULT '{}'
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS window_stats (
                window_start TEXT NOT NULL,
                window_end TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                location_name TEXT NOT NULL DEFAULT '',
                incident_count INTEGER NOT NULL DEFAULT 0,
                severe_count INTEGER NOT NULL DEFAULT 0,
                review_count INTEGER NOT NULL DEFAULT 0,
                avg_stage2_prob REAL NOT NULL DEFAULT 0.0,
                avg_roi_area_ratio REAL NOT NULL DEFAULT 0.0,
                PRIMARY KEY (window_start, window_end, camera_id)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS batch_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_name TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                record_count INTEGER NOT NULL DEFAULT 0,
                duration_ms REAL NOT NULL DEFAULT 0.0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                processed_at TEXT NOT NULL
            )
            """,
        ]
        conn = self._connect()
        try:
            cur = conn.cursor()
            if self.backend == "sqlite":
                for st in stmts_sqlite:
                    cur.execute(st)
            else:
                sql_file = Path(__file__).with_name("init_db.sql")
                cur.execute(sql_file.read_text(encoding="utf-8"))
            conn.commit()
        finally:
            conn.close()

    def upsert_alert(
        self,
        fact: Dict[str, Any],
        embedded: Dict[str, Any],
        alert_written_ms: Optional[int] = None,
    ) -> None:
        now_ms = int(time.time() * 1000.0) if alert_written_ms is None else int(alert_written_ms)
        ingest_ms = int(fact.get("ingest_ms") or now_ms)
        alert_lat = max(0.0, float(now_ms - ingest_ms))
        needs_review_val: Any = int(bool(embedded.get("needs_review"))) if self.backend == "sqlite" else bool(embedded.get("needs_review"))

        params: Tuple[Any, ...] = (
            str(fact["incident_id"]),
            "alert",
            str(fact.get("event_ts") or utc_iso_from_epoch()),
            ingest_ms,
            now_ms,
            0,
            alert_lat,
            0.0,
            str(fact.get("camera_id") or "CAM_CCTV"),
            str(fact.get("location_name") or ""),
            str(embedded.get("camera_type_pred") or fact.get("camera_type") or "cctv"),
            str(fact.get("collision_type") or "unknown"),
            str(fact.get("collision_type_vi") or ""),
            str(fact.get("involved_vehicles") or ""),
            str(embedded.get("severity") or "trung bình"),
            float(fact.get("stage2_prob") or 0.0),
            float(fact.get("kinematic_score") or 0.0),
            float(fact.get("roi_area_ratio") or 0.0),
            json.dumps(fact.get("bbox_roi") or [], ensure_ascii=False),
            json.dumps(fact.get("evidence_frames") or {}, ensure_ascii=False),
            needs_review_val,
            json.dumps(embedded.get("review_reasons") or [], ensure_ascii=False),
            json.dumps(embedded.get("action_recommendations") or [], ensure_ascii=False),
            "",
            "pending",
            "[]",
            json.dumps(fact, ensure_ascii=False),
        )
        sql = self._sql(
            f"""
            INSERT INTO reports (
                incident_id, stage, event_ts, ingest_ms, alert_written_ms, final_written_ms,
                alert_latency_ms, final_latency_ms, camera_id, location_name, camera_type,
                collision_type, collision_type_vi, involved_vehicles, severity,
                stage2_prob, kinematic_score, roi_area_ratio, bbox_roi_json, evidence_frames_json,
                needs_review, review_reasons_json, action_recommendations_json,
                vlm_description, vlm_source, validation_warnings_json, raw_fact_json
            ) VALUES ({self._ph(27)})
            ON CONFLICT (incident_id) DO UPDATE SET
                event_ts = excluded.event_ts,
                camera_type = excluded.camera_type,
                collision_type = excluded.collision_type,
                collision_type_vi = excluded.collision_type_vi,
                involved_vehicles = excluded.involved_vehicles,
                severity = excluded.severity,
                stage2_prob = excluded.stage2_prob,
                kinematic_score = excluded.kinematic_score,
                roi_area_ratio = excluded.roi_area_ratio,
                bbox_roi_json = excluded.bbox_roi_json,
                evidence_frames_json = excluded.evidence_frames_json,
                needs_review = excluded.needs_review,
                review_reasons_json = excluded.review_reasons_json,
                action_recommendations_json = excluded.action_recommendations_json,
                raw_fact_json = excluded.raw_fact_json,
                stage = CASE WHEN reports.stage = 'final' THEN 'final' ELSE 'alert' END,
                vlm_source = CASE WHEN reports.stage = 'final' THEN reports.vlm_source ELSE 'pending' END
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def finalize_report(
        self,
        incident_id: str,
        vlm_result: Dict[str, Any],
        final_written_ms: Optional[int] = None,
    ) -> None:
        now_ms = int(time.time() * 1000.0) if final_written_ms is None else int(final_written_ms)
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT ingest_ms FROM reports WHERE incident_id = %s"), (incident_id,))
            row = cur.fetchone()
            ingest_ms = int(row[0]) if row is not None else now_ms
            final_lat = max(0.0, float(now_ms - ingest_ms))
            cur.execute(
                self._sql(
                    """
                    UPDATE reports
                    SET stage = 'final',
                        vlm_description = %s,
                        vlm_source = %s,
                        validation_warnings_json = %s,
                        final_written_ms = %s,
                        final_latency_ms = %s
                    WHERE incident_id = %s
                    """
                ),
                (
                    str(vlm_result.get("description") or ""),
                    str(vlm_result.get("vlm_source") or "template"),
                    json.dumps(vlm_result.get("validation_warnings") or [], ensure_ascii=False),
                    now_ms,
                    final_lat,
                    incident_id,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def upsert_window_stat(self, row: Dict[str, Any]) -> None:
        sql = self._sql(
            f"""
            INSERT INTO window_stats (
                window_start, window_end, camera_id, location_name,
                incident_count, severe_count, review_count, avg_stage2_prob, avg_roi_area_ratio
            ) VALUES ({self._ph(9)})
            ON CONFLICT (window_start, window_end, camera_id) DO UPDATE SET
                location_name = excluded.location_name,
                incident_count = excluded.incident_count,
                severe_count = excluded.severe_count,
                review_count = excluded.review_count,
                avg_stage2_prob = excluded.avg_stage2_prob,
                avg_roi_area_ratio = excluded.avg_roi_area_ratio
            """
        )
        params = (
            str(row["window_start"]),
            str(row["window_end"]),
            str(row["camera_id"]),
            str(row.get("location_name") or ""),
            int(row.get("incident_count") or 0),
            int(row.get("severe_count") or 0),
            int(row.get("review_count") or 0),
            float(row.get("avg_stage2_prob") or 0.0),
            float(row.get("avg_roi_area_ratio") or 0.0),
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            conn.commit()
        finally:
            conn.close()

    def log_batch(
        self,
        job_name: str,
        batch_id: str | int,
        record_count: int,
        duration_ms: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        sql = self._sql(
            f"""
            INSERT INTO batch_log (job_name, batch_id, record_count, duration_ms, metadata_json, processed_at)
            VALUES ({self._ph(6)})
            """
        )
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                sql,
                (
                    str(job_name),
                    str(batch_id),
                    int(record_count),
                    round(float(duration_ms), 2),
                    json.dumps(metadata or {}, ensure_ascii=False),
                    utc_iso_from_epoch(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _rows_to_dicts(self, cur: Any, rows: Any) -> List[Dict[str, Any]]:
        cols = [d[0] for d in cur.description]
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(zip(cols, r))
            if "needs_review" in item:
                item["needs_review"] = bool(item["needs_review"])
            out.append(item)
        return out

    def list_reports(
        self,
        limit: int = 100,
        camera_id: Optional[str] = None,
        severity: Optional[str] = None,
        needs_review_only: bool = False,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if camera_id and camera_id != "ALL":
            clauses.append("camera_id = %s")
            params.append(camera_id)
        if severity and severity != "ALL":
            clauses.append("severity = %s")
            params.append(severity)
        if needs_review_only:
            clauses.append("needs_review = %s")
            params.append(1 if self.backend == "sqlite" else True)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = self._sql(f"SELECT * FROM reports {where_sql} ORDER BY event_ts DESC LIMIT %s")
        params.append(int(limit))
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            return self._rows_to_dicts(cur, cur.fetchall())
        finally:
            conn.close()

    def get_report(self, incident_id: str) -> Optional[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT * FROM reports WHERE incident_id = %s"), (incident_id,))
            rows = self._rows_to_dicts(cur, cur.fetchall())
            return rows[0] if rows else None
        finally:
            conn.close()

    def list_completed_reports_for_date(self, dt_str: str) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(
                self._sql("SELECT * FROM reports WHERE stage = 'final' AND event_ts LIKE %s ORDER BY event_ts ASC"),
                (f"{dt_str}%",),
            )
            return self._rows_to_dicts(cur, cur.fetchall())
        finally:
            conn.close()

    def list_window_stats(self, limit: int = 200) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT * FROM window_stats ORDER BY window_start DESC LIMIT %s"), (int(limit),))
            return self._rows_to_dicts(cur, cur.fetchall())
        finally:
            conn.close()

    def list_batch_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(self._sql("SELECT * FROM batch_log ORDER BY id DESC LIMIT %s"), (int(limit),))
            return self._rows_to_dicts(cur, cur.fetchall())
        finally:
            conn.close()

    def compute_latency_summary(self) -> Dict[str, Any]:
        rows = self.list_reports(limit=500)
        alert_lats = [float(r["alert_latency_ms"]) for r in rows if float(r.get("alert_latency_ms") or 0.0) > 0.0]
        final_lats = [
            float(r["final_latency_ms"])
            for r in rows
            if r.get("stage") == "final" and float(r.get("final_latency_ms") or 0.0) > 0.0
        ]
        vlm_ok = sum(1 for r in rows if str(r.get("vlm_source") or "").startswith("vlm"))
        template_cnt = sum(1 for r in rows if str(r.get("vlm_source") or "").startswith("template"))
        pending_cnt = sum(1 for r in rows if str(r.get("vlm_source") or "") == "pending")
        return {
            "total_reports": len(rows),
            "vlm_count": vlm_ok,
            "template_count": template_cnt,
            "pending_count": pending_cnt,
            "alert_p50_ms": _percentile(alert_lats, 50.0),
            "alert_p95_ms": _percentile(alert_lats, 95.0),
            "final_p50_ms": _percentile(final_lats, 50.0),
            "final_p95_ms": _percentile(final_lats, 95.0),
        }
