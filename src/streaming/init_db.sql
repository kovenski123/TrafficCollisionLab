-- SE363 Real-Time CCTV Incident Streaming Database Schema (PostgreSQL 16)

CREATE TABLE IF NOT EXISTS reports (
    incident_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL DEFAULT 'alert',
    event_ts TEXT NOT NULL,
    ingest_ms BIGINT NOT NULL DEFAULT 0,
    alert_written_ms BIGINT NOT NULL DEFAULT 0,
    final_written_ms BIGINT NOT NULL DEFAULT 0,
    alert_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    final_latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    camera_id TEXT NOT NULL,
    location_name TEXT NOT NULL DEFAULT '',
    camera_type TEXT NOT NULL DEFAULT 'cctv',
    collision_type TEXT NOT NULL DEFAULT 'unknown',
    collision_type_vi TEXT NOT NULL DEFAULT '',
    involved_vehicles TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'trung bình',
    stage2_prob DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    kinematic_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roi_area_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    bbox_roi_json TEXT NOT NULL DEFAULT '[]',
    evidence_frames_json TEXT NOT NULL DEFAULT '{}',
    needs_review BOOLEAN NOT NULL DEFAULT FALSE,
    review_reasons_json TEXT NOT NULL DEFAULT '[]',
    action_recommendations_json TEXT NOT NULL DEFAULT '[]',
    vlm_description TEXT NOT NULL DEFAULT '',
    vlm_source TEXT NOT NULL DEFAULT 'pending',
    validation_warnings_json TEXT NOT NULL DEFAULT '[]',
    raw_fact_json TEXT NOT NULL DEFAULT '{}',
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_reports_event_ts ON reports (event_ts DESC);
CREATE INDEX IF NOT EXISTS idx_reports_camera_id ON reports (camera_id);
CREATE INDEX IF NOT EXISTS idx_reports_stage ON reports (stage);

CREATE TABLE IF NOT EXISTS window_stats (
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    location_name TEXT NOT NULL DEFAULT '',
    incident_count INTEGER NOT NULL DEFAULT 0,
    severe_count INTEGER NOT NULL DEFAULT 0,
    review_count INTEGER NOT NULL DEFAULT 0,
    avg_stage2_prob DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    avg_roi_area_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (window_start, window_end, camera_id)
);

CREATE INDEX IF NOT EXISTS idx_window_stats_start ON window_stats (window_start DESC);

CREATE TABLE IF NOT EXISTS batch_log (
    id SERIAL PRIMARY KEY,
    job_name TEXT NOT NULL,
    batch_id TEXT NOT NULL,
    record_count INTEGER NOT NULL DEFAULT 0,
    duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    processed_at TEXT NOT NULL
);
