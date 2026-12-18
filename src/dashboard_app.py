"""Dark Smart-City SOC Traffic Command Center (Gradio + DuckDB over Apache Parquet Lakehouse)."""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any, List, Optional, Tuple

from src.config import (
    ALERTS_PARQUET,
    BASE_DIR,
    CLIPS_DIR,
    DRIVE_DIR,
    LIVE_FRAMES_DIR,
    MODELS_DIR,
    RUNTIME_DIR,
    SNAPSHOTS_DIR,
    TELEMETRY_RAW_PARQUET,
    WINDOWED_KPIS_PARQUET,
    ensure_directories,
    load_cameras_config,
    save_cameras_config,
)
from src.kafka_lag_monitor import get_kafka_consumer_lag
from src.kafka_producer import fetch_live_caltrans_streams
from src.spark_embedded_vs_served import BENCHMARK_JSON_PATH, run_embedded_vs_served_benchmark

SOC_CSS = """
.gradio-container {
    background: radial-gradient(circle at top left, #0f172a 0%, #070b14 60%, #030712 100%) !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.soc-header {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(6, 78, 99, 0.45));
    border: 1px solid rgba(6, 182, 212, 0.35);
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.45);
}
.soc-header h1 {
    margin: 0 0 6px 0;
    font-size: 22px;
    font-weight: 700;
    color: #f8fafc;
    letter-spacing: 0.3px;
}
.soc-header p {
    margin: 0;
    color: #94a3b8;
    font-size: 13px;
}
.soc-pill {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: rgba(6, 182, 212, 0.16);
    border: 1px solid rgba(6, 182, 212, 0.45);
    color: #22d3ee;
    margin-right: 6px;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
}
.kpi-card {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
}
.kpi-card.alert-card {
    border-color: rgba(239, 68, 68, 0.5);
    background: linear-gradient(145deg, rgba(69, 10, 10, 0.45), rgba(15, 23, 42, 0.9));
}
.kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: #94a3b8;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 26px;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.1;
}
.kpi-sub {
    font-size: 11.5px;
    color: #38bdf8;
    margin-top: 4px;
}
.kpi-card.alert-card .kpi-value { color: #f87171; }
.kpi-card.alert-card .kpi-sub { color: #fca5a5; }
"""


def _has_parquet_files(folder: Path) -> bool:
    return bool(glob.glob(str(folder / "**" / "*.parquet"), recursive=True))


def _query_duckdb(sql: str) -> Any:
    import duckdb  # type: ignore

    con = duckdb.connect(database=":memory:")
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def _render_kpi_cards_html() -> str:
    stats_path = RUNTIME_DIR / "worker_stats.json"
    total_frames = 0
    s2_triggers = 0
    gpu_savings = 0.0
    alerts = 0
    verifier_mode = "initializing"
    updated_at = "--"

    if stats_path.exists():
        try:
            s = json.loads(stats_path.read_text(encoding="utf-8"))
            total_frames = int(s.get("total_frames", 0))
            s2_triggers = int(s.get("stage2_triggers", 0))
            gpu_savings = float(s.get("gpu_filter_savings_pct", 0.0))
            alerts = int(s.get("alerts_emitted", 0))
            verifier_mode = str(s.get("verifier_mode", "unknown"))
            updated_at = str(s.get("updated_at", "--"))[11:19] + " UTC"
        except Exception:
            pass

    pq_count = (
        len(glob.glob(str(TELEMETRY_RAW_PARQUET / "**" / "*.parquet"), recursive=True))
        + len(glob.glob(str(WINDOWED_KPIS_PARQUET / "**" / "*.parquet"), recursive=True))
        + len(glob.glob(str(ALERTS_PARQUET / "**" / "*.parquet"), recursive=True))
    )

    alert_cls = "kpi-card alert-card" if alerts > 0 else "kpi-card"
    return f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Kafka Stream Throughput</div>
        <div class="kpi-value">{total_frames:,}</div>
        <div class="kpi-sub">Frames processed · Sync {updated_at}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Stage-2 GPU Savings</div>
        <div class="kpi-value">{gpu_savings:.1f}%</div>
        <div class="kpi-sub">3D-CNN triggers: {s2_triggers:,} · {verifier_mode}</div>
      </div>
      <div class="{alert_cls}">
        <div class="kpi-label">Verified Traffic Accidents</div>
        <div class="kpi-value">{alerts}</div>
        <div class="kpi-sub">Kafka `accident-alerts` + H.264 Clips</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Spark Parquet Lakehouse</div>
        <div class="kpi-value">{pq_count}</div>
        <div class="kpi-sub">Live Parquet partitions (DuckDB Ready)</div>
      </div>
    </div>
    """


def _load_live_grid() -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str], str, Any]:
    import pandas as pd  # type: ignore

    cams = [c["camera_id"] for c in load_cameras_config()[:4]]
    imgs: List[Optional[str]] = []
    for cid in cams:
        p = LIVE_FRAMES_DIR / f"{cid}.jpg"
        imgs.append(str(p) if p.exists() else None)
    while len(imgs) < 4:
        imgs.append(None)

    kpi_html = _render_kpi_cards_html()

    if _has_parquet_files(ALERTS_PARQUET):
        try:
            df = _query_duckdb(
                f"""
                SELECT alert_id, event_time, camera_id, location_name, severity,
                       ROUND(crash_probability, 3) AS crash_prob,
                       ROUND(detection_latency_ms, 1) AS latency_ms,
                       trigger_reason
                FROM read_parquet('{ALERTS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
                ORDER BY event_time DESC
                LIMIT 20
                """
            )
        except Exception:
            df = pd.DataFrame(columns=["alert_id", "event_time", "camera_id", "severity", "crash_prob", "trigger_reason"])
    else:
        df = pd.DataFrame(columns=["alert_id", "event_time", "camera_id", "severity", "crash_prob", "trigger_reason"])

    return imgs[0], imgs[1], imgs[2], imgs[3], kpi_html, df


def _list_evidence_choices() -> List[str]:
    snaps = sorted(SNAPSHOTS_DIR.glob("ALT-*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in snaps]


def _inspect_evidence(alert_id: str) -> Tuple[Optional[str], Optional[str], str, str]:
    if not alert_id:
        return None, None, "Chua co su kien tai nan nao duoc ghi nhan.", ""
    snap = SNAPSHOTS_DIR / f"{alert_id}.jpg"
    clip = CLIPS_DIR / f"{alert_id}.mp4"
    meta = f"Alert ID: {alert_id}\nSnapshot: {snap}\nVideo Clip: {clip}"
    vlm_caption = "Dang cho mo ta hien truong tu BLIP VLM..."

    if _has_parquet_files(ALERTS_PARQUET):
        try:
            df = _query_duckdb(
                f"""
                SELECT * FROM read_parquet('{ALERTS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
                WHERE alert_id = '{alert_id}'
                LIMIT 1
                """
            )
            if not df.empty:
                row = df.iloc[0].to_dict()
                vlm_caption = str(row.get("vlm_caption") or row.get("trigger_reason") or "")
                meta = json.dumps(row, indent=2, default=str, ensure_ascii=False)
        except Exception:
            pass

    return (
        str(snap) if snap.exists() else None,
        str(clip) if clip.exists() and clip.stat().st_size > 1000 else None,
        vlm_caption,
        meta,
    )


def _search_incidents_nl(query_text: str) -> Any:
    import pandas as pd  # type: ignore

    if not _has_parquet_files(ALERTS_PARQUET):
        return pd.DataFrame([{"info": "Chua co du lieu alerts Parquet."}])
    q = query_text.strip().replace("'", "''")
    where_clause = ""
    if q:
        where_clause = (
            f"WHERE LOWER(COALESCE(vlm_caption, '') || ' ' || COALESCE(trigger_reason, '') || ' ' "
            f"|| COALESCE(location_name, '') || ' ' || COALESCE(severity, '')) LIKE '%{q.lower()}%'"
        )
    try:
        return _query_duckdb(
            f"""
            SELECT alert_id, event_time, camera_id, severity,
                   ROUND(crash_probability, 3) AS crash_prob,
                   vlm_caption, trigger_reason
            FROM read_parquet('{ALERTS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
            {where_clause}
            ORDER BY event_time DESC
            LIMIT 25
            """
        )
    except Exception as exc:
        return pd.DataFrame([{"error": str(exc)}])


def _load_offline_test_report() -> Tuple[Any, Optional[str]]:
    import pandas as pd  # type: ignore

    report_path = MODELS_DIR / "training_report.json"
    plot_path = MODELS_DIR / "evaluation_summary.png"
    if not report_path.exists():
        df = pd.DataFrame(
            [
                {
                    "Thang do": "Chua co training_report.json",
                    "Validation": "-",
                    "Held-out Test": "-",
                    "Y nghia": "Chay Notebook 01 tren GPU L4 de sinh bao cao Accuracy, F1, Macro-F1, PR-AUC, ROC-AUC, MCC, FAR, Recall@5%FAR, Brier, ECE.",
                }
            ]
        )
        return df, None

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    val_m = rep.get("val_final") or {}
    test_m = rep.get("test_final") or {}
    metric_specs = [
        ("Accuracy", "accuracy", "Ti le du doan dung tong the"),
        ("F1-Score (Accident)", "f1", "Can bang Precision & Recall tren lop Tai nan"),
        ("Macro-F1", "macro_f1", "Trung binh F1 deu ca 2 lop (chong lech du lieu)"),
        ("PR-AUC (Average Precision)", "pr_auc", "Thang do TOT NHAT cho du lieu tai nan hiem / mat can bang"),
        ("ROC-AUC", "roc_auc", "Chuan benchmark video anomaly (UCF-Crime / CADP / TAD)"),
        ("MCC (Matthews Corr.)", "mcc", "Tuong quan doi xung toan dien 4 o TP/TN/FP/FN [-1, +1]"),
        ("Precision (Accident)", "precision", "Do chinh xac khi phat canh bao tai nan"),
        ("Recall / Sensitivity", "recall", "Ty le bat trung cac vu tai nan that (khong bo sot)"),
        ("FAR (False Alarm Rate)", "far", "Ty le bao dong gia (cang thap cang tot cho trung tam SOC)"),
        ("Recall @ FAR <= 5%", "recall_at_far_5pct", "Ty le bat trung tai nan khi khong che bao gia <= 5%"),
        ("Recall @ FAR <= 10%", "recall_at_far_10pct", "Ty le bat trung tai nan khi khong che bao gia <= 10%"),
        ("Brier Score (lower better)", "brier_score", "Do chinh xac xac suat du bao (0.0 la ly tuong)"),
        ("ECE (Calibration Error)", "ece", "Sai so hieu chuan xac suat 10-bin (cang thap cang tin cay)"),
        ("Optimal Threshold (tau*)", "threshold", "Nguong toi uu tu tap Val ap dung mu len tap Test"),
        ("Mean / P95 Latency (ms)", "p95_clip_latency_ms", "Do tre suy luan P95 moi clip 16 frames (ms)"),
    ]
    rows = []
    for label, key, desc in metric_specs:
        rows.append(
            {
                "Thang do": label,
                "Validation": val_m.get(key, "-"),
                "Held-out Test": test_m.get(key, "-"),
                "Y nghia": desc,
            }
        )
    return pd.DataFrame(rows), (str(plot_path) if plot_path.exists() else None)


def _load_kafka_lag_and_benchmark() -> Tuple[Any, Any, Any, Any, Optional[str]]:
    import matplotlib.pyplot as plt  # type: ignore
    import pandas as pd  # type: ignore

    lag_rows = get_kafka_consumer_lag()
    lag_df = pd.DataFrame(lag_rows) if lag_rows else pd.DataFrame(columns=["topic", "partition", "high_watermark", "committed_offset", "lag"])

    fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor="#0f172a")
    ax.set_facecolor("#111827")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    if BENCHMARK_JSON_PATH.exists():
        data = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
        bench_df = pd.DataFrame(data.get("results", []))
        if not bench_df.empty:
            labels = ["Embedded AI\n(Spark Pandas UDF)", "Served AI\n(Spark -> FastAPI)"]
            vals = bench_df["throughput_clips_per_sec"].tolist()
            bars = ax.bar(labels[: len(vals)], vals, color=["#22d3ee", "#f59e0b"], width=0.45)
            ax.set_title("SE363 Slide 7/8: Embedded AI vs Served AI Throughput (clips/sec)", color="#f8fafc", fontsize=10.5)
            ax.set_ylabel("Throughput (clips / sec)", color="#94a3b8")
            ax.grid(axis="y", color="#334155", alpha=0.35, linestyle="--")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", color="#f8fafc", fontsize=10)
            fig.tight_layout()
    else:
        bench_df = pd.DataFrame([{"info": "Chua chay benchmark — bam nut ben duoi de so sanh Embedded AI vs Served AI."}])
        ax.text(0.5, 0.5, "Bam nut 'Chay Benchmark Embedded vs Served AI'", color="#94a3b8", ha="center", va="center")

    test_df, eval_img = _load_offline_test_report()
    return lag_df, bench_df, fig, test_df, eval_img


def _run_live_se363_benchmark() -> Tuple[Any, Any, Any, Any, Optional[str]]:
    run_embedded_vs_served_benchmark(num_clips=16)
    return _load_kafka_lag_and_benchmark()


def _refresh_analytics() -> Tuple[Any, Any, Any]:
    import matplotlib.pyplot as plt  # type: ignore
    import pandas as pd  # type: ignore

    bg_fig = "#0f172a"
    bg_ax = "#111827"
    neon_colors = ["#22d3ee", "#f59e0b", "#fb7185", "#34d399"]

    fig_speed, ax1 = plt.subplots(figsize=(7.2, 3.8), facecolor=bg_fig)
    fig_mix, ax2 = plt.subplots(figsize=(7.2, 3.8), facecolor=bg_fig)
    for ax in (ax1, ax2):
        ax.set_facecolor(bg_ax)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#334155")

    if _has_parquet_files(TELEMETRY_RAW_PARQUET):
        try:
            df_ts = _query_duckdb(
                f"""
                SELECT camera_id,
                       date_trunc('second', event_ts) AS sec_ts,
                       AVG(avg_speed_px_s) AS avg_speed,
                       AVG(vehicle_count) AS avg_veh,
                       AVG(motorcycle_count) AS avg_moto,
                       AVG(car_count) AS avg_car,
                       AVG(heavy_vehicle_count) AS avg_heavy
                FROM read_parquet('{TELEMETRY_RAW_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
                GROUP BY 1, 2
                ORDER BY 2 DESC
                LIMIT 240
                """
            )
            if not df_ts.empty:
                df_ts = df_ts.sort_values("sec_ts")
                for idx, (cid, grp) in enumerate(df_ts.groupby("camera_id")):
                    c = neon_colors[idx % len(neon_colors)]
                    ax1.plot(grp["sec_ts"], grp["avg_speed"], color=c, linewidth=2.0, marker="o", markersize=2.5, label=cid)
                ax1.set_title("Traffic Flow Velocity (px/s) — Live Spark Parquet", color="#f8fafc", fontsize=11, pad=10)
                ax1.set_ylabel("Avg Speed (px/s)", color="#94a3b8")
                leg = ax1.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155")
                for txt in leg.get_texts():
                    txt.set_color("#e2e8f0")
                ax1.grid(color="#334155", alpha=0.35, linestyle="--")
                fig_speed.autofmt_xdate()

                mix_df = df_ts.groupby("camera_id")[["avg_moto", "avg_car", "avg_heavy"]].mean()
                mix_df.columns = ["Motorcycle", "Car", "Bus/Truck"]
                mix_df.plot(kind="bar", stacked=True, ax=ax2, color=["#f59e0b", "#22d3ee", "#a855f7"])
                ax2.set_title("Vehicle Mix per Municipal Camera", color="#f8fafc", fontsize=11, pad=10)
                ax2.set_ylabel("Avg Vehicles / Frame", color="#94a3b8")
                ax2.set_xlabel("")
                leg2 = ax2.legend(fontsize=8, facecolor="#0f172a", edgecolor="#334155")
                for txt in leg2.get_texts():
                    txt.set_color("#e2e8f0")
                ax2.grid(axis="y", color="#334155", alpha=0.35, linestyle="--")
                fig_speed.tight_layout()
                fig_mix.tight_layout()
        except Exception as exc:
            ax1.text(0.5, 0.5, f"Waiting for Parquet telemetry...\n({exc})", color="#94a3b8", ha="center", va="center")
            ax2.text(0.5, 0.5, "Waiting for Parquet telemetry...", color="#94a3b8", ha="center", va="center")
    else:
        ax1.text(0.5, 0.5, "Waiting for PySpark Streaming Parquet...", color="#94a3b8", ha="center", va="center")
        ax2.text(0.5, 0.5, "Waiting for PySpark Streaming Parquet...", color="#94a3b8", ha="center", va="center")

    if _has_parquet_files(WINDOWED_KPIS_PARQUET):
        try:
            win_df = _query_duckdb(
                f"""
                SELECT window_start, window_end, camera_id, frame_samples,
                       avg_vehicles, avg_motorcycles, avg_cars,
                       avg_speed_px_s, max_anomaly_score, max_crash_prob, verifier_trigger_count
                FROM read_parquet('{WINDOWED_KPIS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)
                ORDER BY window_start DESC
                LIMIT 25
                """
            )
        except Exception:
            win_df = pd.DataFrame()
    else:
        win_df = pd.DataFrame()

    return fig_speed, fig_mix, win_df


def _run_custom_sql(sql_text: str) -> Any:
    import pandas as pd  # type: ignore

    try:
        resolved = (
            sql_text.replace("{{TELEMETRY}}", f"read_parquet('{TELEMETRY_RAW_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)")
            .replace("{{WINDOWED}}", f"read_parquet('{WINDOWED_KPIS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)")
            .replace("{{ALERTS}}", f"read_parquet('{ALERTS_PARQUET.as_posix()}/**/*.parquet', union_by_name=true)")
        )
        return _query_duckdb(resolved)
    except Exception as exc:
        return pd.DataFrame([{"error": str(exc)}])


def _register_hls_camera(camera_id: str, location_name: str, hls_url: str) -> str:
    if not hls_url.strip():
        return "Vui long nhap URL luong .m3u8 / RTSP / duong dan video."
    cameras = load_cameras_config()
    updated = False
    for cam in cameras:
        if cam["camera_id"] == camera_id:
            cam["location_name"] = location_name or cam["location_name"]
            cam["source"] = hls_url.strip()
            cam["source_type"] = "live" if hls_url.strip().startswith(("http", "rtsp")) else "video"
            cam["enabled"] = True
            updated = True
            break
    if not updated:
        cameras.append(
            {
                "camera_id": camera_id,
                "location_name": location_name or camera_id,
                "source": hls_url.strip(),
                "source_type": "live",
                "fps": 10.0,
                "enabled": True,
            }
        )
    save_cameras_config(cameras)
    return (
        f"Da luu cau hinh {camera_id} -> {hls_url.strip()}.\n"
        "Hay khoi dong lai Producer cell (Buoc 5) de ap dung luong camera moi."
    )


def _scan_caltrans_cameras() -> Any:
    import pandas as pd  # type: ignore

    cams = fetch_live_caltrans_streams(limit=12)
    if not cams:
        return pd.DataFrame([{"info": "Khong ket noi duoc Caltrans API luc nay."}])
    return pd.DataFrame(cams)


def build_dashboard() -> Any:
    import gradio as gr  # type: ignore

    ensure_directories()
    cams_cfg = load_cameras_config()
    cam_labels = [f"{c['camera_id']} · {c.get('location_name', '')}" for c in cams_cfg[:4]]
    while len(cam_labels) < 4:
        cam_labels.append(f"CAM_GOV_0{len(cam_labels) + 1}")

    theme = gr.themes.Base(
        primary_hue="cyan",
        secondary_hue="slate",
        neutral_hue="slate",
    ).set(
        body_background_fill="#070b14",
        block_background_fill="#0f172a",
        block_border_color="#1e293b",
        block_label_text_color="#94a3b8",
        body_text_color="#e2e8f0",
        input_background_fill="#111827",
    )

    with gr.Blocks(title="Smart City Big Data SOC - Traffic Accident Detection", theme=theme, css=SOC_CSS) as demo:
        gr.HTML(
            """
            <div class="soc-header">
              <h1>SMART CITY TRAFFIC OPERATIONS CENTER · BIG DATA ACCIDENT DETECTION</h1>
              <p>
                <span class="soc-pill">APACHE KAFKA 3.8 KRaft</span>
                <span class="soc-pill">YOLO26s + ByteTrack</span>
                <span class="soc-pill">3D CNN R(2+1)D-18</span>
                <span class="soc-pill">BLIP VLM</span>
                <span class="soc-pill">PYSPARK STRUCTURED STREAMING</span>
                <span class="soc-pill">EMBEDDED vs SERVED AI</span>
              </p>
            </div>
            """
        )

        with gr.Tab("1. Live Multi-CCTV Operations"):
            kpi_html = gr.HTML(_render_kpi_cards_html())
            with gr.Row():
                cam1 = gr.Image(label=cam_labels[0], type="filepath")
                cam2 = gr.Image(label=cam_labels[1], type="filepath")
            with gr.Row():
                cam3 = gr.Image(label=cam_labels[2], type="filepath")
                cam4 = gr.Image(label=cam_labels[3], type="filepath")
            alerts_table = gr.Dataframe(label="Verified Real-Time Accident Alerts (Kafka -> Spark Parquet)")
            refresh_live_btn = gr.Button("Refresh Operations Feed", variant="primary")
            refresh_live_btn.click(
                _load_live_grid,
                outputs=[cam1, cam2, cam3, cam4, kpi_html, alerts_table],
            )
            timer = gr.Timer(1.5)
            timer.tick(_load_live_grid, outputs=[cam1, cam2, cam3, cam4, kpi_html, alerts_table])

        with gr.Tab("2. Crash Evidence Vault & BLIP VLM Search"):
            with gr.Row():
                nl_query = gr.Textbox(
                    placeholder="Tim su co bang ngon ngu tu nhien (vd: motorcycle, collision, intersection, CRITICAL)...",
                    label="Natural-Language Incident Search (BLIP VLM + Parquet)",
                )
                nl_btn = gr.Button("Tim kiem Su co", variant="primary")
            nl_results = gr.Dataframe(label="Ket qua Tim kiem Su co")
            nl_btn.click(_search_incidents_nl, inputs=[nl_query], outputs=[nl_results])

            with gr.Row():
                ev_dropdown = gr.Dropdown(
                    choices=_list_evidence_choices(),
                    label="Select Verified Incident (Alert ID)",
                    interactive=True,
                )
                ev_refresh_btn = gr.Button("Refresh Incident List", variant="primary")
            ev_vlm = gr.Textbox(label="BLIP Vision-Language Incident Description", lines=2)
            with gr.Row():
                ev_snap = gr.Image(label="Annotated Impact Snapshot", type="filepath")
                ev_video = gr.Video(label="8-Second H.264 Pre/Post-Crash Evidence Clip")
            ev_json = gr.Code(label="Kafka Alert Event Payload (JSON)", language="json")

            def _refresh_choices() -> Any:
                choices = _list_evidence_choices()
                return gr.update(choices=choices, value=choices[0] if choices else None)

            ev_refresh_btn.click(_refresh_choices, outputs=[ev_dropdown])
            ev_dropdown.change(_inspect_evidence, inputs=[ev_dropdown], outputs=[ev_snap, ev_video, ev_vlm, ev_json])

        with gr.Tab("3. Big Data Lakehouse Analytics (Spark + DuckDB)"):
            an_btn = gr.Button("Refresh Lakehouse Charts & Windowed KPIs", variant="primary")
            with gr.Row():
                plot_speed = gr.Plot(label="Traffic Flow Velocity Over Time")
                plot_mix = gr.Plot(label="Vehicle Class Distribution")
            win_table = gr.Dataframe(label="PySpark Sliding Window Aggregations (60s window / 15s slide)")
            an_btn.click(_refresh_analytics, outputs=[plot_speed, plot_mix, win_table])

            gr.Markdown("### Interactive DuckDB SQL Console over Live Parquet Data Lake (`{{TELEMETRY}}`, `{{WINDOWED}}`, `{{ALERTS}}`)")
            sql_box = gr.Textbox(
                value=(
                    "SELECT camera_id, COUNT(*) AS frames, ROUND(AVG(vehicle_count),2) AS avg_veh, "
                    "ROUND(AVG(avg_speed_px_s),2) AS avg_speed, ROUND(MAX(crash_probability),3) AS peak_crash_p "
                    "FROM {{TELEMETRY}} GROUP BY camera_id ORDER BY peak_crash_p DESC"
                ),
                lines=3,
                label="DuckDB SQL Query",
            )
            sql_run_btn = gr.Button("Execute Lakehouse SQL", variant="primary")
            sql_out = gr.Dataframe(label="Query Result")
            sql_run_btn.click(_run_custom_sql, inputs=[sql_box], outputs=[sql_out])

        with gr.Tab("4. Live Government DOT Streams (.m3u8 HLS)"):
            gr.Markdown(
                "Quet truc tiep danh sach **Camera Giao thong Nha nuoc Live (Caltrans DOT `.m3u8`)** hoac dan URL `.m3u8` / duong dan `.mp4` CCTV cua ban:"
            )
            scan_btn = gr.Button("Quet Camera Nha nuoc Live (Caltrans DOT API)", variant="primary")
            dot_table = gr.Dataframe(label="Live Government CCTV Feeds (.m3u8)")
            scan_btn.click(_scan_caltrans_cameras, outputs=[dot_table])

            with gr.Row():
                cam_sel = gr.Dropdown(
                    choices=["CAM_GOV_01", "CAM_GOV_02", "CAM_GOV_03", "CAM_GOV_04"],
                    value="CAM_GOV_04",
                    label="Target Channel",
                )
                loc_in = gr.Textbox(value="Caltrans Live Highway CCTV", label="Location Name")
            url_in = gr.Textbox(placeholder="https://wzmedia.dot.ca.gov/.../playlist.m3u8 hoac /content/video.mp4", label="Stream URL / Video Path")
            save_cam_btn = gr.Button("Save Camera Feed")
            cam_status = gr.Textbox(label="Status")
            save_cam_btn.click(_register_hls_camera, inputs=[cam_sel, loc_in, url_in], outputs=[cam_status])

        with gr.Tab("5. SE363 Evaluation, Benchmark & Kafka Lag"):
            gr.Markdown(
                "### Danh gia Mo hinh (Held-out Test) & Hieu nang He thong chuan SE363 (Slide 7 & Slide 8)\n"
                "Bao gom **15+ thang do AI** (`Accuracy, F1, Macro-F1, PR-AUC, ROC-AUC, MCC, FAR, Recall@5%FAR, Brier, ECE`), "
                "**Kafka Partition Consumer Lag**, va so sanh **Embedded AI (Spark Pandas UDF)** vs **Served AI (FastAPI)**."
            )
            with gr.Row():
                lag_btn = gr.Button("Cap nhat Bao cao Test, Kafka Lag & Benchmark", variant="primary")
                run_bench_btn = gr.Button("Chay Benchmark Embedded vs Served AI (16 clips)")
            test_metrics_df = gr.Dataframe(label="Bao cao Danh gia Tren Tap Held-out Test (Notebook 01)")
            eval_plot_img = gr.Image(label="Bieu do ROC / PR-AUC / Confusion Matrix (Held-out Test)", type="filepath")
            lag_table = gr.Dataframe(label="Apache Kafka Consumer Group Offset & Partition Lag (`cctv-raw-frames`)")
            bench_plot = gr.Plot(label="Throughput Comparison: Embedded AI vs Served AI")
            bench_table = gr.Dataframe(label="SE363 Serving Architecture Trade-off Metrics")
            lag_btn.click(
                _load_kafka_lag_and_benchmark,
                outputs=[lag_table, bench_table, bench_plot, test_metrics_df, eval_plot_img],
            )
            run_bench_btn.click(
                _run_live_se363_benchmark,
                outputs=[lag_table, bench_table, bench_plot, test_metrics_df, eval_plot_img],
            )

    return demo


def launch_dashboard(share: bool = True, server_port: int = 7860) -> None:
    demo = build_dashboard()
    demo.launch(
        share=share,
        server_name="0.0.0.0",
        server_port=server_port,
        inline=True,
        allowed_paths=[str(BASE_DIR), str(DRIVE_DIR), "/content"],
    )


if __name__ == "__main__":
    launch_dashboard(share=True)
