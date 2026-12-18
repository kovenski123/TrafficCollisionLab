"""Streamlit SOC Dashboard (port 8501) for Real-Time CCTV Incident Monitoring & Reporting."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

from src.streaming.postgres_store import IncidentStore
from src.streaming.schemas import HDFS_WEBHDFS_URL, OLLAMA_URL, POSTGRES_DSN


def _probe_http(url: str, timeout: float = 2.0) -> str:
    if not url:
        return "Chưa cấu hình"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return f"OK (HTTP {getattr(resp, 'status', 200)})"
    except Exception as exc:
        return f"Offline ({type(exc).__name__})"


def _parse_json_field(raw: Any, default: Any) -> Any:
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(str(raw or ""))
    except Exception:
        return default


def render_app() -> None:
    import pandas as pd  # type: ignore
    import streamlit as st  # type: ignore

    st.set_page_config(
        page_title="CCTV Incident Streaming SOC (SE363)",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    dsn = os.environ.get("POSTGRES_DSN", POSTGRES_DSN)
    store = IncidentStore(dsn=dsn)
    try:
        store.ensure_schema()
        db_status = "OK"
    except Exception as exc:
        db_status = f"Lỗi kết nối DB: {exc}"

    st.title("Trung tâm Giám sát Va chạm CCTV Thời gian thực (SE363)")
    st.caption(
        "Edge CCTV Ingestion (RTSP/Motion Gate/YOLO+BoT-SORT/R(2+1)D-18) → Kafka `incidents.facts` "
        "→ Spark Structured Streaming (Embedded AI + Ollama VLM Validator) → PostgreSQL / HDFS / Airflow"
    )

    tab_incidents, tab_stats, tab_sys = st.tabs(["Sự cố & báo cáo", "Thống kê", "Hệ thống"])

    with tab_incidents:
        if db_status != "OK":
            st.error(db_status)
        else:
            all_reports = store.list_reports(limit=200)
            cams = ["ALL"] + sorted({str(r.get("camera_id") or "") for r in all_reports if r.get("camera_id")})
            c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
            cam_filter = c1.selectbox("Camera", cams, index=0)
            sev_filter = c2.selectbox("Mức độ", ["ALL", "nặng", "trung bình", "nhẹ"], index=0)
            review_only = c3.checkbox("Chỉ hiện sự cố cần xác minh", value=False)
            if c4.button("Làm mới"):
                st.rerun()

            reports = store.list_reports(
                limit=100,
                camera_id=cam_filter,
                severity=sev_filter,
                needs_review_only=review_only,
            )

            if not reports:
                st.info("Chưa có sự cố CCTV nào trong PostgreSQL. Hãy chạy Edge CCTV Ingestion hoặc Airflow DAG `incident_replay`.")
            else:
                left, right = st.columns([1.15, 1.0], gap="large")
                ids = [str(r["incident_id"]) for r in reports]
                with right:
                    st.subheader("Dòng sự cố trực tiếp")
                    selected_id = st.selectbox("Chọn mã sự cố để xem chi tiết", ids, index=0)
                    table_rows = []
                    for r in reports:
                        reasons = _parse_json_field(r.get("review_reasons_json"), [])
                        table_rows.append(
                            {
                                "Thời điểm": str(r.get("event_ts") or "")[:19].replace("T", " "),
                                "Mã sự cố": r.get("incident_id"),
                                "Camera": r.get("camera_id"),
                                "Mức độ": r.get("severity"),
                                "Xác minh": f"⚠ {len(reasons)}" if reasons else "OK",
                                "VLM": "xong" if r.get("stage") == "final" else "đang xử lý",
                                "Kiểu va chạm": r.get("collision_type_vi") or r.get("collision_type"),
                            }
                        )
                    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

                selected = next((r for r in reports if str(r["incident_id"]) == selected_id), reports[0])
                with left:
                    vlm_src = str(selected.get("vlm_source") or "pending")
                    src_badge = "VLM viết" if vlm_src.startswith("vlm") else ("Đang chờ VLM" if vlm_src == "pending" else f"Mẫu câu dự phòng ({vlm_src})")
                    st.subheader(f"{selected['incident_id']}  ·  [{selected.get('severity', 'trung bình')}]  ·  {src_badge}")
                    st.caption(
                        f"CCTV cố định · {selected.get('location_name') or selected.get('camera_id')} "
                        f"· {selected.get('collision_type_vi') or selected.get('collision_type')}"
                    )

                    ev = _parse_json_field(selected.get("evidence_frames_json"), {})
                    img_cols = st.columns(4)
                    frame_specs = [
                        ("pre_m1s", "-1 s · trước va chạm"),
                        ("impact_0s", "0 s · điểm va chạm"),
                        ("post_p1s", "+1 s · sau va chạm"),
                        ("roi_crop", "Crop phóng to ROI"),
                    ]
                    for col, (key, cap) in zip(img_cols, frame_specs):
                        p = ev.get(key)
                        if p and Path(str(p)).is_file():
                            col.image(str(p), caption=cap, use_container_width=True)
                        else:
                            col.caption(f"{cap}\n(chưa có ảnh)")

                    st.markdown("#### Mô tả hiện trường (Fact-First + Validator)")
                    desc = str(selected.get("vlm_description") or "")
                    if desc:
                        st.write(desc)
                    else:
                        st.info("Cảnh báo tức thì đã ghi nhận; đang chờ Ollama VLM sinh mô tả đầy đủ ở luồng nền...")

                    recs: List[str] = _parse_json_field(selected.get("action_recommendations_json"), [])
                    if recs:
                        st.markdown("#### Gợi ý xử lý (theo luật, không do VLM viết)")
                        for rec in recs:
                            st.markdown(f"- {rec}")

                    reasons = _parse_json_field(selected.get("review_reasons_json"), [])
                    if reasons:
                        st.warning("Cờ cần người trực xác minh: " + " | ".join(str(x) for x in reasons))

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Phương tiện", str(selected.get("involved_vehicles") or "N/A"))
                    m2.metric("Điểm 3D CNN", f"{float(selected.get('stage2_prob') or 0.0) * 100:.1f}%")
                    m3.metric("Tỷ lệ ROI CCTV", f"{float(selected.get('roi_area_ratio') or 0.0) * 100:.2f}%")
                    m4.metric(
                        "Độ trễ (Cảnh báo / Đầy đủ)",
                        f"{float(selected.get('alert_latency_ms') or 0.0) / 1000.0:.2f}s / "
                        f"{float(selected.get('final_latency_ms') or 0.0) / 1000.0:.1f}s",
                    )

    with tab_stats:
        if db_status != "OK":
            st.error(db_status)
        else:
            st.subheader("Thống kê cửa sổ 5 phút (Spark Structured Streaming + Watermark 10 phút)")
            w_rows = store.list_window_stats(limit=200)
            if w_rows:
                wdf = pd.DataFrame(w_rows)
                st.dataframe(wdf, use_container_width=True, hide_index=True)
                st.bar_chart(wdf.set_index("window_start")[["incident_count", "severe_count", "review_count"]])
            else:
                st.info("Chưa có dữ liệu `window_stats`.")

            reps = store.list_reports(limit=500)
            if reps:
                rdf = pd.DataFrame(reps)
                c_a, c_b = st.columns(2)
                c_a.markdown("#### Phân bố kiểu va chạm")
                c_a.bar_chart(rdf["collision_type"].value_counts())
                c_b.markdown("#### Phân bố mức độ")
                c_b.bar_chart(rdf["severity"].value_counts())

    with tab_sys:
        st.subheader("Giám sát hạ tầng & Độ trễ 2 giai đoạn")
        if db_status == "OK":
            lat = store.compute_latency_summary()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tổng báo cáo", str(lat["total_reports"]))
            k2.metric("Cảnh báo p50 / p95", f"{lat['alert_p50_ms'] / 1000:.2f}s / {lat['alert_p95_ms'] / 1000:.2f}s")
            k3.metric("Báo cáo đầy đủ p50 / p95", f"{lat['final_p50_ms'] / 1000:.1f}s / {lat['final_p95_ms'] / 1000:.1f}s")
            k4.metric("VLM / Mẫu câu / Chờ", f"{lat['vlm_count']} / {lat['template_count']} / {lat['pending_count']}")

            st.markdown("#### Nhật ký Micro-batch & Airflow (`batch_log`)")
            blogs = store.list_batch_logs(limit=50)
            if blogs:
                st.dataframe(pd.DataFrame(blogs), use_container_width=True, hide_index=True)

        st.markdown("#### Kiểm tra kết nối dịch vụ")
        h1, h2, h3, h4 = st.columns(4)
        h1.info(f"**PostgreSQL:** {db_status}")
        h2.info(f"**Ollama VLM:** {_probe_http(OLLAMA_URL.rstrip('/') + '/api/tags')}")
        h3.info(f"**HDFS WebHDFS:** {_probe_http(HDFS_WEBHDFS_URL.rstrip('/') + '/webhdfs/v1/?op=LISTSTATUS') if HDFS_WEBHDFS_URL else 'Chưa bật (--profile hadoop)'}")
        h4.info(f"**Airflow:** {_probe_http(os.environ.get('AIRFLOW_URL', 'http://airflow:8080/health'))}")


if __name__ == "__main__":
    render_app()
