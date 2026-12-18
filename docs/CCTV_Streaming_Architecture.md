# Kiến trúc Hệ thống Phát hiện Va chạm CCTV Thời gian thực (SE363)

Tài liệu này mô tả kiến trúc streaming thời gian thực cho **camera cố định (CCTV)** trong `TrafficCollisionLab`, kế thừa điểm mạnh từ hệ thống mẫu **Kafka → Spark → PostgreSQL / HDFS → Airflow → Streamlit** và khắc phục trực tiếp các điểm yếu ghi nhận từ 2 báo cáo tham khảo.

---

## 1. Luồng dữ liệu 7 thành phần

```text
RTSP / HLS (.m3u8) / CCTV Video
        │
        ▼
[1] Edge / CCTV Ingestion Service (src/streaming/edge_cctv_ingestion.py)
    ├── Stage 0: CCTVStaticMotionFilter (MOG2 + frame-diff, bỏ qua khung tĩnh)
    ├── Stage 1: YOLO26s + BoT-SORT (models/botsort_cctv.yaml, gmc_method=none)
    │            + Small-ROI Zoom Pass (xe nhỏ <15% khung hình)
    │            + KinematicAnomalyDetector / collision_v3 (FPS-normalized)
    ├── Stage 2: R(2+1)D-18 3D CNN Verifier (models/r2plus1d_crash_verifier.pt)
    └── Stage 3: Đóng gói JSON CCTVIncidentFact + 3 ảnh che dải trên/dưới (-1s, 0s, +1s)
                 + ảnh crop phóng to ROI (roi_crop.jpg)
        │  JSON (không đẩy raw video frames vào Kafka!)
        ▼
[2] Apache Kafka 3.8 KRaft — topic `incidents.facts` (3 partitions, key=camera_id)
        │
        ▼
[3] Spark Structured Streaming (src/streaming/spark_cctv_job.py)
    ├── Query 1: Cửa sổ 5 phút + Watermark 10 phút → PostgreSQL `window_stats`
    ├── Query 2: foreachBatch:
    │     ├── Embedded AI (src/streaming/embedded_ai.py): định tuyến nền tĩnh,
    │     │   phân mức nặng/trung bình/nhẹ, gắn cờ cần xác minh, gợi ý theo luật
    │     ├── Ghi tức thì `stage='alert'` vào PostgreSQL `reports` (ON CONFLICT)
    │     └── Đưa vào hàng đợi nền (không chặn Spark) → [4] Served AI (Ollama)
    └── Query 3: Ghi dữ liệu thô Bronze Parquet → HDFS / Data Lake
        │
        ▼
[4] Served AI: Ollama + Qwen3-VL-8B (chạy GPU máy chủ, gọi qua HTTP)
    └── Fact-First Prompt + Validator (src/streaming/vlm_validator.py):
        cấm biển số, tốc độ số, thương vong, quy lỗi, mâu thuẫn dashcam/CCTV
        → viết lại 1 lần → lược câu sai → mẫu câu dự phòng tất định
        → nâng cấp bản ghi PostgreSQL lên `stage='final'`
        │
        ▼
[5] PostgreSQL 16 (`reports`, `window_stats`, `batch_log`)
    └── [6] Streamlit SOC Dashboard (:8501 — 3 tab: Sự cố & báo cáo / Thống kê / Hệ thống)
        │
        ▼
[7] Apache Airflow (:8080, 3 DAG) & HDFS Data Lake (:9870 — Bronze / Silver / Gold)
    ├── DAG `incident_replay`        : kích hoạt Edge Ingestion phát sự cố mẫu vào Kafka
    ├── DAG `incident_daily_metrics` : tổng hợp độ trễ p50/p95 & xuất CSV cần xác minh
    └── DAG `lake_export_daily`      : xuất báo cáo hoàn tất → HDFS Silver (WebHDFS)
                                       + Spark Batch `batch_lake_stats.py` → Gold
```

---

## 2. Bài học rút ra từ 2 báo cáo & cách khắc phục trong mã nguồn

| Điểm yếu trong báo cáo tham khảo | Giải pháp đã triển khai trong `TrafficCollisionLab` | File mã nguồn |
|---|---|---|
| Phát lại offline, chưa có luồng CCTV gần thời gian thực | Xây **Edge/CCTV Ingestion Service** hỗ trợ RTSP/HLS/video với **Stage-0 Motion Gate** (bỏ qua cảnh tĩnh), chỉ bật YOLO + BoT-SORT khi có chuyển động | `src/streaming/edge_cctv_ingestion.py`, `models/botsort_cctv.yaml` |
| Định vị CCTV yếu (`0,23`) do xe rất nhỏ (0,1–4,8% khung) | Giữ `collision_v3` + `R(2+1)D-18` trên ROI, thêm **Small-ROI Zoom Pass** khi vùng chuyển động nhỏ `<15%`, xuất ảnh **crop phóng to ROI** gửi VLM | `src/streaming/edge_cctv_ingestion.py`, `src/streaming/schemas.py` |
| Thả toàn khung cho VLM tụt điểm (`0,34` vs `0,46`) & 22% câu sai dữ kiện | **Dữ kiện trước, VLM sau**: không bắt VLM tự định vị; che dải trên/dưới (ẩn giờ in/logo); **Validator** cấm biển số/tốc độ/thương vong/quy lỗi + retry 1 lần + fallback mẫu câu | `src/streaming/vlm_validator.py`, `src/streaming/ollama_vlm_client.py` |
| Bộ định tuyến nhầm CCTV (`243/300`) | Bổ sung đặc trưng độ ổn định nền tĩnh (`bg_global_flow_median`) trong **Embedded AI** (hỗ trợ `EMBEDDED_AI=0` fallback) | `src/streaming/embedded_ai.py` |
| Trùng bản ghi khi phát lại hoặc khởi động lại Spark | Khóa chính `incident_id` tất định + `ON CONFLICT (incident_id) DO UPDATE` không ghi đè báo cáo đã `final` | `src/streaming/postgres_store.py`, `src/streaming/init_db.sql` |

---

## 3. Hướng dẫn chạy nhanh

### A. Kiểm thử Edge CCTV Ingestion cục bộ (không cần Docker/Kafka)
```powershell
python -m src.streaming.edge_cctv_ingestion `
  --source samples/real_videos/c_fIpDR79Wo_00.mp4 `
  --camera-id CAM_CCTV_01 `
  --tracker botsort `
  --max-seconds 15 `
  --dry-run `
  --output-jsonl runtime_data/dry_run_incidents.jsonl
```
Hoặc chạy trực tiếp với luồng RTSP/HLS camera thật:
```powershell
python -m src.streaming.edge_cctv_ingestion `
  --source rtsp://<user>:<pass>@<camera-ip>:554/stream1 `
  --camera-id CAM_CCTV_RTSP `
  --tracker botsort `
  --bootstrap-servers 127.0.0.1:9092 `
  --loop
```

### B. Chuẩn bị Ollama trên máy chủ (GPU RTX 4060 8GB)
```powershell
ollama pull qwen3-vl:8b
```
*(Nếu chưa cài Ollama, hệ thống vẫn chạy bình thường và tự động dùng mẫu câu dự phòng tất định hoặc `VLM_MODE=mock`.)*

### C. Khởi chạy toàn bộ cụm Streaming bằng Docker Compose
- **Cụm lõi (Kafka + PostgreSQL + Edge CCTV + Spark Streaming + Streamlit `:8501`):**
  ```powershell
  docker compose up -d --build
  ```
- **Bật đầy đủ cả Airflow (`:8080`) và Hadoop HDFS (`:9870`):**
  ```powershell
  docker compose --profile airflow --profile hadoop up -d --build
  ```
- Mở Dashboard trực tại: `http://localhost:8501`
- Mở Airflow tại: `http://localhost:8080`
- Mở HDFS NameNode UI tại: `http://localhost:9870`
