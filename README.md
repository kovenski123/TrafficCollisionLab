# TrafficCollisionLab — Hệ thống Phát hiện Va chạm Giao thông CCTV Thời gian thực (SE363)

Dự án kết hợp **3 khối thống nhất** trong cùng một repository:

1. **Hệ thống CCTV Streaming Thời gian thực (`src/streaming/`, `dags/cctv_incident_pipeline.py`, `docker-compose.yml`):**
   - **Edge / CCTV Ingestion Service** (`src/streaming/edge_cctv_ingestion.py`): đọc luồng **RTSP / HLS (`.m3u8`) / video CCTV** → **Stage 0: Bộ lọc chuyển động nền tĩnh (`CCTVStaticMotionFilter`)** bỏ qua khung hình tĩnh → **Stage 1: `YOLO26s + BoT-SORT`** (`models/botsort_cctv.yaml`, `gmc_method: none`) + **Small-ROI Zoom Pass** cho xe nhỏ `<15%` khung hình + động học `collision_v3` → **Stage 2: `R(2+1)D-18`** (`models/r2plus1d_crash_verifier.pt`) → **Stage 3: Đóng gói `CCTVIncidentFact` JSON + 3 ảnh đã che dải trên/dưới (`-1s`, `0s`, `+1s`, rộng 640px) + ảnh crop phóng to ROI** → đẩy vào **Kafka (`incidents.facts`)**.
   - **Spark Structured Streaming** (`src/streaming/spark_cctv_job.py`): đọc `incidents.facts` chạy song song 3 luồng:
     1. Cửa sổ thời gian sự kiện 5 phút + watermark 10 phút → PostgreSQL `window_stats`.
     2. `foreachBatch`: chạy **Embedded AI** (`src/streaming/embedded_ai.py`) phân mức/gắn cờ xác minh/gợi ý theo luật → ghi tức thì **`stage = 'alert'`** vào PostgreSQL (`ON CONFLICT (incident_id)` chống trùng) → đẩy hàng đợi nền không chặn Spark sang **Served AI Ollama (`qwen3-vl:8b`)** + **Fact-First Validator** (`src/streaming/vlm_validator.py`) → nâng cấp bản ghi lên **`stage = 'final'`**.
     3. Ghi dữ liệu thô **Bronze Parquet** phân vùng theo ngày (`dt=YYYY-MM-DD`) vào HDFS / Data Lake.
   - **Lưu trữ, Điều phối & Giao diện trực:** **PostgreSQL 16** (`reports`, `window_stats`, `batch_log`) + **HDFS Data Lake (Bronze / Silver / Gold)** + **Apache Airflow** (3 DAG: `incident_replay`, `incident_daily_metrics`, `lake_export_daily`) + **Streamlit SOC Dashboard (`:8501`)**.

2. **Local Model Inspection Lab (`app.py`, `analysis.py`, `stream.py`, `src/collision_v3.py`):**
   - Web Flask (`http://127.0.0.1:8765`) & CLI để kiểm thử chi tiết thuật toán nhận diện/theo dõi/xác nhận va chạm trên từng video CCTV cục bộ trước khi đưa lên streaming.

3. **Huấn luyện trên Colab Pro & Notebook tham chiếu (`notebooks/`, các module legacy trong `src/*.py`):**
   - `01_ColabPro_Train_CrashVerifier.ipynb`: huấn luyện & hiệu chuẩn `R(2+1)D-18` trên TADBench + kiểm thử chéo SO-TAD.
   - `02_ColabPro_BigData_Streaming_System.ipynb`: bản demo streaming Colab trước đây (giữ nguyên tương thích toàn bộ test).

---

## Cấu trúc thư mục

```text
TrafficCollisionLab/
├── README.md                          # Tổng quan, hướng dẫn chạy & lộ trình hiện tại
├── AGENTS.md                          # Tài liệu handoff ngắn cho các phiên làm việc tiếp theo
├── docker-compose.yml                 # Cụm 7 thành phần (Kafka, Postgres, Edge CCTV, Spark, Streamlit + profiles airflow/hadoop)
├── Dockerfile.streaming               # Image Python 3.11 cho Edge CCTV & Streamlit
├── requirements-streaming.txt         # Thư viện cho nhánh streaming Docker
│
├── src/
│   ├── streaming/                     # [MỚI - LÕI CCTV STREAMING THỜI GIAN THỰC]
│   │   ├── schemas.py                 # CCTVIncidentFact, mask_privacy_strips, extract_roi_zoom_crop
│   │   ├── edge_cctv_ingestion.py     # Stage 0 Motion Gate -> YOLO+BoT-SORT -> R(2+1)D-18 -> Kafka `incidents.facts`
│   │   ├── embedded_ai.py             # Embedded AI trong Spark (định tuyến nền tĩnh, mức độ, cờ xác minh, gợi ý luật)
│   │   ├── vlm_validator.py           # Bộ kiểm tra VLM (cấm biển số/tốc độ/thương vong/lỗi) + mẫu câu dự phòng
│   │   ├── ollama_vlm_client.py       # Served AI HTTP gọi Ollama Qwen3-VL-8B (retry 1x -> strip -> template)
│   │   ├── init_db.sql                # Schema PostgreSQL: reports, window_stats, batch_log
│   │   ├── postgres_store.py          # IncidentStore (PostgreSQL + SQLite cho unit test, upsert chống trùng)
│   │   ├── lakehouse.py               # WebHDFS client (xử lý 307 redirect) & xuất Silver JSONL
│   │   ├── spark_cctv_job.py          # Spark Structured Streaming (3 query song song + VLMBackgroundQueue)
│   │   ├── batch_lake_stats.py        # Spark Batch tổng hợp Bronze -> Gold daily_stats
│   │   └── streamlit_app.py           # Dashboard trực Streamlit :8501 (3 tab: Sự cố & báo cáo / Thống kê / Hệ thống)
│   │
│   ├── collision_v3.py                # Động học V3 (TrackingSanitizer, DCPA/TCPA, VirtualLane, Post-Impact)
│   ├── kinematics_tracker.py          # Bộ phát hiện bất thường động học Tầng 1 cho CCTV
│   ├── crash_verifier.py              # Bộ xác thực 3D CNN R(2+1)D-18 Tầng 2 + calibration
│   ├── ring_buffer.py                 # Bộ đệm khung hình vòng + hysteresis/cooldown
│   └── config.py, kafka_producer.py, hybrid_ai_consumer.py, spark_analytics_job.py,
│       vlm_narrator.py, served_ai_api.py, dashboard_app.py  # Module Colab/legacy (giữ tương thích test)
│
├── dags/
│   ├── cctv_incident_pipeline.py      # [MỚI] 3 DAG Airflow: incident_replay, incident_daily_metrics, lake_export_daily
│   └── se363_traffic_lakehouse_dag.py # DAG legacy SE363
│
├── models/
│   ├── botsort_cctv.yaml              # [MỚI] Cấu hình BoT-SORT tối ưu cho CCTV nền tĩnh (gmc_method: none)
│   ├── bytetrack_cctv.yaml            # Cấu hình ByteTrack dự phòng
│   ├── yolo26s.pt                     # Detector chính
│   └── r2plus1d_crash_verifier.pt     # Checkpoint 3D CNN Tầng 2 đã huấn luyện
│
├── app.py, analysis.py, stream.py     # Local Flask Lab (:8765) & CLI phân tích video cục bộ
├── docs/
│   ├── CCTV_Streaming_Architecture.md # Tài liệu chi tiết kiến trúc streaming CCTV & đối chiếu bài học
│   ├── Ke_hoach_xac_nhan_va_cham.md   # Kế hoạch tối ưu P0/P1/P2 cho thuật toán xác nhận va chạm
│   └── SE363_Architecture_ScaleUp.md  # Giải trình Scale-up 5.000 camera
└── tests/
    ├── test_cctv_streaming.py         # [MỚI] 9 bộ test end-to-end cho toàn bộ nhánh CCTV streaming
    ├── test_analysis.py               # Test Local Lab & động học V3
    ├── test_pipeline_components.py    # Test thành phần Big Data & notebook Colab
    └── test_temporal.py               # Test mô hình chuỗi thời gian
```

---

## Hướng dẫn chạy nhanh

### Chuẩn bị sau khi clone

Video demo và cấu hình tracker có sẵn trong repository. Checkpoint huấn luyện không đi kèm: đặt bản `R(2+1)D-18` đã huấn luyện bằng [Notebook 01](notebooks/01_ColabPro_Train_CrashVerifier.ipynb) tại `models/r2plus1d_crash_verifier.pt` để chạy bước xác thực va chạm. YOLO tải `yolo26s.pt` khi cần nếu máy có Internet. Các đường dẫn `runs/` và `runtime_data/` trong tài liệu trỏ đến kết quả tạo trên máy chạy.

### 1. Chạy toàn bộ bộ kiểm thử
```powershell
python -m unittest discover -s tests -v
```

### 2. Chạy thử Edge CCTV Ingestion cục bộ trên video thật (không cần Docker/Kafka)
```powershell
python -m src.streaming.edge_cctv_ingestion `
  --source samples/real_videos/c_fIpDR79Wo_00.mp4 `
  --camera-id CAM_CCTV_01 `
  --tracker botsort `
  --max-seconds 15 `
  --dry-run `
  --output-jsonl runtime_data/dry_run_incidents.jsonl
```
Kết quả đầu ra gồm file JSONL theo schema `CCTVIncidentFact` và thư mục ảnh bằng chứng (`pre_m1s.jpg`, `impact_0s.jpg`, `post_p1s.jpg` đã che dải trên/dưới + `roi_crop.jpg` phóng to + `storyboard.jpg`).

### 3. Khởi chạy hệ thống Streaming đầy đủ bằng Docker Compose
- **Chuẩn bị Ollama VLM trên máy chủ GPU** (tùy chọn; nếu chưa cài, hệ thống tự fallback sang mẫu câu tất định sạch hoặc đặt `VLM_MODE=mock`):
  ```powershell
  ollama pull qwen3-vl:8b
  ```
- **Chạy cụm lõi (Kafka + PostgreSQL + Edge CCTV + Spark Streaming + Streamlit `:8501`):**
  ```powershell
  docker compose up -d --build
  ```
- **Bật đầy đủ cả Airflow (`:8080`) và Hadoop HDFS (`:9870`):**
  ```powershell
  docker compose --profile airflow --profile hadoop up -d --build
  ```
- **Kiểm tra cấu hình Compose:**
  ```powershell
  docker compose config --quiet
  ```

### 4. Chạy Web Lab phân tích video cục bộ (Windows)
```powershell
python app.py
# Mở http://127.0.0.1:8765
```

---

## Bài học rút ra từ báo cáo tham khảo & nơi xử lý trong mã nguồn

| Nút thắt đã gặp ở báo cáo trước | Cách giải quyết trong `TrafficCollisionLab` | Mã nguồn |
|---|---|---|
| Chỉ replay offline, chưa có luồng CCTV thật | **Edge/CCTV Ingestion Service** (RTSP/HLS/video + **Stage-0 Motion Gate** bỏ qua cảnh tĩnh, chỉ bật YOLO+BoT-SORT khi có chuyển động) | `src/streaming/edge_cctv_ingestion.py`, `models/botsort_cctv.yaml` |
| Định vị CCTV yếu (`0,23`) vì xe nhỏ `0,1–4,8%` khung | Kết hợp `collision_v3` + `R(2+1)D-18` trên ROI + **Small-ROI Zoom Pass** + ảnh **crop phóng to ROI** gửi VLM | `src/streaming/edge_cctv_ingestion.py`, `src/streaming/schemas.py` |
| VLM tự định vị tụt điểm (`0,34` vs `0,46`) & `22%` sai dữ kiện | **Dữ kiện trước, VLM sau**: che dải trên/dưới (ẩn giờ/logo), gửi ảnh crop ROI, **Validator** cấm biển số/tốc độ/thương vong/lỗi + retry 1 lần + fallback mẫu câu | `src/streaming/vlm_validator.py`, `src/streaming/ollama_vlm_client.py` |
| Bộ định tuyến nhầm CCTV (`243/300`) | **Embedded AI** dùng thêm đặc trưng độ ổn định nền tĩnh (`bg_global_flow_median`) và hỗ trợ `EMBEDDED_AI=0` | `src/streaming/embedded_ai.py` |
| Trùng bản ghi khi phát lại hoặc restart Spark | Khóa `incident_id` tất định + `ON CONFLICT (incident_id) DO UPDATE` không ghi đè báo cáo đã `final` | `src/streaming/postgres_store.py`, `src/streaming/init_db.sql` |

---

## Trạng thái hiện tại & Lộ trình phiên làm việc tiếp theo

- **Đã hoàn thành & kiểm chứng:**
  - Toàn bộ kiến trúc streaming 7 thành phần (`src/streaming/`, `dags/cctv_incident_pipeline.py`, `docker-compose.yml`, `models/botsort_cctv.yaml`).
  - **85/85** bài kiểm thử trong `tests/` đạt.
  - Đã chạy kiểm chứng thật `edge_cctv_ingestion` trên `samples/real_videos/c_fIpDR79Wo_00.mp4` (Stage-0 bỏ qua ~78% khung tĩnh, phát hiện & đóng gói sự cố kèm 3 ảnh che dải + ROI crop).
- **Việc nên làm ở các phiên tiếp theo:**
  1. Cài/chạy Ollama (`qwen3-vl:8b`) trên GPU máy chủ và chạy `docker compose --profile airflow --profile hadoop up -d --build` để đo thực tế độ trễ cảnh báo vs báo cáo đầy đủ.
  2. Chạy 3 thí nghiệm tải cao (1 sự cố/giây), chịu lỗi (restart `spark-streaming` giữa chừng), và dữ liệu đến muộn (quá watermark 10 phút) để điền bảng đánh giá hệ thống.
  3. Triển khai mục **P1** trong [docs/Ke_hoach_xac_nhan_va_cham.md](docs/Ke_hoach_xac_nhan_va_cham.md) (xử lý ca xe bị che khuất/nhỏ như `7.mp4`, `12.mp4`, `50.mp4`, và nhánh tai nạn 1 xe).
  4. Kết nối luồng RTSP/HLS camera giao thông thật vào biến `CCTV_SOURCE` của `edge-cctv-ingestion`.
