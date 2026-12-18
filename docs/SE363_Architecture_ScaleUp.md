# Tài liệu Kiến trúc & Scale-Up Đồ án SE363 (2026)
**Đề tài:** Hệ thống Big Data Phát hiện, Xác thực và Mô tả Tai nạn Giao thông Thời gian thực từ Luồng Camera Giám sát Nhà nước  
**Môn học:** SE363 – Phát triển ứng dụng trên nền tảng dữ liệu lớn (Khoa CNPM – UIT)

---

## 1. Ánh xạ 1-1 với Kiến trúc Tham chiếu SE363 (`SE363_arch.png`)

| Thành phần chuẩn SE363 | Triển khai thực tế trong đồ án | File mã nguồn |
| :--- | :--- | :--- |
| **Streaming Data Sources** | Tối đa 2 luồng Caltrans `.m3u8` + 2 video replay TADBench (tai nạn và bình thường) | `src/kafka_producer.py` |
| **Offline Pipeline** | Tải dataset CCTV → Stratified Split → Fine-tune 3D CNN `R(2+1)D-18` (BF16) → Đánh giá Spark MLlib `MulticlassClassificationEvaluator` + Ablation Study | `notebooks/01_ColabPro_Train_CrashVerifier.ipynb`, `src/crash_verifier.py` |
| **Message Broker (Kafka)** | Apache Kafka 3.8.0 (KRaft mode) với 3 topic phân vùng (`cctv-raw-frames`, `traffic-telemetry`, `accident-alerts`) + Giám sát **Kafka Consumer Lag** | `src/kafka_setup.py`, `src/kafka_lag_monitor.py` |
| **Spark Structured Streaming** | PySpark 3.5.3 (`spark-sql-kafka-0-10`) xử lý Watermarking 30s + Sliding Window 60s/15s + Arrow Vectorized `@pandas_udf` | `src/spark_analytics_job.py`, `src/spark_embedded_vs_served.py` |
| **Modern AI Workload (3 Tầng)** | **Stage 1:** `YOLO26s + ByteTrack` + Kinematic Anomaly Filter → **Stage 2:** 3D CNN `R(2+1)D-18` xác thực va chạm (tiết kiệm ~85% GPU) → **Stage 3:** **BLIP VLM** sinh mô tả hiện trường & tìm kiếm bằng ngôn ngữ tự nhiên | `src/hybrid_ai_consumer.py`, `src/kinematics_tracker.py`, `src/crash_verifier.py`, `src/vlm_narrator.py` |
| **AI Deployment Patterns** | Hỗ trợ & Benchmark thực nghiệm so sánh **Embedded AI** (Spark `@pandas_udf` với `worker.reuse=true`) vs **Served AI** (`FastAPI` `/v1/verify_clip`) vs **Decoupled AI** (Kafka GPU Consumer) | `src/served_ai_api.py`, `src/spark_embedded_vs_served.py` |
| **Airflow Orchestration** | DAG hàng ngày: Compact Bronze → Silver Parquet → Mine Hard Examples (`0.40 ≤ P ≤ 0.65`) → Retrain Gate → Hot-reload Served AI | `dags/se363_traffic_lakehouse_dag.py` |
| **Storage / Data Lake** | Apache Parquet Data Lake (Raw Telemetry, Windowed KPIs, Alerts) + DuckDB OLAP + Kho bằng chứng Snapshot & Clip H.264 8 giây | `src/config.py`, `src/ring_buffer.py` |
| **AI-Powered Software** | Dark Smart-City SOC Dashboard (5 Tab: Live 4-CCTV Grid, Evidence Vault + BLIP Natural-Language Search, Spark/DuckDB Analytics, Live DOT `.m3u8` Scanner, SE363 Benchmark & Kafka Lag) | `src/dashboard_app.py` |
| **Containerization** | Docker Compose đầy đủ 6 dịch vụ cho triển khai cụm thực tế | `docker-compose.yml` |

---

## 2. Trả lời 3 Câu hỏi Duyệt Đề tài (Slide 6 – SE363 Project Guidance)

1. **Bài toán này có cần Big Data platform khi triển khai thật không?**
   * **Có (3V rõ rệt):**
     * **Volume & Velocity:** 1 thành phố như TP.HCM có ~1.000–5.000 camera giao thông. Ở mức 10 FPS × 40 KB JPEG/frame × 5.000 camera = **~2 GB/giây (~172 TB/ngày)** dữ liệu ảnh và **50.000 bản ghi telemetry/giây**. Một máy chủ đơn lẻ không thể xử lý nổi mà bắt buộc phải dùng **Kafka partitioning** + **Spark Structured Streaming** phân tán.
     * **Variety:** Kết hợp video đa phương tiện không cấu trúc (CCTV `.m3u8`/RTSP), chuỗi sự kiện JSON bán cấu trúc (quỹ đạo, vận tốc, TTC), dữ liệu bảng có cấu trúc (Parquet Windowed KPIs), và văn bản mô tả từ **BLIP VLM**.
2. **AI module có đủ sâu (không chỉ YOLO đơn thuần) không?**
   * **Có (3 tầng kết hợp):**
     * Không dừng ở phát hiện vật thể (`YOLO26s`), mà kết hợp **Multi-Object Tracking (`ByteTrack`)**, **suy luận động học không-thời gian** (điểm tiếp đất giảm méo phối cảnh 2D CCTV, TTC, gia tốc giật, dấu hiệu ngã xe máy), **mạng 3D CNN `R(2+1)D-18`** xác thực chuỗi 16 frames quanh ROI va chạm (loại bỏ báo động giả do che khuất 2D), và **Vision-Language Model (`BLIP`)** sinh mô tả hiện trường hỗ trợ truy vấn ngôn ngữ tự nhiên.
3. **Kiến trúc có thể scale-up khi triển khai thực tế (từ 4 camera lên 5.000 camera) không?**
   * **Kafka Layer:** Tăng số broker (3–9 nodes) và phân vùng topic `cctv-raw-frames` / `traffic-telemetry` thành `64–256 partitions` keyed theo `camera_id` (đảm bảo thứ tự frame tuyệt đối cho từng camera trong khi xử lý song song hàng nghìn camera).
   * **AI Inference Layer (Event-Triggered + Served AI):** Stage 1 (`YOLO26s`) chạy phân tán tại Edge/Regional GPU nodes; Stage 2 (`R(2+1)D-18`) và Stage 3 (`BLIP VLM`) chỉ kích hoạt khi có sự kiện nghi vấn (~5–15% số frame), triển khai dạng **Served AI** autoscaling trên Kubernetes/Triton tách biệt hoàn toàn với Spark JVM.
   * **Analytics & Lakehouse Layer:** Spark Structured Streaming scale ngang số Executor; Parquet ghi xuống **HDFS / MinIO S3 (Delta Lake / Iceberg)** phân vùng theo `date/district/camera_id`, được **Apache Airflow** nén (compaction) định kỳ và khai thác Hard Examples để tái huấn luyện mô hình liên tục.

---

## 3. So sánh Embedded AI vs. Served AI vs. Decoupled AI (Slide 7)

| Tiêu chí | Embedded AI (`Spark Pandas UDF`) | Served AI (`Spark → FastAPI`) | Decoupled AI (`Kafka GPU Worker`) |
| :--- | :--- | :--- | :--- |
| **Cách hoạt động** | Model nạp trong Python worker của Spark (`worker.reuse=true`) | Spark gửi batch qua HTTP REST tới GPU Service độc lập | Service AI đọc thẳng từ Kafka và ghi kết quả lại Kafka |
| **Độ trễ (Latency)** | Thấp trên batch lớn (không tốn HTTP overhead) | Thêm 2–8 ms mạng HTTP nội bộ | Thấp nhất cho video thời gian thực (<150 ms/frame) |
| **Cách ly lỗi (Fault Isolation)** | Thấp (OOM GPU làm sập Spark Executor) | **Cao** (cập nhật/hot-reload model không dừng Spark) | **Rất cao** (tách biệt hoàn toàn vòng đời AI và Spark) |
| **Phù hợp nhất cho** | Batch inference / đánh giá offline trên DataFrame lớn | Gọi mô hình nặng (`R(2+1)D-18`, `BLIP VLM`) từ nhiều job Spark | Xử lý luồng video 10–30 FPS độ trễ cực thấp (Stage 1) |
