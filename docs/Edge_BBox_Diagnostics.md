# Đối chiếu box CCTV mà không train

Áp dụng cho Edge replay, không phải web upload, Kaggle hoặc RTSP đang chạy.
Dùng cùng một clip development, cùng checkpoint và cùng tracker; không chọn
ngưỡng dựa trên test holdout. Các lệnh dưới đây dành cho PowerShell:

```powershell
$clip = ".\path\dev-clip.mp4"
$weights = ".\path\yolo26s.pt"
$ckpt = ".\path\r2plus1d_crash_verifier.pt"
python -m src.streaming.edge_cctv_ingestion --source $clip --weights $weights --verifier-ckpt $ckpt --dry-run --max-seconds 25 --target-fps 10 --detector-conf 0.25 --frame-trace-jsonl runtime_data/edge-baseline.jsonl
python -m src.streaming.edge_cctv_ingestion --source $clip --weights $weights --verifier-ckpt $ckpt --dry-run --max-seconds 25 --target-fps 10 --detector-conf 0.08 --frame-trace-jsonl runtime_data/edge-weak.jsonl
# Chỉ đổi cadence so với dòng trên. Thay 25 bằng FPS thật của clip nếu khác.
python -m src.streaming.edge_cctv_ingestion --source $clip --weights $weights --verifier-ckpt $ckpt --dry-run --max-seconds 25 --target-fps 25 --detector-conf 0.08 --frame-trace-jsonl runtime_data/edge-dense.jsonl
```

Để thử riêng lọc rung box, lặp lại dòng baseline bằng một trace mới và thêm
`--enable-small-box-motion-filter`. Cờ này chỉ đổi cách đo chuyển động của
box nhỏ; box thô vẫn giữ nguyên. Kiểm cả góc ngoặt/va chạm thật để thấy
lọc nhiễu có che mất tín hiệu hay không.

Dùng các tên JSONL mới mỗi lần chạy (file được ghi nối tiếp). Các mức .25
và .08 là ngưỡng đầu vào **detector**, không phải ngưỡng cảnh báo. Mức .08
phù hợp để thử với ngưỡng bắt cặp yếu .08 trong YAML mặc định; ngưỡng tạo ID
mới .55 không đổi. Baseline ở đây là chế độ đo trên **cùng phiên bản code đã
sửa**, không phải kết quả của commit cũ.

- `sampling_skip`: video đã đọc khung này nhưng bỏ qua trước Edge.
- `motion_gate_skip`: đã vào Edge nhưng chưa gọi detector.
- `kinematic_gate_skip`: chưa gọi verifier; xem danh sách box đã gán ID.
  Không thấy track trong trace chưa chứng minh YOLO không tạo proposal,
  vì đây không phải log raw detections.
- `trained_verifier_unavailable` hoặc `insufficient_video_context`: chưa có
  điểm hợp lệ; tránh diễn giải trường `verifier_score: null` thành 0%.
- `verified_below_threshold`: verifier đã chấm điểm, chưa qua ngưỡng;
  `verified_hit` có thể chưa thành alert vì còn bộ đếm/hysteresis.
- Các box `roi_frame_box` không được tính quỹ đạo: chúng chưa có ID thật.
  Chúng nằm trong trace để đối chiếu ca xe xa mà full-frame tracker bỏ qua.

Dùng 2–3 clip đã biết tình huống (xe nhỏ rung box, xe xuất hiện ngắn, clip
bình thường có xe chạy đều). So thời điểm quan sát được box đầu tiên, track
mất đoạn và các cổng nói trên. Chỉ khi cần mới thử `--disable-motion-gate`
trên cùng clip để xem cổng này có bỏ mất xe không. `processing_ms` đo thời
gian xử lý offline, không phải độ trễ capture-to-alert; tăng FPS cũng thay
đổi số giây mà cửa sổ verifier theo số frame bao phủ. Không đổi FPS production
trước khi kiểm tra thêm trên replay có nhãn và đo độ trễ thật.

Đối với web upload, gửi `analytics.json`, `model_events.csv` và nhãn thật của
các clip: score từ scene scan khác score cặp xe và khác verdict cuối.
