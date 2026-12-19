# Benchmark YOLO/tracker theo xe va chạm

Chạy ở thư mục gốc `TrafficCollisionLab`. Benchmark lấy YOLO26s và checkpoint
R(2+1)D-18 hiện tại. Cấu hình mặc định của Edge và schema Kafka giữ nguyên.
Chi tiết thiết kế: [kế hoạch](Ke_hoach_Sol_YOLO_Tracking_CCTV.md).

## 1. Chuẩn bị dữ liệu và duyệt xe

```powershell
$r = 'runtime_data/actor-bench'
$m = "$r/my-manifest.csv"
python -m scripts.cctv_actor_bench inventory --accident-root "$r/accident-train" --so-tad "$env:USERPROFILE/Desktop/SO-TAD_test" --extra "$env:USERPROFILE/Desktop/CCTV_Extra_Test" --check-near-duplicates --output $m
```

Đặt clip ACCIDENT trong `accident-train/real_videos/` với tên gốc. Lấy dữ liệu
từng file bằng `kaggle datasets download picekl/accident -f <path> -p <folder>`;
chỉ chọn hàng `train` ở cả hai cột trong `samples/metadata-real.csv`. Inventory
đọc FPS, kích thước và nguồn thời gian, giữ nguồn SO-TAD/Extra/ACCIDENT-holdout
ở `reference`. `candidate` cần kiểm tra camera, trùng cảnh, mốc va chạm và
khả năng chồng lấn với dữ liệu CNN đã dùng. Mã dHash chỉ gợi ý trùng; vẫn phải
so video/cảnh trước khi đánh dấu `camera_verified=yes` và đặt `split` thành
`dev`, `validation` hoặc `independent`. Giữ những clip cùng camera trong một
split. Video CCTV bình thường do người vận hành bổ sung dùng loại `normal`,
nguồn `operator_verified_local` sau khi đã kiểm tra; giữ nguyên video liên tục.

```powershell
$weights = 'models/yolo26s.pt'
$clip = 'accident-CnsDyfXdf8s_0_00'
python -m scripts.cctv_actor_bench cache --manifest $m --clip $clip --weights $weights --imgsz 960 --floor 0.03 --device 0 --output "$r/cache"
python -m scripts.cctv_actor_bench review --manifest $m --clip $clip --cache "$r/cache" --output "$r/review"
```

Lặp `--clip` để chọn nhiều clip. Cache lưu detection sau hậu xử lý, trước gán ID,
ở nhịp nguồn. Chạy riêng kích thước 640/960/1280. Không dùng config có
confidence thấp hơn sàn cache; detector chạy thật cần được so lại bằng `parity`.
Cache tái sử dụng theo video, checkpoint, cấu hình và phiên bản Ultralytics.
Để lấy dấu mốc ổn định và số liệu so sánh bên dưới dùng Ultralytics `8.4.220`.

Mỗi thư mục review có `review.mp4`, `frames.csv`, `suggested_actors.csv`,
`actors.csv` và `events.csv`. Xem quanh mốc, sửa loại sự kiện `impact|single`,
`t0_s`, và danh sách ID thật cách nhau bằng dấu cách trong `actor_ids`. Dùng tọa
độ pixel gốc và ID nhãn ổn định (`A`, `B`…). Copy các box gợi ý đúng sang
`actors.csv`, tự thêm xe YOLO bỏ qua, đánh dấu xe dễ nhầm là `distractor`.
Với che khuất/thất lạc, chọn `occluded|out_of_view|uncertain` và để box trống.
Chỉ đặt `reviewed=yes` cho những hàng đã kiểm tra. Ghép CSV từ các clip thành
hai file cho cả tập; giữ một dòng tiêu đề mỗi file. Các box đề xuất bỏ ngỏ
không được tính là nhãn.

```powershell
$actors = "$r/labels/actors.csv"
$events = "$r/labels/events.csv"
python -m scripts.cctv_actor_bench validate --manifest $m --actors $actors --events $events
```

## 2. Tách hiệu quả lấy mẫu, detector và tracker

- Giữ top-level Edge baseline với `edge --variant baseline`. Các variant
  `fps10`, `fps15`, `fps20`, `native-raw` tắt gate/zoom và dùng cửa sổ CNN quá
  khứ 1,4 giây để so cadence trực tiếp. `native` và `native-weak` giữ gate/zoom
  rồi đổi confidence. Dùng `time-control` để đối chiếu `merge-roi`, `adaptive`,
  `zoom-off`, `small-box-filter` hoặc `bytetrack`. Đối chiếu `img640`, `img1280`,
  `conf15`, `conf05` với `fps10` trên GPU mặc định 960.
- `parity` đối chiếu cache 960 trên BoT-SORT baseline với trace local direct
  (giữ `legacy` stride, motion gate bật); so box bằng IoU và ID theo ánh xạ
  một-một. Chạy kiểm chứng này trước khi dùng sweep để chọn shortlist.
- `sweep` dùng chung detection cho hai tracker, tách thứ tự chọn frame và
  motion gate nếu bật. Crop theo motion được đo trực tiếp bằng `edge`; cache
  chỉ replay các detection full-frame. Quét trên `dev`; dùng `--split validation
  --yaml <ứng-viên>` cho shortlist. Dùng tùy chọn `--conf` để giữ cùng sàn trên
  mọi ứng viên khi so riêng tracker. Khi muốn dùng trực tiếp YAML, chuyển cả
  `detector_conf` (cột trong `summary.csv`), cadence và các tùy chọn verifier.
  `--diagnostic` không xếp hạng, dùng để kiểm tra kỹ thuật và nhãn thưa.

```powershell
python -m scripts.cctv_actor_bench edge --manifest $m --clip $clip --output "$r/direct" --variant baseline --variant fps10 --variant fps15 --variant fps20 --variant native-raw --variant time-control --variant merge-roi
python -m scripts.cctv_actor_bench parity --manifest $m --clip $clip --cache "$r/cache" --trace "$r/direct/$clip/baseline/trace.jsonl"
python -m scripts.cctv_actor_bench sweep --manifest $m --clip $clip --actors $actors --events $events --cache "$r/cache" --fps 15 --count 40 --output "$r/sweep15"
```

So trên tập phát triển nhiều camera, báo số mẫu và lỗi từng tầng. Đối chiếu
ID switch/fragmentation với khả năng chọn đúng xe trước CNN, tránh lấy điểm
CNN hoặc số cảnh báo làm thước đo YOLO. `score` chấm cả cảnh báo sai xe đúng
giờ, bỏ sót, ±0,5/±1 giây và báo sai theo giờ video âm đã chạy. Với ca có
nhãn thưa, kết quả phải ghi rõ độ phủ frame; chưa có box đã duyệt thì không
tính là phát hiện đúng. Có thể chồng nhãn đã duyệt lên trace trực tiếp bằng
`review --edge-trace "$r/direct" --variant <name> --actors $actors --events $events`.

```powershell
$candidate = "$r/sweep15/bytetrack-001.yaml" # ví dụ đường dẫn, không phải cấu hình khuyến nghị
python -m scripts.cctv_actor_bench edge --manifest $m --clip $clip --output "$r/paced" --paced --extra --tracker-yaml $candidate --timestamp-sampling --target-fps 15 --detector-conf 0.05 --verifier-window-s 1.4
python -m scripts.cctv_actor_bench score --manifest $m --clip $clip --actors $actors --events $events --edge-trace "$r/paced" --variant custom --output "$r/scored.jsonl"
```

Chỉ giữ một config đã khóa khi chạy `independent` (`--locked`). Trace
`incident_emitted` là bản ghi bổ sung: khi phân tích frame chỉ dùng các hàng
có `frame_idx`. `processing_ms` đo trên máy Edge; replay có pacing thêm độ trễ
so với lịch phát. Sau khởi tạo model, kiểm tra backlog có tăng theo thời gian
không. Số nhớ GPU là đỉnh tensor allocator PyTorch, không phải VRAM toàn hệ
thống. Dry-run không đo Kafka ACK hay thời gian cập nhật PostgreSQL.

## Kết quả pilot

Máy: RTX 4060 Laptop 8 GB, YOLO26s và verifier checkpoint tại `models/`.

- Đã tải 20 clip ACCIDENT từ 17 nhóm video gốc sơ bộ; inventory còn có 71 clip
  tham chiếu. Nhóm video sơ bộ chưa phải danh tính camera đã xác minh.
- Đã dựng cache/overlay và gán nhãn thưa trên ba ca: `9fKAb-gGLRM_1_00`
  (một xe tải đâm cầu), `CnsDyfXdf8s_0_00`, `9DRFJxKHc6g_4_00` (hai xe).
  Có 56 hàng actor/distractor được kiểm tra trực quan ở một số frame quanh
  va chạm. Đây là pilot, chưa phải bộ ground truth đủ frame/camera.
- Đã chạy **42 lượt Edge replay** (14 cấu hình × 3 clip tham chiếu) và tạo
  gói duyệt cho 25 clip. Clip âm UCSD 5,2 giây không có cảnh báo ở cả 14
  cấu hình; thời lượng này quá ngắn để ước lượng báo giả/giờ.
- Ở 15 FPS, quét **82 cấu hình** trên ba ca. Hai YAML baseline với YOLO
  `0.25` đưa đúng xe qua gate ở **1/3** ca; **15/82** cấu hình đạt **2/3**;
  không cấu hình nào đạt **3/3**. Đây là kết quả **trước CNN**, trên tập
  diagnosis đã dùng để xem mẫu. Không khóa YAML từ kết quả này.
- Chấm luồng Edge đầy đủ trên ba ca đó: cả baseline, lấy mẫu theo timestamp
  với cửa sổ 1,4 s và biến thể hợp nhất ROI đều đạt **1/3** cảnh báo đúng xe
  đúng giờ (±0,5 s). Cả ba đều bỏ sót ca chồng xe `9DRFJxKHc6g_4_00`.
- Trên `c_fIpDR79Wo_00`, đối chiếu 210 frame giữa cache và direct baseline:
  không thấy lệch lịch, box đầu vào/đầu ra hoặc cặp được chọn. Edge baseline
  vẫn báo 6,06 s so với mốc 6,172833 s; loại va chạm vẫn lệch `head-on`
  so với nhãn `t-bone`.
- Replay có pacing trên chính clip này: baseline có 15 lượt YOLO, biến thể
  nhịp gốc với `conf=0.08` có 38 lượt, cả hai báo một sự kiện. Độ trễ cuối
  clip so với lịch phát là khoảng 2,69 s và 4,93 s, gồm cả khởi tạo model.
  Đây là số đo kiểm tra ngắn có bật trace, chưa phải throughput hay SLA live.
- Ở SO-TAD `7.mp4`, crop kiểm tra cho thấy nhiều đề xuất yếu và chồng lấn
  trong nhóm xe xa, trong khi một xe có box rõ hơn. Replay cũ 25 FPS / `0.08`
  cảnh báo 0,92 s sai vùng. Replay 25 FPS với cửa sổ theo giây cho ba lượt
  chấm CNN và không báo; ca thật vẫn chưa được phát hiện. Cache và direct
  baseline cũng khớp trên 79 frame của clip này.
- Edge đọc HLS qua HTTP cục bộ bằng HLS VOD phát có pacing: 106 frame được
  lấy mẫu, 22 lượt YOLO, một incident dry-run. Chưa xác nhận camera RTSP/HLS
  liên tục, multi-camera, Kafka/Spark/PostgreSQL/Ollama end-to-end.

Kết luận pilot: **giữ mặc định**. Cần duyệt hết quỹ đạo ở các camera mới và
có đủ giờ âm để đo báo giả/giờ trước khi thay cấu hình. Raw trace, YAML,
cache, CSV kết quả và video review ở `runtime_data/actor-bench/` (local).
