# Giao việc cho Sol: bắt đúng xe va chạm trên CCTV thời gian thực

Hãy thực thi kế hoạch này trong `TrafficCollisionLab`. Đọc `AGENTS.md` và
`docs/Edge_BBox_Diagnostics.md` trước. Mốc đối chiếu: `main` tại `58304e6`.
Ưu tiên `src/streaming/edge_cctv_ingestion.py` và `src/kinematics_tracker.py`.
Đây là bài toán camera cố định chạy liên tục RTSP/HLS. Flask upload chỉ hỗ trợ
kiểm tra hình ảnh. Giữ nguyên checkpoint YOLO26s và R(2+1)D-18 trong thí nghiệm.

**Câu hỏi chính:** khi xe thật sự va chạm, YOLO nhìn thấy từng xe trong bao
nhiêu khung hình, tracker có giữ đúng danh tính qua thời điểm đó, và Edge có
chọn chính những xe ấy để cảnh báo kịp thời không? Chọn cấu hình bằng số liệu
trên nhiều camera; báo rõ nếu chưa đủ bằng chứng để thay mặc định.

## 1. Kiểm kê và khóa tập đánh giá

1. Tạo `manifest.csv` gồm `clip_id,source,path,sha256,camera_group,split,
   event_kind,t0_s,t0_source,time_uncertainty_s,impact_roi,actor_label_status,
   fps,width,height,duration_s`. Xác minh FPS, PTS, frame đầu đánh số 0 hay 1,
   thời điểm tiếp xúc đầu tiên và độ dài trước/sau va chạm. Ghi nguồn thời
   gian dự phòng nếu thiếu PTS. Không coi mọi keyframe là lúc tiếp xúc chính xác.
2. Kiểm tra các file nhãn đi kèm trước khi tự gán nhãn. `samples/metadata-real.csv`
   có 2.027 dòng ACCIDENT, thời gian, frame, một vùng sự kiện và hai cột split.
   Thư mục `samples/real_videos` ở máy hiện tại chỉ có một video khớp. Clip
   `c_fIpDR79Wo_00.mp4` là `test` theo `split_in_distribution`, `train` theo
   `split_geo_aware`: chỉ dùng kiểm tra hồi quy. Không chọn cột split theo kết quả.
3. `~/Desktop/SO-TAD_test/manifest.csv` có `accident_keyframe`, không có ID xe.
   Giữ SO-TAD riêng; `7.mp4`, `12.mp4`, `50.mp4` là ca chẩn đoán đã biết.
   `~/Desktop/CCTV_Extra_Test/manifest_accident.csv` có 20 clip gallery thiếu
   `impact_time_s`. Không ghép nhãn theo thứ tự dòng hoặc tên gần giống. Chỉ
   nhận nhãn sau khi đối chiếu nội dung, căn chỉnh thời gian và xác minh split.
4. Dùng **nguồn train được phép**: ưu tiên ACCIDENT real có cả hai split là
   `train` hoặc CCTV train khác có va chạm nhìn thấy. Nếu thiếu, lập danh sách
   clip cần lấy và tìm bản local/cache trước. Có thể lấy mẫu từ
   [ACCIDENT](https://www.kaggle.com/datasets/picekl/accident) nếu có quyền
   truy cập. Loại dashcam, clip trùng/cắt lại bằng hash, khung hình và cảnh nền.
   Không đụng official test TADBench, test của nguồn khác hay các bộ tham chiếu
   đã giữ riêng. Dữ liệu đã xem kết quả không còn là đánh giá độc lập.
5. Mục tiêu pilot: 20 ca có va chạm quan sát được và 20 đoạn âm khó, ít nhất
   5 góc camera nếu có. Bao gồm xe nhỏ/xa, xe nhanh, che khuất, va chạm ngang,
   một xe tự ngã/đâm vật cố định; âm khó gồm dừng đèn đỏ, kẹt xe, vượt sát,
   khuất sau xe lớn. Gắn `aftermath_only` và `uncertain` riêng. Bổ sung video
   bình thường liên tục để đo báo giả/giờ. Báo số giờ thật, không nhân bản clip.
6. Chia theo camera/cảnh và video gốc **trước khi chỉnh ngưỡng**: phát triển,
   validation và tập độc lập chưa xem. Nếu ít camera, dùng leave-one-camera-out
   trên tập phát triển, dành camera mới cho lần xác nhận cuối. Kiểm tra chồng
   lấn với dữ liệu CNN đã train nếu có manifest. Thiếu mẫu thì báo pilot.

## 2. Dùng mốc tai nạn để giảm công gán nhãn

- Trích `[t0−2 s, t0+2 s]`, cắt theo biên thật và ghi phần thiếu. Dùng ROI
  sự kiện để tìm xe cho người duyệt. Vẽ hộp cho từng xe ngay trước lúc chạm,
  lúc chạm và khi tách ra. Lấy mẫu mỗi 0,2 s ở hai đầu; trong `t0 ± 0,5 s`
  duyệt từng frame nguồn, nhất là khi xe đổi hướng hoặc khuất nhau.
- Tạo nhãn gợi ý bằng detector/tracker và nội suy giữa các mốc rõ. Xuất video
  phóng to có số frame, thời gian, ID gợi ý cùng ảnh toàn cảnh để sửa. Duyệt
  cả xe bị YOLO bỏ sót và xe dễ nhầm bên cạnh. Không dùng đầu ra tự động của
  tracker đang chấm làm đáp án. Khóa phiên bản nhãn sau duyệt.
- `actors.csv`: `clip_id,event_id,frame_idx,pts_s,actor_id,role,class,
  x1,y1,x2,y2,visibility,reviewed`. Tọa độ pixel ảnh gốc. ID nhãn ổn định
  trong clip, độc lập số ID tracker. `role=involved|distractor`; phân biệt
  `visible|partial|occluded|out_of_view|uncertain`. Không ép vẽ hộp khi khuất
  hoàn toàn. `events.csv`: lưu `event_id,t0_s,kind,actor_ids,impact_roi`
  kèm `clip_id`. Một xe có một ID; nhiều xe ghi từng cặp tiếp xúc nếu xác định được.
- Nếu chưa có nhãn đã duyệt, vẫn triển khai công cụ, xuất gói cần duyệt, chạy
  kiểm tra kỹ thuật và đo tốc độ. Liệt kê chính xác clip/frame cần người xác nhận.
  Để trống chỉ số cần nhãn; không suy ngược danh tính từ timestamp hay điểm CNN.

**Chỉ bộ tạo nhãn và bộ chấm được đọc t0, ROI thật và actor_id.** Replay từ
đầu clip, không reset tại t0, không chỉ chạy YOLO gần tai nạn, không dùng
frame tương lai để quyết định tăng FPS, chọn crop, ghép ID hoặc kích hoạt CNN.

## 3. Tách detector, tracker và chọn cặp

Tạo CLI thí nghiệm dưới `scripts/` và công cụ dùng lại dưới `src/streaming/`.
Mọi thay đổi hành vi Edge phải bật riêng. Ghi cấu hình, phiên bản Ultralytics,
hash model, seed, phần cứng và mã nguồn cho mỗi lần chạy; hỗ trợ chạy tiếp.

1. Tái hiện baseline Edge nguyên bản. Ghi theo frame: chỉ số, PTS, lý do bỏ
   frame, motion ROI, thời gian xử lý, box YOLO **sau hậu xử lý nhưng trước
   tracker** gồm cả box chưa có ID, nguồn full/crop, class, confidence, box và
   ID sau tracking, cặp ứng viên/được chọn, lý do loại, ROI CNN, thời gian đầu
   và cuối cửa sổ CNN, điểm, cooldown, lúc xếp hàng và lúc phát sự kiện.
   Trace hiện tại lấy `model.track()` rồi chỉ giữ full-frame có ID nên chưa
   đủ để phân biệt mất detection và mất liên kết.
2. Cache detection ở FPS gốc theo từng clip, kích thước ảnh và cấu hình crop,
   dùng sàn confidence thấp, ví dụ `0.03`. Lưu cả frame rỗng. Giữ đồng nhất
   lớp, hậu xử lý, `max_det`, thiết bị và độ chính xác số. Kiểm tra lọc từ
   cache khớp chạy trực tiếp trên một mẫu; nếu khác, cache riêng từng cấu hình.
   Với motion gate, tính lại theo đúng chuỗi frame mà từng lịch lấy mẫu nhìn thấy.
3. Đưa **cùng chuỗi detection** vào ByteTrack và BoT-SORT, reset trạng thái
   giữa clip/camera/cấu hình. So khớp replay cache với Edge trực tiếp ở baseline
   theo quỹ đạo và cặp, không so số ID tuyệt đối. Nếu lệch, giải thích trước
   khi sweep. Đo tốc độ thật bằng inference trực tiếp, không dùng cache.
4. Mỗi ca sai phải có điểm lỗi đầu tiên: bỏ frame → motion gate → thiếu box
   → mất/đổi/gộp ID → sai cặp/ROI → thiếu ngữ cảnh → CNN → cooldown/phát tin.
   Xuất overlay GT/detection/track/cặp cạnh nhau cho ca cải thiện và ca kém đi.

## 4. Thử nghiệm có đối chứng

| Vòng | Thay đổi | Cố định và đo |
|---|---|---|
| A | Baseline thật: `target_fps=10`, `conf=0.25`, BoT-SORT, gate và zoom mặc định | `imgsz=960` trên CUDA, `640` CPU; crop hiện dùng `640/0.22`. Ghi FPS decode, lấy mẫu, YOLO và cập nhật tracker riêng. |
| B | Lịch thời gian `10, 15, 20, native` FPS, giới hạn theo nguồn; thêm native với `0.25` và `0.08` | So với lịch cũ và 10 FPS thực. Đầu tiên khóa `conf=0.25`, ảnh, tracker; chạy đối chứng tắt gate/zoom để tách tác động. Không tạo frame giả. |
| C | `imgsz=640,960,1280`; `conf=0.25,0.15,0.08,0.05` | Chọn 1–2 lịch tốt từ B. Đo riêng theo kích thước xe, độ che khuất, tốc độ dịch chuyển theo bề rộng box/giây và chi phí GPU. |
| D | Cùng cache, so hai tracker và quét ngưỡng bên dưới | Cố định lịch, detector, gate, ROI. Sau đó kiểm tra lại các tổ hợp đứng đầu ở lịch khác. |
| E | Bật/tắt riêng motion gate, zoom hiện tại, zoom hợp nhất trước tracking, lọc rung box; thử FPS thích ứng | Đo phần lợi/hại của từng thay đổi. Chỉ tăng nhịp từ chuyển động/xe nhỏ/tiếp cận quan sát được, có nhịp dò nền và thời gian giữ. |
| F | Chạy lại toàn bộ Edge, sau đó replay có pacing và RTSP/HLS nếu có | So sánh baseline và cấu hình đã khóa trên cùng nguồn, cùng số camera. |

**Ba bẫy cần kiểm tra:**

- `round(src_fps / target_fps)` khiến nguồn 25 FPS đặt 10 chạy thành 12,5;
  đặt 20 có thể thành 25. Thử bộ lấy mẫu theo mốc thời gian tích lũy, giữ
  baseline cũ. Ghi khoảng cách giữa các lần cập nhật và frame rơi.
- Edge đang lấy `num_frames` gần nhất. Nếu lấy 16 frame, khoảng từ frame đầu
  đến cuối là 1,2 s ở 12,5 FPS nhưng chỉ 0,6 s ở 25 FPS. Khi so end-to-end,
  thêm đối chứng lấy cùng số ảnh trải đều trên một cửa sổ quá khứ cố định
  theo quy ước checkpoint. Ghi thiếu lịch sử, không lấp bằng frame tương lai.
  Kiểm tra cả lịch sử quỹ đạo, tiêu chí theo số frame và cooldown theo giây.
- Zoom hiện chỉ xét `motion_rois[:1]`; box `roi_frame_box` chưa có ID nên
  không dùng suy vận tốc. Thử map về tọa độ gốc, loại trùng có kiểm tra hai xe
  sát nhau rồi cập nhật tracker **một lần/frame**. Không cấp ID theo thứ tự box.
  Đo riêng tỷ lệ ROI tự chọn chứa xe thật. Không cắt theo ROI nhãn khi chạy.

### Quét ByteTrack và BoT-SORT

Đọc `models/{bytetrack,botsort}_cctv.yaml` và phiên bản thư viện thực tế.
Mặc định Edge là **BoT-SORT**; cả hai YAML có `high=0.45`, `low=0.08`,
`new=0.55`, `match=0.85`, `buffer=45`, `fuse_score=true`. Giữ
`gmc_method: none` và `with_reid: false` cho BoT-SORT ở vòng đầu.

- Với YOLO `conf=0.25`, tracker không nhận được box `0.08–0.25` bị lọc trước.
  Đo phân bố confidence của xe thật và xe dễ nhầm trước, trong, sau va chạm.
  Tách lỗi **không khởi tạo được ID** và **không giữ được ID đã có**.
- Miền thử ban đầu, không phải ngưỡng triển khai: `low ∈ {0.05,0.08,0.12}`,
  `high ∈ {0.30,0.45,0.60}`, `new ∈ {0.35,0.45,0.55,0.65}`,
  `match ∈ {0.70,0.80,0.85,0.90}`; thử giữ track mất dấu `0.5,1,2 s`
  cùng baseline 45 bước. Kiểm tra cách thư viện tính `match_thresh` theo
  chi phí ghép; không diễn giải thành IoU tối thiểu.
- Giữ baseline nguyên trạng. Khi khảo sát low, dùng `detector_conf ≤ low < high ≤ new`.
  Quy đổi giây sang bước theo nhịp update thực, báo thời gian mất dấu thực khi
  gate bỏ frame. Lấy mẫu 30–50 tổ hợp/tracker có seed trên tập phát triển,
  tinh chỉnh quanh nhóm tốt, chỉ mang danh sách ngắn sang validation. Không
  dò ngưỡng bằng các clip test. Lưu YAML ứng viên riêng.

## 5. Cách chấm và điều kiện chọn cấu hình

Ghép một-một box dự đoán với box đã duyệt trong từng frame bằng tối ưu IoU,
dùng IoU ≥ 0,5 làm chuẩn; báo thêm 0,3 cho xe rất nhỏ. Ghi nhầm lớp riêng.
Liên kết ID dự đoán với actor bằng lịch sử ghép trong cửa sổ; không đổi tên
ID theo từng frame để che ID switch. Chỉ chấm phần đã gán nhãn. Không tính
mọi xe ngoài vùng được duyệt là false positive.

| Tầng | Chỉ số phải có |
|---|---|
| Lấy mẫu | Tỷ lệ frame có xe thật được chọn, bị gate chặn và tới YOLO; số cơ hội thấy đủ xe trong `t0 ± 0,5 s`. |
| YOLO | Recall từng xe trên frame được chạy và nhìn thấy; tỷ lệ frame thấy đủ các xe cùng lúc; tỷ lệ sự kiện có đủ xe ít nhất một lần. Chia theo nhóm kích thước, báo cả số mẫu. |
| Tracking | Tỷ lệ thời gian thấy xe có ID đúng, độ dài khoảng mất dấu lớn nhất, ID switch, đứt đoạn, gộp nhầm, giữ ID trước/sau che khuất. Chỉ báo IDF1 toàn cảnh nếu có nhãn đủ. |
| Chọn xe | Recall cặp ứng viên và cặp được chọn trước CNN. So tập actor không xét thứ tự, yêu cầu hai ID riêng; đo ca một xe độc lập. |
| Sự kiện | Chỉ số chính: số sự kiện có cảnh báo đúng actor và `abs(t_pred−t0) ≤ 0,5 s` / tổng sự kiện đủ nhãn, kể cả ca không trigger. Báo thêm ±1 s, precision, sai số thời gian, ROI và loại va chạm riêng. |
| Vận hành | Cảnh báo sai/giờ trên video âm, cảnh báo trùng, p50/p95 xử lý và độ trễ đến queue, publish, PostgreSQL alert/final nếu có. Đo VRAM, FPS bền vững, frame rơi, độ dài hàng đợi và độ trễ tích lũy. |

Ghép một cảnh báo với tối đa một sự kiện và ngược lại. Đúng giờ nhưng sai
xe tính là báo sai và sự kiện thật vẫn bị bỏ sót nếu không có cảnh báo đúng.
Tách thời gian sự kiện trong video khỏi thời điểm phát tin thật, kể cả thời
gian chờ ảnh sau va chạm. Tách replay offline khỏi kết quả live.

Đăng ký trước tiêu chí pilot: ưu tiên tăng recall đúng xe đúng giờ **ít nhất
5 điểm phần trăm** so với baseline, không tăng báo sai/giờ hoặc tỷ lệ chọn sai
xe, không tụt nhịp mục tiêu hoặc tích lũy backlog. Đây là mục tiêu đề xuất.
Ghi số ca đúng/tổng, chênh lệch từng camera, khoảng bất định theo camera và
thời lượng âm; nếu mẫu nhỏ hoặc kết quả không ổn định, chỉ đề xuất thu thêm
dữ liệu. Với các cấu hình tương đương, ưu tiên ít tải GPU và p95 thấp hơn.
Khóa cấu hình rồi chạy một lần trên tập độc lập. Chưa đủ bằng chứng thì giữ mặc định.

## 6. Hồi quy và bàn giao

- `7.mp4`: 25 FPS, keyframe danh nghĩa 1,16 s. Lần chạy `25/0.08` báo
  0,92 s ở xe máy và người đi bộ bên trái, va chạm thật ở xa bên phải. Phải
  chỉ ra xe thứ hai mất tại bước nào; không tính đạt chỉ vì lệch 0,24 s.
- `c_fIpDR79Wo_00.mp4`: báo 6,06 s gần nhãn 6,172833 s, ROI bao phủ vùng
  thật nhưng `head-on` khác `t-bone`. Điểm CNN tăng không chứng minh ID đúng.
- Dừng sau va chạm chỉ là bằng chứng bổ sung. Nếu xử lý phần này, đo chuyển
  động trước/sau cho từng ID còn quan sát được; mất ID là `unobserved`.
  Không suy `stopped_*` từ `trigger_reason`, không kích hoạt chỉ vì xe dừng.
  Chỉ đề xuất train CNN khi đã xác minh đúng xe, ROI và cửa sổ mà CNN vẫn sai.

**Lệnh có sẵn** (PowerShell, thay đường dẫn bằng clip phát triển; tạo thư mục
run mới để không nối nhầm trace cũ):

```powershell
$clip = 'C:\data\dev\clip.mp4'
$out = "runtime_data/actor-bench/$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m src.streaming.edge_cctv_ingestion --source $clip --camera-id DEV01 --weights models/yolo26s.pt --verifier-ckpt models/r2plus1d_crash_verifier.pt --tracker botsort --target-fps 10 --detector-conf 0.25 --dry-run --frame-trace-jsonl "$out/baseline.jsonl" --output-jsonl "$out/incidents.jsonl"
```

**Bàn giao:** CLI có hướng dẫn chạy từ kiểm kê → tạo nhãn → kiểm tra nhãn →
cache → sweep → đánh giá → overlay. Đặt dữ liệu, trace, cache, CSV từng ca,
YAML ứng viên, báo cáo Markdown và video trong `runtime_data/actor-bench/<run>/`.
Trong báo cáo ghi lệnh tái lập, kết quả đối chứng, lỗi theo tầng và đề xuất
`giữ mặc định / thử nghiệm live / đủ bằng chứng triển khai`. Không đưa dữ liệu
runtime lên Git. Giữ tương thích schema streaming, Flask, Docker và Colab.

Kiểm thử lấy mẫu 25→10/15/20, frame rỗng, reset camera, crop trùng,
đổi/gộp ID, sai cặp đúng giờ, một xe, mất dấu khác dừng và cửa sổ CNN theo
giây. Chạy `python -m unittest discover -s tests -v`, `python -m pytest -q`,
dry-run CCTV thật theo `AGENTS.md` và
`docker compose --profile airflow --profile hadoop config --quiet`.
Ghi rõ bước chưa chạy được và điều kiện còn thiếu.
