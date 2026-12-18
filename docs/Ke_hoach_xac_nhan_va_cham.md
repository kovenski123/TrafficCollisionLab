# Xác nhận va chạm khi xe dừng sau sự cố

Rà soát ngày 15/12/2026 — kế hoạch cho web phân tích video, sau đó kiểm chứng riêng khi phát trực tuyến.

**Mục tiêu:** nhận ra đúng phương tiện và mốc va chạm khi xe dừng ngay hoặc trôi thêm rồi dừng. Cần phân biệt với xe dừng chờ, phanh tránh được va chạm, kẹt xe, xe ra khỏi hình và xe bị che khuất.

## Kết quả triển khai P0

Web upload giữ mốc đề xuất ban đầu để hiển thị trong lúc phân tích. Khi đọc xong clip, hệ thống kiểm tra chuỗi tiếp xúc của đúng cặp từ các hộp đã theo dõi. Những ứng viên có mốc sửa được chấm lại bằng ảnh gốc; kết luận, clip bằng chứng và bảng quỹ đạo dùng mốc mới. Hậu kiểm quan sát tối đa 5 giây và ghi trạng thái theo từng ID. Xác nhận dựa vào xe dừng phải có dấu hiệu tiếp xúc, thay đổi chuyển động, dừng đủ gần thời điểm nghi va chạm và hai cửa sổ CNN cùng ủng hộ.

Đối chứng cùng cấu hình mặc định 1,25 s trên 13 clip chẩn đoán:

- `3.mp4`: nghi ngờ sai cặp #6–#8 (1,44 s) → xác nhận xe trắng #5 và van #8 (1,56 s; cách keyframe 0,52 s). Cả hai có đoạn đứng yên được quan sát.
- `64.mp4`: nghi ngờ từ CNN toàn cảnh (1,42 s) → xác nhận #1–#2 (2,32 s; cách keyframe 0,32 s). Chỉ ghi nhận #1 đã dừng; #2 thiếu dữ liệu sau tiếp xúc.
- `19.mp4`, `20.mp4` và `tbone_3.mp4` giữ kết luận xác nhận. Cả ba clip bình thường SO-TAD `1991`, `2023`, `2065` từ báo tai nạn chuyển sang **cần xem lại**. Clip ùn tắc trời mưa UCSD vẫn cần xem lại.
- `7.mp4` và `12.mp4` vẫn cần xem lại. `50.mp4` và `single-rd.mp4` vẫn bỏ sót.

Đã kiểm tra API upload, tải clip bằng chứng và ảnh đúng mốc, cùng 66 bài kiểm thử. Hai ca mục tiêu cũng được xác nhận khi chọn cửa sổ 0,75 s và 1,0 s. Các kết quả trên là kiểm tra chẩn đoán; số liệu toàn bộ 102 clip được chạy riêng và lưu trong [CSV trước sửa](../runs/stop-baseline-20261215/results.csv) và [CSV sau sửa](../runs/stop-final-20261215/results.csv).

### Đối chiếu đủ 102 clip

| Tập dữ liệu | Xác nhận trên clip nhãn tai nạn | Xác nhận sai trên clip bình thường |
|---|---:|---:|
| SO-TAD | 3/15 → 5/15 | 3/15 → 0/15 |
| CCTV Extra Test | 10/20 → 10/20 | 2/20 → 1/20 |
| TADBench official test | 3/16 → 3/16 | 2/16 → 2/16 |
| Tổng | 16/51 → 18/51 | 7/51 → 3/51 |

Trên SO-TAD, số ca được xác nhận trong ±1 giây quanh keyframe tăng từ 2/15 lên 4/15. Số clip bình thường bị đưa vào mức cần xem lại tăng từ 22/51 lên 26/51; số clip nhãn tai nạn hoàn toàn không phát hiện vẫn là 5/51. Đây là benchmark web upload. TADBench và CCTV Extra Test được tính theo nhãn clip, chưa xác minh mốc va chạm hoặc đúng cặp trên mọi clip. Kết quả không đo chất lượng hay độ trễ trên Kafka/RTSP.

## 1. Đối chiếu các lượt tải lên

Đã khớp SHA-256 của `input.mp4` với các bản SO-TAD trên máy. Các liên kết ảnh bên dưới trỏ tới 6 khung hình mỗi clip, vẽ lại ID từ `trajectories.csv`. Thời gian tham chiếu là keyframe của bộ dữ liệu, không mặc định là khung đầu tiên hai xe chạm nhau.

| Clip / lần chạy | Quan sát và nguyên nhân cần xử lý |
|---|---|
| [3.mp4](../runs/review-stop-20261215/stop-case-3.jpg) · [075fea42d792](../runs/075fea42d792/candidates.csv) | Xe trắng #5 và van #8 áp sát rồi dừng. Xe đen #6 chạy tiếp. Tại 1,44 s, cặp #5–#8 có cờ dừng, điểm CNN 99,3%; cặp #6–#8 không có cờ dừng nhưng điểm 99,8% và được chọn. Cả hai thiếu bằng chứng tiếp xúc ở thời điểm này. Trong khoảng 5,08–6,08 s, độ dời đầu–cuối của #5 và #8 chỉ khoảng 0 và 1 px. |
| [64.mp4](../runs/review-stop-20261215/stop-case-64.jpg) · [046c663e3a4a](../runs/046c663e3a4a/candidates.csv) | Cặp #1–#2 được ghi lúc 1,68 s, IoU = 0. Hậu kiểm có cờ dừng và điểm CNN 99,6%, nhưng cặp bị loại; web lấy mốc toàn cảnh 1,42 s. IoU tăng tới khoảng 0,40 lúc 2,52 s, sau đó #2 mất dấu. Dữ liệu chỉ hỗ trợ kết luận dừng cho #1. |
| [12.mp4](../runs/review-stop-20261215/stop-case-12.jpg) · [651996be1478](../runs/651996be1478/candidates.csv) | Ô tô #2 dừng muộn; người #4 chỉ được theo dõi từ 1,80 đến 2,04 s. Không suy ra người đã dừng hoặc gán vụ việc cho xe lớn #1 vốn đứng sẵn. Cần xem lại vùng bị che ở cạnh xe. |
| [7.mp4](../runs/review-stop-20261215/stop-case-7.jpg) · [eb8e6677a5d7](../runs/eb8e6677a5d7/candidates.csv) | Thiếu ID ở nhóm phương tiện nhỏ tại giao lộ. Chỉ có một ứng viên ở 3,08 s, xa mốc tham chiếu 1,16 s. |
| [50.mp4](../runs/review-stop-20261215/stop-case-50.jpg) · [444e9038d901](../runs/444e9038d901/candidates.csv) | Xe bị che ở mép dưới ảnh; không tạo được cặp, điểm toàn cảnh cao nhất 18,7%. Xe gần dải phân cách xuất hiện với ID #6 từ 3,76 s. Chỉ thay quy tắc xác nhận sẽ không xử lý được clip này. |

**Thử nghiệm tái hiện:** phát lại các hộp đã làm tròn trong CSV qua `CandidateFinder` ở 25 FPS, so sánh mặc định với việc đặt lại thời điểm phát ứng viên trước mỗi khung. Với `64.mp4`, mặc định chỉ ghi một lần ở 1,68 s; khi cho phép ghi tiếp, `impact_geometry=True` xuất hiện từ 1,92 s. Với `3.mp4`, cặp #5–#8 vẫn thiếu `contact_evidence` ngay cả khi bỏ giới hạn. Đây là kiểm tra riêng bước tạo ứng viên, chưa phải kết quả chạy lại mô hình.

## 2. Thứ tự tối ưu

### P0 — Giữ bằng chứng theo diễn biến của cùng một vụ

1. **Đo lại bản hiện tại.** Cố định checkpoint, cấu hình YOLO/ByteTrack, cửa sổ CNN 1,25 s và chế độ đọc hết clip. Ghi cho từng cặp: lúc tiếp cận, thời điểm tiếp xúc ước tính, khoảng quan sát thực, trạng thái từng xe, điểm từng cửa sổ và lý do bị loại. Lưu tách biệt mỗi lần chạy. Kết quả benchmark cũ có trước thay đổi ngưỡng YOLO.
2. **Cập nhật cặp đến khi đủ bằng chứng** (`analysis.py:554–598`, `src/collision_v3.py:675–689`). Hiện giới hạn 5 s chỉ cho phát lại sớm khi tăng cấp, còn độ chồng lớn nhất chỉ được đo tới +0,65 s và không cập nhật `impact_geometry`. Tạo một sự kiện đang mở cho mỗi cặp, theo dõi tiếp cả khi hai xe giảm tốc làm điều kiện tiếp cận biến mất. Chỉ dùng giới hạn để tránh xuất cảnh báo trùng. Chọn mốc dựa trên chuỗi thu hẹp khoảng cách → sát mép/chồng hình phù hợp hướng đi → thay đổi chuyển động. Không lấy đỉnh IoU đơn lẻ làm thời điểm va chạm.
3. **Chấm lại đúng vùng, đúng thời điểm** (`analysis.py:205–221`). Hiện hai cửa sổ kết thúc ở +0,25 và +0,50 s so với lần phát đầu. Nếu mốc tiếp xúc thay đổi, tính lại vùng ảnh của hai xe theo quỹ đạo và chấm các cửa sổ bao quanh mốc mới. Chỉ chấm một số mốc tốt nhất mỗi vụ; đồng bộ ảnh, clip, biểu đồ và báo cáo. Cuối video chỉ dùng số khung thực có.
4. **Nhận diện dừng riêng từng ID** (`analysis.py:836–843`, `src/collision_v3.py:540–596,699–703`). Hiện tốc độ giữa hai khung rất nhạy với rung hộp; chỉ tìm dừng đến +3 s và gộp hai xe bằng phép OR. Đo thêm độ dời, độ phân tán vị trí theo kích thước xe và mức giảm tốc qua nhiều khung. Phân biệt `đã đứng sẵn`, `dừng ngay`, `trôi rồi dừng`, `còn chạy`, `thiếu quan sát`. Thử so sánh theo dõi 3 và 5 s tính từ mốc tiếp xúc đã chỉnh, dừng sớm khi đủ bằng chứng. Khoảng mất ID không cộng vào thời gian đứng yên.
5. **Chọn cặp và quyết định** (`analysis.py:677–706`). Ưu tiên cặp có diễn biến tiếp xúc nhất quán, thay đổi chuyển động và hậu quả đúng ID trước khi so điểm CNN. Khi hai vùng ảnh chứa chung một vụ, điểm CNN cao không chứng minh từng cặp đều liên quan. Cho phép xác nhận khi bằng chứng tiếp xúc qua nhiều khung, biến đổi chuyển động và hình ảnh cùng ủng hộ, kể cả khi IoU ở khung đầu thấp. Một xe dừng là bằng chứng hỗ trợ; hai xe đang chạy cùng dừng sau tiếp xúc là bằng chứng mạnh hơn. Không yêu cầu mọi tai nạn đều phải dừng. Nếu chỉ thấy dừng, xe phanh còn khoảng cách, hoặc cả dòng xe dừng, không tự xác nhận.

### P1 — Xử lý trường hợp không tạo được cặp

- Với `7`, `12`, `50`: khi có xe đổi hướng, bị che hoặc xuất hiện đứng bất thường, xem lại đoạn trước đó trong vùng ảnh liên quan ở độ phân giải cao hơn. Không phụ thuộc hoàn toàn vào điểm CNN toàn cảnh để kích hoạt. Đo tỷ lệ tìm lại đúng xe, đổi ID và ghép nhầm; chỉ nối ID nếu vị trí, thời gian, kích thước và hướng đi phù hợp. Nếu không đủ dữ liệu, nêu rõ vì sao chưa xác định được cặp.
- Tối ưu ByteTrack trên dữ liệu phát triển có nhãn ID, tách camera. Phân biệt lỗi YOLO không sinh hộp với lỗi ByteTrack làm đứt ID. Chỉ cân nhắc huấn luyện lại CNN khi đã có đúng vùng và thời điểm mà CNN vẫn phân loại sai.
- Tai nạn một xe với vật cố định và hiện trường có sẵn khi clip bắt đầu cần hai nhánh đánh giá riêng. Không suy diễn mốc va chạm từ một xe đã đứng sẵn.

### P2 — Đưa sang luồng trực tuyến sau khi kiểm chứng

`src/hybrid_ai_consumer.py:384–405` dùng `KinematicAnomalyDetector` và cơ chế phát cảnh báo riêng. Phát lại theo thời gian, chỉ xử lý khung đã nhận. Lưu riêng lúc nghi ngờ, ước tính mốc va chạm và lúc đủ bằng chứng xác nhận; dùng cùng mã sự kiện để cập nhật thay vì gửi trùng. Báo cáo độ trễ xác nhận và số báo sai mỗi giờ theo camera.

## 3. Kiểm chứng trước khi áp dụng

- **Kiểm thử hồi quy:** `3` phải chọn xe trắng–van, loại xe đen chạy tiếp; `64` phải cập nhật mốc, giữ bằng chứng của xe còn thấy và không gán dừng cho xe bị che. Đích cho hai ca là xác nhận đúng cặp trong ±1 s so với keyframe, mỗi vụ một lần. Xác định bằng hình ảnh, không mã hóa cứng số ID. Giữ các ca phát hiện đúng `19`, `20`. Kiểm tra thêm va chạm không dừng, xe đang đỗ bị đâm, phanh tránh nhau, ùn tắc, đèn đỏ, vượt xe, mất ID và video hết giữa chừng.
- **Đối chứng:** ở [benchmark SO-TAD cũ](../runs/benchmark-so-tad-20261215-181106/visual_review.md), chỉ 2/15 clip tai nạn được xác nhận trong ±1 s; 3/15 clip bình thường bị báo tai nạn. Trong 6/15 clip bình thường có ít nhất một ứng viên mang cờ dừng. Theo dõi riêng `1991`, `2023`, `2065` do cùng góc cao tốc. Không dùng kết quả này làm mốc thay cho lần đo lại P0.
- **Đánh giá độc lập:** dùng dữ liệu phát triển tách camera để chọn tham số. Với 40 clip bổ sung, kiểm tra nhãn, đánh dấu cặp, khoảng va chạm, dừng và đoạn che khuất, rà trùng cảnh trước khi chia theo camera. Các ca đã xem dùng chẩn đoán, không coi là kiểm thử mù. Giữ nguyên 32 video test chính thức TADBench để báo cáo mức clip sau khi khóa cấu hình. Chỉ chấm thời điểm khi thấy cú va chạm.
- **Điều kiện áp dụng:** so sánh từng thay đổi với cùng bản gốc, cùng tập clip và thiết bị. Số vụ xác nhận đúng cặp và đúng mốc phải tăng, số clip bình thường bị xác nhận sai không tăng, không chuyển hàng loạt clip bình thường sang nghi ngờ. Báo riêng tỷ lệ cần xem lại, bỏ sót, sai cặp, sai mốc, thời gian xử lý và kết quả từng camera. Đánh giá lại nếu mức tăng chỉ xuất hiện ở các ca đã dùng để chẩn đoán.
