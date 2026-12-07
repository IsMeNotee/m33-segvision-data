# Nghiệm thu và triển khai thí nghiệm v6

Phạm vi của bảng này là bàn giao thực nghiệm M33. Các mục cần train mới giữ trạng thái chờ cho đến khi có log và kết quả.

## Kiểm tra trước khi train

| Cổng kiểm tra | Tiêu chí | Trạng thái | Tài liệu để xác minh |
|---|---|---|---|
| Gói phát hành | ZIP tải về khớp SHA-256, có đúng 1.245 mask và đủ ảnh RGB | Đạt với gói phát hành | [Checksum](../data/RELEASE_SHA256SUMS.txt), [preflight](../scripts/verify_data.py) |
| Không gian nhãn | Mask có màu hợp lệ, sau import giữ ID 0–18 và 255, có đủ 19 lớp | Đạt với ZIP v6 | [Data card](DATA_CARD.md), [bảng đếm lớp](../reports/class_coverage.csv) |
| Tập đánh giá | Có 998 cặp hợp lệ, khớp fingerprint, trùng ID và SHA-256 với train/dev bằng 0 | Đạt với gói phát hành và BDD100K trên máy chuẩn bị | [Val lock](../data/splits/bdd10k_val_locked.json) |
| Lineage ảnh ghép | Kiểm được nền và donor của từng ảnh ghép đối với split dev | Còn thiếu log đầy đủ cho v6 | [Rủi ro và hành động](#rủi-ro-và-hành-động) |
| Nhãn cần rà | Ghi kết quả rà các lớp `train`, `truck` và `wall` kèm ID và ảnh | Còn mở | [Audit ghép cặp](MASK_AUDIT.md) |
| Môi trường | Máy nhận có Python 3.11, Torch CUDA, BF16 và đủ VRAM cho profile chọn | Cần xác nhận trên máy train | [Runbook RTX 3060](TRAIN_V6.md) |

## Ma trận thí nghiệm

| ID đề xuất | Vai trò | Dữ liệu | Giữ cố định |
|---|---|---|---|
| `matched-v5-segformer-b5-hd` | Đối chứng | v5 | SegFormer-B5, độ phân giải, optimizer, seed 33, tiêu chí chọn checkpoint, chính sách dev và 998 Val |
| `student-v6-segformer-b5-hd` | Pilot chính | v6 | Cùng giao thức với v5, ghi lại mọi thay đổi nếu có |
| `student-v6-sota-ensemble-658m-hd` | Mở rộng sau pilot | v6 | Báo riêng tác động của đổi kiến trúc và MS-TTA. Chọn trọng số ensemble trên dev đã xác minh |

Chấm đơn lượt cho mọi run. Khi báo MS-TTA, báo song song với điểm đơn lượt cùng checkpoint. Xác định cấu hình bằng dev trước lượt chấm Val cuối. Nếu dùng Val nhiều lần trong phát triển, ghi rõ lịch sử để người duyệt hiểu Val đã được tham khảo.

### Điều kiện đề xuất để thay bản v5

1. Hai run đối chứng có chung fingerprint Val và cấu hình so sánh. Ghi rõ pool ảnh, ảnh thật, ảnh ghép, train và dev từng run.
2. Báo riêng chênh lệch mIoU 19 lớp, IoU của từng lớp, và biến động ở ban đêm theo số ảnh thực. Đọc cả mức tăng và các lớp tụt điểm. Nếu kết quả rất sát, chạy bổ sung một seed đã khai báo và lưu cả hai lần.
3. Xem overlay tối thiểu ở những ca GT có tàu nhưng mask v6 bỏ qua và ở những ca xe tải bị gán thành xe con. Ghi quyết định kèm ID và lỗi cụ thể.
4. Chỉ ghi v6 là bản mô hình đã nghiệm thu khi người duyệt có đủ kết quả để chọn giữa v5 và v6. Bản chạy thử với dev chưa xác minh lineage có thể dùng để kiểm kỹ thuật và thu log.

## Rủi ro và hành động

| Rủi ro | Tác động | Hành động |
|---|---|---|
| ID riêng của ảnh ghép che mất liên hệ nền/donor | Dev có thể gần với dữ liệu train và làm sai lệch lựa chọn checkpoint | Log v5 xác nhận 0 nền/donor trùng 90 dev đã tái dựng. Với v6, khôi phục log nguồn hoặc tạo lại ảnh ghép sau khi khóa dev. Nếu chưa khôi phục được, thực hiện lượt đối chứng ảnh thật trước khi diễn giải tác động của Copy-Paste |
| IoU lớp tàu giảm dù số ảnh chứa tàu tăng | Dữ liệu có mặt của lớp nhưng vị trí, quy ước nhãn hoặc nguồn ảnh có thể khác | Rà ảnh tàu thật, lưu overlay GT/AI, sửa theo quy ước thống nhất và báo số pixel/lớp |
| Chênh protocol 798/998 và đổi backbone | Mức tăng có thể bị gán nhầm cho dữ liệu | Đối chiếu cùng 998 Val, cùng backbone, kèm cả đơn lượt và MS-TTA |
| Thiếu checkpoint hoặc sai bản phát hành | Người nhận không thể chạy lại kết quả | Ghi commit, tag, hash tài sản, run ID và vị trí checkpoint trong phiếu bàn giao |
| Máy train phải giảm batch | Có thể đổi effective batch size và chất lượng run | Ghi batch size, tích lũy gradient và VRAM thực tế trước khi so kết quả |

## Phiếu bàn giao sau run

Lưu cùng `summary.json` trong thư mục run. Các trường cần điền:

- Commit và tag dữ liệu, tên máy/GPU, Python/PyTorch/CUDA, thời điểm chạy.
- Tên study, config chính xác, seed, ảnh train/dev/eval, fingerprint Val và thay đổi ngoài mặc định.
- Best epoch và tiêu chí chọn. Đường dẫn checkpoint và SHA-256.
- mIoU 19 lớp đơn lượt và MS-TTA, Pixel Accuracy, bảng 19 IoU, breakdown điều kiện.
- Các lỗi nhãn phát hiện, ID ảnh đối chiếu, quyết định và người duyệt.
