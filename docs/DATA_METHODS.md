# Kỹ thuật xây dựng bộ dữ liệu M33

Pipeline kết nối ảnh BDD100K thô với mask huấn luyện 19 lớp, từ khâu khảo sát chất lượng ảnh đến kiểm định sau khi chốt ZIP. Các số liệu bên dưới đi kèm log, mẫu trực quan hoặc mã nguồn tương ứng.

## 1. Tuyển chọn ảnh theo chất lượng và độ phủ lớp

| Bước | Quyết định kỹ thuật | Dấu vết |
|:---|:---|:---|
| Đo chất lượng RGB | Đọc kích thước, độ nét qua phương sai Laplacian và độ sáng. Ghi tỷ lệ pixel rất tối hoặc chói trên kênh sáng HSV. | **7.000 → 6.996** ảnh đúng 1280×720. [Log quét RGB](../reports/data-methods/v5-rgb-scan.csv) |
| Giảm cảnh lặp | Nhóm ảnh theo khóa video lưu trong log; ở lượt chọn cuối giữ tối đa một ảnh mỗi khóa. Loại ứng viên giao với Val theo ID hoặc SHA-256. | **6.096 khóa video** trong pool hợp lệ, **900 khóa riêng** trong v5 thật. [Log v5](../reports/data-methods/v5-real-qa.csv) |
| Chọn lớp còn thiếu | Dùng dự đoán sơ bộ từ Mapillary để phát hiện lớp, ưu tiên ảnh có vật thể đủ pixel và đồng thời bù những lớp khác còn thiếu. Điểm chọn có thành phần độ nét, độ tin cậy và thưởng cho lớp/ánh sáng còn thiếu. | Log v5 giữ lý do chọn từng ảnh, ví dụ `rare_motorcycle`, `target_truck` và `adverse_night`. |
| Giữ nhiều điều kiện ánh sáng | Dùng ngưỡng khác nhau cho ngày, đêm và nhóm thời tiết khó. Trong lượt chọn v5, nhánh đêm chấp nhận độ nét từ 135 và độ sáng trung bình từ 32; nhánh ngày thông thường dùng độ nét từ 300 và chói tối đa 16%. | **650 ngày, 167 chạng vạng, 83 đêm** trong 900 ảnh v5. Ngưỡng này thuộc bộ lọc ứng viên, trước khi chốt danh sách. |

V6 dùng thêm ảnh thật từ hai tập con BDD100K và bổ sung metadata theo ID gồm nguồn, ánh sáng, đồng thuận và độ phủ mask. Bảng QA giữ 1.095 ảnh thật đã vào gói cuối. [Metadata v6](../reports/data-methods/v6-real-qa.csv)

## 2. Gán nhãn AI và chuẩn hóa về 19 lớp

1. **Hai mô hình tạo nhãn:** Mask2Former Swin-Large huấn luyện trên Cityscapes và Mapillary Vistas. Ánh xạ lớp nguồn sang schema 19 lớp BDD100K. Mô hình Mapillary hỗ trợ phân biệt vùng xe mang camera, vùng chưa phân loại và các lớp phương tiện có quy ước khác.
2. **HFlip-TTA ở bước tạo mask:** đưa cả ảnh gốc và ảnh lật ngang vào mô hình, lật ngược bản đồ xác suất của ảnh lật rồi gộp lại. V6 thực hiện ở **832×1472**. Bản đồ xác suất được nội suy về kích thước ảnh gốc trước khi chọn ID lớp cho PNG cuối **1280×720**.
3. **Gộp xác suất theo lớp:** mã v6 pha hai bản đồ xác suất theo trọng số từng lớp, hạ trọng số Mapillary trên vùng có xác suất void cao. Luật hiệu chỉnh `truck` được kích hoạt khi Mapillary cho xác suất truck từ 0,38 và Cityscapes cho xác suất car từ 0,35. Mục đích là rà lại xe bán tải hoặc xe kéo bị gán như ô tô con. `wall` được giữ thành lớp riêng trong schema.
4. **Giữ vùng bỏ qua:** mã v6 đặt `255` cho vùng ego vehicle được mở rộng nhẹ, pixel có xác suất lớn nhất dưới 0,34, hoặc vùng Mapillary void cao mà Cityscapes cũng chưa đủ tự tin. Trainer bỏ qua 255 khi tính loss. Quy tắc giới hạn nhãn `train` theo danh sách ảnh được duyệt giúp kiểm soát nhầm tàu giả. Audit cuối cho thấy phải rà cả ca bỏ sót tàu thật.

| Chỉ số của mask v5 thật | Giá trị | Ý nghĩa |
|:---|---:|:---|
| Đồng thuận hai mô hình tạo nhãn | **93,80%** | Hai mô hình dự đoán cùng lớp trên những pixel được dùng để đo đồng thuận |
| Độ phủ nhãn | **88,77%** | Tỷ lệ pixel đã nhận ID lớp, phần còn lại bỏ qua |
| Trung vị độ khớp với GT trên 900 ảnh | **94,75%** | So với nhãn BDD100K trong audit sau khi chốt mask |

![Một ảnh thật v3 và overlay mask AI dùng để rà nhãn](../reports/data-methods/v3-ai-mask-overlay.jpg)

*Một mẫu hậu kiểm ở v3. [Log v3](../reports/data-methods/v3-curation-measurements.csv) lưu 274 ảnh với độ nét, độ sáng, đồng thuận, độ phủ và số pixel từng lớp.*

## 3. Object-Level Copy-Paste

### Từ ảnh nguồn tới mask mới

| Bước | Cách thực hiện trong mã v6 |
|:---|:---|
| **Cắt theo vật thể** | Giãn nhẹ mask nhị phân để nối vùng gần nhau, tìm thành phần liên thông, rồi lấy lại đúng pixel nhãn của thành phần được chọn. Lọc theo diện tích, kích thước hộp và tỷ lệ lấp đầy. |
| **Giữ liên kết người lái–xe** | Tách pool xe đỗ độc lập khỏi pool `rider+motorcycle` và `rider+bicycle`. Cặp người lái–xe cần đủ pixel của cả hai lớp. |
| **Đặt và đổi tỷ lệ** | Lấy chiều cao chân vật thể tương đối trong ảnh, ước lượng tỷ lệ theo khoảng cách đến đường chân trời giả định ở 32% chiều cao, giới hạn tỷ lệ từ 0,78× đến 1,18×. Ưu tiên tiếp xúc với đường, vỉa hè hoặc địa hình, tránh vùng trời, vùng ignore, lớp được bảo vệ và vùng đã dán. |
| **Hòa màu, giữ ID mask** | Cân cường độ sáng và màu theo vùng đích, bổ sung bóng tiếp xúc và làm mềm viền RGB bằng erosion/Gaussian. Ảnh RGB nội suy tuyến tính, mask ID dùng nearest-neighbor. Ghi nhãn trực tiếp theo pixel vật thể đã biến đổi. |

Mã khôi phục dùng lại logic cắt và ghép từ lần làm dữ liệu v6. [Xem mã](../m33/v6_copy_paste.py)

![Mẫu v5 có ảnh nền, vùng donor của tàu, vị trí ghép và overlay mask](../reports/data-methods/v5-train-copypaste.jpg)

*V5 `aug_cp_001_124bd265`. Một lần dán tàu với scale 1,10× và xoay −3,9°, một lần dán cặp người lái–xe đạp với scale 1,09× và xoay −3,4°. Xem ID nền, donor và tọa độ trong [manifest v5](../reports/data_audit_v5/copypaste_v5_manifest.json).*

![Mẫu Copy-Paste v6 cho người lái và xe đạp](../reports/data-methods/v6-rider-bicycle-copypaste.jpg)

*V6 `aug_cp_084_eadfbd9d` dùng ảnh nền `eadfbd9d-00000000` và donor `127f8da7-4a206db8`, scale 0,91×, xoay −1°, đặt trong hộp `(699, 325)–(794, 434)`. [Xem thêm mẫu ghép xe máy](../reports/data-methods/v6-motorcycle-copypaste.jpg).*

### Đo mức bổ sung lớp

![Ảnh thật và ảnh ghép chứa các lớp ưu tiên trong gói v5 và v6](../reports/data-methods/copy-paste-class-coverage.png)

V5 ghi **187 lượt dán trên 120 ảnh ghép**, sử dụng **102 ảnh nền và 133 ảnh donor**. Lớp tàu có **29 ảnh thật + 44 ảnh ghép** ở v5 và **23 ảnh thật + 55 ảnh ghép** ở v6. Đếm ảnh có nhãn theo mask cuối và đếm số lượt dán theo log là hai phép đo riêng. Một ảnh ghép có thể chứa sẵn một lớp trong nền hoặc có nhiều lượt dán. [Bảng 19 lớp](../reports/class_coverage.csv) · [Thống kê lineage v5](../reports/data-methods/method_evidence.json)

### Tái tạo và truy xuất nguồn của 150 ảnh ghép v6

Chạy lại khâu ghép từ ảnh RGB, mask thật trong ZIP, nhãn ánh sáng và seed gốc. Kết quả có **215 lượt dán**, **139 ảnh nền** và **127 ảnh donor**. Trong 150 ảnh đầu ra, **150/150 mask trùng từng pixel** và **150/150 ảnh JPEG trùng SHA-256** với release ở lần tái tạo kiểm chứng. Không có ID nền hoặc donor trùng **110 ảnh dev** khi tái dựng đúng split v6 với seed 33.

| Vật thể ghép chính | Số mẫu v6 |
|:---|---:|
| Tàu/tàu điện | 54 |
| Người lái + xe máy | 28 |
| Người lái + xe đạp | 28 |
| Xe máy | 20 |
| Xe đạp | 20 |

[Log đầy đủ 150 ảnh, vị trí dán và danh sách dev](../reports/data-methods/v6-copy-paste-lineage.json) · [Script tái tạo và đối chiếu](../scripts/replay_v6_copy_paste.py)

## 4. Kiểm định và bài học từ chạy thử

- **Khóa đánh giá:** Kiểm tra ảnh–mask, ID và SHA-256 của 998 ảnh Val. Lưu split dev nội bộ để kiểm tra nguồn ảnh ghép.
- **Chấm nhãn trên cùng dữ liệu:** So v5/v6 trên 869 ảnh có GT chung. Báo cả mIoU toàn bộ GT và mIoU trên vùng cả hai cùng gán để nhìn rõ tác động của vùng bỏ qua. Điểm mIoU toàn GT giảm **64,12% → 61,83%**, lớp tường tăng **3,53 đpt**, lớp tàu giảm **51,08 → 0,00% IoU**. [Audit, ảnh đối chiếu và CSV từng ảnh](MASK_AUDIT.md)
- **Điều chỉnh theo thí nghiệm:** v3 bật trọng số lớp, Repeat Factor Sampling và online Copy-Paste. v3b tắt ba cơ chế đó trong cấu hình và thay đổi thiết lập huấn luyện, đạt **52,52%** so với **51,20%** mIoU đơn lượt trên cùng 998 Val. V5 SegFormer-B5 cũng tắt online Copy-Paste vì ảnh ghép đã nằm trong gói. [Cấu hình v3](../configs/study_10k_v3.json) · [Cấu hình v3b](../configs/study_10k_v3_balanced.json) · [Cấu hình v5](../configs/study_10k_v5_segformer_b5.json)

## 5. Tái kiểm tra từ bộ bàn giao

Chuẩn bị BDD100K và ZIP release theo [runbook](TRAIN_V6.md). Ba lệnh sau chạy riêng việc kiểm tra file, chấm mask và tái tạo ảnh ghép trên CPU:

```powershell
python scripts/verify_data.py v6
python scripts/compare_dataset_masks.py --out-dir reports/paired-mask-audit-rerun
python scripts/replay_v6_copy_paste.py --out reports/v6-copy-paste-replay.json
```

Replay dùng mask thật trong gói, metadata ánh sáng, cách chia dev và seed của lần ghép gốc. Chương trình đọc ảnh nguồn, khôi phục bản đồ donor/nền, đối chiếu từng pixel mask và kiểm SHA-256 JPEG. Báo cáo lưu riêng mức trùng JPEG vì phiên bản thư viện mã hóa có thể làm byte khác nhau. Quy trình tạo pseudo-mask GPU và việc duyệt nhãn dựa trên code, log và bằng chứng từng giai đoạn ở trên.

Để sinh lại thống kê và biểu đồ từ log trong repo, chạy `python scripts/summarize_data_methods.py --out-dir reports/data-methods`. Lệnh này chỉ cần log và manifest đã commit.
