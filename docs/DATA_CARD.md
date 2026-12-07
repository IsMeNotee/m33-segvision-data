# Data card — M33 v5 và v6

## Mục đích và cấu trúc

Mỗi mẫu gồm ảnh đường phố RGB và một mask phân đoạn ngữ nghĩa. ZIP chứa `labelmap.txt`, danh sách mẫu `ImageSets/Segmentation/default.txt` và mask màu `SegmentationClass/<id>.png`. Mask PNG xuất ở 1280×720. Khi import, mã màu được chuyển thành ID 0–18, và nền chưa gán chuyển thành `255` để bỏ qua khi tính loss. Một ảnh có thể chứa nhiều lớp.

| Nguồn ảnh | V5 | V6 | Vai trò |
|---|---:|---:|---|
| BDD100K 10K Train | 900 | 869 | Ảnh thật và nguồn để đối chiếu với mask chuẩn |
| BDD100K 10K Test | 0 | 211 | Ảnh thật bổ sung, dùng mask AI trong lượt train v6 |
| BDD100K 100K Train | 0 | 15 | Ảnh thật bổ sung |
| Copy-Paste | 120 | 150 | Ảnh ghép từ dữ liệu BDD100K |
| **Tổng** | **1.020** | **1.245** | Pool huấn luyện và dev |

211 ảnh lấy từ 10K Test được dùng ở phía huấn luyện v6. Giao thức công bố kết quả của dự án dùng **998 ảnh 10K Val khóa**. Khi thiết kế đánh giá khác có 10K Test, phải đối chiếu danh sách ID đã dùng để train.

## Các bước xây dựng

| Bước | Thao tác đã ghi nhận | Bằng chứng bàn giao |
|---|---|---|
| Chọn ảnh | V5 lọc từ pool 7.000 ảnh 10K Train. Ưu tiên độ phủ, phân bố lớp và điều kiện cảnh. Trong 900 ảnh thật, báo cáo ghi 650 ngày, 167 chạng vạng và 83 đêm. V6 mở rộng nguồn để tăng ca hiếm. | [Manifest v5](../data/v5_manifest.csv) · [Manifest v6](../data/v6_manifest.csv) |
| Tạo mask | V5 ghi nhận hai mô hình nhãn từ Mapillary và Cityscapes, đồng thuận trung bình 93,80%. Với v6, nhật ký ghi suy luận gán nhãn 832×1472 với lật ngang, hiệu chỉnh truck/pickup, wall và rà soát tàu. | [Kiểm định v5](../reports/data_audit_v5/mask_quality_900.json) · [Kiểm định v6](../reports/data_audit_v6/mask_quality_v6.json) |
| Bổ sung lớp hiếm | Ghép cặp ảnh–mask, giữ nguyên ID lớp của vùng dán. V5 có log ảnh nền, ảnh cho vật thể, lớp, vị trí và scale. V6 có 150 mẫu ghép đã đóng gói. | [Nhật ký Copy-Paste v5](../reports/data_audit_v5/copypaste_v5_manifest.json) · [Bảng đếm 19 lớp](../reports/class_coverage.csv) |
| Kiểm định hậu kỳ | So mask AI với nhãn chuẩn ở phần có cặp. Khóa tập 998 Val bằng ID, SHA-256 ảnh và SHA-256 mask. | [Tập Val khóa](../data/splits/bdd10k_val_locked.json) · [Script kiểm tra](../scripts/verify_data.py) |

Mask do AI hỗ trợ gán nhãn. Phần rà soát bằng mắt được ghi nhận trong nhật ký nhóm. Repo lưu mask cuối qua release, metadata QA v5/v6 và log truy xuất ảnh ghép. V6 có [bằng chứng tái tạo 150/150 ảnh ghép](../reports/data-methods/v6-copy-paste-lineage.json) và [mã tạo vật thể ghép](../m33/v6_copy_paste.py). Các ngưỡng gán pseudo-mask và phần duyệt thủ công được mô tả theo mã và log lịch sử trong [tài liệu kỹ thuật](DATA_METHODS.md).

## Độ phủ đủ 19 lớp trong ZIP cuối

Mỗi ô đếm số ảnh có ít nhất một pixel được gán lớp đó trong ZIP cuối. Một ảnh có thể xuất hiện ở nhiều hàng. Cả v5 và v6 đều có **19/19 lớp đạt ngưỡng 50 ảnh** khi tính chung ảnh thật và ảnh ghép. Số ảnh có lớp chưa phản ánh diện tích hay độ đúng của vùng nhãn.

| ID · Lớp | V5 ảnh thật | V5 ảnh ghép | V5 tổng | V6 ảnh thật | V6 ảnh ghép | V6 tổng | V6 − V5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0 · `road` | 900 | 120 | 1.020 | 1.095 | 150 | 1.245 | +225 |
| 1 · `sidewalk` | 870 | 117 | 987 | 1.067 | 145 | 1.212 | +225 |
| 2 · `building` | 891 | 119 | 1.010 | 1.086 | 148 | 1.234 | +224 |
| 3 · `wall` | 348 | 52 | 400 | 498 | 60 | 558 | +158 |
| 4 · `fence` | 559 | 60 | 619 | 729 | 106 | 835 | +216 |
| 5 · `pole` | 897 | 120 | 1.017 | 1.089 | 150 | 1.239 | +222 |
| 6 · `traffic light` | 619 | 83 | 702 | 790 | 108 | 898 | +196 |
| 7 · `traffic sign` | 838 | 111 | 949 | 1.029 | 141 | 1.170 | +221 |
| 8 · `vegetation` | 867 | 115 | 982 | 1.065 | 148 | 1.213 | +231 |
| 9 · `terrain` | 376 | 48 | 424 | 480 | 67 | 547 | +123 |
| 10 · `sky` | 871 | 117 | 988 | 1.065 | 149 | 1.214 | +226 |
| 11 · `person` | 731 | 100 | 831 | 860 | 107 | 967 | +136 |
| 12 · `rider` | 308 | 83 | 391 | 335 | 115 | 450 | +59 |
| 13 · `car` | 895 | 116 | 1.011 | 1.086 | 149 | 1.235 | +224 |
| 14 · `truck` | 388 | 47 | 435 | 528 | 86 | 614 | +179 |
| 15 · `bus` | 321 | 48 | 369 | 355 | 39 | 394 | +25 |
| 16 · `train` | 29 | 44 | **73** | 23 | 55 | **78** | +5 |
| 17 · `motorcycle` | 243 | 73 | 316 | 283 | 90 | 373 | +57 |
| 18 · `bicycle` | 402 | 85 | 487 | 445 | 98 | 543 | +56 |

**Lớp tàu** có 73 ảnh ở v5 và 78 ảnh ở v6. Số ảnh thật giảm từ 29 xuống 23, còn số ảnh ghép tăng từ 44 lên 55. Đây là lý do bảng tách riêng ảnh thật và ảnh ghép. [Tải bảng CSV](../reports/class_coverage.csv)

## Chất lượng mask AI

| Chỉ số so với nhãn BDD100K | V5 | V6 |
|---|---:|---:|
| Ảnh được đối chiếu | 900 | 869 |
| Trung vị khớp pixel trên tập của từng bản | 94,75% | 94,78% |
| Trung vị khớp pixel trên **cùng 869 ID** | 94,77% | 94,78% |
| Độ phủ pixel được gán trong từng audit | 88,77% | 89,08% |
| mIoU chỉ trên vùng AI đã gán, theo tập của từng bản | 64,72% | 62,57% |

Median tính trên tỷ lệ khớp của từng ảnh. mIoU vùng đã gán tính theo lớp, nên có thể thấp dù đường, trời và nền lớn khớp tốt. Hai mIoU audit ở trên dùng tập ảnh khác nhau. Với v6, audit trên 869 ảnh có nhãn chuẩn cho lớp `train` IoU **0%**. Trong lượt rà soát tiếp theo, ưu tiên xem overlay 23 ảnh thật chứa tàu và những vùng tàu có GT nhưng dự đoán thiếu.

Kiểm định bổ sung dùng **cùng 869 ảnh và 683.240.477 pixel GT hợp lệ** cho cả hai bản. Kết quả toàn bộ GT là **64,12% mIoU v5 → 61,83% v6**. Cách tính, phân tích nhầm nhãn, ảnh trực quan và kết quả theo ID nằm trong [báo cáo kiểm định ghép cặp](MASK_AUDIT.md).

## Kiểm tra để tiếp tục

- [Manifest v5](../data/v5_manifest.csv) và [manifest v6](../data/v6_manifest.csv) có ID, split nguồn, đường dẫn ảnh, tên mask trong ZIP, SHA-256, kích thước và lớp hiện diện.
- [Bảng đếm 19 lớp](../reports/class_coverage.csv) và [tổng hợp theo nguồn](../reports/data_summary.json) lấy từ file đóng gói.
- Hai ID Val bị loại trong thiết lập ban đầu giữ nguyên theo [tập Val khóa](../data/splits/bdd10k_val_locked.json). Fingerprint chuẩn của 998 cặp nằm trong [hướng dẫn train](TRAIN_V6.md).
- Ảnh và nhãn gốc tải từ [BDD100K](https://bdd-data.berkeley.edu/). Ảnh bổ sung, preview và dữ liệu dẫn xuất phục vụ mục đích học tập, kèm [thông báo giấy phép của UC Berkeley](BDD100K-LICENSE.rst).
