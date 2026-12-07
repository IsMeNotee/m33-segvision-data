# M33 SegVision — Dữ liệu và kết quả phân đoạn giao thông

Nhóm A-012 fine-tune mô hình phân đoạn ngữ nghĩa 19 lớp trên BDD100K. Repo ghi lại quá trình cải thiện dữ liệu từ pilot 100 ảnh, kết quả đã đo của v5 và bộ dữ liệu v6 bàn giao cho lượt train tiếp theo.

| | V5 · đã huấn luyện | V6 · đã đóng gói dữ liệu |
|---|---:|---:|
| Cặp ảnh–mask | **1.020** | **1.245** |
| Ảnh thật / Copy-Paste | 900 / 120 | 1.095 / 150 |
| Lớp có trong mask | 19/19 | 19/19 |
| Số ảnh ít nhất của một lớp | 73 | 78 |
| Trùng với 998 Val theo ID hoặc SHA-256 | 0 | 0 |
| mIoU 19 lớp trên 998 Val | **65,07%** đơn lượt · **65,97%** MS-TTA | Chờ huấn luyện |

[Bảng đủ 19 lớp](#phân-bố-đủ-19-lớp) · [Hồ sơ duyệt dự án](docs/PROJECT_REPORT.md) · [Data card](docs/DATA_CARD.md) · [Kiểm định mask ghép cặp](docs/MASK_AUDIT.md) · [Nghiệm thu v6](docs/ACCEPTANCE.md) · [Tải dữ liệu bàn giao](../../releases/tag/v6.0.0)

## Dữ liệu đã thay đổi thế nào?

1. **Pilot 100 ảnh** dùng để chạy thử quy trình fine-tune và tìm chỗ thiếu lớp. Bản v2 đạt 49,15% mIoU đơn lượt trên giao thức cũ gồm 798 ảnh đánh giá. Xem kết quả riêng theo từng giao thức.
2. **V5** lọc 900 ảnh thật từ pool 7.000 ảnh 10K Train, dùng mask AI hỗ trợ gán nhãn và bổ sung 120 ảnh Smart Copy-Paste. Mỗi điểm ảnh giữ ID lớp chuẩn 0–18 hoặc nhãn bỏ qua 255 sau khi import. Lớp tàu `train` có mặt trong 29 ảnh thật và 44 ảnh ghép.
3. **V6** giữ 869 ID từ v5 và cập nhật mask cho chúng. Bổ sung ảnh thật từ 10K Test và 100K Train, làm lại Copy-Paste để có 150 ảnh ghép. Tổng cộng tăng **225 cặp**.

## Nguồn ảnh

| Nguồn ảnh | V5 | V6 |
|:---|---:|---:|
| BDD100K 10K Train | 900 | 869 |
| BDD100K 10K Test | 0 | 211 |
| BDD100K 100K Train | 0 | 15 |
| Ảnh ghép Copy-Paste | 120 | 150 |
| **Tổng số cặp ảnh–mask** | **1.020** | **1.245** |

## Phân bố đủ 19 lớp

Mỗi ô đếm số ảnh có ít nhất một pixel được gán lớp đó trong ZIP cuối. Một ảnh có thể xuất hiện ở nhiều hàng. Cả v5 và v6 đều có **19/19 lớp đạt ngưỡng 50 ảnh** khi tính chung ảnh thật và ảnh ghép.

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

**Lớp tàu** có 73 ảnh ở v5 và 78 ảnh ở v6. Số ảnh thật giảm từ 29 xuống 23, còn số ảnh ghép tăng từ 44 lên 55. Đây là lý do bảng tách riêng ảnh thật và ảnh ghép. [Tải bảng CSV](reports/class_coverage.csv)

![Phân bố dữ liệu v5 và v6 theo nguồn và các lớp ít ảnh](reports/data-overview.png)

## Kiểm định chất lượng mask

**Điểm cần duyệt trước khi chốt v6.** Chấm lại trên đúng **869 ảnh có GT chung**, mIoU mask giảm **64,12% → 61,83%** dù Pixel Accuracy tăng **91,02% → 91,11%**. Lớp tường tăng **3,53 đpt IoU**, lớp tàu giảm **51,08% → 0,00%**. Báo cáo ghi cặp nhãn hay bị nhầm, 2 ảnh đối chiếu và cách chạy lại audit. [Xem kiểm định ghép cặp](docs/MASK_AUDIT.md)

## Kết quả đã đo

| Mô hình | 998 Val · mIoU 19 lớp | Chênh so với baseline |
|---|---:|---:|
| SegFormer-B0 pretrained Cityscapes | 45,14% | — |
| V5 · SegFormer-B5 + DINOv2-Large + ConvNeXt-Base | **65,07%** | +19,93 đpt |
| V5 · cùng ensemble, bật MS-TTA | **65,97%** | +20,83 đpt |

V5 chia 930 ảnh train và 90 ảnh dev nội bộ. Mức tăng đo được phản ánh cả dữ liệu, cấu hình huấn luyện và kiến trúc. MS-TTA đóng góp thêm **0,90 đpt** so với cùng ensemble chạy đơn lượt.

[Bảng IoU 19 lớp và kết quả theo điều kiện](docs/RESULTS.md) · [Sổ 10 lượt train từ v1 đến v5](reports/experiment_registry.csv)

![Ảnh gốc và kết quả so sánh trên một mẫu BDD100K 10K Val](reports/v5-eval998/examples/7d06fefd-f7be05a6.png)

## Bắt đầu bàn giao

1. Clone repo. Tải ZIP mask v6 và `m33-supplemental-images.zip` ở [Release v6.0.0](../../releases/tag/v6.0.0).
2. Chuẩn bị ảnh và nhãn chính thức ở `data/bdd100k/`. Giữ ZIP mask tại `data/student_masks/`. Giải nén gói ảnh bổ sung ở gốc repo.
3. Dùng `python scripts/verify_data.py v6` để kiểm tra checksum, đủ 1.245 cặp và tập 998 Val. Sau đó chạy SegFormer-B5 theo [runbook v6](docs/TRAIN_V6.md).
4. Dùng [bảng nghiệm thu](docs/ACCEPTANCE.md) để chốt lineage ảnh ghép, rà lại lớp tàu và so v5/v6 với cùng cấu hình. Lưu kết quả theo mẫu phiếu bàn giao ở cuối tài liệu.

Nguồn dự án ban đầu là [repo M33 của Trường Giang](https://github.com/truonggiangbg00-ctrl/m33-semantic-segmentation). Ảnh và nhãn chuẩn thuộc [BDD100K của UC Berkeley](https://bdd-data.berkeley.edu/) và đi kèm [thông báo giấy phép BDD100K](docs/BDD100K-LICENSE.rst). Cấu trúc data card tham khảo [Hugging Face Dataset Cards](https://huggingface.co/docs/datasets/dataset_card).
