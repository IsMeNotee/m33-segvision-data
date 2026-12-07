# Kết quả thực nghiệm — M33 SegVision

## Giao thức đánh giá

Tập đánh giá cố định gồm **998 ảnh BDD100K 10K Val**. v5 dùng 930 ảnh train và 90 ảnh dev lấy trong pool v5. Chọn cấu hình/chốt checkpoint dựa trên dev. Dùng mIoU 19 lớp làm kết quả chính. Pixel accuracy và mIoU 18 lớp là số bổ sung.

| Phương án | mIoU 19 lớp | Chênh so với B0 |
|---|---:|---:|
| Baseline SegFormer-B0 Cityscapes, đầu vào 448×768 | 45,14% | — |
| V5 ensemble đơn lượt | **65,07%** | +19,93 đpt |
| V5 ensemble với MS-TTA | **65,97%** | +20,83 đpt |

Ensemble v5 gộp SegFormer-B5 (0,50), DINOv2-Large UPerNet (0,25) và ConvNeXt-Base UPerNet (0,25). MS-TTA dùng suy luận nhiều tỷ lệ và lật để kết hợp dự đoán ở thời điểm chạy. Số 49,15% của pilot v2 dùng 798 ảnh đánh giá theo giao thức trước, nên trình bày riêng.

[JSON baseline](../reports/v5-eval998/baseline.json) · [JSON v5 đơn lượt](../reports/v5-eval998/pilot_student.json) · [JSON v5 MS-TTA](../reports/v5-eval998/pilot_student_tta.json) · [Tổng hợp run](../reports/v5-eval998/summary.json)

## Lịch sử thí nghiệm

| Bản / Backbone | Pool dữ liệu | Train / Dev | Eval | Baseline | Pilot đơn lượt | Pilot MS-TTA |
|---|---:|---:|---:|---:|---:|---:|
| v2 · SegFormer-B0 | 100 | 100 / 200¹ | **798** | 45,56% | 49,15% | 51,04% |
| v3 · SegFormer-B0 | 274 | 233 / 41 | 998 | 45,14% | 51,20% | 53,59% |
| v3b · SegFormer-B0 | 274 | 233 / 41 | 998 | 45,14% | 52,52% | 55,22% |
| v4 · SegFormer-B0 | 370 | 329 / 41 | 998 | 45,14% | 52,09% | 54,17% |
| v4 · SegFormer-B2 | 370 | 329 / 41 | 998 | 52,00% | 59,88% | 60,95% |
| v5 · ConvNeXt-Base UPerNet | 1.020 | 930 / 90 | 998 | 45,14% | 60,30% | 61,21% |
| v5 · SegFormer-B5 | 1.020 | 930 / 90 | 998 | 55,51% | 62,51% | 63,74% |
| v5 · DINOv2-Large UPerNet | 1.020 | 930 / 90 | 998 | 45,14% | 62,85% | 64,22% |
| v5 · ensemble | 1.020 | 930 / 90 | 998 | 45,14% | **65,07%** | **65,97%** |

¹ Dev của v2 lấy từ BDD100K Val theo giao thức cũ. Từ v3, dev lấy trong pool của nhóm và 998 Val giữ cho đánh giá.

Sổ run giữ baseline theo bản ghi của từng study, nên so chênh lệch phải xem cả backbone. Trên cùng 998 Val, v4 dùng SegFormer-B0 và 96 ảnh ghép đạt thấp hơn v3b ở cả hai chế độ suy luận. Khi đổi sang B2, điểm tăng. Chuỗi này cho thấy việc thêm ảnh ghép tự nó chưa chứng minh được mức tăng tổng.

Đối chứng dùng mask chính thức trong các run từng có: v2 đạt **49,92%** trên 798 ảnh, v3 đạt **51,35%** và v3b **52,13%** trên 998 ảnh. [Sổ 10 run với fingerprint, cấu hình và mIoU](../reports/experiment_registry.csv)

## Lớp và điều kiện cần chú ý

| Lớp | Baseline IoU | V5 đơn lượt IoU | Chênh |
|---|---:|---:|---:|
| bus | 22,70% | 85,93% | +63,23 đpt |
| motorcycle | 35,85% | 72,86% | +37,00 đpt |
| bicycle | 31,38% | 61,11% | +29,73 đpt |
| wall | 16,44% | 35,18% | +18,74 đpt |
| train | 0,00% | 0,00% | 0,00 đpt |

| Điều kiện Val | Số ảnh | Baseline mIoU | V5 đơn lượt mIoU |
|---|---:|---:|---:|
| Ngày | 923 | 46,03% | 65,17% |
| Chạng vạng hoặc khác | 42 | 39,25% | 60,63% |
| Đêm | 33 | 30,57% | 53,15% |
| Mặt đường ướt | 103 | 39,11% | 60,35% |

Các nhóm điều kiện có số lớp GT khác nhau, ví dụ đêm có 15 lớp. Xem [bảng IoU đủ 19 lớp](../reports/v5-eval998/per_class_3way.csv) và [ảnh minh họa](../reports/v5-eval998/examples/7d06fefd-f7be05a6.png).

## Kiểm chứng tác động của v6

Chạy v5 và v6 với cùng SegFormer-B5, cấu hình, seed và chế độ suy luận, sau đó chấm cùng 998 Val. Kiểm tra riêng `train`, `truck`, `wall`, `fence` và lát cắt đêm. Khi so hai ensemble khác thành phần, ghi riêng thay đổi kiến trúc và MS-TTA. V6 hiện ở trạng thái bàn giao dữ liệu.
