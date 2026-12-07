# Kiểm định chất lượng mask v5 và v6

## Kết luận kiểm định

**Giữ v6 ở trạng thái dữ liệu thử nghiệm. Ưu tiên sửa hoặc giải trình lớp tàu trước khi nâng v6 thành bộ dữ liệu dùng cho bản kết quả.** V6 gán nhiều pixel GT hơn một chút và cải thiện lớp tường. mIoU 19 lớp giảm trên cùng 869 ảnh, chủ yếu do lớp tàu trong v6 bị gán thành xe buýt hoặc nền khác. Pixel Accuracy tăng nhẹ vì chỉ số này chịu ảnh hưởng lớn của lớp có nhiều pixel.

## Mẫu và cách tính

- Giao của hai ZIP gồm **869 ID**, tất cả có GT từ BDD100K 10K Train. Dùng toàn bộ giao này, không chọn lại theo độ đúng của mask. Đây là kiểm định chất lượng nhãn ở nguồn train. Bộ 998 Val dành cho đánh giá mô hình.
- Giải mã RGB theo bảng màu trong từng ZIP, kiểm SHA-256 của PNG theo manifest, đối chiếu theo vị trí pixel với GT ID 0–18. Loại pixel GT 255 ở mọi giao thức.
- **Toàn bộ GT** giữ toàn bộ pixel có GT hợp lệ. Khi mask AI bỏ qua một pixel, pixel đó tính là bỏ sót lớp trong GT. Hai phiên bản có cùng mẫu số.
- **Vùng cả hai cùng gán** chỉ giữ pixel GT hợp lệ có nhãn ở cả hai bản, nên kiểm soát được chênh độ phủ. **Vùng từng bản gán** dùng để tra lại phương pháp audit cũ. Mẫu số ở dòng này được ghi riêng cho mỗi bản.
- IoU từng lớp tính từ TP/(TP+FP+FN), mIoU lấy trung bình 19 lớp có GT. Pixel Accuracy lấy tổng pixel khớp chia tổng pixel đưa vào chấm.

## Kết quả tổng

| Phạm vi pixel | Pixel đưa vào chấm | V5 mIoU | V6 mIoU | Δ mIoU | V5 Pixel Acc. | V6 Pixel Acc. |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ GT | 683.240.477 mỗi bản | 64,12% | **61,83%** | **−2,29 đpt** | 91,02% | 91,11% |
| Vùng cả hai cùng gán | 672.343.361 mỗi bản | 65,23% | 62,97% | −2,26 đpt | 92,37% | 92,42% |
| Vùng từng bản gán | 673.747.965 / 674.312.258 | 64,99% | 62,57% | −2,42 đpt | 92,30% | 92,32% |

V6 bỏ qua ít hơn 564.293 pixel GT hợp lệ. Tính Pixel Accuracy toàn bộ GT theo từng ảnh, v6 tăng ở 554 ảnh và giảm ở 315 ảnh. Tăng giảm theo ảnh và tăng giảm theo lớp trả lời hai câu hỏi khác nhau, nên cả hai bảng được giữ lại.

## Lớp và lỗi có thể xử lý

| Lớp | Pixel GT | IoU v5 | IoU v6 | Δ IoU toàn bộ GT | Nhận định |
|---|---:|---:|---:|---:|---|
| train | 470.636 | **51,08%** | **0,00%** | **−51,08 đpt** | 328.264 pixel tàu được v6 gán thành xe buýt |
| wall | 2.496.902 | 31,99% | 35,52% | +3,53 đpt | Pixel tường gán nhầm sang công trình giảm từ 493.869 xuống 374.812 |
| truck | 9.800.542 | 72,43% | 73,09% | +0,66 đpt | Pixel truck→car giảm từ 1.253.744 xuống 1.129.449. IoU hầu như ngang trên vùng cả hai cùng gán |
| fence | 6.773.888 | 50,05% | 49,47% | −0,58 đpt | Cần soi đường biên giữa tường và hàng rào |
| motorcycle | 1.050.493 | 61,80% | 62,34% | +0,54 đpt | Cải thiện nhẹ trên cùng mẫu |

![Chênh lệch IoU lớp giữa hai phiên bản trên cùng GT](../reports/paired-mask-audit/iou-delta.png)

### Ca kiểm tra trực quan

Màu hồng đánh dấu lớp `train` trong GT/v5. Màu xanh đánh dấu `bus` trong mask v6. Có 14 ảnh chứa lớp tàu theo GT trong tập kiểm định. Hai trường hợp dưới đây có nhiều pixel GT tàu và ở v6 phần lớn vùng đó được gán thành xe buýt. Người rà nhãn cần xác nhận loại phương tiện và quy ước nhãn dựa trên ảnh gốc.

| ID | Pixel GT tàu | v6 gán thành xe buýt | Tỷ lệ |
|---|---:|---:|---:|
| `065a3868-00000000` | 166.145 | 153.812 | 92,6% |
| `0bcc752f-fd302777` | 47.942 | 44.854 | 93,6% |

![Vùng GT tàu có nhãn xe buýt trong mask v6](../reports/paired-mask-audit/train-review.png)

### Xử lý trước lượt chấm quyết định

1. Lọc 23 ảnh thật có lớp `train` từ [manifest v6](../data/v6_manifest.csv) và đối chiếu các ID GT tàu trong bảng audit. Đọc đồng thời mẫu có GT tàu bị mất lớp và mẫu v6 tự gán tàu, vì hai tập có thể khác nhau.
2. Với từng ca sai, ghi ID, lớp cũ/mới, ảnh crop, quy ước nhãn và nguồn dữ liệu. Tạo phiên bản mask mới với checksum mới sau khi có người duyệt.
3. Chấm lại trên **đúng 869 ID**, giữ cả IoU lớp hiếm và độ phủ, rồi mới đánh giá mô hình trên 998 Val.

## Tái tạo và truy xuất bằng chứng

```powershell
.\.venv\Scripts\python.exe scripts/compare_dataset_masks.py --out-dir reports/paired-mask-audit-rerun
```

Đặt hai ZIP mask và GT 10K Train theo [runbook](TRAIN_V6.md). Fingerprint trên tổ hợp ID và SHA-256 GT là `87c478701fa336e42919dc618be555702cc13cf544e05ecfbefa53d76d072807`. Cột trong confusion matrix là 19 lớp dự đoán và `__ignore__`. Hàng là 19 lớp GT theo thứ tự chuẩn.

[Tổng hợp và confusion matrix](../reports/paired-mask-audit/summary.json) · [IoU đủ 19 lớp](../reports/paired-mask-audit/per_class.csv) · [Điểm từng ảnh và hash GT](../reports/paired-mask-audit/per_image.csv)
