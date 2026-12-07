# Hồ sơ duyệt dự án M33

## Quyết định bàn giao

**Chốt v5 làm bản kết quả và demo. Giao v6 cho lượt train tiếp theo.** V5 có checkpoint thử nghiệm và báo cáo đánh giá trên 998 ảnh chuẩn. V6 đã đóng gói đủ 1.245 cặp ảnh–mask và kiểm tra toàn vẹn. Việc đánh giá chất lượng nhãn và việc nghiệm thu mô hình v6 cần hai bộ tiêu chí riêng.

| Phạm vi | Hiện trạng | Bằng chứng |
|---|---|---|
| Bộ dữ liệu có thể chuyển giao | V5 và v6 đã đối chiếu từng ảnh, từng mask và checksum | [Manifest v5](../data/v5_manifest.csv), [manifest v6](../data/v6_manifest.csv), [release checksum](../data/RELEASE_SHA256SUMS.txt) |
| Chất lượng nhãn | So sánh gói mask cuối trên cùng ảnh có GT. Điểm tổng và lỗi theo lớp được lưu riêng | [Kiểm định ghép cặp](MASK_AUDIT.md) |
| Kết quả mô hình hiện hành | V5 · 65,07% mIoU đơn lượt, 65,97% với MS-TTA | [Kết quả](RESULTS.md), [log JSON v5](../reports/v5-eval998/) |
| V6 dùng cho báo cáo mô hình | Chờ train, đối chiếu với v5 cùng cấu hình và duyệt lớp ưu tiên | [Kế hoạch nghiệm thu](ACCEPTANCE.md), [runbook](TRAIN_V6.md) |

## Bài toán và phạm vi dữ liệu

Đầu vào là ảnh đường phố BDD100K. Mô hình gán một trong 19 lớp cho từng pixel. Đầu ra bàn giao gồm gói mask dùng được với pipeline fine-tune, manifest ảnh–mask, đánh giá mIoU/IoU theo lớp và minh họa trực quan. Nguồn ảnh nằm trong BDD100K. Mask AI hỗ trợ gán theo phương án nhóm được phép sử dụng, với nhãn chuẩn dùng cho kiểm định hậu kỳ và chấm Val.

Câu hỏi thực nghiệm chính là liệu mô hình fine-tune với bộ mask của nhóm có cải thiện trên ảnh BDD100K chưa dùng huấn luyện, và phần nào trong bộ dữ liệu cần sửa để nâng độ tin cậy. Mức tăng tổng của v5 chịu ảnh hưởng của dữ liệu, backbone và cấu hình. Câu hỏi riêng về tác động của nhãn v6 cần chạy đối chứng cùng điều kiện.

## Quá trình xử lý dữ liệu

| Công đoạn | Việc đã làm | Đầu ra dùng để kiểm tra |
|---|---|---|
| Khảo sát pilot | Đọc kết quả theo từng lớp, nhận diện nhóm ít mẫu và khu vực mô hình hay nhầm. Chạy pilot 100 ảnh để kiểm quy trình trước khi tăng dữ liệu. | [Sổ thí nghiệm](../reports/experiment_registry.csv) |
| Lọc ảnh thật | Chọn v5 từ pool 7.000 ảnh 10K Train. Dùng độ phủ lớp và điều kiện ánh sáng để bao phủ thêm tình huống khó. Giữ thông tin nguồn ảnh theo ID. | [Data card](DATA_CARD.md) |
| Chuẩn hóa mask | Đóng gói bảng màu CVAT, chuẩn hóa 19 ID lớp, giữ pixel chưa gán ở 255 sau import. Kiểm tra ảnh, mask, màu, kích thước và liên kết theo ID. | [Format dữ liệu](DATA_CARD.md), [script preflight](../scripts/verify_data.py) |
| Tăng lớp hiếm | Cắt vùng mang lớp mục tiêu rồi ghép đồng thời lên ảnh và mask. V5 có log nền, donor, vùng dán, scale và lớp. V6 mở rộng thành 150 mẫu ghép và thêm 226 ảnh thật từ hai nguồn BDD100K khác bên cạnh 869 ảnh 10K Train. | [Lineage Copy-Paste v5](../reports/data_audit_v5/copypaste_v5_manifest.json), [bảng đếm lớp](../reports/class_coverage.csv) |
| Kiểm định | Mở lại ZIP cuối, chấm trực tiếp pixel với GT trên cùng 869 ID, tách phần mask chưa gán, xuất kết quả từng lớp và từng ảnh để người khác rà lại. | [Kiểm định ghép cặp](MASK_AUDIT.md) |
| Bàn giao | Phát hành ZIP, ảnh ghép và ảnh bổ sung có checksum. Tài liệu cho phép chạy lại kiểm tra và huấn luyện theo từng mô hình. | [Runbook](TRAIN_V6.md), [bảng nghiệm thu](ACCEPTANCE.md) |

### Delta thực tế từ v5 sang v6

| Thay đổi | Số lượng | Cách diễn giải |
|---|---:|---|
| Giữ ID ở cả hai bộ | 869 | Tạo tập ghép cặp tự nhiên để so lại mask trên cùng ảnh |
| ID chỉ có ở v5 | 151 | 31 ảnh thật 10K Train và 120 ảnh ghép v5 |
| ID chỉ có ở v6 | 376 | 211 ảnh 10K Test, 15 ảnh 100K Train và 150 ảnh ghép v6 |
| Thay đổi ròng | +225 | Từ 1.020 lên 1.245 cặp, tăng khoảng 22,1% |
| Lớp `train` | 73 → 78 | Ảnh thật 29 → 23 và ảnh ghép 44 → 55. Độ phủ ảnh tăng nhẹ, dựa nhiều hơn vào ảnh ghép |
| Lớp `truck` | 435 → 614 | Tăng 179 ảnh có ít nhất một pixel của lớp |
| Lớp `wall` | 400 → 558 | Tăng 158 ảnh có ít nhất một pixel của lớp |

## Kiểm soát phân chia dữ liệu

Tập đánh giá khóa giữ 998 ảnh BDD100K 10K Val và kiểm tra theo ID cùng SHA-256. Những run lịch sử dùng 798 ảnh đánh giá được đánh dấu là giao thức khác. Tập train/dev nội bộ được chia từ dữ liệu của nhóm, seed 33. Việc tách ID ảnh ghép khỏi dev chỉ kiểm được trùng trực tiếp. Nền hoặc donor vẫn có thể xuất hiện trong dev dưới ID của ảnh gốc. Vì vậy báo cáo đánh giá Val và điểm dev cần đi cùng kiểm định lineage tương ứng.

Đã tái dựng split **930 train / 90 dev** của v5 từ mask đã import và config gốc. Có **0 nền và 0 donor** của 120 ảnh ghép trùng danh sách 90 dev. [Bảng đối chiếu v5](../reports/v5-eval998/train_dev_lineage.csv)

V6 tái tạo đủ **150/150 ảnh ghép** từ split 985 ảnh thật train và 110 ảnh dev. Mask trùng từng pixel, JPEG trùng SHA-256. Có **0 nền và 0 donor** trùng 110 dev ở seed 33. [Log tái tạo v6](../reports/data-methods/v6-copy-paste-lineage.json) · [Kỹ thuật ghép](DATA_METHODS.md)

V6 đã dùng ảnh từ 10K Test của bộ phát hành BDD100K để bổ sung dữ liệu train. Lượt nghiệm thu này tiếp tục chấm trên 10K Val khóa. Nếu chuyển sang giao thức sử dụng 10K Test, người phụ trách đánh giá phải kiểm lại giao nhau.

## Hai kết quả dùng để ra quyết định

1. **Kết quả hệ thống.** V5 phục vụ demo vì có điểm trên 998 Val, báo cáo từng lớp và ảnh minh họa. Lớp tàu vẫn 0% IoU ở báo cáo v5. Các thay đổi kiến trúc cần được ghi khi so với các phiên bản trước.
2. **Kết quả dữ liệu.** V6 mở rộng số ảnh và đổi phân bố lớp. Điểm audit phải đọc cùng độ phủ và lỗi theo lớp. V6 qua kiểm tra đóng gói, còn quyết định thay v5 dựa trên bài so v5/v6 cùng cấu hình ở [bảng nghiệm thu](ACCEPTANCE.md).

## Phân công bàn giao theo vai trò

| Vai trò | Điều họ cần nhận | Điều họ cần trả lại |
|---|---|---|
| Phụ trách dữ liệu | Hai ZIP mask, manifest, audit ghép cặp và danh sách lớp cần rà | Biên bản sửa nhãn có ID, lý do và ảnh minh họa trước/sau |
| Phụ trách train | Dataset v6, runbook, preflight và profile SegFormer-B5 | Run ID, config, trạng thái, checkpoint và log train |
| Phụ trách đánh giá | Tập 998 Val khóa và kết quả v5 tham chiếu | Báo cáo so sánh 19 lớp, theo điều kiện, chung fingerprint và chế độ suy luận |
| Người duyệt | Báo cáo dữ liệu, báo cáo mô hình và thông tin lineage | Quyết định giữ v5, thử tiếp hoặc nâng v6 thành bản kết quả |
