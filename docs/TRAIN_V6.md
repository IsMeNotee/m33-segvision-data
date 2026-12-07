# Bàn giao huấn luyện v6

V6 đã qua kiểm tra tập tin và còn chờ lượt train đánh giá. Trước khi chọn v6 làm kết quả báo cáo, xem [kiểm định mask ghép cặp](MASK_AUDIT.md) và [các điều kiện nghiệm thu](ACCEPTANCE.md). Lượt chạy dưới đây dùng được để kiểm tra kỹ thuật, ghi log hoặc thực hiện đối chứng.

## 1. Chuẩn bị dữ liệu

Tải `10K Images` và `Semantic Segmentation Masks` từ [BDD100K](https://bdd-data.berkeley.edu/). Giải nén theo cấu trúc sau.

```text
data/
  bdd100k/
    images/10k/train/
    images/10k/test/
    images/10k/val/
    labels/sem_seg/masks/train/
    labels/sem_seg/masks/val/
  student_masks/
    student_curated_v6_1250_cvat.zip
    v6_extra_images/
```

Từ [Release v6.0.0](../../../releases/tag/v6.0.0), đặt `student_curated_v6_1250_cvat.zip` vào `data/student_masks/`. Giải nén `m33-supplemental-images.zip` ở gốc repo. Gói ảnh thêm đúng thư mục `v6_extra_images/` và thư mục ảnh ghép v5. Mask v5 nằm ở asset `student_curated_900_plus_cp120_cvat.zip` nếu cần chạy đối chứng. Kiểm tra `SHA256SUMS.txt` cho các ZIP tải về.

```powershell
python scripts/verify_data.py v6
```

Kết quả dự kiến là 1.245 cặp dữ liệu hợp lệ, 998 cặp Val và 0 giao nhau theo ID hoặc SHA-256. Fingerprint Val là `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`. Preflight kiểm cả hash mask lẫn ảnh. Với v5, chạy cùng lệnh và thay `v6` thành `v5`.

## 2. Dựng môi trường

Dùng Python 3.11 và bản PyTorch CUDA tương thích với driver. Ví dụ Windows sau khi cài driver NVIDIA:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

Các profile HD trong repo được thiết kế cho RTX 3060 12 GB, CUDA và BF16. Đợt train đầu cần tải model pretrained nếu cache chưa có. Xem [PyTorch Start Locally](https://pytorch.org/get-started/locally/) để chọn bản tương thích.

## 3. Chạy SegFormer-B5 trước

```powershell
$py = '.\.venv\Scripts\python.exe'
$masks = 'data/student_masks/student_curated_v6_1250_cvat.zip'
$images = 'data/student_masks/v6_extra_images'
$common = @('--student-masks', $masks, '--student-images', $images, '--val-mode', 'full10k', '--skip-official-control', '--eval-tta', '--device', 'cuda')
& $py scripts/run_study.py @common --study student-v6-segformer-b5-hd --config configs/rtx3060_12gb_segformer_b5_704x1280.json
```

Kiểm tra `reports/studies/student-v6-segformer-b5-hd/summary.json` và thư mục checkpoint trước khi chạy hai kiến trúc còn lại. Để chạy tiếp, giữ cùng các biến PowerShell:

```powershell
& $py scripts/run_study.py @common --study student-v6-dinov2-large-hd --config configs/rtx3060_12gb_dinov2_large_700x1260.json
& $py scripts/run_study.py @common --study student-v6-convnext-large-hd --config configs/rtx3060_12gb_convnext_large_640x1152.json
& $py scripts/build_ensemble_v6.py --student-masks $masks --student-images $images
```

Nếu profile vượt VRAM, thử từng model với `--batch 1` và ghi lại thay đổi. Đặt ID study mới cho thí nghiệm ngoài giao thức. Khi so v5/v6 ở cùng kiến trúc SegFormer-B5, dùng cùng config và tham số với lệnh trên, đổi `--student-masks` sang ZIP v5, `--student-images` sang `data/student_masks/aug_copypaste_v5/images` và `--study` thành `matched-v5-segformer-b5-hd`.

## 4. Bàn giao kết quả

Giữ `summary.json`, `pilot_student.json`, `pilot_student_tta.json`, `per_class_3way.csv` và bảng điều kiện từ study. Ghi size train/dev/eval, fingerprint, mIoU 19 lớp, IoU từng lớp và cấu hình suy luận. Đính kèm overlay lớp tàu trên một vài ảnh có GT. Khi có checkpoint trong thư mục của repo, dùng `.\run-demo.cmd` để mở M33 SegVision.
