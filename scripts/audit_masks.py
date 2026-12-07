"""Bước 2 (QC nhanh trước khi train) · Kiểm toán chất lượng mask học viên vs mask chính thức BDD100K 10K."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("PIL", "numpy"))

from m33.config import DEFAULT_CONFIG_PATH, load_config, resolve_path, write_json
from m33.dataset import index_10k_images, index_10k_official_masks
from m33.importer import audit_student_vs_official_masks, import_student_masks, match_student_rows
from m33.reporting import fmt_pct
from m33.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Kiểm toán nhanh chất lượng mask học viên (độ phủ, thiếu lớp, mIoU vs mask chính thức, ảnh đối chiếu QC).")
    p.add_argument("--student-masks", type=Path, required=True, help="Đường dẫn file CVAT .zip, thư mục CVAT hoặc thư mục PNG mask học viên.")
    p.add_argument("--student-images", type=Path, help="Thư mục ảnh gốc bổ sung (nếu ảnh không nằm trong BDD100K 10K).")
    p.add_argument("--out-dir", type=Path, default=Path("reports/mask_audit"), help="Thư mục lưu báo cáo kiểm toán & ảnh QC.")
    p.add_argument("--previews", type=int, default=8, help="Số ảnh ghép 3 cột (Input | Mask HV | Mask chính thức) cần xuất để soi lỗi.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    imported = import_student_masks(args.student_masks, out_dir / "imported_masks", overwrite=True)
    img_lookup = index_10k_images(cfg["data"]["bdd10k_root"], extra_dirs=[args.student_images] if args.student_images else None)
    off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])

    rows, missing, empty_masks = match_student_rows(imported, img_lookup, tags_map=tags_map)
    print(f"[M33 · QC] Đã nhập {len(imported)} mask | Ghép được ảnh gốc: {len(rows)} | Thiếu ảnh gốc: {len(missing)} | Mask trống: {len(empty_masks)}.")
    if missing:
        print(f"  ! Ảnh không tìm thấy trong BDD100K 10K: {missing[:10]}")
    if empty_masks:
        print(f"  ! Mask trống hoàn toàn (toàn 255): {empty_masks[:10]}")
    if not rows:
        return 1

    audit = audit_student_vs_official_masks(
        rows,
        off_masks,
        preview_dir=out_dir / "previews",
        preview_count=args.previews,
    )
    write_json(out_dir / "mask_quality.json", audit)

    print(f"\n{'=' * 72}\nKẾT QUẢ KIỂM TOÁN CHẤT LƯỢNG MASK HỌC VIÊN\n{'=' * 72}")
    print(f"  Số ảnh hợp lệ         : {audit['student_image_count']} (khớp bộ 10K chính thức: {audit['matched_official_count']})")
    print(f"  Độ phủ pixel đã gán   : {audit['coverage_pct']:.2f}%")
    print(f"  Số lớp có mặt         : {len(audit['annotated_classes'])}/19")
    if audit["missing_classes"]:
        print(f"  Lớp đang thiếu        : {', '.join(audit['missing_classes'])}")
    if audit["mask_vs_official_all_pixels"]:
        print(f"  mIoU HV vs Chính thức (toàn ảnh)      : {fmt_pct(audit['mask_vs_official_all_pixels']['miou'])}")
        print(f"  mIoU HV vs Chính thức (vùng đã vẽ)    : {fmt_pct(audit['mask_vs_official_labeled_only']['miou'])}")
    if audit["top_confusions"]:
        print("\n  Top lỗi gán nhầm lớn nhất cần sửa trên CVAT:")
        for cf in audit["top_confusions"][:8]:
            print(f"    - Nhãn chuẩn '{cf['official_class']:13s}' bị gán thành '{cf['student_class']:13s}' ({cf['rate_pct']:5.1f}%, {cf['pixels']:,} px)")
    print(f"\nĐã lưu chi tiết JSON tại: {out_dir / 'mask_quality.json'}")
    if audit["preview_paths"]:
        print(f"Đã xuất {len(audit['preview_paths'])} ảnh đối chiếu QC tại: {out_dir / 'previews'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
