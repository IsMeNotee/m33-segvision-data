"""Bước 3 (Lệnh chính 1-click) · Thí nghiệm đối chứng 3 chiều M33 trên BDD100K 10K Val:
1. Nhập & kiểm toán mask học viên (CVAT ZIP / thư mục CVAT / PNG).
2. Khóa tập đánh giá BDD100K 10K Val (0% rò rỉ dữ liệu theo cả ID và SHA-256).
3. Nạp hoặc chấm Baseline (SegFormer-B0/Cityscapes chưa train BDD100K).
4. Fine-tune Pilot bằng mask học viên & đánh giá trên đúng tập 10K Val đó.
5. Nếu ảnh tuần 1 nằm trong BDD100K 10K -> fine-tune Control bằng mask chính thức của ĐÚNG cùng những ảnh đó.
6. Xuất trọn bộ Báo cáo Markdown, CSV 19 lớp, Biểu đồ 2 tầng (19 lớp + Ngày/Đêm & Mưa/Khô) và Ảnh đối chiếu 5 cột.
"""

import argparse
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.bootstrap import ensure_project_venv

ensure_project_venv(__file__)

from m33.config import DEFAULT_CONFIG_PATH, load_config, read_json, resolve_path, safe_run_dir, write_json
from m33.dataset import (
    build_or_load_locked_val_split,
    file_hash,
    index_10k_images,
    index_10k_official_masks,
    split_fingerprint,
    verify_zero_leakage,
)
from m33.importer import audit_student_vs_official_masks, import_student_masks, match_student_rows
from m33.reporting import export_study_report, export_visual_examples, fmt_delta, fmt_pct
from m33.tags import load_condition_tags


def parse_args():
    p = argparse.ArgumentParser(description="Chạy trọn luồng đối chứng 3 chiều M33 trên BDD100K 10K Val.")
    p.add_argument("--study", help="Tên đợt thí nghiệm (vd: week1-team, week1-50imgs).")
    p.add_argument("--student-masks", type=Path, required=True, help="Nguồn mask học viên: CVAT .zip, thư mục CVAT, hoặc thư mục PNG.")
    p.add_argument("--student-images", type=Path, help="Thư mục ảnh gốc bổ sung (nếu không thuộc BDD100K 10K).")
    p.add_argument("--val-mode", choices=("split", "full10k"), default="split", help="split=200 dev + 798 eval khóa (mặc định), full10k=toàn bộ 998 ảnh 10K val làm eval khóa.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    p.add_argument("--epochs", type=int, help="Ghi đè số epoch tối đa.")
    p.add_argument("--batch", type=int, help="Ghi đè batch size.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Ghi đè thiết bị.")
    p.add_argument("--skip-official-control", action="store_true", help="Bỏ qua lượt đối chứng bằng mask chính thức.")
    p.add_argument("--eval-tta", action="store_true", help="Chấm thêm Upward MS-TTA (1.0x/1.25x + Flip) cho Pilot mà không cần huấn luyện lại.")
    p.add_argument("--examples", type=int, default=6, help="Số ảnh đối chiếu 5 cột cần xuất.")
    p.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè nếu --study đã tồn tại.")
    return p.parse_args()


def _banner(title):
    print(f"\n{'=' * 74}\n[M33 · 10K STUDY] {title}\n{'=' * 74}", flush=True)


def _stratified_student_dev_split(student_rows, dev_fraction, seed):
    """Stratify internal dev split by rarest present class on REAL images ONLY; synthetic aug_cp_* stay strictly in train."""
    import numpy as np
    from m33.dataset import read_mask

    real_rows = [r for r in student_rows if not r["id"].startswith("aug_cp_")]
    aug_rows = [r for r in student_rows if r["id"].startswith("aug_cp_")]

    n_total = len(real_rows)
    target_dev = max(1, round(n_total * dev_fraction)) if n_total >= 5 else 1
    per_row_classes = []
    class_freq = np.zeros(19, dtype=np.int64)
    for row in real_rows:
        arr = read_mask(resolve_path(row["mask"]))
        cnt = np.bincount(arr.ravel(), minlength=256)[:19]
        present = [i for i in range(19) if cnt[i] >= 40]
        per_row_classes.append(present)
        for c in present:
            class_freq[c] += 1

    # Assign each real row to its rarest present class bucket
    buckets = {}
    for row, present in zip(real_rows, per_row_classes):
        rarest = min(present, key=lambda c: (int(class_freq[c]), c)) if present else -1
        buckets.setdefault(rarest, []).append(row)

    rng = random.Random(seed)
    dev_rows, train_rows = [], []
    for key in sorted(buckets):
        grp = list(buckets[key])
        rng.shuffle(grp)
        # Keep at least 1 in train; allocate ~dev_fraction to dev
        n_d = int(round(len(grp) * dev_fraction))
        if len(grp) >= 4 and n_d == 0:
            n_d = 1
        n_d = min(n_d, max(0, len(grp) - 1))
        dev_rows.extend(grp[:n_d])
        train_rows.extend(grp[n_d:])

    # Fine-adjust total dev size close to target_dev from largest train buckets
    if len(dev_rows) > target_dev:
        rng.shuffle(dev_rows)
        train_rows.extend(dev_rows[target_dev:])
        dev_rows = dev_rows[:target_dev]
    elif len(dev_rows) < target_dev and len(train_rows) > 1:
        rng.shuffle(train_rows)
        need = min(target_dev - len(dev_rows), len(train_rows) - 1)
        dev_rows.extend(train_rows[:need])
        train_rows = train_rows[need:]

    # Synthetic Copy-Paste composites ALWAYS stay strictly inside train_rows (0% train<->dev leakage!)
    train_rows.extend(aug_rows)
    return sorted(train_rows, key=lambda r: r["id"]), sorted(dev_rows, key=lambda r: r["id"])


def _prepare_splits(cfg, locked, student_rows, val_mode):
    st_ids = {r["id"] for r in student_rows}
    st_shas = {r["image_sha256"] for r in student_rows}

    def _clean(rows):
        kept, removed = [], []
        for r in rows:
            if r["id"] in st_ids or r["image_sha256"] in st_shas:
                removed.append(r["id"])
            else:
                kept.append(r)
        return kept, removed

    if val_mode == "full10k":
        eval_rows, leaked = _clean(locked["all_rows"])
        dev_frac = float(cfg["data"].get("student_dev_fraction", cfg["data"].get("dev_fraction", 0.2)))
        train_rows, dev_rows = _stratified_student_dev_split(student_rows, dev_frac, int(cfg["data"]["seed"]))
    else:
        dev_rows, leak_dev = _clean(locked["dev_rows"])
        eval_rows, leak_ev = _clean(locked["eval_rows"])
        leaked = sorted(set(leak_dev + leak_ev))
        train_rows = sorted(student_rows, key=lambda r: r["id"])

    verify_zero_leakage(train_rows, dev_rows, eval_rows)
    return train_rows, dev_rows, eval_rows, leaked


def _load_or_run_baseline(cfg, eval_rows, val_mode, tags_map, device):
    import torch
    from m33.model import load_model
    from m33.trainer import evaluate_model_with_conditions

    eval_fp = split_fingerprint(eval_rows)
    base_src = cfg["model"].get("baseline_source") or cfg["model"]["source"]
    base_rev = cfg["model"].get("baseline_revision") if "baseline_source" in cfg["model"] else cfg["model"].get("revision")
    base_size = list(cfg["model"].get("baseline_input_size") or cfg["model"]["input_size"])
    h, w = base_size
    src_slug = base_src.split("/")[-1].replace("-", "_")
    cache_dir = resolve_path("reports/baseline_10k") if val_mode == "split" else resolve_path("reports/baseline_10k_full998")
    candidates = [cache_dir / f"baseline_{src_slug}_{h}x{w}.json", cache_dir / f"baseline_{h}x{w}.json", cache_dir / "baseline.json"]
    for cache_file in candidates:
        if cache_file.is_file():
            cached = read_json(cache_file)
            if (
                cached.get("eval_fingerprint") == eval_fp
                and cached.get("model", {}).get("input_size") == base_size
                and cached.get("model", {}).get("source") == base_src
            ):
                print(
                    f"Đã nạp Baseline 10K Val ({len(eval_rows)} ảnh, {h}×{w}, {src_slug}) từ cache: "
                    f"mIoU = {fmt_pct(cached['conditions']['all']['miou'])}",
                    flush=True,
                )
                return cached

    model = load_model(base_src, device, base_rev).eval()
    conds = evaluate_model_with_conditions(
        model, eval_rows, base_size, device, tags_map, progress_desc=f"Baseline 10K ({len(eval_rows)} img)"
    )
    if device.type == "cuda":
        del model
        torch.cuda.empty_cache()
    payload = {
        "kind": "baseline",
        "val_mode": val_mode,
        "device": str(device),
        "model": {"source": base_src, "revision": base_rev, "input_size": base_size, "device": cfg["model"]["device"]},
        "eval_count": len(eval_rows),
        "eval_fingerprint": eval_fp,
        "conditions": conds,
    }
    write_json(cache_dir / f"baseline_{src_slug}_{h}x{w}.json", payload)
    print(f"Baseline 10K Val ({len(eval_rows)} ảnh, {h}×{w}) | mIoU = {fmt_pct(conds['all']['miou'])}", flush=True)
    return payload


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch:
        cfg["training"]["batch_size"] = args.batch
    if args.device:
        cfg["model"]["device"] = args.device

    study_name = args.study or datetime.now().strftime("study-%Y%m%d-%H%M")
    study_dir = safe_run_dir("reports/studies", study_name)
    ckpt_root = safe_run_dir("checkpoints/studies", study_name)
    if (study_dir.exists() or ckpt_root.exists()) and not args.overwrite:
        raise ValueError(f"Đợt thí nghiệm '{study_name}' đã tồn tại. Đổi --study hoặc thêm --overwrite.")
    if args.overwrite:
        if study_dir.exists():
            shutil.rmtree(study_dir)
        if ckpt_root.exists():
            shutil.rmtree(ckpt_root)
    study_dir.mkdir(parents=True, exist_ok=True)

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)

    _banner(f"1/5 · NHẬP & KIỂM TOÁN MASK HỌC VIÊN ({args.student_masks})")
    imported_dir = study_dir / "imported_student_masks"
    imported = import_student_masks(args.student_masks, imported_dir, overwrite=True)
    img_lookup = index_10k_images(cfg["data"]["bdd10k_root"], extra_dirs=[args.student_images] if args.student_images else None)
    off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])

    student_rows, missing, empty_masks = match_student_rows(imported, img_lookup, tags_map=tags_map)
    if missing:
        raise ValueError(f"Không tìm thấy ảnh gốc cho {len(missing)} mask ({missing[:5]}). Truyền thêm --student-images.")
    if empty_masks:
        raise ValueError(f"Phát hiện {len(empty_masks)} mask rỗng hoàn toàn (toàn 255): {empty_masks[:5]}.")
    if len(student_rows) < 2:
        raise ValueError("Cần tối thiểu 2 ảnh có mask học viên hợp lệ để huấn luyện.")

    mask_audit = audit_student_vs_official_masks(student_rows, off_masks)
    write_json(study_dir / "mask_quality.json", mask_audit)
    print(
        f"Đã ghép {len(student_rows)} cặp ảnh–mask | Phủ pixel: {mask_audit['coverage_pct']:.1f}% | "
        f"Số lớp: {len(mask_audit['annotated_classes'])}/19 | Khớp BDD100K 10K: {mask_audit['matched_official_count']}/{len(student_rows)}",
        flush=True,
    )

    _banner("2/5 · KHÓA TẬP ĐÁNH GIÁ BDD100K 10K VAL (0% RÒ RỈ DỮ LIỆU)")
    train_student, dev_rows, eval_rows, leaked_ids = _prepare_splits(cfg, locked, student_rows, args.val_mode)
    print(
        f"Phân tập ({args.val_mode}): train={len(train_student)} | dev={len(dev_rows)} | "
        f"eval={len(eval_rows)} | ảnh trùng bị loại={len(leaked_ids)} | train ∩ eval = 0.",
        flush=True,
    )

    from m33.model import load_model, select_device
    from m33.trainer import evaluate_model_with_conditions, train_segformer

    device = select_device(cfg["model"]["device"])
    input_size = cfg["model"]["input_size"]

    _banner("3/5 · BASELINE (SEGFORMER-B0 / CITYSCAPES CHƯA TRAIN BDD100K)")
    base_res = _load_or_run_baseline(cfg, eval_rows, args.val_mode, tags_map, device)
    write_json(study_dir / "baseline.json", base_res)

    _banner(f"4/5 · FINE-TUNE PILOT BẰNG MASK HỌC VIÊN ({len(train_student)} ảnh)")
    st_best, st_meta = train_segformer(
        cfg, train_student, dev_rows, eval_rows, ckpt_root / "pilot_student", label_desc=f"{study_name} · Mask học viên"
    )
    st_model = load_model(st_best, device).eval()
    st_conds = evaluate_model_with_conditions(
        st_model, eval_rows, input_size, device, tags_map, progress_desc=f"Eval Pilot ({len(eval_rows)} img)"
    )
    student_res = {
        "kind": "pilot_student",
        "checkpoint": st_best.as_posix(),
        "best_epoch": st_meta["best_epoch"],
        "best_dev_miou": st_meta["best_dev_miou"],
        "eval_fingerprint": base_res["eval_fingerprint"],
        "conditions": st_conds,
    }
    write_json(study_dir / "pilot_student.json", student_res)
    print(f"Pilot (Mask học viên) | 10K Val mIoU = {fmt_pct(st_conds['all']['miou'])} ({fmt_delta(base_res['conditions']['all']['miou'], st_conds['all']['miou'])})", flush=True)

    pilot_tta_res = None
    if args.eval_tta:
        _banner("4b/5 · CHẤM THÊM UPWARD MS-TTA (1.0×/1.25× + FLIP) CHO PILOT")
        tta_conds = evaluate_model_with_conditions(
            st_model, eval_rows, input_size, device, tags_map, progress_desc=f"Pilot MS-TTA ({len(eval_rows)} img)", tta=True
        )
        pilot_tta_res = {
            "kind": "pilot_student_tta",
            "checkpoint": st_best.as_posix(),
            "best_epoch": st_meta["best_epoch"],
            "eval_fingerprint": base_res["eval_fingerprint"],
            "conditions": tta_conds,
        }
        write_json(study_dir / "pilot_student_tta.json", pilot_tta_res)
        print(
            f"Pilot + Upward MS-TTA | 10K Val mIoU = {fmt_pct(tta_conds['all']['miou'])} "
            f"({fmt_delta(st_conds['all']['miou'], tta_conds['all']['miou'])} vs đơn lượt | "
            f"{fmt_delta(base_res['conditions']['all']['miou'], tta_conds['all']['miou'])} vs Baseline)",
            flush=True,
        )

    # Control run with official BDD100K 10K masks on EXACT same training images
    official_res, off_model = None, None
    matched_train_official = []
    for row in train_student:
        entry = off_masks.get(row["id"])
        if entry is not None:
            matched_train_official.append({**row, "mask": entry[0].as_posix(), "mask_sha256": file_hash(entry[0])})

    if not args.skip_official_control and matched_train_official:
        dev_for_off = [
            ({**r, "mask": off_masks[r["id"]][0].as_posix(), "mask_sha256": file_hash(off_masks[r["id"]][0])}
             if args.val_mode == "full10k" and r["id"] in off_masks else r)
            for r in dev_rows
        ]
        verify_zero_leakage(matched_train_official, dev_for_off, eval_rows)
        _banner(f"5/5 · ĐỐI CHỨNG CONTROL BẰNG MASK CHÍNH THỨC BDD100K 10K (ĐÚNG CÙNG {len(matched_train_official)} ẢNH)")
        off_best, off_meta = train_segformer(
            cfg, matched_train_official, dev_for_off, eval_rows, ckpt_root / "control_official", label_desc=f"{study_name} · Mask chính thức"
        )
        off_model = load_model(off_best, device).eval()
        off_conds = evaluate_model_with_conditions(
            off_model, eval_rows, input_size, device, tags_map, progress_desc=f"Eval Control ({len(eval_rows)} img)"
        )
        official_res = {
            "kind": "control_official",
            "checkpoint": off_best.as_posix(),
            "best_epoch": off_meta["best_epoch"],
            "best_dev_miou": off_meta["best_dev_miou"],
            "eval_fingerprint": base_res["eval_fingerprint"],
            "conditions": off_conds,
        }
        write_json(study_dir / "control_official.json", official_res)
        print(
            f"Control (Mask chính thức) | 10K Val mIoU = {fmt_pct(off_conds['all']['miou'])} "
            f"(Δ HV−Chính thức = {fmt_delta(off_conds['all']['miou'], st_conds['all']['miou'])})",
            flush=True,
        )

    _banner("XUẤT BÁO CÁO ĐỐI CHỨNG 3 CHIỀU, BIỂU ĐỒ & ẢNH MINH HỌA")
    base_src = cfg["model"].get("baseline_source") or cfg["model"]["source"]
    base_rev = cfg["model"].get("baseline_revision") if "baseline_source" in cfg["model"] else cfg["model"].get("revision")
    base_model = load_model(base_src, device, base_rev).eval()
    examples = export_visual_examples(
        study_dir, eval_rows, tags_map, input_size, device, base_model, st_model, off_model, count=args.examples
    )
    pilot_hist_path = ckpt_root / "pilot_student" / "history.json"
    ctrl_hist_path = ckpt_root / "control_official" / "history.json"
    pilot_hist = read_json(pilot_hist_path) if pilot_hist_path.is_file() else None
    ctrl_hist = read_json(ctrl_hist_path) if ctrl_hist_path.is_file() else None
    md_path = export_study_report(
        study_name, study_dir, cfg, args.val_mode, len(train_student), len(dev_rows), eval_rows, leaked_ids,
        mask_audit, base_res, student_res, official_res, examples,
        pilot_tta_res=pilot_tta_res, pilot_history=pilot_hist, control_history=ctrl_hist,
    )

    b_m = base_res["conditions"]["all"]["miou"]
    s_m = student_res["conditions"]["all"]["miou"]
    t_m = pilot_tta_res["conditions"]["all"]["miou"] if pilot_tta_res is not None else None
    o_m = official_res["conditions"]["all"]["miou"] if official_res is not None else None
    write_json(study_dir / "summary.json", {
        "study": study_name,
        "config": str(args.config),
        "val_mode": args.val_mode,
        "input_size": input_size,
        "train_images": len(train_student),
        "dev_images": len(dev_rows),
        "eval_images": len(eval_rows),
        "leaked_removed": len(leaked_ids),
        "eval_fingerprint": base_res["eval_fingerprint"],
        "baseline_miou": b_m,
        "pilot_student_miou": s_m,
        "pilot_student_tta_miou": t_m,
        "student_vs_baseline_pp": 100.0 * (s_m - b_m),
        "control_official_miou": o_m,
        "student_minus_official_pp": None if o_m is None else 100.0 * (s_m - o_m),
        "pilot_checkpoint": student_res["checkpoint"],
        "control_checkpoint": official_res["checkpoint"] if official_res is not None else None,
    })

    print(f"\nHOÀN TẤT THÍ NGHIỆM M33 '{study_name}'!", flush=True)
    print(f"  - Baseline (10K Val)         : {fmt_pct(b_m)}")
    print(f"  - Pilot (Mask học viên)      : {fmt_pct(s_m)} ({fmt_delta(b_m, s_m)} vs Baseline)")
    if t_m is not None:
        print(f"  - Pilot + Upward MS-TTA      : {fmt_pct(t_m)} ({fmt_delta(b_m, t_m)} vs Baseline)")
    if o_m is not None:
        print(f"  - Control (Mask chính thức)  : {fmt_pct(o_m)} ({fmt_delta(b_m, o_m)} vs Baseline | Chênh HV−Chính thức: {fmt_delta(o_m, s_m)})")
    print(f"  - Báo cáo Markdown           : {md_path}")
    print(f"  - Bảng CSV 19 lớp            : {study_dir / 'per_class_3way.csv'}")
    print(f"  - Biểu đồ 19 lớp & điều kiện : {study_dir / 'per_class_comparison.png'}")
    if pilot_hist:
        print(f"  - Đường cong huấn luyện      : {study_dir / 'training_curves.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
