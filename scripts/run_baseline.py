"""Bước 1 · Khóa tập BDD100K 10K Val & chấm Baseline SegFormer-B0 (Cityscapes)."""

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.bootstrap import ensure_project_venv

ensure_project_venv(__file__)

from m33.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from m33.dataset import build_or_load_locked_val_split, split_fingerprint
from m33.labels import CLASSES
from m33.reporting import export_baseline_report, fmt_pct
from m33.tags import (
    SURFACE_LABELS,
    SURFACE_ORDER,
    TIMEOFDAY_LABELS,
    TIMEOFDAY_ORDER,
    WEATHER_LABELS,
    WEATHER_ORDER,
    load_condition_tags,
)


def parse_args():
    p = argparse.ArgumentParser(description="Chấm Baseline chuẩn (SegFormer-B0/Cityscapes) trên BDD100K 10K Val.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Tệp cấu hình JSON.")
    p.add_argument("--val-mode", choices=("split", "full10k"), default="split", help="split=798 eval khóa (mặc định), full10k=toàn bộ 998 ảnh 10K val.")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Ghi đè thiết bị chạy.")
    p.add_argument("--rebuild-split", action="store_true", help="Dựng lại tệp bdd10k_val_locked.json từ đầu.")
    return p.parse_args()


def main():
    args = parse_args()
    os.chdir(PROJECT)

    cfg = load_config(args.config)
    if args.device:
        cfg["model"]["device"] = args.device

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    print(f"[M33] Đã nạp {len(tags_map)} tag điều kiện (ngày/đêm, mưa/khô) từ {cfg['data']['tags_csv']}.", flush=True)

    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map, force_rebuild=args.rebuild_split)
    eval_rows = locked["eval_rows"] if args.val_mode == "split" else locked["all_rows"]
    print(
        f"[M33] Tập BDD100K 10K Val khóa sẵn sàng: tổng={locked['total_valid']} | "
        f"dev={locked['dev_count']} | eval={len(eval_rows)} (chế độ {args.val_mode}).",
        flush=True,
    )

    from m33.model import load_model, select_device
    from m33.trainer import evaluate_model_with_conditions

    device = select_device(cfg["model"]["device"])
    print(f"[M33] Đang nạp Baseline {cfg['model']['source']} trên {device}...", flush=True)
    model = load_model(cfg["model"]["source"], device, cfg["model"]["revision"]).eval()

    conds = evaluate_model_with_conditions(
        model,
        eval_rows,
        cfg["model"]["input_size"],
        device,
        tags_map,
        progress_desc=f"Baseline 10K ({len(eval_rows)} img)",
    )

    out_dir = resolve_path("reports/baseline_10k") if args.val_mode == "split" else resolve_path("reports/baseline_10k_full998")
    payload = {
        "kind": "baseline",
        "val_mode": args.val_mode,
        "device": str(device),
        "model": cfg["model"],
        "eval_count": len(eval_rows),
        "eval_fingerprint": split_fingerprint(eval_rows),
        "conditions": conds,
    }
    md_path, csv_path, chart_path = export_baseline_report(out_dir, payload)

    print(f"\n{'=' * 72}\nKẾT QUẢ BASELINE CHUẨN TRÊN BDD100K 10K VAL ({len(eval_rows)} ảnh · {args.val_mode})\n{'=' * 72}")
    print(f"  mIoU tổng ({conds['all']['classes_in_mean']}/19 lớp) : {fmt_pct(conds['all']['miou'])}")
    for lbl, bkt, order, lmap in (
        ("Ánh sáng", "timeofday", TIMEOFDAY_ORDER, TIMEOFDAY_LABELS),
        ("Mặt đường", "surface", SURFACE_ORDER, SURFACE_LABELS),
        ("Thời tiết", "weather", WEATHER_ORDER, WEATHER_LABELS),
    ):
        parts = [f"{lmap[k]}={fmt_pct(conds[bkt][k]['miou'])} (n={conds[bkt][k]['image_count']})" for k in order if conds[bkt][k]["image_count"] > 0]
        if parts:
            print(f"  {lbl:10s}: " + " | ".join(parts))
    print("\n  IoU từng lớp (19 lớp):")
    for cls in CLASSES:
        c = conds["all"]["classes"][cls]
        print(f"    {cls:14s} | GT={c['gt_pixels']:11,d} | IoU={fmt_pct(c['iou'])}")
    print(f"\nĐã xuất báo cáo Baseline:")
    print(f"  - Markdown : {md_path}")
    print(f"  - CSV 19 lớp: {csv_path}")
    print(f"  - Biểu đồ  : {chart_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
