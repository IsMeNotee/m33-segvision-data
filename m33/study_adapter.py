"""Adapter mapping new m33-bdd100k-segmentation studies (Pilot & Control) to the rich M33 SegVision Dashboard."""

import csv
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, load_config, read_json, resolve_path
from .dataset import build_or_load_locked_val_split
from .tags import load_condition_tags

ROLE_SUFFIXES = (
    ("pilot_student", "pilot"),
    ("control_official", "control"),
)


def parse_run_id(run_id):
    """Split '<study>__pilot' or '<study>__control' -> (study_name, role_dir, role_short)."""
    if "__" in run_id:
        study, short = run_id.rsplit("__", 1)
        role_dir = "pilot_student" if short == "pilot" else "control_official"
        return study, role_dir, short
    return run_id, "pilot_student", "pilot"


def completed_runs():
    """List all trained study checkpoints (both Pilot student & Control official) in checkpoints/studies/."""
    root = resolve_path("checkpoints/studies")
    runs = []
    if root.is_dir():
        for study_dir in sorted(root.iterdir()):
            if not study_dir.is_dir():
                continue
            for role_dir, short in ROLE_SUFFIXES:
                rdir = study_dir / role_dir
                best = rdir / "best"
                if (rdir / "training.json").is_file() and (
                    (best / "config.json").is_file() or (best / "ensemble.json").is_file()
                ):
                    if any((best / f).is_file() for f in ("model.safetensors", "pytorch_model.bin", "ensemble.json")):
                        runs.append(f"{study_dir.name}__{short}")
    return runs


def read_run(run_id):
    """Return (best_checkpoint_path, normalized_info_dict) for the rich M33 SegVision dashboard."""
    study, role_dir, short = parse_run_id(run_id)
    rdir = resolve_path("checkpoints/studies") / study / role_dir
    best = rdir / "best"
    meta = read_json(rdir / "training.json")

    base_cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg = {
        "model": meta.get("model") or base_cfg["model"],
        "data": base_cfg["data"],
        "training": meta.get("training") or base_cfg["training"],
    }

    # Read baseline dev / eval mIoU if present in study report
    sdir = resolve_path("reports/studies") / study
    base_miou = None
    if (sdir / "baseline.json").is_file():
        try:
            base_miou = read_json(sdir / "baseline.json")["conditions"]["all"]["miou"]
        except Exception:
            pass

    eval_cnt = int(meta.get("splits", {}).get("eval_count", 798))
    cfg["_eval_count"] = eval_cnt

    info = {
        "config": cfg,
        "best_epoch": meta.get("best_epoch", 1),
        "best_dev_miou": meta.get("best_dev_miou"),
        "baseline_dev_miou": base_miou,
        "device": meta.get("device", "cuda"),
        "label": meta.get("label", run_id),
        "arch": meta.get("arch", cfg["model"].get("arch_label", cfg["model"].get("source", "SegFormer"))),
        "role": short,
        "study": study,
        "splits": {
            "eval": {"fingerprint": meta.get("splits", {}).get("eval_fingerprint", ""), "count": eval_cnt},
            "train": {"count": meta.get("splits", {}).get("train_count", 100)},
            "dev": {"count": meta.get("splits", {}).get("dev_count", 200)},
        },
    }
    return best, info


def load_pilot(run_id, cfg=None, rows=None):
    return read_run(run_id)


def load_eval_rows(cfg):
    """Load locked BDD100K 10K Val rows (all 998 for full10k studies, or 798 for legacy split studies)."""
    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
    use_full = int(cfg.get("_eval_count", 0)) >= 900 or ("student_dev_fraction" in cfg.get("data", {}))
    src_rows = locked["all_rows"] if use_full else locked["eval_rows"]
    rows = []
    for r in src_rows:
        item = dict(r)
        item["image"] = str(resolve_path(r["image"]))
        item["mask"] = str(resolve_path(r["mask"]))
        item["group"] = r.get("timeofday", "unknown")
        rows.append(item)
    return rows


def read_study_scores(run_id):
    """Read Baseline and Pilot/Control mIoU (+ optional MS-TTA) from reports/studies/<study>/."""
    study, _role_dir, short = parse_run_id(run_id)
    sdir = resolve_path("reports/studies") / study
    values = {}
    try:
        if (sdir / "baseline.json").is_file():
            values["baseline"] = float(read_json(sdir / "baseline.json")["conditions"]["all"]["miou"])
        target_file = "pilot_student.json" if short == "pilot" else "control_official.json"
        if (sdir / target_file).is_file():
            values["pilot"] = float(read_json(sdir / target_file)["conditions"]["all"]["miou"])
        if short == "pilot" and (sdir / "pilot_student_tta.json").is_file():
            values["pilot_tta"] = float(read_json(sdir / "pilot_student_tta.json")["conditions"]["all"]["miou"])
    except Exception:
        pass
    return values


def read_study_per_class(run_id):
    """Read 19-class IoU rows from reports/studies/<study>/per_class_3way.csv for the analytics page."""
    study, _role_dir, short = parse_run_id(run_id)
    csv_path = resolve_path("reports/studies") / study / "per_class_3way.csv"
    rows = []
    if not csv_path.is_file():
        return rows
    val_col = "student_pilot_iou" if short == "pilot" else "official_control_iou"
    delta_col = "delta_student_vs_base_pp" if short == "pilot" else "delta_official_vs_base_pp"
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gt_px = int(float(r.get("gt_pixels_val") or 0))
                b_iou = float(r["baseline_iou"]) if r.get("baseline_iou") not in (None, "") else None
                p_iou = float(r[val_col]) if r.get(val_col) not in (None, "") else None
                delta = float(r[delta_col]) if r.get(delta_col) not in (None, "") else None
                rows.append({
                    "class": r["class"],
                    "gt": gt_px,
                    "base": b_iou,
                    "pilot": p_iou,
                    "delta": delta,
                })
    except Exception:
        rows = []
    return rows


def read_study_history(run_id):
    """Adapt m33/trainer.py history.json into the schema expected by M33 SegVision's matplotlib curves."""
    study, role_dir, _short = parse_run_id(run_id)
    hist_path = resolve_path("checkpoints/studies") / study / role_dir / "history.json"
    if not hist_path.is_file():
        return []
    try:
        raw = read_json(hist_path)
        adapted = []
        for item in raw:
            dev_m = item.get("dev_miou")
            adapted.append({
                "epoch": item.get("epoch"),
                "loss_per_pixel": item.get("train_loss"),
                "dev_miou": {"all": dev_m} if isinstance(dev_m, (int, float)) else dev_m,
                "lr": item.get("lr"),
            })
        return adapted
    except Exception:
        return []


def study_report_folder(run_id):
    study, role_dir, _short = parse_run_id(run_id)
    rep = resolve_path("reports/studies") / study
    if rep.is_dir():
        return rep
    return resolve_path("checkpoints/studies") / study / role_dir


def format_score(value):
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def format_delta(before, after):
    if before is None or after is None:
        return "n/a"
    return f"{100.0 * (after - before):+.2f} pp"
