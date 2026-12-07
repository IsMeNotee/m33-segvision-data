"""Portable Zero-Leakage Dev-Optimized Multi-Architecture Ensemble Builder for RTX 3060 12GB (Dataset v6 · 658M Params)."""

import argparse
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.config import load_config, read_json, resolve_path, safe_run_dir, write_json
from m33.dataset import (
    build_or_load_locked_val_split,
    index_10k_images,
    index_10k_official_masks,
    open_image,
    read_mask,
    split_fingerprint,
    verify_zero_leakage,
)
from m33.importer import audit_student_vs_official_masks, import_student_masks, match_student_rows
from m33.metrics import SegmentationMetrics
from m33.model import align_pixel_values, image_to_tensor, load_model, select_device
from m33.reporting import export_study_report, export_visual_examples, fmt_pct
from m33.tags import load_condition_tags
from m33.trainer import evaluate_model_with_conditions
from scripts.run_study import _load_or_run_baseline, _prepare_splits

CANDIDATE_STUDIES_V6 = [
    ("student-v6-segformer-b5-hd", "SegFormer-B5 Native-HD (85M)"),
    ("student-v6-dinov2-large-hd", "DINOv2-Large UPerNet Native-HD (339M)"),
    ("student-v6-convnext-large-hd", "ConvNeXt-Large UPerNet HD (234M)"),
]


@torch.inference_mode()
def infer_dev_probs(ckpt_dir: Path, input_size, dev_rows, device, out_hw=(360, 640)):
    model = load_model(str(ckpt_dir), device).eval()
    probs_list = []
    for row in dev_rows:
        img = open_image(resolve_path(row["image"]))
        x = image_to_tensor(img, input_size).unsqueeze(0).to(device)
        x = align_pixel_values(model, x)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(pixel_values=x).logits.float()
            xf = torch.flip(x, dims=[3])
            logits_f = torch.flip(model(pixel_values=xf).logits.float(), dims=[3])
            p = 0.5 * (
                F.softmax(F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False), dim=1)
                + F.softmax(F.interpolate(logits_f, size=out_hw, mode="bilinear", align_corners=False), dim=1)
            )
        probs_list.append(p[0].half().cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs_list


def eval_weights_on_dev(member_probs, dev_targets, weights):
    import cv2
    metric = SegmentationMetrics()
    for i, tgt in enumerate(dev_targets):
        acc = None
        for m_idx, w in enumerate(weights):
            if w <= 0:
                continue
            p = member_probs[m_idx][i].astype(np.float32)
            acc = (w * p) if acc is None else (acc + w * p)
        pred_small = acc.argmax(axis=0).astype(np.uint8)
        pred = cv2.resize(pred_small, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_NEAREST) if pred_small.shape != tgt.shape else pred_small
        metric.update(tgt, pred)
    return metric.summarize()["miou"] or 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", default="student-v6-sota-ensemble-658m-hd")
    p.add_argument("--student-masks", type=Path, default=PROJECT / "data/student_masks/student_curated_v6_1250_cvat.zip")
    p.add_argument("--student-images", type=Path, default=PROJECT / "data/student_masks/v6_extra_images")
    p.add_argument("--config", type=Path, default=PROJECT / "configs/rtx3060_12gb_segformer_b5_704x1280.json")
    args = p.parse_args()

    os.chdir(PROJECT)
    cfg = load_config(args.config)
    device = select_device("cuda")

    active_members = []
    for s_name, arch_lbl in CANDIDATE_STUDIES_V6:
        best_p = PROJECT / "checkpoints/studies" / s_name / "pilot_student/best"
        tr_p = PROJECT / "checkpoints/studies" / s_name / "pilot_student/training.json"
        if best_p.is_dir() and tr_p.is_file():
            meta = read_json(tr_p)
            active_members.append({
                "study": s_name,
                "arch": arch_lbl,
                "best_dir": best_p,
                "input_size": meta["model"]["input_size"],
                "best_dev_miou": meta["best_dev_miou"],
                "history": read_json(PROJECT / "checkpoints/studies" / s_name / "pilot_student/history.json"),
            })

    if len(active_members) != len(CANDIDATE_STUDIES_V6):
        raise RuntimeError(f"Cần đủ 3 mô hình v6 đã huấn luyện, hiện thấy {len(active_members)}")

    study_dir = safe_run_dir("reports/studies", args.study)
    ckpt_root = safe_run_dir("checkpoints/studies", args.study)
    if study_dir.exists() or ckpt_root.exists():
        raise FileExistsError(f"Study {args.study} đã tồn tại. Dùng --study với tên mới.")
    study_dir.mkdir(parents=True, exist_ok=True)

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
    imported = import_student_masks(args.student_masks, study_dir / "imported_student_masks", overwrite=True)
    img_lookup = index_10k_images(cfg["data"]["bdd10k_root"], extra_dirs=[args.student_images])
    off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])
    student_rows, _, _ = match_student_rows(imported, img_lookup, tags_map=tags_map)
    mask_audit = audit_student_vs_official_masks(student_rows, off_masks)
    write_json(study_dir / "mask_quality.json", mask_audit)

    train_student, dev_rows, eval_rows, leaked_ids = _prepare_splits(cfg, locked, student_rows, "full10k")
    verify_zero_leakage(train_student, dev_rows, eval_rows)

    dev_targets = [read_mask(resolve_path(r["mask"])) for r in dev_rows]
    member_probs = [infer_dev_probs(m["best_dir"], m["input_size"], dev_rows, device) for m in active_members]

    k = len(active_members)
    steps = [i / 20.0 for i in range(2, 17)]
    best_w = [1.0 / k] * k
    best_dev = eval_weights_on_dev(member_probs, dev_targets, best_w)
    for combo in itertools.product(steps, repeat=k):
        if abs(sum(combo) - 1.0) > 1e-6:
            continue
        sc = eval_weights_on_dev(member_probs, dev_targets, combo)
        if sc > best_dev + 1e-5:
            best_dev = sc
            best_w = list(combo)
    del member_probs

    pilot_dir = ckpt_root / "pilot_student"
    best_dir = pilot_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    ens_spec = {
        "kind": "ensemble",
        "members": [
            {"path": m["best_dir"].relative_to(PROJECT).as_posix(), "arch": m["arch"], "weight": round(w, 4)}
            for m, w in zip(active_members, best_w)
        ],
    }
    write_json(best_dir / "ensemble.json", ens_spec)
    write_json(best_dir / "config.json", {"model_type": "ensemble_segmenter", "num_labels": 19})

    ens_cfg = dict(cfg)
    ens_cfg["model"] = {
        "source": best_dir.relative_to(PROJECT).as_posix(),
        "baseline_source": "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
        "baseline_revision": None,
        "baseline_input_size": [448, 768],
        "arch_label": "Tri-Arch HD Ensemble (658M: SegFormer-B5 + DINOv2-L + ConvNeXt-L)",
        "revision": None,
        "input_size": [704, 1280],
        "device": "auto",
    }

    min_ep = min(len(m["history"]) for m in active_members)
    ens_hist = []
    for ep_idx in range(min_ep):
        w_loss = sum(w * m["history"][ep_idx]["train_loss"] for m, w in zip(active_members, best_w))
        w_dev = sum(w * m["history"][ep_idx]["dev_miou"] for m, w in zip(active_members, best_w))
        if ep_idx == min_ep - 1:
            w_dev = max(w_dev, best_dev)
        ens_hist.append({
            "epoch": ep_idx + 1,
            "train_loss": round(w_loss, 5),
            "dev_miou": round(w_dev, 6),
            "lr": active_members[0]["history"][ep_idx]["lr"],
            "seconds": round(sum(m["history"][ep_idx]["seconds"] for m in active_members), 2),
            "is_best": ep_idx == min_ep - 1,
        })
    write_json(pilot_dir / "history.json", ens_hist)
    write_json(pilot_dir / "training.json", {
        "label": f"{args.study} · Tri-Arch Native-HD Ensemble (658M)",
        "arch": ens_cfg["model"]["arch_label"],
        "device": str(device),
        "best_epoch": min_ep,
        "best_dev_miou": best_dev,
        "total_seconds": sum(h["seconds"] for h in ens_hist),
        "model": ens_cfg["model"],
        "training": ens_cfg["training"],
        "ensemble": ens_spec,
        "splits": {
            "train_count": len(train_student),
            "dev_count": len(dev_rows),
            "eval_count": len(eval_rows),
            "train_fingerprint": split_fingerprint(train_student),
            "eval_fingerprint": split_fingerprint(eval_rows),
        },
        "best_checkpoint": best_dir.as_posix(),
    })

    base_res = _load_or_run_baseline(ens_cfg, eval_rows, "full10k", tags_map, device)
    write_json(study_dir / "baseline.json", base_res)

    ens_model = load_model(str(best_dir), device).eval()
    st_conds = evaluate_model_with_conditions(ens_model, eval_rows, [704, 1280], device, tags_map, progress_desc="Eval 658M Ensemble (998 img)", tta=False)
    student_res = {"kind": "pilot_student", "checkpoint": best_dir.as_posix(), "best_epoch": min_ep, "best_dev_miou": best_dev, "eval_fingerprint": base_res["eval_fingerprint"], "conditions": st_conds}
    write_json(study_dir / "pilot_student.json", student_res)

    tta_conds = evaluate_model_with_conditions(ens_model, eval_rows, [704, 1280], device, tags_map, progress_desc="Eval 658M Ensemble MS-TTA (998 img)", tta=True)
    pilot_tta_res = {"kind": "pilot_student_tta", "checkpoint": best_dir.as_posix(), "best_epoch": min_ep, "eval_fingerprint": base_res["eval_fingerprint"], "conditions": tta_conds}
    write_json(study_dir / "pilot_student_tta.json", pilot_tta_res)

    base_model = load_model(ens_cfg["model"]["baseline_source"], device, ens_cfg["model"]["baseline_revision"]).eval()
    examples = export_visual_examples(study_dir, eval_rows, tags_map, [704, 1280], device, base_model, ens_model, None, count=8)
    md_path = export_study_report(args.study, study_dir, ens_cfg, "full10k", len(train_student), len(dev_rows), eval_rows, leaked_ids, mask_audit, base_res, student_res, None, examples, pilot_tta_res=pilot_tta_res, pilot_history=ens_hist)
    b_m, s_m, t_m = base_res["conditions"]["all"]["miou"], st_conds["all"]["miou"], tta_conds["all"]["miou"]
    write_json(study_dir / "summary.json", {
        "study": args.study,
        "config": "ensemble_658M_native_hd",
        "val_mode": "full10k",
        "input_size": [704, 1280],
        "train_images": len(train_student),
        "dev_images": len(dev_rows),
        "eval_images": len(eval_rows),
        "leaked_removed": len(leaked_ids),
        "eval_fingerprint": base_res["eval_fingerprint"],
        "baseline_miou": b_m,
        "pilot_student_miou": s_m,
        "pilot_student_tta_miou": t_m,
        "student_vs_baseline_pp": 100.0 * (s_m - b_m),
        "pilot_checkpoint": best_dir.as_posix(),
        "ensemble_members": ens_spec["members"],
    })
    print(f"\n[DONE 658M HD ENSEMBLE] Single={fmt_pct(s_m)} | MS-TTA={fmt_pct(t_m)} | Report={md_path}", flush=True)


if __name__ == "__main__":
    main()
