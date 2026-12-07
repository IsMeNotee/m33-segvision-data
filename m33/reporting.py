"""Report, CSV, 2-row chart, and 5-column visual comparison exporter for M33."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .config import resolve_path, write_json
from .dataset import open_image, read_mask
from .inference import render_overlay
from .labels import CLASSES
from .model import predict_mask
from .tags import (
    SURFACE_LABELS,
    SURFACE_ORDER,
    TIMEOFDAY_LABELS,
    TIMEOFDAY_ORDER,
    WEATHER_LABELS,
    WEATHER_ORDER,
)


def fmt_pct(val):
    return "n/a" if val is None else f"{100.0 * val:.2f}%"


def fmt_delta(before, after):
    if before is None or after is None:
        return "n/a"
    diff = 100.0 * (after - before)
    return f"{diff:+.2f} đpt"


def _write_panel(out_path, panels, footer_text):
    tile_w = 360
    tile_h = max(1, round(panels[0][1].height * tile_w / panels[0][1].width))
    canvas = Image.new("RGB", (tile_w * len(panels), tile_h + 56), (17, 24, 39))
    draw = ImageDraw.Draw(canvas)
    for idx, (title, img) in enumerate(panels):
        x0 = idx * tile_w
        draw.text((x0 + 12, 8), title, fill=(248, 250, 252))
        canvas.paste(img.resize((tile_w, tile_h), Image.Resampling.LANCZOS), (x0, 28))
    draw.text((12, tile_h + 35), footer_text, fill=(203, 213, 225))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def select_diverse_examples(eval_rows, tags_map, count=6):
    """Pick representative BDD100K 10K Val samples spanning Night, Rainy/Wet, Dawn/Dusk, and Day."""
    buckets = [
        [r for r in eval_rows if tags_map.get(r["id"], {}).get("timeofday") == "night"],
        [r for r in eval_rows if tags_map.get(r["id"], {}).get("weather") == "rainy"],
        [r for r in eval_rows if tags_map.get(r["id"], {}).get("weather") == "snowy" and tags_map.get(r["id"], {}).get("surface") == "wet"],
        [r for r in eval_rows if tags_map.get(r["id"], {}).get("timeofday") == "other"],
        [r for r in eval_rows if tags_map.get(r["id"], {}).get("timeofday") == "day" and tags_map.get(r["id"], {}).get("surface") == "dry"],
    ]
    selected, seen = [], set()
    while len(selected) < min(count, len(eval_rows)):
        progressed = False
        for b in buckets:
            while b and b[0]["id"] in seen:
                b.pop(0)
            if b and len(selected) < count:
                item = b.pop(0)
                seen.add(item["id"])
                selected.append(item)
                progressed = True
        if not progressed:
            break
    return selected


def save_baseline_chart(out_path, conds, title_suffix="BDD100K 10K Val"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_m = conds["all"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 9.0), dpi=130, gridspec_kw={"height_ratios": [1.4, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    names, vals, cols = [], [], []
    for cls in CLASSES:
        if all_m["classes"][cls]["gt_pixels"] <= 0:
            continue
        v = 100.0 * (all_m["classes"][cls]["iou"] or 0.0)
        names.append(cls)
        vals.append(v)
        cols.append("#10B981" if v >= 60 else ("#2563EB" if v >= 35 else "#F59E0B"))

    x = np.arange(len(names))
    bars1 = ax1.bar(x, vals, width=0.62, color=cols)
    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#1E293B")
    ax1.axhline(100.0 * (all_m["miou"] or 0.0), color="#EF4444", linestyle="--", linewidth=1.3, label=f"mIoU tổng = {fmt_pct(all_m['miou'])}")
    ax1.set_title(f"M33 · Baseline SegFormer-B0 (Cityscapes) — IoU 19 lớp trên {title_suffix}", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("IoU (%)", fontsize=9.5, color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 106)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC")

    cond_specs = [
        ("Toàn tập", ("all", None), "#2563EB"),
        ("Ban ngày", ("timeofday", "day"), "#0EA5E9"),
        ("Hoàng hôn", ("timeofday", "other"), "#F59E0B"),
        ("Ban đêm", ("timeofday", "night"), "#6366F1"),
        ("Đường khô", ("surface", "dry"), "#10B981"),
        ("Mưa / Ướt / Tuyết", ("surface", "wet"), "#EF4444"),
        ("Trời mưa", ("weather", "rainy"), "#DC2626"),
        ("Có tuyết", ("weather", "snowy"), "#38BDF8"),
    ]
    clabels, cvals, ccols = [], [], []
    for label, (bkt, key), color in cond_specs:
        item = conds["all"] if bkt == "all" else conds[bkt].get(key)
        if not item or item["image_count"] == 0 or item["miou"] is None:
            continue
        clabels.append(f"{label}\n(n={item['image_count']})")
        cvals.append(100.0 * item["miou"])
        ccols.append(color)

    xc = np.arange(len(clabels))
    bars2 = ax2.bar(xc, cvals, width=0.55, color=ccols)
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.set_title("Baseline mIoU phân theo điều kiện Ánh sáng (Ngày/Đêm) & Mặt đường / Thời tiết (Khô/Mưa/Tuyết)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("mIoU (%)", fontsize=9.5, color="#334155")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=8.5)
    ax2.set_ylim(0, max(cvals + [50.0]) + 12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def export_baseline_report(out_dir, baseline_payload):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conds = baseline_payload["conditions"]
    all_m = conds["all"]

    write_json(out_dir / "baseline.json", baseline_payload)

    csv_path = out_dir / "baseline_per_class.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt_pixels", "pred_pixels", "baseline_iou"])
        for cls in CLASSES:
            c = all_m["classes"][cls]
            w.writerow([cls, c["gt_pixels"], c["pred_pixels"], c["iou"]])

    chart_path = out_dir / "baseline_overview.png"
    save_baseline_chart(chart_path, conds, f"BDD100K 10K Val ({all_m['image_count']} ảnh)")

    lines = [
        "# M33 · Báo cáo Baseline chuẩn trên BDD100K 10K Val",
        "",
        f"- **Mô hình Baseline**: `{baseline_payload['model']['source']}` (chưa train trên BDD100K, revision `{baseline_payload['model']['revision']}`)",
        f"- **Kích thước đầu vào**: `{baseline_payload['model']['input_size'][0]} × {baseline_payload['model']['input_size'][1]}` | Chế độ đánh giá: `{baseline_payload['val_mode']}`",
        f"- **Số ảnh BDD100K 10K Val**: **{all_m['image_count']} ảnh** (đủ **{all_m['classes_in_mean']}/19 lớp** có GT)",
        f"- **Chữ ký tập đánh giá (SHA-256)**: `{baseline_payload['eval_fingerprint']}`",
        f"- **Baseline mIoU tổng**: **`{fmt_pct(all_m['miou'])}`** | Pixel Accuracy: **`{fmt_pct(all_m['pixel_accuracy'])}`**",
        "",
        "## 1. Baseline mIoU theo điều kiện Ngày/Đêm & Mưa/Khô",
        "",
        "![Tổng quan Baseline 10K Val](baseline_overview.png)",
        "",
        "| Nhóm điều kiện | Giá trị | Số ảnh | Lớp GT | Baseline mIoU | Chênh vs Toàn tập |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for grp_title, bucket, order, labels_map in (
        ("Ánh sáng", "timeofday", TIMEOFDAY_ORDER, TIMEOFDAY_LABELS),
        ("Mặt đường", "surface", SURFACE_ORDER, SURFACE_LABELS),
        ("Thời tiết", "weather", WEATHER_ORDER, WEATHER_LABELS),
    ):
        for k in order:
            item = conds[bucket].get(k)
            if not item or item["image_count"] == 0:
                continue
            lines.append(
                f"| {grp_title} | {labels_map[k]} | {item['image_count']} | {item['classes_in_mean']} | "
                f"**{fmt_pct(item['miou'])}** | {fmt_delta(all_m['miou'], item['miou'])} |"
            )

    lines.extend([
        "",
        "## 2. Baseline IoU chi tiết đủ 19 lớp BDD100K",
        "",
        "| Lớp BDD100K | Pixel GT | Pixel dự đoán | Baseline IoU |",
        "|---|---:|---:|---:|",
    ])
    for cls in CLASSES:
        c = all_m["classes"][cls]
        lines.append(f"| `{cls}` | {c['gt_pixels']:,} | {c['pred_pixels']:,} | **{fmt_pct(c['iou'])}** |")

    md_path = out_dir / "baseline_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, csv_path, chart_path


def save_3way_chart(out_path, base_conds, student_conds, official_conds, study_name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    b_all, s_all = base_conds["all"], student_conds["all"]
    o_all = official_conds["all"] if official_conds is not None else None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14.0, 9.4), dpi=130, gridspec_kw={"height_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    names, bv, sv, ov = [], [], [], []
    for cls in CLASSES:
        if b_all["classes"][cls]["gt_pixels"] <= 0:
            continue
        names.append(cls)
        bv.append(100.0 * (b_all["classes"][cls]["iou"] or 0.0))
        sv.append(100.0 * (s_all["classes"][cls]["iou"] or 0.0))
        if o_all is not None:
            ov.append(100.0 * (o_all["classes"][cls]["iou"] or 0.0))

    x = np.arange(len(names))
    if o_all is not None:
        w = 0.27
        ax1.bar(x - w, bv, width=w, color="#94A3B8", label=f"Baseline ({fmt_pct(b_all['miou'])})")
        ax1.bar(x, sv, width=w, color="#2563EB", label=f"Pilot · Mask học viên ({fmt_pct(s_all['miou'])})")
        ax1.bar(x + w, ov, width=w, color="#10B981", label=f"Control · Mask chính thức ({fmt_pct(o_all['miou'])})")
    else:
        w = 0.36
        ax1.bar(x - w / 2, bv, width=w, color="#94A3B8", label=f"Baseline ({fmt_pct(b_all['miou'])})")
        ax1.bar(x + w / 2, sv, width=w, color="#2563EB", label=f"Pilot · Mask học viên ({fmt_pct(s_all['miou'])})")

    ax1.set_title(f"M33 · So sánh IoU từng lớp trên BDD100K 10K Val ({study_name})", fontsize=12, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_ylabel("IoU (%)", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=28, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC")

    cond_specs = [
        ("Toàn tập", ("all", None)),
        ("Ban ngày", ("timeofday", "day")),
        ("Hoàng hôn", ("timeofday", "other")),
        ("Ban đêm", ("timeofday", "night")),
        ("Đường khô", ("surface", "dry")),
        ("Mưa / Ướt / Tuyết", ("surface", "wet")),
        ("Trời mưa", ("weather", "rainy")),
    ]
    clabels, cb, cs, co = [], [], [], []
    for title, (bkt, key) in cond_specs:
        bi = base_conds["all"] if bkt == "all" else base_conds[bkt].get(key)
        if not bi or bi["image_count"] == 0 or bi["miou"] is None:
            continue
        si = student_conds["all"] if bkt == "all" else student_conds[bkt][key]
        clabels.append(f"{title}\n(n={bi['image_count']})")
        cb.append(100.0 * bi["miou"])
        cs.append(100.0 * (si["miou"] or 0.0))
        if official_conds is not None:
            oi = official_conds["all"] if bkt == "all" else official_conds[bkt][key]
            co.append(100.0 * (oi["miou"] or 0.0))

    xc = np.arange(len(clabels))
    if official_conds is not None and clabels:
        wc = 0.26
        g1 = ax2.bar(xc - wc, cb, width=wc, color="#94A3B8", label="Baseline")
        g2 = ax2.bar(xc, cs, width=wc, color="#2563EB", label="Mask học viên")
        g3 = ax2.bar(xc + wc, co, width=wc, color="#10B981", label="Mask chính thức")
        for grp in (g1, g2, g3):
            for bar in grp:
                v = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    elif clabels:
        wc = 0.34
        g1 = ax2.bar(xc - wc / 2, cb, width=wc, color="#94A3B8", label="Baseline")
        g2 = ax2.bar(xc + wc / 2, cs, width=wc, color="#2563EB", label="Mask học viên")
        for grp in (g1, g2):
            for bar in grp:
                v = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_title("mIoU phân theo điều kiện Ngày / Hoàng hôn / Đêm và Đường khô / Mưa-Ướt-Tuyết", fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
    ax2.set_ylabel("mIoU (%)", fontsize=9.5)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(clabels, fontsize=8.5)
    ax2.set_ylim(0, max(cb + cs + co + [50.0]) + 12)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.5)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def export_visual_examples(study_dir, eval_rows, tags_map, input_size, device, base_model, student_model, official_model=None, count=6):
    if count <= 0:
        return []
    study_dir = Path(study_dir)
    selected = select_diverse_examples(eval_rows, tags_map, count=count)
    rel_list = []
    for row in selected:
        img = open_image(resolve_path(row["image"]))
        gt = read_mask(resolve_path(row["mask"]), img.size)
        b_pred = predict_mask(base_model, img, input_size, device)
        s_pred = predict_mask(student_model, img, input_size, device)
        panels = [
            ("Anh goc", img),
            ("Ground Truth 10K", render_overlay(img, gt)),
            ("Baseline", render_overlay(img, b_pred)),
            ("Pilot (Mask hoc vien)", render_overlay(img, s_pred)),
        ]
        if official_model is not None:
            o_pred = predict_mask(official_model, img, input_size, device)
            panels.append(("Control (Mask chinh thuc)", render_overlay(img, o_pred)))
        t = tags_map.get(row["id"], {})
        cond_txt = f"{t.get('timeofday', 'unknown')} / {t.get('weather', 'unknown')} / {t.get('surface', 'unknown')}"
        rel = Path("examples") / f"{row['id']}.png"
        _write_panel(study_dir / rel, panels, f"{row['id']} | {cond_txt}")
        rel_list.append((row["id"], cond_txt, rel.as_posix()))
    return rel_list


def _condition_table(title, bucket, order, labels_map, base_c, st_c, off_c):
    rows = []
    for k in order:
        b = base_c[bucket].get(k)
        if not b or b["image_count"] == 0:
            continue
        s = st_c[bucket][k]
        if off_c is not None:
            o = off_c[bucket][k]
            rows.append(
                f"| {labels_map[k]} | {b['image_count']} | {b['classes_in_mean']} | {fmt_pct(b['miou'])} | "
                f"**{fmt_pct(s['miou'])}** | {fmt_delta(b['miou'], s['miou'])} | {fmt_pct(o['miou'])} | {fmt_delta(o['miou'], s['miou'])} |"
            )
        else:
            rows.append(
                f"| {labels_map[k]} | {b['image_count']} | {b['classes_in_mean']} | {fmt_pct(b['miou'])} | "
                f"**{fmt_pct(s['miou'])}** | {fmt_delta(b['miou'], s['miou'])} |"
            )
    if not rows:
        return []
    head = (
        ["| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
        if off_c is not None
        else ["| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |",
              "|---|---:|---:|---:|---:|---:|"]
    )
    return ["", f"### {title}", "", *head, *rows]


def save_training_curves(out_path, pilot_history, control_history=None, study_name="", dev_count=None):
    """Plot Loss and Dev mIoU curves per epoch for Pilot (student) vs Control (official)."""
    if not pilot_history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.4), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")

    pe = [h["epoch"] for h in pilot_history]
    pl = [h["train_loss"] for h in pilot_history]
    pm = [100.0 * h["dev_miou"] for h in pilot_history]

    ax1.plot(pe, pl, "-o", markersize=4, linewidth=2.0, color="#2563EB", label="Pilot · Mask học viên")
    ax2.plot(pe, pm, "-o", markersize=4, linewidth=2.0, color="#2563EB", label=f"Pilot · Mask HV (đỉnh {max(pm):.2f}%)")

    if control_history:
        ce = [h["epoch"] for h in control_history]
        cl = [h["train_loss"] for h in control_history]
        cm = [100.0 * h["dev_miou"] for h in control_history]
        ax1.plot(ce, cl, "-s", markersize=4, linewidth=2.0, color="#10B981", label="Control · Mask chính thức")
        ax2.plot(ce, cm, "-s", markersize=4, linewidth=2.0, color="#10B981", label=f"Control · Chính thức (đỉnh {max(cm):.2f}%)")

    ax1.set_title(f"Train Loss theo Epoch ({study_name})", fontsize=11, fontweight="bold", color="#0F172A")
    ax1.set_xlabel("Epoch", fontsize=9.5)
    ax1.set_ylabel("Loss (CE + Dice)", fontsize=9.5)
    ax1.grid(linestyle="--", alpha=0.35, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="#F8FAFC", fontsize=8.5)

    dev_lbl = f"({dev_count} ảnh)" if dev_count else "(Dev)"
    ax2.set_title(f"Dev mIoU {dev_lbl} theo Epoch", fontsize=11, fontweight="bold", color="#0F172A")
    ax2.set_xlabel("Epoch", fontsize=9.5)
    ax2.set_ylabel("Dev mIoU (%)", fontsize=9.5)
    ax2.grid(linestyle="--", alpha=0.35, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", fontsize=8.5)

    fig.tight_layout(pad=1.3)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def export_study_report(
    study_name, study_dir, cfg, val_mode, train_count, dev_count, eval_rows, leaked_ids,
    mask_audit, base_res, student_res, official_res, examples,
    pilot_tta_res=None, pilot_history=None, control_history=None,
):
    study_dir = Path(study_dir)
    bc, sc = base_res["conditions"], student_res["conditions"]
    oc = official_res["conditions"] if official_res is not None else None
    b_all, s_all = bc["all"], sc["all"]
    o_all = oc["all"] if oc is not None else None
    t_all = pilot_tta_res["conditions"]["all"] if pilot_tta_res is not None else None
    h, w = cfg["model"]["input_size"]

    save_3way_chart(study_dir / "per_class_comparison.png", bc, sc, oc, study_name)
    has_curves = bool(pilot_history)
    if has_curves:
        save_training_curves(study_dir / "training_curves.png", pilot_history, control_history, study_name, dev_count=dev_count)

    csv_path = study_dir / "per_class_3way.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f)
        wr.writerow([
            "class", "gt_pixels_val", "student_train_pixels",
            "baseline_iou", "student_pilot_iou", "delta_student_vs_base_pp",
            "official_control_iou", "delta_official_vs_base_pp", "gap_student_minus_official_pp",
        ])
        for cls in CLASSES:
            gt_px = b_all["classes"][cls]["gt_pixels"]
            st_px = mask_audit["student_class_pixels"].get(cls, 0)
            bi, si = b_all["classes"][cls]["iou"], s_all["classes"][cls]["iou"]
            oi = o_all["classes"][cls]["iou"] if o_all is not None else None
            d_sb = None if (bi is None or si is None) else round(100.0 * (si - bi), 4)
            d_ob = None if (bi is None or oi is None) else round(100.0 * (oi - bi), 4)
            g_so = None if (si is None or oi is None) else round(100.0 * (si - oi), 4)
            wr.writerow([cls, gt_px, st_px, bi, si, d_sb, oi, d_ob, g_so])

    lines = [
        f"# M33 · Báo cáo đối chứng chất lượng mask học viên (`{study_name}`)",
        "",
        "## 1. Tổng hợp kết quả trên BDD100K 10K Val",
        "",
        f"- **Baseline**: `{cfg['model']['source']}` (chưa train trên BDD100K, revision `{cfg['model']['revision']}`)",
        f"- **Cấu hình cố định**: `{h} × {w}`, `seed = {cfg['data']['seed']}`, `epochs <= {cfg['training']['epochs']}`, "
        f"`LR = {cfg['training']['learning_rate']}` (`head × {cfg['training']['decode_head_lr_mult']}`), `CE + Dice ({cfg['training']['dice_weight']})`, `EMA ({cfg['training']['ema_decay']})`.",
        f"- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = {train_count}` ảnh | `dev = {dev_count}` ảnh | "
        f"`eval (10K Val khóa) = {len(eval_rows)}` ảnh (`{b_all['classes_in_mean']}/19` lớp có GT, chế độ `{val_mode}`) | "
        f"ảnh trùng loại khỏi eval = `{len(leaked_ids)}`.",
        f"- **Chữ ký tập đánh giá (SHA-256)**: `{base_res['eval_fingerprint']}`",
        "",
        "| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **{fmt_pct(b_all['miou'])}** | — | — |",
        f"| **Pilot · Mask học viên** | Mask học viên ({mask_audit['coverage_pct']:.1f}% phủ pixel) | {train_count} | {student_res['best_epoch']} | "
        f"**{fmt_pct(s_all['miou'])}** | **{fmt_delta(b_all['miou'], s_all['miou'])}** | "
        f"{fmt_delta(o_all['miou'], s_all['miou']) if o_all is not None else '—'} |",
    ]
    if t_all is not None:
        lines.append(
            f"| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | {train_count} | {student_res['best_epoch']} | "
            f"**{fmt_pct(t_all['miou'])}** | **{fmt_delta(b_all['miou'], t_all['miou'])}** | "
            f"{fmt_delta(o_all['miou'], t_all['miou']) if o_all is not None else '—'} |"
        )
    if o_all is not None:
        g_st = s_all["miou"] - b_all["miou"]
        g_of = o_all["miou"] - b_all["miou"]
        retain = f"{100.0 * g_st / g_of:.1f}%" if g_of > 1e-6 else "n/a"
        lines.append(
            f"| **Control · Mask chính thức** | Mask BDD100K 10K của **đúng cùng {mask_audit['matched_official_count']} ảnh** | "
            f"{train_count} | {official_res['best_epoch']} | **{fmt_pct(o_all['miou'])}** | "
            f"**{fmt_delta(b_all['miou'], o_all['miou'])}** | — |"
        )
        lines.extend([
            "",
            "### Trả lời trực tiếp 2 câu hỏi thí nghiệm",
            f"1. **Fine-tune bằng mask học viên giúp model tốt lên bao nhiêu?** "
            f"Trên **{len(eval_rows)} ảnh BDD100K 10K Val** chưa từng thấy, mIoU thay đổi từ **{fmt_pct(b_all['miou'])}** → "
            f"**{fmt_pct(s_all['miou'])}** (**{fmt_delta(b_all['miou'], s_all['miou'])}**).",
            f"2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?** "
            f"Huấn luyện lại trên **đúng cùng danh sách ảnh và cấu hình** bằng mask chính thức BDD100K 10K đạt **{fmt_pct(o_all['miou'])}** "
            f"(**{fmt_delta(b_all['miou'], o_all['miou'])}** vs Baseline). Độ chênh giữa hai lần fine-tune là "
            f"**{fmt_delta(o_all['miou'], s_all['miou'])}** (mask học viên giữ được **{retain}** mức cải thiện của mask chính thức).",
        ])

    lines.extend(["", "## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô"])
    lines.extend(_condition_table("Theo ánh sáng (Ngày / Hoàng hôn / Đêm)", "timeofday", TIMEOFDAY_ORDER, TIMEOFDAY_LABELS, bc, sc, oc))
    lines.extend(_condition_table("Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)", "surface", SURFACE_ORDER, SURFACE_LABELS, bc, sc, oc))
    lines.extend(_condition_table("Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)", "weather", WEATHER_ORDER, WEATHER_LABELS, bc, sc, oc))
    lines.extend(["", "![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)", ""])
    if has_curves:
        lines.extend(["![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)", ""])

    lines.extend([
        "## 3. Kiểm toán trực tiếp chất lượng mask học viên",
        "",
        f"- Tổng ảnh học viên: **{mask_audit['student_image_count']}** (khớp BDD100K 10K chính thức: **{mask_audit['matched_official_count']}** ảnh).",
        f"- Độ phủ pixel đã gán (`!= 255`): **{mask_audit['coverage_pct']:.2f}%** | Số lớp có mặt: **{len(mask_audit['annotated_classes'])}/19**.",
    ])
    if mask_audit["missing_classes"]:
        lines.append(f"- Lớp chưa xuất hiện trong mask học viên: `{', '.join(mask_audit['missing_classes'])}`.")
    if mask_audit["mask_vs_official_all_pixels"] is not None:
        lines.extend([
            f"- Độ khớp trực tiếp **Mask học viên vs Mask chính thức (toàn ảnh)**: mIoU = **{fmt_pct(mask_audit['mask_vs_official_all_pixels']['miou'])}**.",
            f"- Độ khớp **chỉ trên vùng học viên đã gán**: mIoU = **{fmt_pct(mask_audit['mask_vs_official_labeled_only']['miou'])}**.",
        ])
        if mask_audit["top_confusions"]:
            lines.extend([
                "",
                "| Nhãn chuẩn BDD100K | Học viên gán thành | Số pixel lệch | Tỷ lệ trên lớp chuẩn |",
                "|---|---|---:|---:|",
            ])
            for cf in mask_audit["top_confusions"][:8]:
                lines.append(f"| `{cf['official_class']}` | `{cf['student_class']}` | {cf['pixels']:,} | {cf['rate_pct']:.1f}% |")

    lines.extend(["", "## 4. Bảng IoU chi tiết đủ 19 lớp trên BDD100K 10K Val", ""])
    if o_all is not None:
        lines.extend([
            "| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
    else:
        lines.extend([
            "| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base |",
            "|---|---:|---:|---:|---:|---:|",
        ])
    for cls in CLASSES:
        gt_px = b_all["classes"][cls]["gt_pixels"]
        st_px = mask_audit["student_class_pixels"].get(cls, 0)
        bi, si = b_all["classes"][cls]["iou"], s_all["classes"][cls]["iou"]
        if o_all is not None:
            oi = o_all["classes"][cls]["iou"]
            lines.append(
                f"| `{cls}` | {gt_px:,} | {st_px:,} | {fmt_pct(bi)} | **{fmt_pct(si)}** | "
                f"{fmt_delta(bi, si)} | {fmt_pct(oi)} | {fmt_delta(oi, si)} |"
            )
        else:
            lines.append(f"| `{cls}` | {gt_px:,} | {st_px:,} | {fmt_pct(bi)} | **{fmt_pct(si)}** | {fmt_delta(bi, si)} |")

    if examples:
        lines.extend(["", "## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val", ""])
        for img_id, cond_txt, rel in examples:
            lines.append(f"- [{img_id} ({cond_txt})]({rel})")
        lines.extend(["", f"![Đối chiếu trực quan {examples[0][0]}]({examples[0][2]})"])

    lines.extend(["", "[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)"])
    md_path = study_dir / "study_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
