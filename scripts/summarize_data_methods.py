"""Regenerate data curation and Copy-Paste evidence from the committed logs."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METHODS = ROOT / "reports/data-methods"
CLASSES = ("train", "motorcycle", "rider", "bus", "bicycle", "truck")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paste_summary(records):
    pastes = [paste for record in records for paste in record["pastes"]]
    return {
        "composites": len(records),
        "paste_operations": len(pastes),
        "distinct_backgrounds": len({record["bg_id"] for record in records}),
        "distinct_donors": len({paste["donor_id"] for paste in pastes}),
        "primary_pools": dict(Counter(record["primary_pool"] for record in records)),
        "pastes_by_pool": dict(Counter(paste["pool"] for paste in pastes)),
        "scale_min": min(paste["scale"] for paste in pastes),
        "scale_max": max(paste["scale"] for paste in pastes),
        "angle_min": min(paste["angle"] for paste in pastes),
        "angle_max": max(paste["angle"] for paste in pastes),
    }


def method_evidence():
    scanned = read_csv(METHODS / "v5-rgb-scan.csv")
    valid = [row for row in scanned if row["ok"] == "True" and row["w"] == "1280" and row["h"] == "720"]
    selected = read_csv(METHODS / "v5-real-qa.csv")
    v5 = json.loads((ROOT / "reports/data_audit_v5/copypaste_v5_manifest.json").read_text(encoding="utf-8"))
    v6 = json.loads((METHODS / "v6-copy-paste-lineage.json").read_text(encoding="utf-8"))
    records = v6["records"]
    assert len({r["id"] for r in records}) == v6["replayed_composites"] == 150
    return {
        "v5_rgb_input": {
            "scanned": len(scanned),
            "valid_1280x720": len(valid),
            "distinct_video_keys": len({r["video_id"] for r in valid}),
        },
        "v5_real": {
            "count": len(selected),
            "distinct_video_keys": len({r["video_id"] for r in selected}),
            "lighting": dict(Counter(r["lighting"] for r in selected)),
            "selection_reason": dict(Counter(r["select_reason"] for r in selected)),
            "mean_teacher_agreement_pct": round(mean(float(r["agreement_pct"]) for r in selected), 2),
            "mean_mask_coverage_pct": round(mean(float(r["coverage_pct"]) for r in selected), 2),
        },
        "v5_copy_paste": paste_summary(v5),
        "v6_copy_paste": {
            **paste_summary(records),
            "mask_pixel_matches": sum(r["mask_pixels_match"] for r in records),
            "jpeg_sha256_matches": sum(r["jpeg_sha256_matches"] for r in records),
            "dev_parent_id_overlap": v6["dev_parent_id_overlap"],
        },
    }


def render(path):
    coverage = {row["class"]: row for row in read_csv(ROOT / "reports/class_coverage.csv")}
    background = "#f5f8fc"
    fig, axes = plt.subplots(ncols=2, sharey=True, figsize=(11.5, 4.35), facecolor=background)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.74, bottom=0.22, wspace=0.23)
    fig.text(0.15, 0.92, "Ảnh thật và ảnh Copy-Paste theo lớp", fontsize=20, fontweight="bold", color="#14283f")
    fig.text(0.15, 0.83, "Số ảnh có pixel của lớp trong mask phát hành", fontsize=11, color="#475569")
    for axis, version in zip(axes, ("v5", "v6")):
        real = [int(coverage[name][f"{version}_real"]) for name in CLASSES]
        synthetic = [int(coverage[name][f"{version}_copy_paste"]) for name in CLASSES]
        axis.set_facecolor(background)
        axis.barh(CLASSES, real, height=0.59, color="#275382", label="Ảnh thật")
        axis.barh(CLASSES, synthetic, left=real, height=0.59, color="#158c80", label="Ảnh Copy-Paste")
        for i, (a, b) in enumerate(zip(real, synthetic)):
            axis.text(a + b + 10, i, str(a + b), va="center", fontsize=10, color="#334155")
        axis.axvline(50, color="#b2674b", linestyle="--", linewidth=1.2, label="Ngưỡng 50 ảnh")
        axis.set(xlim=(0, 665), xticks=[0, 150, 300, 450, 600])
        axis.set_title(version.upper(), loc="left", fontweight="bold", pad=12)
        axis.spines[["top", "right", "left", "bottom"]].set_visible(False)
        axis.grid(axis="x", color="#dce5ee")
        axis.set_axisbelow(True)
        axis.tick_params(length=0)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.15, 0.045), ncols=3, frameon=False)
    fig.savefig(path, dpi=150, facecolor=background)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "method_evidence.json"
    path.write_text(json.dumps(method_evidence(), indent=2) + "\n", encoding="utf-8")
    render(args.out_dir / "copy-paste-class-coverage.png")
    print(f"Regenerated evidence and chart in {args.out_dir}")


if __name__ == "__main__":
    main()
