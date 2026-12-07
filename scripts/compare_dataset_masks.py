"""Compare two packaged M33 mask versions against GT on the same BDD100K images."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m33.dataset import index_10k_official_masks, read_mask
from m33.labels import CLASSES, IGNORE
from verify_data import PACKAGES

COUNT = len(CLASSES)
ABSTAIN = COUNT


def load_manifest(version):
    path = ROOT / "data" / f"{version}_manifest.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def decoder(archive):
    lookup = np.full(1 << 24, 255, dtype=np.uint8)
    known = np.zeros(1 << 24, dtype=bool)
    for line in archive.read("labelmap.txt").decode("utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, color, *_ = line.split(":")
        red, green, blue = (int(v) for v in color.split(","))
        key = (red << 16) | (green << 8) | blue
        lookup[key] = IGNORE if name == "background" else CLASSES.index(name)
        known[key] = True
    return lookup, known


def read_prediction(archive, row, table):
    payload = archive.read(row["mask"])
    if hashlib.sha256(payload).hexdigest() != row["mask_sha256"]:
        raise ValueError(f'Hash mismatch for {row["mask"]}')
    with Image.open(io.BytesIO(payload)) as mask:
        pixels = np.asarray(mask.convert("RGB"), dtype=np.uint32)
    rgb = (pixels[..., 0] << 16) | (pixels[..., 1] << 8) | pixels[..., 2]
    lookup, known = table
    if not known[rgb].all():
        raise ValueError(f'Unknown palette color in {row["mask"]}')
    return lookup[rgb]


def confusion(target, prediction):
    bins = target.astype(np.int32) * (COUNT + 1) + prediction
    return np.bincount(bins, minlength=COUNT * (COUNT + 1)).reshape(COUNT, COUNT + 1)


def summarize(cm):
    exact = np.diag(cm[:, :COUNT])
    gt = cm.sum(axis=1)
    predicted = cm[:, :COUNT].sum(axis=0)
    union = gt + predicted - exact
    iou = np.divide(exact, union, out=np.zeros(COUNT), where=union > 0)
    valid = gt > 0
    return {
        "evaluated_pixels": int(gt.sum()),
        "correct_pixels": int(exact.sum()),
        "abstained_pixels": int(cm[:, ABSTAIN].sum()),
        "miou": float(iou[valid].mean()) if valid.any() else None,
        "pixel_accuracy": float(exact.sum() / gt.sum()) if gt.sum() else None,
        "classes": {
            label: {
                "iou": float(iou[i]) if union[i] else None,
                "gt_pixels": int(gt[i]),
                "predicted_pixels": int(predicted[i]),
                "gt_pixels_abstained": int(cm[i, ABSTAIN]),
            }
            for i, label in enumerate(CLASSES)
        },
        "confusion": cm.tolist(),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pct(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def run(args):
    manifests = {version: load_manifest(version) for version in PACKAGES}
    gt_index = index_10k_official_masks(args.bdd_root)
    shared = manifests["v5"].keys() & manifests["v6"].keys()
    ids = sorted(shared & {sid for sid, (_, split) in gt_index.items() if split == "train"})
    if ids != sorted(shared) or not ids:
        raise ValueError(f"Expected a GT train mask for every shared ID. Found {len(ids)}/{len(shared)}")

    modes = ("all_gt", "common_labeled", "own_labeled")
    totals = {
        mode: {v: np.zeros((COUNT, COUNT + 1), dtype=np.int64) for v in PACKAGES} for mode in modes
    }
    per_image = []
    digest = hashlib.sha256()
    with zipfile.ZipFile(args.assets_dir / PACKAGES["v5"][0]) as v5_zip, zipfile.ZipFile(
        args.assets_dir / PACKAGES["v6"][0]
    ) as v6_zip:
        archives = {"v5": v5_zip, "v6": v6_zip}
        decoders = {v: decoder(archive) for v, archive in archives.items()}
        for sid in ids:
            gt_path, _ = gt_index[sid]
            with gt_path.open("rb") as gt_file:
                gt_digest = hashlib.file_digest(gt_file, "sha256").hexdigest()
            digest.update(f"{sid}|{gt_digest}\n".encode())
            gt = read_mask(gt_path)
            valid_gt = gt < COUNT
            target = gt[valid_gt]
            estimates = {}
            for v, archive in archives.items():
                item = manifests[v][sid]
                prediction = read_prediction(archive, item, decoders[v])
                if prediction.shape != gt.shape:
                    raise ValueError(f"{v} mask and GT dimensions differ for {sid}")
                estimates[v] = prediction[valid_gt]
            common = (estimates["v5"] < COUNT) & (estimates["v6"] < COUNT)
            row = {"id": sid, "gt_sha256": gt_digest, "gt_pixels": int(target.size), "common_pixels": int(common.sum())}
            for v, prediction in estimates.items():
                own = prediction < COUNT
                all_values = np.where(own, prediction, ABSTAIN)
                totals["all_gt"][v] += confusion(target, all_values)
                totals["common_labeled"][v] += confusion(target[common], prediction[common])
                totals["own_labeled"][v] += confusion(target[own], prediction[own])
                row[f"{v}_gt_coverage_pct"] = pct(int(own.sum()), target.size)
                row[f"{v}_pixel_accuracy_all_gt_pct"] = pct(int((prediction == target).sum()), target.size)
                row[f"{v}_pixel_accuracy_common_pct"] = pct(
                    int((prediction[common] == target[common]).sum()), int(common.sum())
                )
            row["v6_minus_v5_accuracy_all_gt_pp"] = (
                row["v6_pixel_accuracy_all_gt_pct"] - row["v5_pixel_accuracy_all_gt_pct"]
                if target.size
                else None
            )
            per_image.append(row)

    result = {
        "bdd_split": "10K Train",
        "paired_images": len(ids),
        "gt_fingerprint": digest.hexdigest(),
        "labels_gt_by_row_and_prediction_by_column": [*CLASSES, "__ignore__"],
        "protocols": {mode: {v: summarize(cm) for v, cm in by_version.items()} for mode, by_version in totals.items()},
    }
    class_rows = []
    for mode, versions in result["protocols"].items():
        for name in CLASSES:
            a, b = (versions[v]["classes"][name] for v in PACKAGES)
            a_iou, b_iou = a["iou"], b["iou"]
            class_rows.append(
                {
                    "protocol": mode,
                    "class": name,
                    "v5_iou_pct": None if a_iou is None else 100 * a_iou,
                    "v6_iou_pct": None if b_iou is None else 100 * b_iou,
                    "delta_iou_pp": None if a_iou is None or b_iou is None else 100 * (b_iou - a_iou),
                    "v5_gt_pixels": a["gt_pixels"],
                    "v6_gt_pixels": b["gt_pixels"],
                    "v5_gt_pixels_abstained": a["gt_pixels_abstained"],
                    "v6_gt_pixels_abstained": b["gt_pixels_abstained"],
                }
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_csv(args.out_dir / "per_class.csv", class_rows)
    write_csv(args.out_dir / "per_image.csv", per_image)
    print(f"{len(ids)} shared GT masks. Outputs: {args.out_dir}")
    for mode, versions in result["protocols"].items():
        print(mode, *(f"{v} {values['miou']:.4%}" for v, values in versions.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-root", type=Path, default=ROOT / "data/bdd100k")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "data/student_masks")
    parser.add_argument("--out-dir", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
