"""Recover v6 Copy-Paste provenance and verify each replay against the released data."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from m33.importer import import_student_masks
from m33.v6_copy_paste import extract_v6_instances, paste_perspective_aware
from scripts.run_study import _stratified_student_dev_split
from scripts.verify_data import PACKAGES

RECIPE = (
    (54, "train", ["rider_motorcycle", "rider_bicycle", None, None]),
    (28, "rider_motorcycle", ["truck", "bicycle", None]),
    (28, "rider_bicycle", ["truck", "motorcycle", None]),
    (20, "motorcycle", ["rider_bicycle", "truck", None]),
    (20, "bicycle", ["rider_motorcycle", "truck", None]),
)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def replay(train_rows, mask_dir):
    pools = extract_v6_instances(train_rows, mask_dir)
    by_light = {
        light: [row for row in train_rows if row["lighting"] == light] for light in ("day", "dusk", "night")
    }
    rng = random.Random(202606)
    index = 0
    for target, primary, secondary_options in RECIPE:
        produced = 0
        for _ in range(target * 55):
            if produced == target or not pools[primary]:
                break
            inst = rng.choice(pools[primary])
            candidates = [row for row in by_light[inst["lighting"]] if row["id"] != inst["donor_id"]]
            if not candidates:
                candidates = [row for row in train_rows if row["id"] != inst["donor_id"]]
            bg = rng.choice(candidates)
            with Image.open(bg["img_path"]) as image:
                bg_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            with Image.open(mask_dir / f'{bg["id"]}.png') as image:
                bg_mask = np.asarray(image, dtype=np.uint8)
            result = paste_perspective_aware(bg_rgb, bg_mask, inst, rng, mask_dir)
            if result is None:
                continue
            rgb, mask, occupied, info = result
            pastes = [info]
            secondary = rng.choice(secondary_options)
            if secondary is not None and pools[secondary]:
                candidates = [
                    cutout
                    for cutout in pools[secondary]
                    if cutout["lighting"] == bg["lighting"] and cutout["donor_id"] != bg["id"]
                ]
                if candidates:
                    second = paste_perspective_aware(rgb, mask, rng.choice(candidates), rng, mask_dir, occupied)
                    if second is not None:
                        rgb, mask, _, info = second
                        pastes.append(info)
            produced += 1
            index += 1
            yield {
                "id": f'aug_cp_{index:03d}_{bg["id"][:8]}',
                "bg_id": bg["id"],
                "lighting": bg["lighting"],
                "primary_pool": primary,
                "pastes": pastes,
            }, rgb, mask
        if produced != target:
            raise ValueError(f"Only replayed {produced} of {target} expected {primary} composites")


def verify_replay(args, mask_dir):
    dataset = read_rows(ROOT / "data/v6_manifest.csv")
    qa = read_rows(ROOT / "reports/data-methods/v6-real-qa.csv")
    originals = []
    for sid, info in sorted(qa.items()):
        path = Path(dataset[sid]["image"])
        if path.is_relative_to("data/bdd100k"):
            image = args.bdd_root / path.relative_to("data/bdd100k")
        else:
            image = args.assets_dir / path.relative_to("data/student_masks")
        originals.append({"id": sid, "img_path": image, "mask": mask_dir / f"{sid}.png", "lighting": info["lighting"]})

    train, dev = _stratified_student_dev_split(originals, 0.10, 33)
    dev_ids = {row["id"] for row in dev}
    expected = {sid for sid, row in dataset.items() if row["source"] == "copy-paste"}
    records = []
    for info, rgb, mask in replay(train, mask_dir):
        sid = info["id"]
        if sid not in expected:
            raise ValueError(f"Replay produced an unexpected composite: {sid}")
        with Image.open(mask_dir / f"{sid}.png") as original:
            if not np.array_equal(mask, np.asarray(original)):
                raise ValueError(f"Replay mask pixels differ: {sid}")
        image_buffer = io.BytesIO()
        Image.fromarray(rgb).save(image_buffer, format="JPEG", quality=94)
        jpeg_match = hashlib.sha256(image_buffer.getvalue()).hexdigest() == dataset[sid]["image_sha256"]
        parents = {info["bg_id"], *(p["donor_id"] for p in info["pastes"])}
        if parents & dev_ids:
            raise ValueError(f"Composite uses images from dev: {sid}")
        records.append({**info, "mask_pixels_match": True, "jpeg_sha256_matches": jpeg_match})
        expected.remove(sid)
    if expected:
        raise ValueError(f"{len(expected)} released composites were not reproduced")
    return {
        "real_train_images": len(train),
        "real_dev_images": len(dev),
        "dev_ids": sorted(dev_ids),
        "replayed_composites": len(records),
        "mask_pixel_matches": len(records),
        "jpeg_sha256_matches": sum(r["jpeg_sha256_matches"] for r in records),
        "dev_parent_id_overlap": 0,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-root", type=Path, default=ROOT / "data/bdd100k")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "data/student_masks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="m33-replay-v6-") as temp:
        mask_dir = Path(temp) / "masks"
        import_student_masks(args.assets_dir / PACKAGES["v6"][0], mask_dir)
        report = verify_replay(args, mask_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f'Replayed {report["replayed_composites"]} masks, '
        f'{report["jpeg_sha256_matches"]} JPEG byte matches, '
        f'{report["dev_parent_id_overlap"]} parents from dev'
    )


if __name__ == "__main__":
    main()
