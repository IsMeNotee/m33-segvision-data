"""Verify packaged train/dev and locked validation data without loading a model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile


PROJECT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "v5": ("student_curated_900_plus_cp120_cvat.zip", 1020),
    "v6": ("student_curated_v6_1250_cvat.zip", 1245),
}
VAL_FINGERPRINT = "c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf"


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def run(args):
    package, expected_count = PACKAGES[args.version]
    with (PROJECT / "data" / f"{args.version}_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    locked = json.loads((PROJECT / "data/splits/bdd10k_val_locked.json").read_text(encoding="utf-8"))
    val = locked["all_rows"]
    ids = {row["id"] for row in rows}
    if len(rows) != expected_count or len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} unique train/dev pairs")
    if len(val) != 998 or len({row["id"] for row in val}) != 998:
        raise ValueError("Expected 998 unique validation pairs")
    if ids.intersection(row["id"] for row in val):
        raise ValueError("Train/dev and validation overlap by ID")
    val_hashes = {row["image_sha256"] for row in val}
    if val_hashes.intersection(row["image_sha256"] for row in rows):
        raise ValueError("Train/dev and validation overlap by image SHA-256")

    with zipfile.ZipFile(args.assets_dir / package) as archive:
        entries = [
            entry.filename
            for entry in archive.infolist()
            if entry.filename.startswith("SegmentationClass/") and entry.filename.endswith(".png")
        ]
        cvat_ids = archive.read("ImageSets/Segmentation/default.txt").decode("utf-8").splitlines()
        if len(cvat_ids) != expected_count or set(cvat_ids) != ids:
            raise ValueError("CVAT list does not match the expected image IDs")
        if len(entries) != expected_count or set(entries) != {row["mask"] for row in rows}:
            raise ValueError("ZIP does not match the expected mask paths")
        for row in rows:
            img = Path(row["image"])
            if img.is_relative_to("data/bdd100k"):
                root, relative = args.bdd_root, img.relative_to("data/bdd100k")
            else:
                root, relative = args.assets_dir, img.relative_to("data/student_masks")
            verify_file(root / relative, row["image_sha256"])
            with archive.open(row["mask"]) as mask:
                if hashlib.file_digest(mask, "sha256").hexdigest() != row["mask_sha256"]:
                    raise ValueError(f'Mask SHA-256 mismatch: {row["mask"]}')

    fingerprint = hashlib.sha256()
    for row in sorted(val, key=lambda entry: entry["id"]):
        image = verify_file(args.bdd_root / Path(row["image"]).relative_to("data/bdd100k"), row["image_sha256"])
        mask = verify_file(args.bdd_root / Path(row["mask"]).relative_to("data/bdd100k"), row["mask_sha256"])
        fingerprint.update(f'{row["id"]}|{image}|{mask}\n'.encode("utf-8"))
    if fingerprint.hexdigest() != VAL_FINGERPRINT or locked["all_fingerprint"] != VAL_FINGERPRINT:
        raise ValueError("Locked validation fingerprint mismatch")
    print(f"{args.version}: {expected_count} train/dev pairs, 998 validation pairs, 0 ID or SHA-256 overlap")
    print(f"Validation fingerprint: {VAL_FINGERPRINT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=PACKAGES)
    parser.add_argument("--bdd-root", type=Path, default=PROJECT / "data/bdd100k")
    parser.add_argument("--assets-dir", type=Path, default=PROJECT / "data/student_masks")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"[M33] Verification failed: {exc}\n")


if __name__ == "__main__":
    main()
