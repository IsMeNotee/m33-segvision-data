"""BDD100K 10K dataset indexing, zero-leakage validation, and locked 10K Val split management."""

import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import PROJECT_ROOT, read_json, resolve_path, write_json
from .labels import CLASSES, IGNORE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_image_id(name):
    """Strip common BDD100K/CVAT mask suffixes (_train_id, _color, _mask) to canonical lowercase image ID."""
    s = Path(name).stem.lower()
    for suffix in ("_train_id", "_color", "_mask"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_fingerprint(rows):
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["id"]):
        line = f"{row['id']}|{row['image_sha256']}|{row['mask_sha256']}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def open_image(path):
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def read_mask(path, expected_size=None):
    with Image.open(path) as img:
        if img.mode not in ("L", "P"):
            raise ValueError(f"Mask {Path(path).name} phải ở chế độ 1 kênh (L/P), nhận được {img.mode}.")
        if expected_size is not None and img.size != expected_size:
            raise ValueError(f"Kích thước mask {Path(path).name} ({img.size}) khác ảnh gốc ({expected_size}).")
        arr = np.asarray(img, dtype=np.uint8)
    invalid = (arr >= len(CLASSES)) & (arr != IGNORE)
    if invalid.any():
        bad = sorted(int(x) for x in np.unique(arr[invalid])[:8])
        raise ValueError(f"Mask {Path(path).name} chứa ID lớp ngoài 0..18 và 255: {bad}")
    return arr


def _rel_posix(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def index_10k_images(bdd_root="data/bdd100k", extra_dirs=None):
    """Map lowercase image_id -> Path across 10k/train, 10k/val, 10k/test and any extra directories."""
    root = resolve_path(bdd_root)
    search_dirs = [
        root / "images" / "10k" / "train",
        root / "images" / "10k" / "val",
        root / "images" / "10k" / "test",
    ]
    if extra_dirs:
        for d in extra_dirs:
            if d is not None:
                search_dirs.append(resolve_path(d))
    lookup = {}
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                lookup.setdefault(p.stem.lower(), p)
    return lookup


def index_10k_official_masks(bdd_root="data/bdd100k"):
    """Map lowercase image_id -> (Path, 'train'|'val') across official BDD100K 10K sem_seg masks."""
    root = resolve_path(bdd_root)
    lookup = {}
    for split_name in ("train", "val"):
        mdir = root / "labels" / "sem_seg" / "masks" / split_name
        if not mdir.is_dir():
            continue
        for p in sorted(mdir.glob("*.png")):
            lookup[normalize_image_id(p.name)] = (p, split_name)
    return lookup


def build_or_load_locked_val_split(cfg, tags_map=None, force_rebuild=False):
    """Build or load the canonical locked BDD100K 10K Val split (998 valid -> 200 dev + 798 eval)."""
    split_path = resolve_path(cfg["data"]["locked_val_split"])
    bdd_root = resolve_path(cfg["data"]["bdd10k_root"])
    excluded = {x.lower() for x in cfg["data"].get("excluded_val_ids", [])}
    dev_fraction = float(cfg["data"].get("dev_fraction", 0.2))
    seed = int(cfg["data"].get("seed", 33))

    if split_path.is_file() and not force_rebuild:
        cached = read_json(split_path)
        if (
            cached.get("seed") == seed
            and abs(float(cached.get("dev_fraction", -1)) - dev_fraction) < 1e-9
            and set(cached.get("excluded_val_ids", [])) == excluded
            and cached.get("all_rows")
        ):
            # Attach latest tags if tags_map provided
            if tags_map:
                for bucket in ("all_rows", "dev_rows", "eval_rows"):
                    for row in cached[bucket]:
                        t = tags_map.get(row["id"], {})
                        row["timeofday"] = t.get("timeofday", row.get("timeofday", "unknown"))
                        row["weather"] = t.get("weather", row.get("weather", "unknown"))
                        row["surface"] = t.get("surface", row.get("surface", "unknown"))
            return cached

    img_dir = bdd_root / "images" / "10k" / "val"
    msk_dir = bdd_root / "labels" / "sem_seg" / "masks" / "val"
    if not img_dir.is_dir() or not msk_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy bộ BDD100K 10K Val tại {img_dir} và {msk_dir}."
        )

    imgs = {p.stem.lower(): p for p in sorted(img_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    msks = {normalize_image_id(p.name): p for p in sorted(msk_dir.glob("*.png"))}
    common = sorted((set(imgs) & set(msks)) - excluded)

    all_rows = []
    for img_id in common:
        ip, mp = imgs[img_id], msks[img_id]
        with Image.open(ip) as im, Image.open(mp) as mk:
            if im.size != mk.size:
                continue
        tag = (tags_map or {}).get(img_id, {})
        all_rows.append({
            "id": img_id,
            "image": _rel_posix(ip),
            "mask": _rel_posix(mp),
            "image_sha256": file_hash(ip),
            "mask_sha256": file_hash(mp),
            "timeofday": tag.get("timeofday", "unknown"),
            "weather": tag.get("weather", "unknown"),
            "surface": tag.get("surface", "unknown"),
        })

    # Stratified deterministic split into dev (20%) and locked eval (80%) by timeofday
    by_group = {}
    for row in all_rows:
        by_group.setdefault(row["timeofday"], []).append(row)
    rng = random.Random(seed)
    dev_rows, eval_rows = [], []
    for grp in sorted(by_group):
        bucket = list(by_group[grp])
        rng.shuffle(bucket)
        n_dev = max(1, round(len(bucket) * dev_fraction)) if len(bucket) > 1 else 0
        dev_rows.extend(bucket[:n_dev])
        eval_rows.extend(bucket[n_dev:])

    dev_rows.sort(key=lambda r: r["id"])
    eval_rows.sort(key=lambda r: r["id"])

    payload = {
        "dataset": "BDD100K 10K Val (sem_seg)",
        "seed": seed,
        "dev_fraction": dev_fraction,
        "excluded_val_ids": sorted(excluded),
        "total_valid": len(all_rows),
        "dev_count": len(dev_rows),
        "eval_count": len(eval_rows),
        "all_fingerprint": split_fingerprint(all_rows),
        "dev_fingerprint": split_fingerprint(dev_rows),
        "eval_fingerprint": split_fingerprint(eval_rows),
        "all_rows": all_rows,
        "dev_rows": dev_rows,
        "eval_rows": eval_rows,
    }
    write_json(split_path, payload)
    return payload


def verify_zero_leakage(train_rows, dev_rows, eval_rows):
    """Enforce strict disjointness across train, dev, and eval by BOTH Image ID and Image SHA-256."""
    named = [("train", train_rows), ("dev", dev_rows), ("eval", eval_rows)]
    for i in range(len(named)):
        n1, r1 = named[i]
        ids1 = {r["id"] for r in r1}
        sha1 = {r["image_sha256"] for r in r1}
        if len(ids1) != len(r1):
            raise ValueError(f"Phát hiện ảnh trùng lặp ngay trong tập '{n1}'.")
        for j in range(i + 1, len(named)):
            n2, r2 = named[j]
            dup_ids = ids1 & {r["id"] for r in r2}
            dup_sha = sha1 & {r["image_sha256"] for r in r2}
            if dup_ids or dup_sha:
                raise ValueError(
                    f"Phát hiện rò rỉ dữ liệu giữa '{n1}' và '{n2}': "
                    f"{len(dup_ids)} trùng ID ({sorted(dup_ids)[:3]}), {len(dup_sha)} trùng SHA-256."
                )
