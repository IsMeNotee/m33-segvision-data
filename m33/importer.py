"""Universal student mask importer (CVAT ZIP / CVAT folder / PNG) and official mask quality auditor."""

import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .dataset import file_hash, normalize_image_id, open_image, read_mask
from .labels import CLASS_TO_ID, CLASSES, COLOR_TO_ID, COLORS, IGNORE
from .metrics import SegmentationMetrics

_PALETTE = np.zeros((256, 3), dtype=np.uint8)
_PALETTE[:len(CLASSES)] = COLORS


def _parse_labelmap(path):
    """Parse CVAT labelmap.txt -> dict of RGB tuple -> class_id (or IGNORE)."""
    mapping = {}
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(":")
        if len(parts) < 2:
            continue
        label_name = parts[0].strip().lower()
        rgb_str = parts[1].strip()
        if not rgb_str:
            continue
        try:
            rgb = tuple(int(c) for c in rgb_str.split(","))
        except ValueError:
            continue
        if len(rgb) != 3:
            continue
        if label_name in ("background", "unlabeled", "void", "ignore"):
            mapping[rgb] = IGNORE
        elif label_name in CLASS_TO_ID:
            mapping[rgb] = CLASS_TO_ID[label_name]
    return mapping


def _convert_rgb_mask(img, color_map):
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    out = np.full(rgb.shape[:2], IGNORE, dtype=np.uint8)
    packed = (rgb[:, :, 0].astype(np.int32) << 16) | (rgb[:, :, 1].astype(np.int32) << 8) | rgb[:, :, 2].astype(np.int32)
    for (r, g, b), cid in color_map.items():
        key = (r << 16) | (g << 8) | b
        out[packed == key] = cid
    return out


def _convert_single_mask(src_path, dst_path, color_map=None):
    with Image.open(src_path) as im:
        if im.mode in ("L", "P") and color_map is None:
            arr = np.asarray(im, dtype=np.uint8)
            valid_vals = set(range(len(CLASSES))) | {IGNORE}
            if set(int(x) for x in np.unique(arr)).issubset(valid_vals):
                Image.fromarray(arr, mode="L").save(dst_path)
                return
        cmap = color_map if color_map else COLOR_TO_ID
        arr = _convert_rgb_mask(im, cmap)
        Image.fromarray(arr, mode="L").save(dst_path)


def _find_cvat_root(folder):
    folder = Path(folder)
    if (folder / "labelmap.txt").is_file():
        return folder
    for lm in folder.rglob("labelmap.txt"):
        return lm.parent
    return None


def import_student_masks(source_path, output_dir, overwrite=True):
    """Import student masks from CVAT .zip, extracted CVAT folder, or PNG directory into 8-bit train-ID PNGs."""
    src = Path(source_path)
    out = Path(output_dir)
    if not src.exists():
        raise FileNotFoundError(f"Không tìm thấy nguồn mask học viên: {src}")
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Thư mục đích đã tồn tại: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    tmp_dir = None
    try:
        work_root = src
        if src.is_file():
            if src.suffix.lower() != ".zip":
                raise ValueError(f"Tệp nguồn phải là .zip (export CVAT) hoặc thư mục PNG, nhận được: {src.name}")
            tmp_dir = Path(tempfile.mkdtemp(prefix="m33_cvat_"))
            with zipfile.ZipFile(src, "r") as zf:
                zf.extractall(tmp_dir)
            work_root = tmp_dir

        cvat_root = _find_cvat_root(work_root)
        color_map = None
        mask_files = []
        if cvat_root is not None:
            color_map = _parse_labelmap(cvat_root / "labelmap.txt")
            seg_dir = cvat_root / "SegmentationClass"
            if seg_dir.is_dir():
                mask_files = sorted(seg_dir.rglob("*.png"))
            if not mask_files:
                mask_files = sorted(
                    p for p in cvat_root.rglob("*.png")
                    if "segmentationobject" not in p.as_posix().lower()
                )
        else:
            mask_files = sorted(work_root.rglob("*.png"))

        if not mask_files:
            raise ValueError(f"Không tìm thấy tệp mask .png nào trong: {src}")

        imported = []
        seen = set()
        for mp in mask_files:
            stem = normalize_image_id(mp.name)
            if stem in seen:
                continue
            seen.add(stem)
            dst = out / f"{stem}.png"
            _convert_single_mask(mp, dst, color_map=color_map)
            imported.append(dst)
        return sorted(imported)
    finally:
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def match_student_rows(mask_paths, img_lookup, tags_map=None):
    """Pair imported student masks with RGB images and verify non-empty labels."""
    rows, missing, empty_masks = [], [], []
    for mp in sorted(mask_paths):
        img_id = mp.stem.lower()
        ip = img_lookup.get(img_id)
        if ip is None:
            missing.append(img_id)
            continue
        with Image.open(ip) as im:
            arr = read_mask(mp, im.size)
        if not (arr != IGNORE).any():
            empty_masks.append(img_id)
            continue
        tag = (tags_map or {}).get(img_id, {})
        rows.append({
            "id": img_id,
            "image": Path(ip).as_posix(),
            "mask": Path(mp).as_posix(),
            "image_sha256": file_hash(ip),
            "mask_sha256": file_hash(mp),
            "timeofday": tag.get("timeofday", "unknown"),
            "weather": tag.get("weather", "unknown"),
            "surface": tag.get("surface", "unknown"),
        })
    return rows, missing, empty_masks


def _render_overlay(image, mask, opacity=0.50):
    rgb = np.asarray(image, dtype=np.uint8).copy()
    vis = mask != IGNORE
    if vis.any():
        rgb[vis] = ((1.0 - opacity) * rgb[vis] + opacity * _PALETTE[mask[vis]]).astype(np.uint8)
    return Image.fromarray(rgb)


def audit_student_vs_official_masks(student_rows, official_masks_map, preview_dir=None, preview_count=0):
    """Quantify student mask coverage, class balance, agreement with official 10K masks, and top confusions."""
    num_cls = len(CLASSES)
    gt_all = np.zeros(num_cls, dtype=np.int64)
    tp_all = np.zeros(num_cls, dtype=np.int64)
    fp_all = np.zeros(num_cls, dtype=np.int64)
    metric_labeled = SegmentationMetrics()
    total_px, labeled_px, matched_count = 0, 0, 0
    class_px_student = np.zeros(num_cls, dtype=np.int64)
    per_image_scores = []

    for row in student_rows:
        st_mask = read_mask(row["mask"])
        total_px += st_mask.size
        valid_st = (st_mask != IGNORE) & (st_mask < num_cls)
        cov_img = float(100.0 * valid_st.sum() / max(1, st_mask.size))
        labeled_px += int(valid_st.sum())
        class_px_student += np.bincount(st_mask.ravel(), minlength=256)[:num_cls]

        entry = official_masks_map.get(row["id"])
        if entry is None:
            per_image_scores.append({"id": row["id"], "coverage_pct": round(cov_img, 2), "matched_official": False, "agree_pct": None})
            continue

        off_path, split_src = entry
        off_mask = read_mask(off_path, (st_mask.shape[1], st_mask.shape[0]))
        matched_count += 1

        valid_off = (off_mask != IGNORE) & (off_mask < num_cls)
        gt_all += np.bincount(off_mask[valid_off], minlength=num_cls)
        both_valid = valid_off & valid_st
        agree_pct = None
        if both_valid.any():
            off_v = off_mask[both_valid]
            st_v = st_mask[both_valid]
            eq = off_v == st_v
            agree_pct = float(100.0 * eq.mean())
            if eq.any():
                tp_all += np.bincount(off_v[eq], minlength=num_cls)
            if (~eq).any():
                fp_all += np.bincount(st_v[~eq], minlength=num_cls)

        off_restricted = np.where(valid_st, off_mask, IGNORE)
        metric_labeled.update(off_restricted, np.where(valid_st, st_mask, 0))
        per_image_scores.append({
            "id": row["id"],
            "coverage_pct": round(cov_img, 2),
            "matched_official": True,
            "official_split": split_src,
            "agree_pct": round(agree_pct, 2) if agree_pct is not None else None,
        })

    summary_all = None
    if matched_count:
        per_cls = {}
        ious = []
        for idx, name in enumerate(CLASSES):
            gt = int(gt_all[idx])
            denom = int(gt_all[idx] + fp_all[idx])
            iou = float(tp_all[idx] / denom) if (gt > 0 and denom > 0) else None
            if iou is not None:
                ious.append(iou)
            per_cls[name] = {
                "iou": iou,
                "gt_pixels": gt,
                "pred_pixels": int(tp_all[idx] + fp_all[idx]),
            }
        valid_total = int(gt_all.sum())
        summary_all = {
            "image_count": matched_count,
            "valid_pixels": valid_total,
            "pixel_accuracy": float(tp_all.sum() / valid_total) if valid_total else None,
            "miou": float(np.mean(ious)) if ious else None,
            "classes_in_mean": len(ious),
            "classes": per_cls,
        }

    summary_labeled = metric_labeled.summarize() if matched_count else None

    top_confusions = []
    if matched_count:
        cm = metric_labeled.confusion
        for gt_c in range(num_cls):
            row_sum = int(cm[gt_c].sum())
            if row_sum < 100:
                continue
            for pred_c in range(num_cls):
                if pred_c == gt_c:
                    continue
                px = int(cm[gt_c, pred_c])
                ratio = px / row_sum
                if ratio >= 0.08 and px >= 500:
                    top_confusions.append({
                        "official_class": CLASSES[gt_c],
                        "student_class": CLASSES[pred_c],
                        "pixels": px,
                        "rate_pct": round(100.0 * ratio, 2),
                    })
        top_confusions.sort(key=lambda x: -x["pixels"])

    # Optional visual side-by-side audit panels (worst agreement first so QC catches biggest errors!)
    preview_paths = []
    if preview_dir is not None and preview_count > 0:
        pdir = Path(preview_dir)
        pdir.mkdir(parents=True, exist_ok=True)
        row_by_id = {r["id"]: r for r in student_rows}
        ranked = sorted(
            per_image_scores,
            key=lambda x: (x["agree_pct"] if x["agree_pct"] is not None else 999.0, x["coverage_pct"]),
        )
        for item in ranked[:preview_count]:
            row = row_by_id[item["id"]]
            img = open_image(row["image"])
            st_mask = read_mask(row["mask"], img.size)
            panels = [("Anh goc", img), (f"Mask hoc vien (phu {item['coverage_pct']:.1f}%)", _render_overlay(img, st_mask))]
            entry = official_masks_map.get(item["id"])
            if entry is not None:
                off_mask = read_mask(entry[0], img.size)
                lbl = f"Mask chinh thuc (khop {item['agree_pct']:.1f}%)" if item["agree_pct"] is not None else "Mask chinh thuc"
                panels.append((lbl, _render_overlay(img, off_mask)))
            w_tile = 420
            h_tile = max(1, round(img.height * w_tile / img.width))
            canvas = Image.new("RGB", (w_tile * len(panels), h_tile + 44), (20, 25, 34))
            draw = ImageDraw.Draw(canvas)
            for i_p, (title, pimg) in enumerate(panels):
                draw.text((i_p * w_tile + 10, 8), title, fill=(248, 250, 252))
                canvas.paste(pimg.resize((w_tile, h_tile), Image.Resampling.LANCZOS), (i_p * w_tile, 28))
            draw.text((10, h_tile + 30), f"ID: {item['id']}", fill=(148, 163, 184))
            out_p = pdir / f"audit_{item['id']}.png"
            canvas.save(out_p)
            preview_paths.append(out_p.as_posix())

    annotated_classes = [CLASSES[i] for i in range(num_cls) if class_px_student[i] > 0]
    missing_classes = [CLASSES[i] for i in range(num_cls) if class_px_student[i] == 0]

    return {
        "student_image_count": len(student_rows),
        "matched_official_count": matched_count,
        "coverage_pct": round(100.0 * labeled_px / max(1, total_px), 2),
        "annotated_classes": annotated_classes,
        "missing_classes": missing_classes,
        "student_class_pixels": {CLASSES[i]: int(class_px_student[i]) for i in range(num_cls)},
        "mask_vs_official_all_pixels": summary_all,
        "mask_vs_official_labeled_only": summary_labeled,
        "top_confusions": top_confusions[:12],
        "per_image_scores": per_image_scores,
        "preview_paths": preview_paths,
    }
