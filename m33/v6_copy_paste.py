"""Object extraction and perspective-aware compositing from the M33 v6 data build.

The original finalizer is named 13_finalize_v6_and_rtx3060_kit.py. Here the
pixel operations are retained with injected file paths and no build side effects.
"""

import cv2
import numpy as np
from PIL import Image

PROTECTED_FG = {11, 12, 14, 15, 16, 17, 18}
GROUND_CLASSES = {0, 1, 9}


def extract_v6_instances(train_rows, mask_dir):
    specs = [
        ("train", (16,), 4800, 210000, True, 9),
        ("rider_motorcycle", (12, 17), 1300, 75000, True, 11),
        ("rider_bicycle", (12, 18), 1300, 65000, True, 11),
        ("motorcycle", (17,), 1300, 55000, True, 5),
        ("bicycle", (18,), 1300, 45000, True, 5),
        ("wall", (3,), 4000, 95000, True, 5),
        ("truck", (14,), 5500, 145000, True, 5),
    ]
    pools = {s[0]: [] for s in specs}
    for row in train_rows:
        sid = row["id"]
        msk = np.asarray(Image.open(mask_dir / f"{sid}.png"), dtype=np.uint8)
        H, W = msk.shape
        for pname, cids, min_a, max_a, req_all, dk in specs:
            sel = np.isin(msk, cids)
            if int(sel.sum()) < min_a:
                continue
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
            joined = cv2.dilate(sel.astype(np.uint8), k, iterations=1)
            n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
            for cc in range(1, n_cc):
                comp = sel & (lbl == cc)
                area = int(comp.sum())
                if area < min_a or area > max_a:
                    continue
                if req_all and len(cids) > 1 and any(int((comp & (msk == c)).sum()) < 300 for c in cids):
                    continue
                if pname in ("motorcycle", "bicycle") and int(((lbl == cc) & (msk == 12)).sum()) >= 30:
                    continue
                ys, xs = np.nonzero(comp)
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                oh, ow = y1 - y0, x1 - x0
                min_fill = 0.35 if pname == "train" else 0.25
                min_h, min_w = (38, 44) if pname == "train" else (24, 20)
                if oh < min_h or ow < min_w or (area / float(oh * ow)) < min_fill:
                    continue
                touch_l, touch_r, touch_b = (x0 <= 3), (x1 >= W - 4), (y1 >= H - 4)
                if pname not in ("train", "wall", "truck") and (touch_l or touch_r or touch_b):
                    continue
                if touch_l and touch_r:
                    continue
                anchor = "left" if touch_l else ("right" if touch_r else "free")
                pools[pname].append({
                    "donor_id": sid,
                    "donor_img_path": row["img_path"],
                    "lighting": row.get("lighting", "day"),
                    "pool": pname,
                    "cids": list(cids),
                    "bbox": [x0, y0, x1, y1],
                    "area": area,
                    "rel_y_bottom": y1 / float(H),
                    "anchor": anchor,
                })
    print("\n=== V6 CLEAN INSTANCE BANK (STRICTLY FROM REAL TRAIN SPLIT) ===")
    for k, v in pools.items():
        uniq_d = len({x["donor_id"] for x in v})
        print(f"  {k:<18s}: {len(v):3d} cutouts from {uniq_d:3d} unique videos")
    return pools


def paste_perspective_aware(bg_rgb, bg_msk, inst, rng, mask_dir, forbidden_mask=None):
    """Road-Plane Perspective-Aware Copy-Paste with zero-occlusion guard, RGB-guided soft matting & ground shadow."""
    H, W = bg_msk.shape
    donor_rgb = np.asarray(Image.open(inst["donor_img_path"]).convert("RGB"), dtype=np.uint8)
    donor_msk = np.asarray(Image.open(mask_dir / f"{inst['donor_id']}.png"), dtype=np.uint8)
    x0, y0, x1, y1 = inst["bbox"]
    rgb_crop = donor_rgb[y0:y1, x0:x1].copy()
    msk_crop = donor_msk[y0:y1, x0:x1].copy()
    bin_crop = np.isin(msk_crop, inst["cids"])

    anchor = inst["anchor"]
    flipped = False
    if rng.random() < 0.5:
        flipped = True
        rgb_crop = np.ascontiguousarray(np.fliplr(rgb_crop))
        msk_crop = np.ascontiguousarray(np.fliplr(msk_crop))
        bin_crop = np.ascontiguousarray(np.fliplr(bin_crop))
        anchor = "right" if anchor == "left" else ("left" if anchor == "right" else "free")

    # Choose target vertical grounding y_bottom first, then compute perspective-consistent scale!
    src_yb = inst["rel_y_bottom"]
    if inst["pool"] == "train":
        base_yb = max(0.56, src_yb)
        dst_yb = float(np.clip(base_yb + rng.uniform(-0.04, 0.06), 0.54, 0.86))
    else:
        dst_yb = float(np.clip(src_yb + rng.uniform(-0.07, 0.07), 0.44, 0.88))
    horizon = 0.32
    persp_ratio = (dst_yb - horizon) / max(0.14, max(0.46, src_yb) - horizon)
    scale = float(np.clip(persp_ratio * rng.uniform(0.92, 1.06), 0.78, 1.18))
    if anchor != "free":
        scale = float(np.clip(scale, 0.85, 1.06))

    ch, cw = rgb_crop.shape[:2]
    nh, nw = max(20, int(round(ch * scale))), max(16, int(round(cw * scale)))
    rgb_t = cv2.resize(rgb_crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
    msk_t = cv2.resize(msk_crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    bin_t = cv2.resize(bin_crop.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    angle = 0.0
    if anchor == "free" and inst["pool"] not in ("train", "wall"):
        angle = rng.uniform(-3.5, 3.5)
        pad = max(8, int(round(0.10 * max(nh, nw))))
        rgb_p = cv2.copyMakeBorder(rgb_t, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        msk_p = cv2.copyMakeBorder(msk_t, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        bin_p = cv2.copyMakeBorder(bin_t.astype(np.uint8), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        ph, pw = rgb_p.shape[:2]
        M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), angle, 1.0)
        rgb_r = cv2.warpAffine(rgb_p, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        msk_r = cv2.warpAffine(msk_p, M, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=255)
        bin_r = cv2.warpAffine(bin_p, M, (pw, ph), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        ys, xs = np.nonzero(bin_r)
        if len(ys) >= 20:
            ry0, ry1, rx0, rx1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            rgb_t, msk_t, bin_t = rgb_r[ry0:ry1, rx0:rx1], msk_r[ry0:ry1, rx0:rx1], bin_r[ry0:ry1, rx0:rx1]

    oh, ow = rgb_t.shape[:2]
    if oh >= int(0.82 * H) or ow >= int(0.82 * W):
        return None

    best_pos, best_sc = None, -1e9
    for _ in range(36):
        dx = 0 if anchor == "left" else ((W - ow) if anchor == "right" else rng.randint(14, max(14, W - ow - 14)))
        dy = max(12, min(H - oh - 8, int(round(dst_yb * H)) - oh + rng.randint(-12, 12)))
        if forbidden_mask is not None and forbidden_mask[dy:dy + oh, dx:dx + ow][bin_t].any():
            continue
        roi_msk = bg_msk[dy:dy + oh, dx:dx + ow]
        ign_ov = float((roi_msk[bin_t] == 255).mean())
        fg_px = int(np.isin(roi_msk[bin_t], list(PROTECTED_FG)).sum())
        fg_ov = fg_px / float(max(1, int(bin_t.sum())))
        if ign_ov > 0.08 or fg_ov > 0.06 or fg_px > 140:
            continue
        b_y0, b_y1 = min(H - 1, dy + oh - 4), min(H, dy + oh + 8)
        g_match = float(np.isin(bg_msk[b_y0:b_y1, dx:dx + ow], list(GROUND_CLASSES)).mean())
        sky_ov = float((roi_msk[bin_t] == 10).mean())
        if inst["pool"] == "wall":
            struct_match = float(np.isin(bg_msk[b_y0:b_y1, dx:dx + ow], [0, 1, 2, 3, 4, 8, 9]).mean())
            if struct_match < 0.45 or sky_ov > 0.25:
                continue
        elif inst["pool"] == "train":
            if g_match < 0.42 or sky_ov > 0.20:
                continue
        else:
            if g_match < 0.40 or sky_ov > 0.18:
                continue
        sc = 3.8 * g_match - 5.0 * fg_ov - 3.5 * sky_ov - 2.0 * ign_ov
        if sc > best_sc:
            best_sc = sc
            best_pos = (dx, dy)

    if best_pos is None:
        return None
    dx, dy = best_pos

    out_rgb = bg_rgb.astype(np.float32).copy()
    out_msk = bg_msk.copy()
    dst_patch = out_rgb[dy:dy + oh, dx:dx + ow]

    src_f = rgb_t.astype(np.float32)
    dst_mean = dst_patch.mean(axis=(0, 1)) + 1e-3
    src_mean = src_f[bin_t].mean(axis=0) + 1e-3
    l_gain = float(np.clip(dst_mean.mean() / src_mean.mean(), 0.62, 1.38))
    c_gain = np.clip(dst_mean / src_mean, 0.82, 1.20)
    gain = 0.48 + 0.34 * l_gain + 0.18 * c_gain
    src_adj = np.clip(src_f * gain, 0.0, 255.0)

    # Contact shadow on road/sidewalk (including streetcars/trains grounded on road!)
    if inst["pool"] != "wall":
        bottom_cols = np.where(bin_t[max(0, oh - 6):, :].any(axis=0))[0]
        if len(bottom_cols) >= 6:
            cx_s = dx + int(bottom_cols.mean())
            rx_s = max(4, int(0.45 * (bottom_cols.max() - bottom_cols.min())))
            cy_s = min(H - 1, dy + oh + 1)
            sh_mask = np.zeros((H, W), dtype=np.float32)
            cv2.ellipse(sh_mask, (cx_s, cy_s), (rx_s, max(2, min(4, int(oh * 0.03)))), 0, 0, 360, 1.0, -1)
            sh_mask = cv2.GaussianBlur(sh_mask, (9, 9), 2.0)
            g_only = np.isin(out_msk, [0, 1, 9]).astype(np.float32)
            out_rgb *= (1.0 - 0.26 * sh_mask * g_only)[:, :, None]

    # Soft morphological + Gaussian edge matting (keeps core crisp, feathers outer 2px)
    bin_u8 = bin_t.astype(np.uint8)
    eroded = cv2.erode(bin_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    soft = cv2.GaussianBlur(bin_u8.astype(np.float32), (5, 5), 1.0)
    alpha = np.where(eroded > 0, 1.0, np.where(bin_t, np.clip(soft * 1.35, 0.35, 1.0), 0.0))

    out_rgb[dy:dy + oh, dx:dx + ow] = np.clip(
        alpha[:, :, None] * src_adj + (1.0 - alpha[:, :, None]) * out_rgb[dy:dy + oh, dx:dx + ow], 0.0, 255.0
    )
    out_msk[dy:dy + oh, dx:dx + ow][bin_t] = msk_t[bin_t]

    placed_mask = np.zeros((H, W), dtype=bool)
    placed_mask[dy:dy + oh, dx:dx + ow] = cv2.dilate(bin_u8, np.ones((9, 9), np.uint8), iterations=1) > 0

    return out_rgb.astype(np.uint8), out_msk, placed_mask, {
        "pool": inst["pool"],
        "donor_id": inst["donor_id"],
        "pos": [dx, dy, dx + ow, dy + oh],
        "flip": flipped,
        "scale": round(scale, 2),
        "angle": round(angle, 1),
    }
