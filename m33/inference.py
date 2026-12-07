"""Full-featured inference engine, overlays, diff/error maps, and ego-hood filter for M33 SegVision."""

import threading
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image

from .dataset import open_image, read_mask
from .labels import CLASSES, CLASSES_VI, COLORS, IGNORE
from .metrics import SegmentationMetrics
from .model import MEAN, STD, align_pixel_values, load_model, predict_mask, select_device, upward_tta_size

try:
    import cv2
except ImportError:
    cv2 = None

PALETTE = np.zeros((256, 3), dtype=np.uint8)
PALETTE[: len(CLASSES)] = COLORS


@dataclass
class Inspection:
    image: Image.Image
    target: np.ndarray | None
    baseline: np.ndarray
    pilot: np.ndarray
    scores: tuple[float | None, float | None]
    latency_ms: float = 0.0
    tta: bool = False
    ms_tta: bool = False
    class_stats: list[dict] = field(default_factory=list)
    diff_counts: tuple[int, int, int] | None = None


def _frame_to_tensor(frame_rgb, size):
    height, width = size
    if cv2 is not None:
        resized = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        resized = np.asarray(Image.fromarray(frame_rgb).resize((width, height), Image.Resampling.BILINEAR))
    values = resized.astype(np.float32) * (1.0 / 255.0)
    normalized = (values - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1))).unsqueeze(0)


@torch.inference_mode()
def _predict_frame_array(model, frame_rgb, size, device, *, tta=False, ms_tta=False):
    out_hw = (frame_rgb.shape[0], frame_rgb.shape[1])
    sizes = [tuple(size), upward_tta_size(size)] if ms_tta else [tuple(size)]
    do_flip = bool(tta or ms_tta)
    prob_sum = None
    for sz in sizes:
        x = _frame_to_tensor(frame_rgb, sz).to(device, non_blocking=True)
        x = align_pixel_values(model, x)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(pixel_values=x).logits.float()
            if do_flip:
                flipped = torch.flip(x, dims=[3])
                logits_flip = torch.flip(model(pixel_values=flipped).logits.float(), dims=[3])
                logits = 0.5 * (logits + logits_flip)
        logits = functional.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)
        if len(sizes) == 1:
            return logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
        prob = torch.softmax(logits, dim=1)
        prob_sum = prob if prob_sum is None else (prob_sum + prob)
    return prob_sum.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()


class Predictor:
    def __init__(self):
        self._lock = threading.Lock()
        self.key = None
        self.baseline = None
        self.pilot_path = None
        self.pilot = None
        self.device = None

    def ensure_loaded(self, cfg, checkpoint, *, need_baseline=True):
        device = select_device(cfg["device"])
        if device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = device
        base_src = cfg.get("baseline_source") or cfg["source"]
        base_rev = cfg.get("baseline_revision") if "baseline_source" in cfg else cfg.get("revision")
        self.base_size = cfg.get("baseline_input_size") or cfg["input_size"]
        key = (base_src, base_rev, device)
        if key != self.key:
            self.baseline = None
            self.key = key
        if need_baseline and self.baseline is None:
            self.baseline = load_model(base_src, device, base_rev).eval()
        if checkpoint != self.pilot_path or self.pilot is None:
            self.pilot = None
            self.pilot_path = None
            if device.type == "cuda":
                torch.cuda.empty_cache()
            self.pilot = load_model(str(checkpoint), device).eval()
            self.pilot_path = checkpoint
        return device

    def __call__(self, cfg, checkpoint, path, target_path, *, tta=False, ms_tta=False):
        with self._lock:
            image = open_image(path)
            target = read_mask(target_path, image.size) if target_path is not None else None
            device = self.ensure_loaded(cfg, checkpoint, need_baseline=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            baseline = predict_mask(self.baseline, image, self.base_size, device, tta=tta, ms_tta=ms_tta)
            pilot = predict_mask(self.pilot, image, cfg["input_size"], device, tta=tta, ms_tta=ms_tta)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (perf_counter() - t0) * 1000.0 / 2.0
            scores = (image_miou(target, baseline), image_miou(target, pilot))
            stats = per_class_image_stats(target, baseline, pilot) if target is not None else mask_class_coverage(pilot)
            diff_counts = compute_diff_counts(target, baseline, pilot) if target is not None else None
            return Inspection(
                image=image,
                target=target,
                baseline=baseline,
                pilot=pilot,
                scores=scores,
                latency_ms=latency_ms,
                tta=bool(tta or ms_tta),
                ms_tta=bool(ms_tta),
                class_stats=stats,
                diff_counts=diff_counts,
            )

    def predict_frame(self, cfg, checkpoint, frame_rgb, *, need_baseline=False, tta=False, ms_tta=False):
        with self._lock:
            device = self.ensure_loaded(cfg, checkpoint, need_baseline=need_baseline)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = perf_counter()
            pilot = _predict_frame_array(
                self.pilot, frame_rgb, cfg["input_size"], device, tta=tta, ms_tta=ms_tta
            )
            baseline = (
                _predict_frame_array(
                    self.baseline, frame_rgb, self.base_size, device, tta=tta, ms_tta=ms_tta
                )
                if need_baseline
                else None
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (perf_counter() - t0) * 1000.0
            return pilot, baseline, latency_ms


def image_miou(target, prediction):
    if target is None:
        return None
    metric = SegmentationMetrics()
    metric.update(target, prediction)
    return metric.summarize()["miou"]


def compute_diff_counts(target, baseline, pilot):
    valid = target != IGNORE
    b_ok = baseline == target
    p_ok = pilot == target
    fixed = int((valid & (~b_ok) & p_ok).sum())
    regressed = int((valid & b_ok & (~p_ok)).sum())
    both_wrong = int((valid & (~b_ok) & (~p_ok)).sum())
    return fixed, regressed, both_wrong


def per_class_image_stats(target, baseline, pilot):
    mb, mp = SegmentationMetrics(), SegmentationMetrics()
    mb.update(target, baseline)
    mp.update(target, pilot)
    sb, sp = mb.summarize()["classes"], mp.summarize()["classes"]
    rows = []
    total_valid = max(1, int((target != IGNORE).sum()))
    for idx, name in enumerate(CLASSES):
        gt_px = sb[name]["gt_pixels"]
        if gt_px <= 0:
            continue
        ib = sb[name]["iou"] or 0.0
        ip = sp[name]["iou"] or 0.0
        rows.append({
            "id": idx,
            "name": name,
            "gt_pixels": gt_px,
            "ratio": gt_px / total_valid,
            "baseline_iou": ib,
            "pilot_iou": ip,
            "delta": ip - ib,
            "has_gt": True,
        })
    rows.sort(key=lambda item: -item["gt_pixels"])
    return rows


def mask_class_coverage(mask):
    counts = np.bincount(mask.ravel(), minlength=256)[: len(CLASSES)]
    total = max(1, int(counts.sum()))
    rows = []
    for idx in np.flatnonzero(counts):
        px = int(counts[idx])
        rows.append({
            "id": int(idx),
            "name": CLASSES[idx],
            "pixels": px,
            "ratio": px / total,
            "has_gt": False,
        })
    rows.sort(key=lambda item: -item["pixels"])
    return rows


def _apply_hood_mask(mask, hood_crop):
    if hood_crop <= 0.0:
        return mask
    h = mask.shape[0]
    cut = max(0, min(h, int(round(h * (1.0 - min(0.30, float(hood_crop)))))))
    if cut >= h:
        return mask
    clipped = mask.copy()
    clipped[cut:, :] = IGNORE
    return clipped


def overlay_rgb_array(rgb, mask, opacity, *, selected_class=None, hood_crop=0.0):
    """Fast numpy overlay supporting optional single-class spotlight and ego-hood suppression."""
    eff_mask = _apply_hood_mask(mask, hood_crop)
    out = rgb.astype(np.float32, copy=True)
    if selected_class is not None:
        hit = eff_mask == selected_class
        out[~hit] *= 0.42
        if hit.any():
            boost = min(0.85, max(0.55, opacity + 0.15)) if opacity > 0.0 else 0.0
            if boost > 0.0:
                color = PALETTE[selected_class].astype(np.float32)
                out[hit] = (1.0 - boost) * out[hit] + boost * color
    elif opacity > 0.0:
        visible = eff_mask != IGNORE
        if visible.any():
            out[visible] = (1.0 - opacity) * out[visible] + opacity * PALETTE[eff_mask[visible]]
    return np.clip(out, 0, 255).astype(np.uint8)


def filtered_overlay(image, mask, opacity, *, selected_class=None, hood_crop=0.0):
    rgb = np.asarray(image)
    return Image.fromarray(
        overlay_rgb_array(rgb, mask, opacity, selected_class=selected_class, hood_crop=hood_crop)
    )


def pure_mask_image(mask, *, selected_class=None, hood_crop=0.0):
    eff_mask = _apply_hood_mask(mask, hood_crop)
    h, w = eff_mask.shape
    out = np.full((h, w, 3), (15, 23, 42), dtype=np.uint8)
    if selected_class is not None:
        hit = eff_mask == selected_class
        if hit.any():
            out[hit] = PALETTE[selected_class]
    else:
        visible = eff_mask != IGNORE
        if visible.any():
            out[visible] = PALETTE[eff_mask[visible]]
    return Image.fromarray(out)


def error_overlay(image, target, prediction, opacity):
    rgb = np.array(image, dtype=np.float32)
    wrong = (target != IGNORE) & (target != prediction)
    if wrong.any() and opacity > 0.0:
        rgb[wrong] = (1.0 - opacity) * rgb[wrong] + opacity * np.array([244.0, 63.0, 94.0])
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def diff_overlay(image, target, baseline, pilot, opacity):
    rgb = np.array(image, dtype=np.float32)
    valid = target != IGNORE
    b_ok = baseline == target
    p_ok = pilot == target
    fixed = valid & (~b_ok) & p_ok
    regressed = valid & b_ok & (~p_ok)
    both_wrong = valid & (~b_ok) & (~p_ok)
    if opacity > 0.0:
        if fixed.any():
            rgb[fixed] = (1.0 - opacity) * rgb[fixed] + opacity * np.array([34.0, 197.0, 94.0])
        if regressed.any():
            rgb[regressed] = (1.0 - opacity) * rgb[regressed] + opacity * np.array([244.0, 63.0, 94.0])
        if both_wrong.any():
            amb = opacity * 0.55
            rgb[both_wrong] = (1.0 - amb) * rgb[both_wrong] + amb * np.array([245.0, 158.0, 11.0])
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


# Keep helpers used by m33/reporting.py
def render_overlay(image, mask, opacity=0.48, ego_hood_filter=False):
    return filtered_overlay(image, mask, opacity, hood_crop=0.14 if ego_hood_filter else 0.0)


def mask_coverage_summary(mask, top_k=8):
    valid = mask != IGNORE
    total = int(valid.sum())
    if total == 0:
        return []
    counts = np.bincount(mask[valid].ravel(), minlength=len(CLASSES))[: len(CLASSES)]
    rows = []
    for idx, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        name = CLASSES[idx]
        rows.append({
            "id": idx,
            "class": name,
            "name_vi": CLASSES_VI[name],
            "pixels": int(cnt),
            "pct": round(100.0 * cnt / total, 2),
            "color": COLORS[idx],
        })
    rows.sort(key=lambda x: -x["pixels"])
    return rows[:top_k]
