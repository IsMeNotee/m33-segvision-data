"""Clean SegFormer-B0 fine-tuning loop (v1 & v2: RFS, Rare Copy-Paste, Class-Weights, Domain Aug, EMA, AMP)."""

import contextlib
import copy
import logging
import math

logging.getLogger("kernels").setLevel(logging.ERROR)
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .config import resolve_path, write_json
from .dataset import open_image, read_mask, split_fingerprint
from .labels import CLASSES, IGNORE
from .metrics import SegmentationMetrics
from .model import align_pixel_values, image_to_tensor, load_model, predict_mask, save_model, select_device
from .tags import ConditionMetricTracker

# Paired rare-object Copy-Paste pools (class IDs in 0..18)
COPY_PASTE_POOLS = (
    ("rider+bicycle", (12, 18), 40),
    ("rider+motorcycle", (12, 17), 40),
    ("person", (11,), 80),
    ("bus", (15,), 250),
    ("truck", (14,), 250),
    ("train", (16,), 250),
    ("traffic_light", (6,), 45),
    ("traffic_sign", (7,), 60),
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id):
    s = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(s)
    random.seed(s)


def build_train_class_index(train_rows):
    """Scan training masks ONLY (zero leakage) to index class pixel counts & rare-class donors."""
    num_cls = len(CLASSES)
    total_px = np.zeros(num_cls, dtype=np.int64)
    per_image_px = []
    for row in train_rows:
        arr = read_mask(resolve_path(row["mask"]))
        cnt = np.bincount(arr.ravel(), minlength=256)[:num_cls]
        total_px += cnt
        per_image_px.append(cnt)
    return {"total_pixels": total_px, "per_image_pixels": per_image_px}


def compute_class_weights(class_index, power=0.0, bounds=(0.65, 2.2)):
    """Soft inverse-frequency class weights; missing classes stay 1.0 to avoid instability."""
    if power <= 0.0:
        return None
    totals = class_index["total_pixels"].astype(np.float64)
    present = totals > 0
    if not present.any():
        return None
    freqs = totals / max(1.0, totals.sum())
    med = float(np.median(freqs[present]))
    weights = np.ones(len(CLASSES), dtype=np.float32)
    lo, hi = float(bounds[0]), float(bounds[1])
    for i in range(len(CLASSES)):
        if present[i]:
            w = (med / max(freqs[i], 1e-9)) ** float(power)
            weights[i] = float(np.clip(w, lo, hi))
    # Normalize mean weight across present classes to ~1.0
    weights[present] /= float(weights[present].mean())
    return torch.from_numpy(weights)


def compute_rfs_weights(class_index, threshold=0.0, max_repeat=2.5):
    """Repeat-Factor Sampling weights over training images to boost rare classes."""
    if threshold <= 0.0:
        return None, None
    per_img = class_index["per_image_pixels"]
    n_imgs = max(1, len(per_img))
    num_cls = len(CLASSES)
    img_presence = np.zeros(num_cls, dtype=np.int64)
    for cnt in per_img:
        img_presence += (cnt >= 40).astype(np.int64)

    cat_factor = np.ones(num_cls, dtype=np.float64)
    for i in range(num_cls):
        if img_presence[i] > 0:
            frac = img_presence[i] / n_imgs
            if frac < threshold:
                cat_factor[i] = min(float(max_repeat), math.sqrt(threshold / frac))

    sample_w = []
    for cnt in per_img:
        present = np.where(cnt >= 40)[0]
        r = float(cat_factor[present].max()) if present.size > 0 else 1.0
        sample_w.append(r)
    return torch.tensor(sample_w, dtype=torch.double), cat_factor


class ModelEMA:
    """Fast, zero-VRAM CPU state-dict Exponential Moving Average (tracks only trainable parameters & buffers)."""

    def __init__(self, model, decay=0.97):
        self.decay = float(decay)
        self.updates = 0
        self.trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
        self.buffer_keys = {name for name, _ in model.named_buffers()}
        self.active_keys = self.trainable_keys | self.buffer_keys
        msd = model.state_dict()
        self.shadow_state = {k: msd[k].detach().cpu().clone() for k in self.active_keys if k in msd}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k in self.active_keys:
            dst = self.shadow_state.get(k)
            if dst is None:
                continue
            s_cpu = msd[k].detach().to(device="cpu", dtype=dst.dtype)
            if dst.dtype.is_floating_point:
                dst.mul_(d).add_(s_cpu, alpha=1.0 - d)
            else:
                dst.copy_(s_cpu)

    @contextlib.contextmanager
    def eval_context(self, model):
        msd = model.state_dict()
        backup = {k: msd[k].detach().cpu().clone() for k in self.shadow_state}
        was_training = model.training
        try:
            with torch.no_grad():
                for k, sh_v in self.shadow_state.items():
                    msd[k].copy_(sh_v.to(device=msd[k].device, dtype=msd[k].dtype))
            model.eval()
            yield model
        finally:
            with torch.no_grad():
                for k, bk_v in backup.items():
                    msd[k].copy_(bk_v.to(device=msd[k].device, dtype=msd[k].dtype))
            if was_training:
                model.train()
            del backup


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice loss strictly ignoring unlabeled (255) pixels."""

    def __init__(self, num_classes=len(CLASSES), ignore_index=IGNORE, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, targets):
        valid = targets != self.ignore_index
        if not valid.any():
            return logits.sum() * 0.0
        probs = F.softmax(logits.float(), dim=1)
        safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
        one_hot = F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        mask = valid.unsqueeze(1).float()
        probs = probs * mask
        one_hot = one_hot * mask

        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dim=dims)
        denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
        present = one_hot.sum(dim=dims) > 0
        if not present.any():
            return logits.sum() * 0.0
        dice = (2.0 * inter[present] + self.smooth) / (denom[present] + self.smooth)
        return 1.0 - dice.mean()


class SegmentationTrainDataset(Dataset):
    """BDD100K / Student Mask training dataset with multi-scale crop, rare Copy-Paste, and weather/night jitter."""

    def __init__(self, rows, input_size, aug_cfg=None, class_index=None):
        self.rows = list(rows)
        self.size = tuple(input_size)  # (H, W)
        aug = aug_cfg or {}
        self.hflip = bool(aug.get("horizontal_flip", True))
        self.scale_range = tuple(aug.get("scale_range", (0.85, 1.15)))
        self.color_jitter = float(aug.get("color_jitter", 0.2))
        self.night_prob = float(aug.get("night_darken_prob", 0.15))
        self.rain_prob = float(aug.get("rain_glare_prob", 0.10))
        self.snow_prob = float(aug.get("snow_haze_prob", 0.0))
        self.copy_paste_prob = float(aug.get("copy_paste_prob", 0.0))
        self.copy_paste_blend = bool(aug.get("copy_paste_blend", True))
        self.copy_paste_single_instance = bool(aug.get("copy_paste_single_instance", False))
        self.copy_paste_rotate_deg = float(aug.get("copy_paste_rotate_deg", 0.0))
        self.copy_paste_feather = bool(aug.get("copy_paste_feather", False))
        allowed_cp = set(aug.get("copy_paste_pools") or [])

        self.cp_pools = []
        if self.copy_paste_prob > 0.0 and class_index is not None:
            per_img = class_index["per_image_pixels"]
            for name, cids, min_px in COPY_PASTE_POOLS:
                if allowed_cp and name not in allowed_cp:
                    continue
                donors = [
                    idx for idx, cnt in enumerate(per_img)
                    if sum(int(cnt[c]) for c in cids) >= min_px
                ]
                if donors:
                    self.cp_pools.append((name, cids, donors))

    def __len__(self):
        return len(self.rows)

    def _apply_copy_paste(self, img, mask):
        if not self.cp_pools or random.random() >= self.copy_paste_prob:
            return img, mask
        _name, cids, donors = random.choice(self.cp_pools)
        donor_row = self.rows[random.choice(donors)]
        d_img = open_image(resolve_path(donor_row["image"]))
        d_msk = read_mask(resolve_path(donor_row["mask"]), d_img.size)
        if self.hflip and random.random() < 0.5:
            d_img = d_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            d_msk = np.ascontiguousarray(np.fliplr(d_msk))

        th, tw = self.size
        scale = random.uniform(0.85, 1.18)
        sw = max(32, int(round(tw * scale)))
        sh = max(32, int(round(th * scale)))
        d_img_r = d_img.resize((sw, sh), Image.Resampling.BILINEAR)
        d_msk_r = np.asarray(Image.fromarray(d_msk).resize((sw, sh), Image.Resampling.NEAREST), dtype=np.uint8)

        sel_all = np.isin(d_msk_r, cids)
        if int(sel_all.sum()) < 24:
            return img, mask
        if self.copy_paste_single_instance:
            try:
                import cv2
                # Dilate slightly so paired objects (e.g. rider + bicycle) stay linked as one instance
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                joined = cv2.dilate(sel_all.astype(np.uint8), k, iterations=1)
                num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
                valid_ccs = [
                    cid_cc for cid_cc in range(1, num_cc)
                    if int((sel_all & (labels_cc == cid_cc)).sum()) >= 24
                ]
                if valid_ccs:
                    chosen_cc = random.choice(valid_ccs)
                    sel_all = sel_all & (labels_cc == chosen_cc)
            except Exception:
                pass
        ys, xs = np.nonzero(sel_all)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        oh, ow = y1 - y0, x1 - x0
        if oh > th or ow > tw:
            d_img_r = d_img.resize((tw, th), Image.Resampling.BILINEAR)
            d_msk_r = np.asarray(Image.fromarray(d_msk).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
            sel_all = np.isin(d_msk_r, cids)
            if int(sel_all.sum()) < 24:
                return img, mask
            ys, xs = np.nonzero(sel_all)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            oh, ow = y1 - y0, x1 - x0

        # Preserve realistic vertical road-plane height with small jitter
        rel_y = y0 / max(1, d_msk_r.shape[0] - oh) if d_msk_r.shape[0] > oh else 0.5
        rel_x = x0 / max(1, d_msk_r.shape[1] - ow) if d_msk_r.shape[1] > ow else 0.5
        dy = max(0, min(th - oh, int(round((rel_y + random.uniform(-0.07, 0.07)) * max(0, th - oh)))))
        dx = max(0, min(tw - ow, int(round((rel_x + random.uniform(-0.18, 0.18)) * max(0, tw - ow)))))

        src_rgb = np.asarray(d_img_r, dtype=np.float32)[y0:y1, x0:x1]
        src_msk = d_msk_r[y0:y1, x0:x1]
        sel = sel_all[y0:y1, x0:x1]

        # Optional gentle rotation (+/- deg) for free-standing online Copy-Paste
        if self.copy_paste_rotate_deg > 0.1 and x0 > 2 and x1 < d_msk_r.shape[1] - 2:
            try:
                import cv2
                ang = random.uniform(-self.copy_paste_rotate_deg, self.copy_paste_rotate_deg)
                M = cv2.getRotationMatrix2D((ow / 2.0, oh / 2.0), ang, 1.0)
                src_rgb = cv2.warpAffine(src_rgb, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                src_msk = cv2.warpAffine(src_msk, M, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=IGNORE)
                sel = cv2.warpAffine(sel.astype(np.uint8), M, (ow, oh), flags=cv2.INTER_NEAREST, borderValue=0) > 0
                if int(sel.sum()) < 24:
                    return img, mask
            except Exception:
                pass

        out_rgb = np.asarray(img, dtype=np.float32).copy()
        out_msk = mask.copy()
        dst_patch = out_rgb[dy : dy + oh, dx : dx + ow]
        if self.copy_paste_blend:
            src_l = float(src_rgb[sel].mean()) + 1e-3
            dst_l = float(dst_patch.mean()) + 1e-3
            gain = 0.4 + 0.6 * max(0.45, min(1.55, dst_l / src_l))
            src_rgb = np.clip(src_rgb * gain, 0.0, 255.0)
        if self.copy_paste_feather:
            try:
                import cv2
                s_u8 = sel.astype(np.uint8)
                er = cv2.erode(s_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
                soft = cv2.GaussianBlur(s_u8.astype(np.float32), (5, 5), 1.0)
                alpha = np.where(er > 0, 1.0, np.where(sel, np.clip(soft * 1.35, 0.35, 1.0), 0.0))
                blended = alpha[:, :, None] * src_rgb + (1.0 - alpha[:, :, None]) * dst_patch
                out_rgb[dy : dy + oh, dx : dx + ow] = np.clip(blended, 0.0, 255.0)
            except Exception:
                dst_patch[sel] = src_rgb[sel]
        else:
            dst_patch[sel] = src_rgb[sel]
        out_msk[dy : dy + oh, dx : dx + ow][sel] = src_msk[sel]
        return Image.fromarray(out_rgb.astype(np.uint8)), out_msk

    def _random_scale_crop(self, img, mask):
        th, tw = self.size
        s0, s1 = self.scale_range
        if s0 >= 0.999 and s1 <= 1.001:
            img_r = img.resize((tw, th), Image.Resampling.BILINEAR)
            msk_r = np.asarray(Image.fromarray(mask).resize((tw, th), Image.Resampling.NEAREST), dtype=np.uint8)
            return img_r, msk_r

        scale = random.uniform(s0, s1)
        sw = max(32, int(round(tw * scale)))
        sh = max(32, int(round(th * scale)))
        img_r = img.resize((sw, sh), Image.Resampling.BILINEAR)
        msk_r = np.asarray(Image.fromarray(mask).resize((sw, sh), Image.Resampling.NEAREST), dtype=np.uint8)

        if sh < th or sw < tw:
            pad_h, pad_w = max(sh, th), max(sw, tw)
            py = random.randint(0, pad_h - sh)
            px = random.randint(0, pad_w - sw)
            img_pad = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
            img_pad.paste(img_r, (px, py))
            msk_pad = np.full((pad_h, pad_w), IGNORE, dtype=np.uint8)
            msk_pad[py : py + sh, px : px + sw] = msk_r
            img_r, msk_r, sh, sw = img_pad, msk_pad, pad_h, pad_w

        cy = random.randint(0, sh - th)
        cx = random.randint(0, sw - tw)
        img_c = img_r.crop((cx, cy, cx + tw, cy + th))
        msk_c = msk_r[cy : cy + th, cx : cx + tw].copy()
        return img_c, msk_c

    def _photometric(self, img):
        if self.color_jitter > 0:
            cj = self.color_jitter
            img = ImageEnhance.Brightness(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))
            img = ImageEnhance.Color(img).enhance(random.uniform(1.0 - cj, 1.0 + cj))

        roll = random.random()
        # Mutually exclusive domain-gap weather/lighting simulator
        if roll < self.night_prob:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            gamma = random.uniform(1.50, 2.35)
            gain = random.uniform(0.38, 0.70)
            arr = (arr**gamma) * gain
            # Warm sodium or cool LED streetlight color temperature shift
            if random.random() < 0.5:
                tint = np.array([1.08, 0.98, 0.86], dtype=np.float32)
            else:
                tint = np.array([0.88, 0.96, 1.12], dtype=np.float32)
            arr = np.clip(arr * tint, 0.0, 1.0)
            img = Image.fromarray((arr * 255.0).astype(np.uint8))
        elif roll < self.night_prob + self.rain_prob:
            arr = np.asarray(img, dtype=np.float32)
            alpha = random.uniform(0.10, 0.26)
            haze = np.array([175.0, 185.0, 200.0], dtype=np.float32)
            arr = (1.0 - alpha) * arr + alpha * haze
            # Slight wet-road dark glossy contrast in lower half
            h2 = arr.shape[0] // 2
            arr[h2:] = (arr[h2:] - 115.0) * random.uniform(1.08, 1.22) + 108.0
            img = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8))
        elif roll < self.night_prob + self.rain_prob + self.snow_prob:
            # Cool pale low-saturation winter / snowy overcast lift
            img = ImageEnhance.Color(img).enhance(random.uniform(0.35, 0.65))
            arr = np.asarray(img, dtype=np.float32)
            alpha = random.uniform(0.12, 0.25)
            snow_tint = np.array([220.0, 228.0, 238.0], dtype=np.float32)
            arr = np.clip((1.0 - alpha) * arr + alpha * snow_tint, 0.0, 255.0)
            img = Image.fromarray(arr.astype(np.uint8))
        return img

    def __getitem__(self, idx):
        row = self.rows[idx]
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)

        if self.hflip and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            msk = np.ascontiguousarray(np.fliplr(msk))

        img, msk = self._random_scale_crop(img, msk)
        img, msk = self._apply_copy_paste(img, msk)
        img = self._photometric(img)
        return image_to_tensor(img, self.size), torch.from_numpy(msk.astype(np.int64))


def _make_bn_1x1_safe(model):
    """Prevent BatchNorm crash on [1, C, 1, 1] global pooling branches while keeping spatial BatchNorms in train mode."""
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not getattr(mod, "_m33_safe_1x1", False):
            orig_fwd = mod.forward

            def _safe_fwd(x, _m=mod, _orig=orig_fwd):
                if _m.training and (x.numel() // max(1, x.shape[1])) <= 1:
                    return F.batch_norm(x, _m.running_mean, _m.running_var, _m.weight, _m.bias, False, 0.0, _m.eps)
                return _orig(x)

            mod.forward = _safe_fwd
            mod._m33_safe_1x1 = True


def _configure_backbone_and_memory(model, tcfg):
    """Configure optional layer freezing and gradient checkpointing to fit large models cleanly in 6 GB VRAM."""
    _make_bn_1x1_safe(model)
    if getattr(model, "auxiliary_head", None) is not None:
        for p in model.auxiliary_head.parameters():
            p.requires_grad_(False)

    freeze_dino = int(tcfg.get("freeze_dinov2_blocks", 0))
    if freeze_dino > 0 and hasattr(model, "backbone"):
        for name, p in model.backbone.named_parameters():
            if name.startswith("embeddings."):
                p.requires_grad_(False)
            elif name.startswith("encoder.layer."):
                parts = name.split(".")
                if len(parts) > 2 and parts[2].isdigit() and int(parts[2]) < freeze_dino:
                    p.requires_grad_(False)

    if bool(tcfg.get("gradient_checkpointing", False)):
        enabled = False
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable()
                enabled = True
            except Exception:
                pass
        if not enabled and hasattr(model, "backbone") and hasattr(model.backbone, "gradient_checkpointing_enable"):
            try:
                model.backbone.gradient_checkpointing_enable()
            except Exception:
                pass


def _build_optimizer(model, lr, head_mult, weight_decay):
    head_decay, head_no_decay, bb_decay, bb_no_decay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim <= 1 or name.endswith(".bias") or ("layer_norm" in name.lower()) or ("norm" in name.lower())
        is_head = any(h in name for h in ("decode_head", "auxiliary_head", "classifier"))
        if is_head:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (bb_no_decay if is_no_decay else bb_decay).append(param)
    groups = []
    if bb_decay:
        groups.append({"params": bb_decay, "lr": lr, "weight_decay": weight_decay})
    if bb_no_decay:
        groups.append({"params": bb_no_decay, "lr": lr, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": lr * head_mult, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": lr * head_mult, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def _evaluate_dev_miou(model, dev_rows, input_size, device):
    model.eval()
    metrics = SegmentationMetrics()
    for row in dev_rows:
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)
        pred = predict_mask(model, img, input_size, device, tta=False)
        metrics.update(msk, pred)
    return metrics.summarize()["miou"] or 0.0


def evaluate_model_with_conditions(model, eval_rows, input_size, device, tags_map, progress_desc=None, tta=False):
    """Evaluate a SegFormer model across all + Day/Night + Dry/Wet + Weather buckets."""
    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    tracker = ConditionMetricTracker(tags_map)
    model.eval()
    iterator = (
        tqdm(eval_rows, desc=progress_desc, unit="img", dynamic_ncols=True, leave=False, bar_format="{l_bar}{bar:22}{r_bar}")
        if (tqdm is not None and progress_desc and len(eval_rows) >= 16)
        else eval_rows
    )
    for row in iterator:
        img = open_image(resolve_path(row["image"]))
        msk = read_mask(resolve_path(row["mask"]), img.size)
        pred = predict_mask(model, img, input_size, device, tta=tta, ms_tta=tta)
        tracker.update(row["id"], msk, pred)
    return tracker.summarize()


def train_segformer(cfg, train_rows, dev_rows, eval_rows, out_dir, label_desc=""):
    """Fine-tune SegFormer-B0 from the pinned Cityscapes baseline checkpoint."""
    seed = int(cfg["data"]["seed"])
    seed_everything(seed)

    mcfg = cfg["model"]
    tcfg = cfg["training"]
    aug_cfg = tcfg.get("augmentations") or {}
    device = select_device(mcfg["device"])
    input_size = tuple(mcfg["input_size"])
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    req_dtype = str(tcfg.get("amp_dtype", "float16")).lower()
    if use_amp and req_dtype in ("bfloat16", "bf16") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        use_scaler = False
    else:
        amp_dtype = torch.float16
        use_scaler = use_amp

    out_dir = Path(out_dir)
    best_dir = out_dir / "best"
    out_dir.mkdir(parents=True, exist_ok=True)

    cw_power = float(tcfg.get("class_weight_power", 0.0))
    cw_bounds = tuple(tcfg.get("class_weight_bounds", (0.65, 2.2)))
    rfs_thresh = float(tcfg.get("repeat_factor_threshold", 0.0))
    rfs_max = float(tcfg.get("repeat_factor_max", 2.5))
    need_cp = float(aug_cfg.get("copy_paste_prob", 0.0)) > 0.0

    class_index = build_train_class_index(train_rows) if (cw_power > 0 or rfs_thresh > 0 or need_cp) else None
    class_weights = compute_class_weights(class_index, power=cw_power, bounds=cw_bounds) if class_index else None
    sample_weights, cat_factor = compute_rfs_weights(class_index, threshold=rfs_thresh, max_repeat=rfs_max) if class_index else (None, None)

    model = load_model(mcfg["source"], device, mcfg.get("revision"))
    _configure_backbone_and_memory(model, tcfg)
    ema_decay = float(tcfg.get("ema_decay", 0.97))
    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None

    dataset = SegmentationTrainDataset(train_rows, input_size, aug_cfg=aug_cfg, class_index=class_index if need_cp else None)
    batch_size = min(int(tcfg["batch_size"]), max(1, len(dataset)))
    grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
    num_workers = int(tcfg.get("num_workers", 2)) if len(dataset) >= 16 else 0

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader_kw = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if sample_weights is not None:
        loader_kw["sampler"] = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(dataset),
            replacement=True,
            generator=gen,
        )
    else:
        loader_kw["shuffle"] = True
        loader_kw["generator"] = gen
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 2
        loader_kw["worker_init_fn"] = _seed_worker
    if batch_size >= 2 and len(dataset) > batch_size:
        loader_kw["drop_last"] = True
    loader = DataLoader(dataset, **loader_kw)

    epochs = int(tcfg["epochs"])
    patience = int(tcfg.get("patience", 6))
    lr = float(tcfg["learning_rate"])
    head_mult = float(tcfg.get("decode_head_lr_mult", 3.0))
    wd = float(tcfg.get("weight_decay", 0.01))
    warmup_ratio = float(tcfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(tcfg.get("max_grad_norm", 1.0))
    dice_weight = float(tcfg.get("dice_weight", 0.25))
    label_smoothing = float(tcfg.get("label_smoothing", 0.0))
    ohem_keep_ratio = float(tcfg.get("ohem_keep_ratio", 0.30))
    ohem_weight = float(tcfg.get("ohem_weight", 0.0))

    optimizer = _build_optimizer(model, lr, head_mult, wd)
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ce_weight = class_weights.to(device) if class_weights is not None else None
    ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weight, ignore_index=IGNORE, label_smoothing=label_smoothing)
    dice_loss_fn = SoftDiceLoss() if dice_weight > 0 else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history = []
    best_miou = -1.0
    best_epoch = 0
    stale_epochs = 0
    t_start = time.time()

    print(
        f"Huấn luyện [{label_desc}] trên {device} | train={len(train_rows)}, dev={len(dev_rows)} | "
        f"size={input_size[0]}x{input_size[1]}, epochs={epochs}, batch={batch_size}x{grad_accum}, LR={lr}",
        flush=True,
    )
    if cat_factor is not None:
        boosted = [f"{CLASSES[i]}×{cat_factor[i]:.1f}" for i in range(len(CLASSES)) if cat_factor[i] > 1.05]
        if boosted:
            print("  + Repeat-Factor Sampling: " + ", ".join(boosted[:8]), flush=True)
    if dataset.cp_pools:
        print("  + Rare-Class Copy-Paste : " + ", ".join(f"{n}({len(d)})" for n, _c, d in dataset.cp_pools), flush=True)
    if class_weights is not None or label_smoothing > 0:
        print(f"  + Loss nâng cao         : ClassWeightedCE(p={cw_power}) + LabelSmooth({label_smoothing}) + Dice({dice_weight})", flush=True)

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, batch_count = 0.0, 0

        for step_idx, (pixels, targets) in enumerate(loader, start=1):
            pixels = pixels.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(pixel_values=align_pixel_values(model, pixels)).logits
                up_logits = F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)
                if ohem_weight > 0.0 and 0.0 < ohem_keep_ratio < 1.0:
                    ce_map = F.cross_entropy(
                        up_logits.float(), targets, weight=ce_weight, ignore_index=IGNORE,
                        reduction="none", label_smoothing=label_smoothing,
                    )
                    valid_m = targets != IGNORE
                    if valid_m.any():
                        v_vals = ce_map[valid_m]
                        full_ce = v_vals.mean()
                        k_hard = max(64, int(v_vals.numel() * ohem_keep_ratio))
                        hard_ce = torch.topk(v_vals, k_hard).values.mean()
                        loss_ce = (1.0 - ohem_weight) * full_ce + ohem_weight * hard_ce
                    else:
                        loss_ce = up_logits.sum() * 0.0
                else:
                    loss_ce = ce_loss_fn(up_logits, targets)
                loss = loss_ce + (dice_weight * dice_loss_fn(up_logits, targets) if dice_loss_fn else 0.0)
                loss_scaled = loss / grad_accum

            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss_scaled).backward()
            loss_sum += float(loss.item())
            batch_count += 1

            if step_idx % grad_accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                prev_scale = scaler.get_scale() if use_scaler else 1.0
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if (not use_scaler) or (scaler.get_scale() >= prev_scale):
                    scheduler.step()
                if ema is not None:
                    ema.update(model)

        ep_sec = time.time() - ep_t0
        if ema is not None:
            with ema.eval_context(model) as eval_net:
                dev_miou = _evaluate_dev_miou(eval_net, dev_rows, input_size, device)
                improved = dev_miou > best_miou + 1e-5
                if improved:
                    save_model(eval_net, best_dir)
        else:
            dev_miou = _evaluate_dev_miou(model, dev_rows, input_size, device)
            improved = dev_miou > best_miou + 1e-5
            if improved:
                save_model(model, best_dir)
        avg_loss = loss_sum / max(1, batch_count)
        cur_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "dev_miou": round(dev_miou, 6),
            "lr": cur_lr,
            "seconds": round(ep_sec, 2),
            "is_best": improved,
        })

        tag_best = " ★ BEST" if improved else ""
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.4f} | dev mIoU={100 * dev_miou:.2f}% | "
            f"lr={cur_lr:.2e} | {ep_sec:.1f}s{tag_best}",
            flush=True,
        )

        if improved:
            best_miou = dev_miou
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if patience > 0 and stale_epochs >= patience:
                print(f"  Early stopping tại epoch {epoch} (không tăng dev mIoU trong {patience} epoch).", flush=True)
                break

    total_sec = time.time() - t_start
    meta = {
        "label": label_desc,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_dev_miou": best_miou,
        "total_seconds": round(total_sec, 2),
        "model": mcfg,
        "training": tcfg,
        "splits": {
            "train_count": len(train_rows),
            "dev_count": len(dev_rows),
            "eval_count": len(eval_rows),
            "train_fingerprint": split_fingerprint(train_rows),
            "eval_fingerprint": split_fingerprint(eval_rows),
        },
        "best_checkpoint": best_dir.as_posix(),
    }
    write_json(out_dir / "history.json", history)
    write_json(out_dir / "training.json", meta)
    return best_dir, meta
