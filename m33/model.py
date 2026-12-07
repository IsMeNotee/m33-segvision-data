"""Multi-architecture Semantic Segmentation loading (SegFormer, UPerNet-ConvNeXt, UPerNet-DINOv2, & Ensemble)."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoConfig,
    AutoModelForSemanticSegmentation,
    Dinov2Backbone,
    Dinov2Config,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)

from .config import CACHE_DIR, resolve_path
from .labels import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ID2LABEL = {idx: name for idx, name in enumerate(CLASSES)}
LABEL2ID = {name: idx for idx, name in enumerate(CLASSES)}


def select_device(requested="auto"):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã chọn CUDA nhưng không tìm thấy GPU khả dụng.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def image_to_tensor(image, input_size):
    height, width = input_size
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _model_stride_divisor(model) -> int:
    """Return spatial divisor required by model backbone (14 for DINOv2 ViT-14, 32 otherwise)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 32
    bb = getattr(cfg, "backbone_config", None)
    mtype = str(getattr(bb, "model_type", "") or getattr(cfg, "model_type", "")).lower()
    if "dinov2" in mtype:
        return int(getattr(bb, "patch_size", 14) or 14)
    return 32


def align_pixel_values(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Ensure spatial H, W satisfy backbone patch/stage divisor (e.g. 14 for DINOv2, 32 for CNN/MiT)."""
    if isinstance(model, EnsembleSegmenter):
        return pixel_values
    div = _model_stride_divisor(model)
    h, w = pixel_values.shape[-2:]
    nh = max(div * 4, int(round(h / div)) * div)
    nw = max(div * 4, int(round(w / div)) * div)
    if nh == h and nw == w:
        return pixel_values
    return F.interpolate(pixel_values, size=(nh, nw), mode="bilinear", align_corners=False)


class EnsembleSegmenter(nn.Module):
    """Memory-efficient fp16 Multi-Architecture Probability Ensemble compatible with all M33 pipelines & UI."""

    def __init__(self, members_spec: list[dict], device: torch.device):
        super().__init__()
        self.models = nn.ModuleList()
        self.weights: list[float] = []
        self.member_names: list[str] = []
        use_fp16_weights = device.type == "cuda"

        w_raw = [float(m.get("weight", 1.0)) for m in members_spec]
        w_sum = max(1e-8, sum(w_raw))
        for m, wr in zip(members_spec, w_raw):
            m_path = resolve_path(m["path"])
            sub = load_model(str(m_path), device).eval()
            for p in sub.parameters():
                p.requires_grad_(False)
            if use_fp16_weights:
                sub = sub.half()
            self.models.append(sub)
            self.weights.append(wr / w_sum)
            self.member_names.append(m.get("arch", m_path.parent.parent.name))

        self.config = SimpleNamespace(
            model_type="ensemble_segmenter",
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            num_labels=len(CLASSES),
            members=self.member_names,
        )

    def forward(self, pixel_values: torch.Tensor):
        h, w = pixel_values.shape[-2:]
        grid_hw = (max(32, h // 4), max(32, w // 4))
        prob_acc = None
        for sub, weight in zip(self.models, self.weights):
            pv = align_pixel_values(sub, pixel_values)
            if next(sub.parameters()).dtype == torch.float16:
                pv = pv.half()
            logits = sub(pixel_values=pv).logits.float()
            if logits.shape[-2:] != grid_hw:
                logits = F.interpolate(logits, size=grid_hw, mode="bilinear", align_corners=False)
            probs = F.softmax(logits, dim=1)
            prob_acc = (weight * probs) if prob_acc is None else (prob_acc + weight * probs)

        # Log-probabilities preserve exact argmax AND exact softmax() identity in TTA/UI pipelines!
        fused_logits = torch.log(prob_acc.clamp(min=1e-7))
        return SimpleNamespace(logits=fused_logits)


def _build_dinov2_upernet(backbone_id: str):
    """Construct UPerNet + pretrained Meta DINOv2-Large backbone with 19-class segmentation head."""
    cache_s = str(CACHE_DIR)
    try:
        bb_cfg = Dinov2Config.from_pretrained(backbone_id, out_indices=[6, 12, 18, 24], reshape_hidden_states=True, cache_dir=cache_s, local_files_only=True)
        pretrained_bb = Dinov2Backbone.from_pretrained(backbone_id, config=bb_cfg, cache_dir=cache_s, local_files_only=True)
    except OSError:
        bb_cfg = Dinov2Config.from_pretrained(backbone_id, out_indices=[6, 12, 18, 24], reshape_hidden_states=True, cache_dir=cache_s)
        pretrained_bb = Dinov2Backbone.from_pretrained(backbone_id, config=bb_cfg, cache_dir=cache_s)

    up_cfg = UperNetConfig(
        backbone_config=bb_cfg,
        num_labels=len(CLASSES),
        hidden_size=512,
        use_auxiliary_head=False,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
    model = UperNetForSemanticSegmentation(up_cfg)
    model.backbone.load_state_dict(pretrained_bb.state_dict(), strict=True)
    return model


def load_model(source, device, revision=None):
    """Load SegFormer, UPerNet (ConvNeXt / DINOv2), or Multi-Architecture Ensemble seamlessly."""
    src_str = str(source)
    src_path = Path(src_str)
    if not src_path.is_dir():
        alt_path = resolve_path(src_str)
        if alt_path.is_dir():
            src_path = alt_path

    if src_path.is_dir():
        ens_file = src_path / "ensemble.json"
        if ens_file.is_file():
            spec = json.loads(ens_file.read_text(encoding="utf-8"))
            return EnsembleSegmenter(spec["members"], device).eval()
        model = AutoModelForSemanticSegmentation.from_pretrained(str(src_path), local_files_only=True)
        model.config.id2label = dict(ID2LABEL)
        model.config.label2id = dict(LABEL2ID)
        return model.to(device)

    if src_str in ("dinov2-upernet-large", "facebook/dinov2-large"):
        model = _build_dinov2_upernet("facebook/dinov2-large")
        return model.to(device)

    kwargs = {"cache_dir": str(CACHE_DIR)}
    if revision:
        kwargs["revision"] = revision

    try:
        hf_cfg = AutoConfig.from_pretrained(src_str, local_files_only=True, **kwargs)
    except OSError:
        hf_cfg = AutoConfig.from_pretrained(src_str, **kwargs)

    extra = {}
    if getattr(hf_cfg, "num_labels", len(CLASSES)) != len(CLASSES):
        extra = {
            "num_labels": len(CLASSES),
            "id2label": dict(ID2LABEL),
            "label2id": dict(LABEL2ID),
            "ignore_mismatched_sizes": True,
        }

    try:
        model = AutoModelForSemanticSegmentation.from_pretrained(src_str, local_files_only=True, **kwargs, **extra)
    except OSError:
        model = AutoModelForSemanticSegmentation.from_pretrained(src_str, **kwargs, **extra)

    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    return model.to(device)


def save_model(model, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    return out


def _forward_logits(model, image, size_hw, device):
    x = image_to_tensor(image, size_hw).unsqueeze(0).to(device)
    x = align_pixel_values(model, x)
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(pixel_values=x).logits
    else:
        logits = model(pixel_values=x).logits
    return logits.float()


def upward_tta_size(input_size):
    """Return ~1.25x upward resolution (multiples of 32) for Upward MS-TTA."""
    h0, w0 = input_size
    h1 = max(h0, int(round((h0 * 1.25) / 32)) * 32)
    w1 = max(w0, int(round((w0 * 1.25) / 32)) * 32)
    return (h1, w1)


@torch.inference_mode()
def predict_mask(model, image, input_size, device, tta=False, ms_tta=False):
    """Predict full-resolution 19-class mask (supports single-pass, Flip-TTA, and Upward MS-TTA)."""
    target_hw = (image.height, image.width)
    if not tta and not ms_tta:
        logits = _forward_logits(model, image, input_size, device)
        upsampled = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        return upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    scales = [tuple(input_size), upward_tta_size(input_size)] if ms_tta else [tuple(input_size)]
    flipped_img = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    acc_probs = None
    for sz in scales:
        l1 = _forward_logits(model, image, sz, device)
        p1 = F.softmax(F.interpolate(l1, size=target_hw, mode="bilinear", align_corners=False), dim=1)
        l2 = _forward_logits(model, flipped_img, sz, device)
        p2 = torch.flip(
            F.softmax(F.interpolate(l2, size=target_hw, mode="bilinear", align_corners=False), dim=1),
            dims=[3],
        )
        step_p = 0.5 * (p1 + p2)
        acc_probs = step_p if acc_probs is None else (acc_probs + step_p)

    return acc_probs.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
