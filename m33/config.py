"""Project path, JSON I/O, and configuration helpers."""

import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "study_10k.json"
CACHE_DIR = PROJECT_ROOT / "checkpoints" / ".cache"

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def resolve_path(path):
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_config(path=DEFAULT_CONFIG_PATH):
    cfg = read_json(resolve_path(path))
    h, w = int(cfg["model"]["input_size"][0]), int(cfg["model"]["input_size"][1])
    valid_h = h >= 64 and (h % 32 == 0 or h % 14 == 0)
    valid_w = w >= 64 and (w % 32 == 0 or w % 14 == 0)
    if not (valid_h and valid_w):
        raise ValueError(f"model.input_size phải là bội số của 32 hoặc 14 (>= 64), nhận được: {[h, w]}")
    cfg["model"]["input_size"] = [h, w]
    return cfg


def safe_run_dir(root, name):
    if not name or not _SAFE_NAME.match(name):
        raise ValueError(
            f"Tên đợt thí nghiệm không hợp lệ: '{name}'. Chỉ dùng chữ cái, số, '.', '-', '_' (tối đa 64 ký tự)."
        )
    base = resolve_path(root).resolve()
    target = (base / name).resolve()
    if target.parent != base:
        raise ValueError(f"Đường dẫn không hợp lệ cho tên '{name}'.")
    return target
