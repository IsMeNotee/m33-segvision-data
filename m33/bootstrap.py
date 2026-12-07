"""Auto-venv bootstrap helper so CLI scripts work smoothly even when a wrong .venv is active."""

import importlib.util
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def ensure_project_venv(script_file, required=("torch", "transformers", "PIL", "matplotlib")):
    """If required packages are missing in current interpreter, re-exec with the project's .venv."""
    if all(importlib.util.find_spec(pkg) is not None for pkg in required):
        return
    cur = Path(sys.executable).resolve()
    for candidate in (
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT.parent / "m33-semantic-segmentation" / ".venv" / "Scripts" / "python.exe",
    ):
        if candidate.is_file() and candidate.resolve() != cur:
            print(f"[M33] Đang tự động chuyển sang môi trường chuẩn: {candidate}", flush=True)
            raise SystemExit(
                subprocess.call([str(candidate), "-X", "utf8", "-B", "-u", str(Path(script_file).resolve()), *sys.argv[1:]])
            )
