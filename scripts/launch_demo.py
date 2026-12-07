"""Khởi động giao diện trực quan M33 SegVision (3-Way Study Demo)."""

import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.bootstrap import ensure_project_venv

ensure_project_venv(__file__, required=("customtkinter", "torch", "transformers", "cv2", "matplotlib"))

os.chdir(PROJECT)

from m33.demo_app import main

if __name__ == "__main__":
    raise SystemExit(main())
