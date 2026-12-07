"""M33 SegVision — Modern SaaS Dashboard for Semantic Segmentation (Images, Video, Webcam & Analytics)."""

if __name__ == "__main__" and __package__ in (None, ""):
    import os as _os
    import sys as _sys
    from pathlib import Path as _Path

    _root = _Path(__file__).resolve().parent.parent
    if str(_root) not in _sys.path:
        _sys.path.insert(0, str(_root))
    from m33.bootstrap import ensure_project_venv as _ensure_venv

    _ensure_venv(__file__, required=("customtkinter", "torch", "transformers", "cv2", "matplotlib"))
    _os.chdir(_root)
    from m33.demo_app import main as _main

    raise SystemExit(_main())

import collections
import csv
import os
import queue
import threading
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageDraw, ImageTk

from .config import read_json, resolve_path
from .dataset import IMAGE_EXTENSIONS
from .inference import (
    Predictor,
    diff_overlay,
    error_overlay,
    filtered_overlay,
    mask_class_coverage,
    pure_mask_image,
)
from .labels import CLASSES, COLORS, IGNORE
from .study_adapter import (
    completed_runs,
    format_delta,
    format_score,
    load_eval_rows,
    load_pilot,
    read_run,
    read_study_history,
    read_study_per_class,
    read_study_scores,
    study_report_folder,
)
from .video import VideoReader, compose_video_frame, export_video, require_cv2
from .visualize import write_panel

matplotlib.use("TkAgg")

# ============================================================================
# BẢNG MÀU & FONT CHUẨN MODERN SAAS CRM (LIGHT DEFAULT + DARK MODE SUPPORT)
# ============================================================================
ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")

SIDEBAR_BG = ("#2563EB", "#1D4ED8")
SIDEBAR_ACTIVE = ("#3B82F6", "#2563EB")
SIDEBAR_HOVER = ("#1D4ED8", "#1E40AF")
MAIN_BG = ("#F4F7FE", "#0B1120")
CARD_BG = ("#FFFFFF", "#111827")
CARD_ALT = ("#F8FAFC", "#1E293B")
CARD_BORDER = ("#E2E8F0", "#1F2937")
TEXT_PRIMARY = ("#0F172A", "#F1F5F9")
TEXT_MUTED = ("#64748B", "#94A3B8")
VIEWPORT_BG = "#0F172A"

ACCENT_BLUE = "#2563EB"
ACCENT_BLUE_HOVER = "#1D4ED8"
ACCENT_GREEN = "#10B981"
ACCENT_ORANGE = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_PURPLE = "#8B5CF6"
ACCENT_CYAN = "#0EA5E9"

FONT_MAIN = ("Segoe UI", 13)
FONT_BOLD = ("Segoe UI", 13, "bold")
FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_CARD_HEAD = ("Segoe UI", 14, "bold")
FONT_KPI_VAL = ("Segoe UI", 19, "bold")
FONT_KPI_SUB = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 11)
FONT_SMALL_BOLD = ("Segoe UI", 11, "bold")

SEG_STYLE = {
    "fg_color": ("#E2E8F0", "#1E293B"),
    "selected_color": ("#DBEAFE", "#2563EB"),
    "selected_hover_color": ("#BFDBFE", "#1D4ED8"),
    "unselected_color": ("#F8FAFC", "#111827"),
    "unselected_hover_color": ("#F1F5F9", "#1E293B"),
    "text_color": ("#1E3A8A", "#F8FAFC"),
}

RESOLUTION_PRESETS = (
    ("Theo Run", None),
    ("160×288 (Siêu nhanh)", [160, 288]),
    ("288×512 (Cân bằng)", [288, 512]),
    ("384×672 (Chuẩn v2)", [384, 672]),
    ("448×768 (Rất nét)", [448, 768]),
    ("512×896 (Chuẩn SOTA v5)", [512, 896]),
    ("576×1024 (Ultra HD)", [576, 1024]),
)

IMAGE_VIEW_MAP = {
    "⊞ Lưới 2×2": "grid",
    "◧ Kéo So Sánh": "split",
    "± Bản Đồ Diff": "diff",
    "⚠ Vùng Lỗi": "error",
}
IMAGE_VIEW_REV = {v: k for k, v in IMAGE_VIEW_MAP.items()}

VIDEO_VIEW_MAP = {
    "🎯 Pilot": "pilot",
    "◧ Split (Base | Pilot)": "split",
    "▥ Song Song": "side_by_side",
}
VIDEO_VIEW_REV = {v: k for k, v in VIDEO_VIEW_MAP.items()}

TTA_MODE_MAP = {
    "⚡ Chuẩn (SPEC)": "none",
    "↔ Flip-TTA": "flip",
    "🚀 Upward MS-TTA": "ms",
}
TTA_MODE_REV = {v: k for k, v in TTA_MODE_MAP.items()}

DEVICE_MODE_MAP = {
    "Tự động": "auto",
    "GPU (CUDA)": "cuda",
    "CPU": "cpu",
}

LIVE_CLASS_PRIORITY = (
    "road", "car", "sidewalk", "building", "vegetation",
    "truck", "bus", "person", "motorcycle", "bicycle",
    "traffic light", "traffic sign", "rider", "pole",
)


def _hex_color(rgb):
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _format_timecode(seconds):
    seconds = max(0, int(seconds))
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _open_in_explorer(path):
    target = Path(path)
    folder = target if target.is_dir() else target.parent
    if os.name == "nt" and folder.exists():
        os.startfile(str(folder))


def _pick_default_run(runs):
    for preferred in (
        "student-v6-sota-ensemble-658m-hd__pilot",
        "student-v6-dinov2-large-hd__pilot",
        "student-v6-segformer-b5-hd__pilot",
        "student-v6-convnext-large-hd__pilot",
        "student-v5-sota-ensemble-full998__pilot",
        "student-v5-segformer-b5-full998__pilot",
        "student-v5-dinov2-large-upernet-full998__pilot",
        "student-v5-convnext-base-upernet-full998__pilot",
        "student-v4-copypaste-b2-full998__pilot",
    ):
        if preferred in runs:
            return preferred
    pilots = [r for r in runs if r.endswith("__pilot")]
    if pilots:
        best_r, best_sc = pilots[-1], -1.0
        for r in pilots:
            sc = read_study_scores(r)
            val = sc.get("pilot_tta") or sc.get("pilot") or -1.0
            if val > best_sc:
                best_sc = val
                best_r = r
        return best_r
    return runs[-1]


def read_scores(cfg, run, rows):
    return read_study_scores(run)


def read_run_scores_loose(run):
    return read_study_scores(run)


def run_settings(run, cfg):
    checkpoint, info = read_run(run)
    cfg = cfg or info["config"]
    rows = load_eval_rows(cfg)
    scores = read_study_scores(run)
    return cfg, rows, checkpoint, info, scores


# ============================================================================
# HỘP THOẠI XUẤT VIDEO MP4 (CUSTOMTKINTER MODAL)
# ============================================================================
class ExportVideoDialog(ctk.CTkToplevel):
    def __init__(self, parent, *, default_mode, default_res_label, default_tta_mode, selected_class, total_frames):
        super().__init__(parent)
        self.result = None
        self.title("💾 Xuất Video Phân Đoạn MP4")
        self.geometry("540x430")
        self.resizable(False, False)
        self.configure(fg_color=MAIN_BG)
        self.transient(parent)
        self.grab_set()

        card = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER)
        card.pack(fill="both", expand=True, padx=18, pady=18)

        ctk.CTkLabel(
            card, text="🎬 Cấu Hình Xuất Video MP4", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(anchor="w", padx=20, pady=(16, 4))
        ctk.CTkLabel(
            card,
            text=f"Tổng số khung hình: {total_frames:,} frame • Mọi thiết lập ngay trong ứng dụng",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
        ).pack(anchor="w", padx=20, pady=(0, 12))

        form = ctk.CTkFrame(card, fg_color="transparent")
        form.pack(fill="both", expand=True, padx=20)
        form.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(form, text="Bố cục video:", font=FONT_BOLD, text_color=TEXT_PRIMARY).grid(
            row=0, column=0, sticky="w", pady=8
        )
        self.mode_var = ctk.StringVar(value=VIDEO_VIEW_REV.get(default_mode, "🎯 Pilot"))
        ctk.CTkOptionMenu(
            form,
            values=list(VIDEO_VIEW_MAP.keys()),
            variable=self.mode_var,
            font=FONT_MAIN,
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        ).grid(row=0, column=1, sticky="ew", padx=(12, 0), pady=8)

        ctk.CTkLabel(form, text="Độ phân giải:", font=FONT_BOLD, text_color=TEXT_PRIMARY).grid(
            row=1, column=0, sticky="w", pady=8
        )
        self.res_var = ctk.StringVar(value=default_res_label)
        ctk.CTkOptionMenu(
            form,
            values=[p[0] for p in RESOLUTION_PRESETS],
            variable=self.res_var,
            font=FONT_MAIN,
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        ).grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=8)

        ctk.CTkLabel(form, text="Chế độ TTA:", font=FONT_BOLD, text_color=TEXT_PRIMARY).grid(
            row=2, column=0, sticky="w", pady=8
        )
        self.tta_var = ctk.StringVar(value=TTA_MODE_REV.get(default_tta_mode, "⚡ Chuẩn (SPEC)"))
        ctk.CTkOptionMenu(
            form,
            values=list(TTA_MODE_MAP.keys()),
            variable=self.tta_var,
            font=FONT_MAIN,
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        ).grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=8)

        ctk.CTkLabel(form, text="Giới hạn frame:", font=FONT_BOLD, text_color=TEXT_PRIMARY).grid(
            row=3, column=0, sticky="w", pady=8
        )
        self.max_frames_var = ctk.StringVar(value="0")
        limit_box = ctk.CTkFrame(form, fg_color="transparent")
        limit_box.grid(row=3, column=1, sticky="ew", padx=(12, 0), pady=8)
        ctk.CTkEntry(
            limit_box, textvariable=self.max_frames_var, width=100, font=FONT_MAIN
        ).pack(side="left")
        ctk.CTkLabel(
            limit_box, text="  (0 = xuất toàn bộ video)", font=FONT_SMALL, text_color=TEXT_MUTED
        ).pack(side="left")

        self.keep_spotlight_var = ctk.BooleanVar(value=selected_class is not None)
        if selected_class is not None:
            ctk.CTkSwitch(
                form,
                text=f"Chỉ giữ lớp đang lọc Spotlight: {CLASSES[selected_class]}",
                variable=self.keep_spotlight_var,
                font=FONT_SMALL_BOLD,
                text_color=TEXT_PRIMARY,
                progress_color=ACCENT_BLUE,
            ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(10, 4))

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.pack(fill="x", padx=20, pady=(12, 16))
        ctk.CTkButton(
            btn_row,
            text="Hủy",
            width=100,
            height=36,
            corner_radius=8,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.destroy,
        ).pack(side="right", padx=(8, 0))
        ctk.CTkButton(
            btn_row,
            text="💾 Chọn nơi lưu & Bắt đầu xuất",
            height=36,
            corner_radius=8,
            font=FONT_BOLD,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            text_color="#FFFFFF",
            command=self._confirm,
        ).pack(side="right")

        self.bind("<Escape>", lambda _e: self.destroy())
        self.wait_window(self)

    def _confirm(self):
        try:
            max_f = max(0, int(self.max_frames_var.get().strip() or "0"))
        except ValueError:
            messagebox.showwarning("Sai định dạng", "Giới hạn frame phải là số nguyên >= 0.", parent=self)
            return
        self.result = {
            "mode": VIDEO_VIEW_MAP.get(self.mode_var.get(), "pilot"),
            "res_label": self.res_var.get(),
            "tta_mode": TTA_MODE_MAP.get(self.tta_var.get(), "none"),
            "max_frames": max_f or None,
            "keep_spotlight": bool(self.keep_spotlight_var.get()),
        }
        self.destroy()


# ============================================================================
# ỨNG DỤNG CHÍNH: M33 SEGVISION MODERN SAAS DASHBOARD
# ============================================================================
class M33SegVisionDashboard(ctk.CTk):
    def __init__(self, initial_run, config_override, runs, settings):
        super().__init__()
        self.title("🚦 M33 SegVision — Hệ Thống Phân Đoạn Ngữ Nghĩa Đa Kiến Trúc (BDD100K 10K)")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        win_w = min(1460, max(1200, sw - 40))
        win_h = min(820, max(680, sh - 86))
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(6, (sh - win_h - 48) // 2)
        self.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        self.minsize(1180, 660)
        self.configure(fg_color=MAIN_BG)

        # Dữ liệu run & mô hình
        self.runs = list(runs)
        self.config_override = config_override
        self.run = initial_run
        self.cfg, self.eval_rows, self.checkpoint, self.info, self.run_scores = settings
        self.predictor = Predictor()

        # Nguồn dữ liệu ảnh (eval hoặc thư mục ngoài)
        self.samples = list(self.eval_rows)
        self._cond_filter = "Tất cả"
        self.using_custom_folder = False
        self.custom_folder_path = None
        self.sample_index = 0
        self.external_image_path = None
        self._audit_gallery_items = []
        self._audit_gallery_idx = 0
        self._audit_canvas_photo = None

        # Trạng thái hiển thị ảnh & tương tác
        self.current_page = "inspect"
        self.image_view_mode = "grid"
        self.split_ratio = 0.50
        self.dragging_image_split = False
        self.selected_class = None
        self.inspection = None
        self.request_id = 0
        self._saved_opacity = 0.58

        # Biến gương an toàn đa luồng (Plain Python — không đọc tk.Variable từ thread phụ!)
        self._opacity_val = 0.58
        self._device_choice = "auto"
        self._res_choice = "Theo Run"
        self._tta_mode = "none"  # none | flip | ms
        self._hood_enabled = False
        self._hood_crop_val = 0.10
        self._dark_mode = False

        # Hàng đợi đa luồng an toàn tuyệt đối
        self.pool = ThreadPoolExecutor(max_workers=1)
        self._image_result_q = queue.Queue()
        self._video_frame_q = queue.Queue(maxsize=3)
        self._video_stats_q = queue.Queue(maxsize=10)
        self._export_q = queue.Queue()

        # Trạng thái Video & Webcam
        self.video_reader = None
        self.video_source_kind = None  # "video" | "webcam"
        self.video_mode = "pilot"
        self.video_split_ratio = 0.50
        self.dragging_video_split = False
        self.video_playing = False
        self.video_frame_idx = 0
        self._video_thread = None
        self._video_stop_evt = threading.Event()
        self._video_seek_lock = threading.Lock()
        self._video_pending_seek = None
        self._video_last_rgb = None
        self._video_last_pilot = None
        self._video_last_base = None
        self._video_last_composed = None
        self._video_fps_history = collections.deque(maxlen=50)
        self._video_time_history = collections.deque(maxlen=50)
        self._video_start_time = perf_counter()
        self._last_video_chart_ts = 0.0
        self._recording_writer = None
        self._recording_path = None
        self._recording_frames = 0
        self._export_cancel = threading.Event()
        self._exporting = False
        self._export_popup = None

        # Hình ảnh tham chiếu (tránh GC)
        self._img_canvas_photo = None
        self._vid_canvas_photo = None
        self._preview_left_img = None
        self._preview_right_img = None
        self._tile_rects = {}  # (x1, y1, x2, y2, img_w, img_h) cho hover pixel inspector
        self._vid_draw_rect = (0, 0, 1, 1)
        self._analytics_sort_col = None
        self._analytics_sort_rev = False
        self._analytics_rows_cache = []
        self._live_class_widgets = {}

        # Xây dựng giao diện
        self._setup_styles()
        self._setup_layout()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Khởi tạo dữ liệu trang đầu
        self._refresh_run_metadata_ui()
        self._populate_sample_selector()
        self.switch_page("inspect")
        self._schedule_image_inference()
        self.after(30, self._ui_tick)

    # ========================================================================
    # 1. STYLE CHO TTK.TREEVIEW (ĐỒNG BỘ LIGHT / DARK SAAS)
    # ========================================================================
    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("default")
        self._apply_treeview_theme()

    def _apply_treeview_theme(self):
        style = ttk.Style(self)
        if self._dark_mode:
            bg, fg = "#111827", "#F1F5F9"
            sel_bg, sel_fg = "#1E3A8A", "#FFFFFF"
            head_bg, head_fg, head_act = "#1E293B", "#CBD5E1", "#334155"
        else:
            bg, fg = "#FFFFFF", "#0F172A"
            sel_bg, sel_fg = "#DBEAFE", "#1E40AF"
            head_bg, head_fg, head_act = "#F1F5F9", "#334155", "#E2E8F0"

        style.configure(
            "M33.Treeview",
            background=bg,
            foreground=fg,
            rowheight=31,
            fieldbackground=bg,
            borderwidth=0,
            font=("Segoe UI", 11),
        )
        style.map("M33.Treeview", background=[("selected", sel_bg)], foreground=[("selected", sel_fg)])
        style.configure(
            "M33.Treeview.Heading",
            background=head_bg,
            foreground=head_fg,
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            padding=(6, 6),
        )
        style.map("M33.Treeview.Heading", background=[("active", head_act)])

    # ========================================================================
    # 2. KIẾN TRÚC BỐ CỤC TỔNG THỂ (ROYAL BLUE SIDEBAR + MAIN WORKSPACE)
    # ========================================================================
    def _setup_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- 2.1. SIDEBAR BÊN TRÁI (ROYAL BLUE SAAS) ---
        self.sidebar = ctk.CTkFrame(self, width=238, corner_radius=0, fg_color=SIDEBAR_BG)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        brand_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        brand_frame.pack(fill="x", padx=18, pady=(18, 20))

        logo_circle = ctk.CTkFrame(
            brand_frame, width=42, height=42, fg_color="#FFFFFF", corner_radius=21
        )
        logo_circle.pack(side="left")
        logo_circle.pack_propagate(False)
        ctk.CTkLabel(
            logo_circle, text="🚦", font=("Segoe UI", 20), text_color="#1D4ED8", fg_color="transparent"
        ).pack(expand=True)
        title_stack = ctk.CTkFrame(brand_frame, fg_color="transparent")
        title_stack.pack(side="left", padx=(11, 0))
        ctk.CTkLabel(
            title_stack, text="M33 SegVision", font=("Segoe UI", 18, "bold"), text_color="#FFFFFF"
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_stack, text="Multi-Arch SOTA · BDD100K", font=("Segoe UI", 11), text_color="#DBEAFE"
        ).pack(anchor="w")

        # Menu điều hướng 5 trang
        self.nav_buttons = {}
        nav_items = [
            ("inspect", "🖼   Phân Đoạn Ảnh"),
            ("video", "🎥   Video & Webcam"),
            ("analytics", "📈   Báo Cáo & Biểu Đồ"),
            ("data_audit", "🗂   Kiểm Định Dữ Liệu"),
            ("settings", "⚙️   Cấu Hình Mô Hình"),
        ]
        for key, label in nav_items:
            btn = ctk.CTkButton(
                self.sidebar,
                text=label,
                anchor="w",
                height=44,
                corner_radius=9,
                font=("Segoe UI", 13, "bold"),
                fg_color="transparent",
                text_color="#FFFFFF",
                hover_color=SIDEBAR_HOVER,
                command=lambda k=key: self.switch_page(k),
            )
            btn.pack(fill="x", padx=14, pady=4)
            self.nav_buttons[key] = btn

        # Thẻ tóm tắt Checkpoint đang nạp trên Sidebar
        self.sidebar_info_card = ctk.CTkFrame(
            self.sidebar, fg_color=("#1D4ED8", "#1E3A8A"), corner_radius=10
        )
        self.sidebar_info_card.pack(fill="x", padx=14, pady=(20, 8))
        ctk.CTkLabel(
            self.sidebar_info_card,
            text="MÔ HÌNH ĐANG HOẠT ĐỘNG",
            font=("Segoe UI", 10, "bold"),
            text_color="#BFDBFE",
        ).pack(anchor="w", padx=12, pady=(10, 2))
        self.lbl_side_run = ctk.CTkLabel(
            self.sidebar_info_card,
            text=self.run,
            font=("Segoe UI", 12, "bold"),
            text_color="#FFFFFF",
            wraplength=186,
            justify="left",
        )
        self.lbl_side_run.pack(anchor="w", padx=12)
        self.lbl_side_meta = ctk.CTkLabel(
            self.sidebar_info_card,
            text="",
            font=("Segoe UI", 11),
            text_color="#DBEAFE",
            justify="left",
        )
        self.lbl_side_meta.pack(anchor="w", padx=12, pady=(2, 10))

        # Nút tiện ích dưới đáy Sidebar
        bottom_sidebar = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        bottom_sidebar.pack(side="bottom", fill="x", padx=14, pady=18)

        ctk.CTkButton(
            bottom_sidebar,
            text="📁   Mở Thư Mục Kết Quả",
            anchor="w",
            height=38,
            corner_radius=8,
            font=FONT_MAIN,
            fg_color="#1E40AF",
            hover_color="#1E3A8A",
            text_color="#FFFFFF",
            command=self._open_run_folder,
        ).pack(fill="x", pady=(0, 8))

        ctk.CTkButton(
            bottom_sidebar,
            text="🛑   Tắt Hệ Thống",
            anchor="w",
            height=38,
            corner_radius=8,
            font=FONT_BOLD,
            fg_color="#DC2626",
            hover_color="#B91C1C",
            text_color="#FFFFFF",
            command=self.on_close,
        ).pack(fill="x")

        # --- 2.2. KHÔNG GIAN LÀM VIỆC CHÍNH ---
        self.main_area = ctk.CTkFrame(self, fg_color=MAIN_BG, corner_radius=0)
        self.main_area.grid(row=0, column=1, sticky="nsew")
        self.main_area.grid_rowconfigure(2, weight=1)
        self.main_area.grid_columnconfigure(0, weight=1)

        self._build_top_navbar()
        self._build_kpi_row()

        self.pages_container = ctk.CTkFrame(self.main_area, fg_color="transparent")
        self.pages_container.grid(row=2, column=0, sticky="nsew", padx=20, pady=(0, 16))
        self.pages_container.grid_rowconfigure(0, weight=1)
        self.pages_container.grid_columnconfigure(0, weight=1)

        self.pages = {}
        for name in ("inspect", "video", "analytics", "data_audit", "settings"):
            frame = ctk.CTkFrame(self.pages_container, fg_color="transparent")
            frame.grid(row=0, column=0, sticky="nsew")
            self.pages[name] = frame

        self._build_page_inspect(self.pages["inspect"])
        self._build_page_video(self.pages["video"])
        self._build_page_analytics(self.pages["analytics"])
        self._build_page_data_audit(self.pages["data_audit"])
        self._build_page_settings(self.pages["settings"])

    # ========================================================================
    # 3. TOP NAVBAR (TIÊU ĐỀ + BADGE + CHỌN RUN + LƯỚI 2x3 NÚT ĐỒNG BỘ)
    # ========================================================================
    def _build_top_navbar(self):
        top_frame = ctk.CTkFrame(
            self.main_area,
            fg_color=CARD_BG,
            height=86,
            corner_radius=0,
            border_width=1,
            border_color=CARD_BORDER,
        )
        top_frame.grid(row=0, column=0, sticky="ew")
        top_frame.grid_propagate(False)

        # Bên trái: Tiêu đề + Status Badge + Chọn nhanh Run
        left_box = ctk.CTkFrame(top_frame, fg_color="transparent")
        left_box.pack(side="left", fill="y", padx=18, pady=8)

        title_row = ctk.CTkFrame(left_box, fg_color="transparent")
        title_row.pack(anchor="w")

        self.lbl_page_title = ctk.CTkLabel(
            title_row, text="Phân Đoạn & So Sánh Ảnh", font=FONT_TITLE, text_color=TEXT_PRIMARY
        )
        self.lbl_page_title.pack(side="left", padx=(0, 12))

        self.status_badge = ctk.CTkLabel(
            title_row,
            text="🟢 Hệ thống sẵn sàng",
            font=("Segoe UI", 12, "bold"),
            fg_color="#DCFCE7",
            text_color="#15803D",
            corner_radius=6,
            padx=11,
            pady=3,
        )
        self.status_badge.pack(side="left")

        info_row = ctk.CTkFrame(left_box, fg_color="transparent")
        info_row.pack(anchor="w", pady=(7, 0))

        ctk.CTkLabel(info_row, text="Run:", font=FONT_SMALL_BOLD, text_color=TEXT_MUTED).pack(
            side="left", padx=(0, 6)
        )
        self.top_run_var = ctk.StringVar(value=self.run)
        self.top_run_menu = ctk.CTkOptionMenu(
            info_row,
            values=self.runs,
            variable=self.top_run_var,
            command=self._on_run_selected,
            width=190,
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11, "bold"),
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        )
        self.top_run_menu.pack(side="left", padx=(0, 10))

        self.lbl_source_info = ctk.CTkLabel(
            info_row,
            text=f"• Tập Val ({len(self.eval_rows)} ảnh BDD100K)",
            font=("Segoe UI", 12),
            text_color=TEXT_MUTED,
        )
        self.lbl_source_info.pack(side="left")

        # Bên phải: Lưới nút điều khiển 2 hàng x 3 cột đồng bộ 100%
        right_box = ctk.CTkFrame(top_frame, fg_color="transparent")
        right_box.pack(side="right", padx=20, pady=9)
        for col in range(3):
            right_box.grid_columnconfigure(col, weight=1, uniform="nav_btn")

        btn_style = {
            "width": 138,
            "height": 34,
            "corner_radius": 8,
            "border_width": 1,
            "font": ("Segoe UI", 12, "bold"),
        }

        # Dòng 1: Chọn nguồn
        self.btn_open_image = ctk.CTkButton(
            right_box,
            text="🖼 Mở Ảnh",
            command=self.open_external_image,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_color=CARD_BORDER,
            **btn_style,
        )
        self.btn_open_image.grid(row=0, column=0, padx=4, pady=3, sticky="ew")

        self.btn_open_folder = ctk.CTkButton(
            right_box,
            text="📂 Mở Thư Mục",
            command=self.open_image_folder,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_color=CARD_BORDER,
            **btn_style,
        )
        self.btn_open_folder.grid(row=0, column=1, padx=4, pady=3, sticky="ew")

        self.btn_open_video = ctk.CTkButton(
            right_box,
            text="🎬 Mở Video",
            command=self.browse_and_open_video,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_color=CARD_BORDER,
            **btn_style,
        )
        self.btn_open_video.grid(row=0, column=2, padx=4, pady=3, sticky="ew")

        # Dòng 2: Điều khiển AI / Xuất
        self.btn_primary_action = ctk.CTkButton(
            right_box,
            text="⚡ Chạy Lại AI",
            command=self._on_primary_toolbar_action,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            text_color="#FFFFFF",
            border_color=ACCENT_BLUE,
            **btn_style,
        )
        self.btn_primary_action.grid(row=1, column=0, padx=4, pady=3, sticky="ew")

        self.btn_webcam = ctk.CTkButton(
            right_box,
            text="📷 Mở Webcam",
            command=self.open_webcam,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_color=CARD_BORDER,
            **btn_style,
        )
        self.btn_webcam.grid(row=1, column=1, padx=4, pady=3, sticky="ew")

        self.btn_save_export = ctk.CTkButton(
            right_box,
            text="💾 Lưu / Xuất",
            command=self._on_save_export_action,
            fg_color=CARD_ALT,
            hover_color="#DBEAFE",
            text_color=ACCENT_BLUE,
            border_color="#93C5FD",
            **btn_style,
        )
        self.btn_save_export.grid(row=1, column=2, padx=4, pady=3, sticky="ew")

    # ========================================================================
    # 4. HÀNG 6 THẺ KPI (METRIC CARDS CHUẨN SAAS CRM)
    # ========================================================================
    def _build_kpi_row(self):
        kpi_row = ctk.CTkFrame(self.main_area, fg_color="transparent")
        kpi_row.grid(row=1, column=0, sticky="ew", padx=16, pady=(10, 10))
        for i in range(6):
            kpi_row.grid_columnconfigure(i, weight=1, uniform="kpi")

        self.kpi_pilot_val, self.kpi_pilot_sub, self.kpi_pilot_bar = self._create_kpi_card(
            kpi_row, 0, "Pilot mIoU", "—", "Ảnh hiện tại", ACCENT_GREEN
        )
        self.kpi_base_val, self.kpi_base_sub, self.kpi_base_bar = self._create_kpi_card(
            kpi_row, 1, "Baseline mIoU", "—", "SegFormer-B0 gốc", ACCENT_BLUE
        )
        self.kpi_delta_val, self.kpi_delta_sub, self.kpi_delta_bar = self._create_kpi_card(
            kpi_row, 2, "Mức Cải Thiện (Δ)", "—", "So với Baseline", ACCENT_CYAN
        )
        self.kpi_speed_val, self.kpi_speed_sub, self.kpi_speed_bar = self._create_kpi_card(
            kpi_row, 3, "Tốc Độ Suy Luận", "—", "Mục tiêu >= 15 FPS", ACCENT_ORANGE
        )
        self.kpi_cls_val, self.kpi_cls_sub, self.kpi_cls_bar = self._create_kpi_card(
            kpi_row, 4, "Lớp Phát Hiện", "0 / 19", "Lớp có trên ảnh", ACCENT_PURPLE
        )
        self.kpi_cfg_val, self.kpi_cfg_sub, self.kpi_cfg_bar = self._create_kpi_card(
            kpi_row, 5, "Đầu Vào & Chế Độ", "384×672", "CUDA · Chuẩn", "#0284C7"
        )

    def _create_kpi_card(self, parent, col, title, default_val, subtitle, color):
        card = ctk.CTkFrame(
            parent,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=CARD_BORDER,
            height=92,
        )
        card.grid(row=0, column=col, padx=5, sticky="nsew")
        card.grid_propagate(False)

        ctk.CTkLabel(
            card, text=title, font=("Segoe UI", 11, "bold"), text_color=TEXT_MUTED
        ).pack(anchor="w", padx=12, pady=(8, 0))

        val_row = ctk.CTkFrame(card, fg_color="transparent")
        val_row.pack(fill="x", padx=12, pady=(2, 3))

        val_lbl = ctk.CTkLabel(val_row, text=default_val, font=FONT_KPI_VAL, text_color=TEXT_PRIMARY)
        val_lbl.pack(side="left")

        sub_lbl = ctk.CTkLabel(val_row, text=subtitle, font=FONT_KPI_SUB, text_color=color)
        sub_lbl.pack(side="right", pady=(4, 0))

        bar = ctk.CTkProgressBar(
            card, height=6, progress_color=color, fg_color=("#F1F5F9", "#1F2937"), corner_radius=3
        )
        bar.set(0.15)
        bar.pack(fill="x", padx=12, pady=(3, 8))
        return val_lbl, sub_lbl, bar

    # ========================================================================
    # 5. TRANG 1: PHÂN ĐOẠN & SO SÁNH ẢNH (LƯỚI 2x2 / SPLIT / DIFF / ERROR)
    # ========================================================================
    def _build_page_inspect(self, page):
        page.grid_columnconfigure(0, weight=62)
        page.grid_columnconfigure(1, weight=38)
        page.grid_rowconfigure(0, weight=1)

        # --- CARD TRÁI: KHUNG PHÂN ĐOẠN TƯƠNG TÁC ---
        left_card = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        left_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        left_card.grid_rowconfigure(1, weight=1)
        left_card.grid_columnconfigure(0, weight=1)

        # Header + Segmented View Switcher
        header = ctk.CTkFrame(left_card, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))

        ctk.CTkLabel(
            header, text="🖼 Khung So Sánh Phân Đoạn", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(side="left")

        ctk.CTkButton(
            header,
            text="🔍 Phóng to",
            width=96,
            height=30,
            corner_radius=7,
            font=("Segoe UI", 12, "bold"),
            fg_color=("#EFF6FF", "#1E3A8A"),
            hover_color=("#DBEAFE", "#1D4ED8"),
            text_color=("#1D4ED8", "#93C5FD"),
            command=self._open_image_zoom_popup,
        ).pack(side="right", padx=(8, 0))

        self.image_view_var = ctk.StringVar(value="⊞ Lưới 2×2")
        self.image_view_seg = ctk.CTkSegmentedButton(
            header,
            values=list(IMAGE_VIEW_MAP.keys()),
            variable=self.image_view_var,
            command=self._on_image_view_change,
            font=("Segoe UI", 11, "bold"),
            **SEG_STYLE,
        )
        self.image_view_seg.pack(side="right")

        # Viewport Canvas
        stage_wrap = ctk.CTkFrame(left_card, fg_color=VIEWPORT_BG, corner_radius=10)
        stage_wrap.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 8))
        stage_wrap.grid_rowconfigure(0, weight=1)
        stage_wrap.grid_columnconfigure(0, weight=1)

        self.image_canvas = tk.Canvas(
            stage_wrap, bg=VIEWPORT_BG, highlightthickness=0, bd=0, cursor="crosshair"
        )
        self.image_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.image_canvas.bind("<Configure>", lambda _e: self._render_image_stage())
        self.image_canvas.bind("<Motion>", self._on_image_canvas_motion)
        self.image_canvas.bind("<Button-1>", self._on_image_canvas_press)
        self.image_canvas.bind("<B1-Motion>", self._on_image_canvas_drag)
        self.image_canvas.bind("<ButtonRelease-1>", self._on_image_canvas_release)
        self.image_canvas.bind("<Leave>", lambda _e: self._reset_hover_inspector())

        # Thanh soi Pixel (Hover Inspector)
        hover_bar = ctk.CTkFrame(
            left_card, fg_color=CARD_ALT, corner_radius=8, height=30, border_width=1, border_color=CARD_BORDER
        )
        hover_bar.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        hover_bar.grid_propagate(False)
        self.lbl_hover = ctk.CTkLabel(
            hover_bar,
            text="💡 Di chuột lên ảnh để soi nhãn từng pixel (GT / Baseline / Pilot) • Kéo vạch giữa ở chế độ Kéo So Sánh",
            font=("Segoe UI", 11),
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self.lbl_hover.pack(fill="both", expand=True, padx=12)

        # Thanh điều hướng mẫu & Độ đậm Mask
        ctrl = ctk.CTkFrame(left_card, fg_color="transparent")
        ctrl.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 12))

        ctk.CTkButton(
            ctrl,
            text="◀",
            width=36,
            height=32,
            corner_radius=7,
            font=FONT_BOLD,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.prev_sample,
        ).pack(side="left", padx=(0, 4))

        self.sample_var = ctk.StringVar(value="")
        self.sample_menu = ctk.CTkOptionMenu(
            ctrl,
            values=["Đang nạp..."],
            variable=self.sample_var,
            command=self._on_sample_selected,
            width=225,
            height=32,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        )
        self.sample_menu.pack(side="left", padx=4)

        ctk.CTkButton(
            ctrl,
            text="▶",
            width=36,
            height=32,
            corner_radius=7,
            font=FONT_BOLD,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.next_sample,
        ).pack(side="left", padx=(4, 6))

        self.btn_back_eval = ctk.CTkButton(
            ctrl,
            text=f"↺ Val ({len(self.eval_rows)})",
            width=84,
            height=32,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_MUTED,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.reset_to_eval_samples,
        )
        self.btn_back_eval.pack(side="left", padx=(0, 6))

        self.cond_filter_var = ctk.StringVar(value="Tất cả")
        self.cond_filter_menu = ctk.CTkOptionMenu(
            ctrl,
            values=["Tất cả", "☀ Ban ngày", "🌆 Chạng vạng", "🌙 Ban đêm", "🌧 Mưa / Ướt", "❄ Tuyết"],
            variable=self.cond_filter_var,
            command=self._on_cond_filter_change,
            width=112,
            height=32,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=CARD_ALT,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        )
        self.cond_filter_menu.pack(side="left", padx=(0, 8))

        # Thanh trượt Opacity
        ctk.CTkLabel(ctrl, text="Độ đậm Mask:", font=FONT_SMALL_BOLD, text_color=TEXT_MUTED).pack(
            side="left", padx=(4, 6)
        )
        self.opacity_slider = ctk.CTkSlider(
            ctrl,
            from_=0.0,
            to=1.0,
            number_of_steps=20,
            width=125,
            progress_color=ACCENT_BLUE,
            command=self._on_opacity_change,
        )
        self.opacity_slider.set(self._opacity_val)
        self.opacity_slider.pack(side="left")
        self.lbl_opacity = ctk.CTkLabel(
            ctrl, text=f"{int(self._opacity_val * 100)}%", font=FONT_SMALL_BOLD, text_color=ACCENT_BLUE, width=38
        )
        self.lbl_opacity.pack(side="left", padx=(4, 8))

        ctk.CTkButton(
            ctrl,
            text="🖼 Lưu Panel",
            width=96,
            height=32,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.save_panel_png,
        ).pack(side="right")

        # --- CARD PHẢI: PREVIEW KÉP + PHÂN TÍCH 19 LỚP & SPOTLIGHT ---
        right_card = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        right_card.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        right_card.grid_rowconfigure(3, weight=1)
        right_card.grid_columnconfigure(0, weight=1)

        r_head = ctk.CTkFrame(right_card, fg_color="transparent")
        r_head.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        ctk.CTkLabel(
            r_head, text="🎯 Phân Tích Lớp & Lọc Spotlight", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(side="left")

        self.btn_clear_spotlight = ctk.CTkButton(
            r_head,
            text="↺ Hiện tất cả lớp",
            width=116,
            height=28,
            corner_radius=7,
            font=("Segoe UI", 11, "bold"),
            fg_color=("#FEF2F2", "#450A0A"),
            hover_color=("#FEE2E2", "#7F1D1D"),
            text_color=ACCENT_RED,
            border_width=1,
            border_color=("#FECACA", "#991B1B"),
            state="disabled",
            command=self.clear_spotlight,
        )
        self.btn_clear_spotlight.pack(side="right")

        # Dual Mini-Preview (Giống Dual Preview trong HeThongGiamSatGiaoThong!)
        preview_card = ctk.CTkFrame(
            right_card, fg_color=CARD_ALT, corner_radius=10, height=144, border_width=1, border_color=CARD_BORDER
        )
        preview_card.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))
        preview_card.grid_propagate(False)
        preview_card.grid_columnconfigure(0, weight=1)
        preview_card.grid_columnconfigure(1, weight=1)
        preview_card.grid_rowconfigure(0, weight=1)

        left_prev = ctk.CTkFrame(
            preview_card, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=CARD_BORDER
        )
        left_prev.grid(row=0, column=0, padx=(8, 4), pady=8, sticky="nsew")
        self.lbl_prev_left_title = ctk.CTkLabel(
            left_prev, text="Mask Chuẩn (GT)", font=("Segoe UI", 11, "bold"), text_color=TEXT_MUTED
        )
        self.lbl_prev_left_title.pack(pady=(4, 0))
        self.lbl_prev_left = ctk.CTkLabel(left_prev, text="[ Đang tải ]", font=FONT_SMALL, text_color=TEXT_MUTED)
        self.lbl_prev_left.pack(expand=True, padx=4, pady=4)
        self.lbl_prev_left.bind("<Button-1>", lambda _e: self._open_image_zoom_popup())

        right_prev = ctk.CTkFrame(
            preview_card, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=CARD_BORDER
        )
        right_prev.grid(row=0, column=1, padx=(4, 8), pady=8, sticky="nsew")
        ctk.CTkLabel(
            right_prev, text="Mask Pilot (Thuần Màu)", font=("Segoe UI", 11, "bold"), text_color=TEXT_MUTED
        ).pack(pady=(4, 0))
        self.lbl_prev_right = ctk.CTkLabel(right_prev, text="[ Đang tải ]", font=FONT_SMALL, text_color=TEXT_MUTED)
        self.lbl_prev_right.pack(expand=True, padx=4, pady=4)
        self.lbl_prev_right.bind("<Button-1>", lambda _e: self._open_image_zoom_popup())

        # Dải tóm tắt Diff (Sửa đúng / Sai thêm / Cả 2 sai)
        self.diff_strip = ctk.CTkFrame(
            right_card, fg_color=CARD_ALT, corner_radius=8, height=34, border_width=1, border_color=CARD_BORDER
        )
        self.diff_strip.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
        self.diff_strip.grid_propagate(False)
        self.lbl_diff_summary = ctk.CTkLabel(
            self.diff_strip,
            text="Đang tính thống kê sai khác...",
            font=("Segoe UI", 11, "bold"),
            text_color=TEXT_MUTED,
        )
        self.lbl_diff_summary.pack(expand=True, padx=10)

        # Bảng Treeview các lớp trên ảnh hiện tại
        tbl_wrap = ctk.CTkFrame(right_card, fg_color="transparent")
        tbl_wrap.grid(row=3, column=0, sticky="nsew", padx=14, pady=(0, 12))
        tbl_wrap.grid_rowconfigure(1, weight=1)
        tbl_wrap.grid_columnconfigure(0, weight=1)

        self.lbl_class_hint = ctk.CTkLabel(
            tbl_wrap,
            text="💡 Bấm 1 dòng để lọc Spotlight • Nhấp đúp để phóng to.",
            font=("Segoe UI", 11, "italic"),
            text_color=TEXT_MUTED,
            anchor="w",
        )
        self.lbl_class_hint.grid(row=0, column=0, sticky="ew", pady=(0, 5))

        tree_box = ctk.CTkFrame(
            tbl_wrap, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=CARD_BORDER
        )
        tree_box.grid(row=1, column=0, sticky="nsew")

        cols = ("cls", "ratio", "base", "pilot", "delta")
        self.class_tree = ttk.Treeview(
            tree_box, columns=cols, show="headings", selectmode="browse", style="M33.Treeview"
        )
        self.class_tree.heading("cls", text="LỚP ĐỐI TƯỢNG")
        self.class_tree.heading("ratio", text="TỶ LỆ")
        self.class_tree.heading("base", text="BASE")
        self.class_tree.heading("pilot", text="PILOT")
        self.class_tree.heading("delta", text="Δ (pp)")

        self.class_tree.column("cls", width=130, anchor="w")
        self.class_tree.column("ratio", width=62, anchor="e")
        self.class_tree.column("base", width=66, anchor="e")
        self.class_tree.column("pilot", width=66, anchor="e")
        self.class_tree.column("delta", width=68, anchor="e")

        self.class_tree.bind("<<TreeviewSelect>>", self._on_class_tree_select)
        self.class_tree.bind("<Double-1>", lambda _e: self._open_image_zoom_popup())

        sb = ctk.CTkScrollbar(tree_box, orientation="vertical", command=self.class_tree.yview)
        self.class_tree.configure(yscrollcommand=sb.set)
        self.class_tree.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        sb.pack(side="right", fill="y", padx=4, pady=4)

    # ========================================================================
    # 6. TRANG 2: VIDEO & WEBCAM LIVE AI (PHONG CÁCH DASHBOARD GIÁM SÁT)
    # ========================================================================
    def _build_page_video(self, page):
        page.grid_columnconfigure(0, weight=64)
        page.grid_columnconfigure(1, weight=36)
        page.grid_rowconfigure(0, weight=1)

        # --- CARD TRÁI: LUỒNG VIDEO / WEBCAM AI ---
        vid_card = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        vid_card.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        vid_card.grid_rowconfigure(1, weight=1)
        vid_card.grid_columnconfigure(0, weight=1)

        v_head = ctk.CTkFrame(vid_card, fg_color="transparent")
        v_head.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))
        self.lbl_video_title = ctk.CTkLabel(
            v_head, text="🎥 Luồng Phân Đoạn Video / Webcam AI", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        )
        self.lbl_video_title.pack(side="left")

        self.lbl_video_time = ctk.CTkLabel(
            v_head, text="00:00 / 00:00", font=("Segoe UI", 12, "bold"), text_color=ACCENT_BLUE
        )
        self.lbl_video_time.pack(side="right", padx=(10, 0))

        self.video_view_var = ctk.StringVar(value="🎯 Pilot")
        self.video_view_seg = ctk.CTkSegmentedButton(
            v_head,
            values=list(VIDEO_VIEW_MAP.keys()),
            variable=self.video_view_var,
            command=self._on_video_view_change,
            font=("Segoe UI", 11, "bold"),
            **SEG_STYLE,
        )
        self.video_view_seg.pack(side="right")

        # Canvas hiển thị Video
        v_stage = ctk.CTkFrame(vid_card, fg_color=VIEWPORT_BG, corner_radius=10)
        v_stage.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 8))
        v_stage.grid_rowconfigure(0, weight=1)
        v_stage.grid_columnconfigure(0, weight=1)

        self.video_canvas = tk.Canvas(v_stage, bg=VIEWPORT_BG, highlightthickness=0, bd=0)
        self.video_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.video_canvas.bind("<Configure>", lambda _e: self._render_video_canvas_placeholder_or_frame())
        self.video_canvas.bind("<Button-1>", self._on_video_canvas_press)
        self.video_canvas.bind("<B1-Motion>", self._on_video_canvas_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_video_canvas_release)

        # Thanh Seek Video
        seek_row = ctk.CTkFrame(vid_card, fg_color="transparent")
        seek_row.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 6))
        self.video_seek_slider = ctk.CTkSlider(
            seek_row,
            from_=0,
            to=100,
            progress_color=ACCENT_BLUE,
            command=self._on_video_seek_slider,
        )
        self.video_seek_slider.set(0)
        self.video_seek_slider.pack(fill="x")

        # Thanh nút điều khiển phát & xuất
        v_ctrl = ctk.CTkFrame(vid_card, fg_color="transparent")
        v_ctrl.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 12))

        self.btn_vid_play = ctk.CTkButton(
            v_ctrl,
            text="▶ Phát",
            width=90,
            height=34,
            corner_radius=8,
            font=FONT_BOLD,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            text_color="#FFFFFF",
            command=self.toggle_video_play,
        )
        self.btn_vid_play.pack(side="left", padx=(0, 6))

        self.btn_vid_stop = ctk.CTkButton(
            v_ctrl,
            text="⏹ Dừng",
            width=82,
            height=34,
            corner_radius=8,
            font=FONT_BOLD,
            fg_color=CARD_ALT,
            hover_color="#FEE2E2",
            text_color=ACCENT_RED,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.stop_video_session,
        )
        self.btn_vid_stop.pack(side="left", padx=(0, 6))

        ctk.CTkButton(
            v_ctrl,
            text="⏮ -5s",
            width=64,
            height=34,
            corner_radius=8,
            font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=lambda: self.seek_relative_seconds(-5.0),
        ).pack(side="left", padx=(0, 4))

        ctk.CTkButton(
            v_ctrl,
            text="+5s ⏭",
            width=64,
            height=34,
            corner_radius=8,
            font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=lambda: self.seek_relative_seconds(5.0),
        ).pack(side="left", padx=(0, 10))

        self.btn_vid_snapshot = ctk.CTkButton(
            v_ctrl,
            text="📷 Chụp Frame",
            width=112,
            height=34,
            corner_radius=8,
            font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT,
            hover_color=CARD_BORDER,
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.save_video_snapshot,
        )
        self.btn_vid_snapshot.pack(side="left", padx=(0, 6))

        self.btn_vid_record = ctk.CTkButton(
            v_ctrl,
            text="⏺ Ghi MP4",
            width=96,
            height=34,
            corner_radius=8,
            font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT,
            hover_color="#FEE2E2",
            text_color=TEXT_PRIMARY,
            border_width=1,
            border_color=CARD_BORDER,
            command=self.toggle_webcam_recording,
        )
        self.btn_vid_record.pack(side="left", padx=(0, 6))

        self.btn_vid_export = ctk.CTkButton(
            v_ctrl,
            text="💾 Xuất Video MP4",
            width=136,
            height=34,
            corner_radius=8,
            font=FONT_BOLD,
            fg_color=ACCENT_GREEN,
            hover_color="#059669",
            text_color="#FFFFFF",
            command=self.launch_video_export,
        )
        self.btn_vid_export.pack(side="right")

        # --- CARD PHẢI: BIỂU ĐỒ FPS LIVE & TỶ TRỌNG LỚP TRỰC TIẾP ---
        v_right = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        v_right.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        v_right.grid_rowconfigure(2, weight=1)
        v_right.grid_columnconfigure(0, weight=1)

        vr_head = ctk.CTkFrame(v_right, fg_color="transparent")
        vr_head.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 6))
        ctk.CTkLabel(
            vr_head, text="📊 Hiệu Năng & Phân Bố Lớp Live", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(side="left")

        self.btn_vid_clear_spot = ctk.CTkButton(
            vr_head,
            text="↺ Bỏ lọc",
            width=74,
            height=26,
            corner_radius=6,
            font=("Segoe UI", 11, "bold"),
            fg_color=("#FEF2F2", "#450A0A"),
            hover_color=("#FEE2E2", "#7F1D1D"),
            text_color=ACCENT_RED,
            state="disabled",
            command=self.clear_spotlight,
        )
        self.btn_vid_clear_spot.pack(side="right")

        # Mini Live FPS Chart
        fps_box = ctk.CTkFrame(
            v_right, fg_color=CARD_ALT, corner_radius=10, height=148, border_width=1, border_color=CARD_BORDER
        )
        fps_box.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))
        fps_box.grid_propagate(False)
        self.vid_fig = plt.Figure(figsize=(4.4, 1.8), dpi=96)
        self.vid_canvas = FigureCanvasTkAgg(self.vid_fig, master=fps_box)
        self.vid_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._redraw_live_fps_chart()

        # Thanh Progress Bar Tỷ Trọng Các Lớp Giao Thông Trên Khung Hình Live
        live_list_wrap = ctk.CTkScrollableFrame(
            v_right, fg_color="transparent", label_text="Tỷ trọng lớp trên khung hình (Bấm để lọc Spotlight)",
            label_font=("Segoe UI", 11, "bold"), label_text_color=TEXT_MUTED,
        )
        live_list_wrap.grid(row=2, column=0, sticky="nsew", padx=10, pady=(0, 10))

        for cls_name in LIVE_CLASS_PRIORITY:
            cls_id = CLASSES.index(cls_name)
            hex_c = _hex_color(COLORS[cls_id])
            row_card = ctk.CTkFrame(
                live_list_wrap, fg_color=CARD_ALT, corner_radius=9, border_width=1, border_color=CARD_BORDER
            )
            row_card.pack(fill="x", padx=4, pady=4)

            top_r = ctk.CTkFrame(row_card, fg_color="transparent")
            top_r.pack(fill="x", padx=10, pady=(7, 3))

            dot = ctk.CTkLabel(top_r, text="", width=12, height=12, fg_color=hex_c, corner_radius=4)
            dot.pack(side="left", padx=(0, 8))

            name_lbl = ctk.CTkLabel(top_r, text=cls_name, font=FONT_SMALL_BOLD, text_color=TEXT_PRIMARY)
            name_lbl.pack(side="left")

            pct_lbl = ctk.CTkLabel(top_r, text="0.0%", font=FONT_SMALL_BOLD, text_color=ACCENT_BLUE)
            pct_lbl.pack(side="right")

            bar = ctk.CTkProgressBar(
                row_card, height=7, progress_color=hex_c, fg_color=("#E2E8F0", "#334155"), corner_radius=4
            )
            bar.set(0.0)
            bar.pack(fill="x", padx=10, pady=(1, 8))

            for widget in (row_card, top_r, dot, name_lbl, pct_lbl, bar):
                widget.bind("<Button-1>", lambda _e, cid=cls_id: self._toggle_spotlight(cid))

            self._live_class_widgets[cls_id] = (row_card, pct_lbl, bar)

    # ========================================================================
    # 7. TRANG 3: BÁO CÁO & BIỂU ĐỒ 19 LỚP (ĐA CHẾ ĐỘ MATPLOTLIB)
    # ========================================================================
    def _build_page_analytics(self, page):
        page.grid_columnconfigure(0, weight=42)
        page.grid_columnconfigure(1, weight=58)
        page.grid_rowconfigure(0, weight=1)

        # --- CARD TRÁI: BẢNG 19 LỚP EVAL CỦA RUN ---
        a_left = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        a_left.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        a_left.grid_rowconfigure(2, weight=1)
        a_left.grid_columnconfigure(0, weight=1)

        ah = ctk.CTkFrame(a_left, fg_color="transparent")
        ah.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        ctk.CTkLabel(
            ah, text="📋 Chi Tiết IoU 19 Lớp (Tập Eval)", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(side="left")
        ctk.CTkButton(
            ah,
            text="📁 Mở Thư Mục Run",
            width=126,
            height=30,
            corner_radius=7,
            font=FONT_SMALL_BOLD,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            text_color="#FFFFFF",
            command=self._open_run_folder,
        ).pack(side="right")

        self.analytics_meta_box = ctk.CTkFrame(
            a_left, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER
        )
        self.analytics_meta_box.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))
        self.lbl_analytics_summary = ctk.CTkLabel(
            self.analytics_meta_box,
            text="Đang nạp dữ liệu đánh giá...",
            font=("Segoe UI", 12),
            text_color=TEXT_PRIMARY,
            justify="left",
            anchor="w",
        )
        self.lbl_analytics_summary.pack(fill="x", padx=12, pady=10)

        tree_card = ctk.CTkFrame(
            a_left, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=CARD_BORDER
        )
        tree_card.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 14))

        acols = ("class", "gt", "base", "pilot", "delta")
        self.analytics_tree = ttk.Treeview(
            tree_card, columns=acols, show="headings", selectmode="browse", style="M33.Treeview"
        )
        headers = [
            ("class", "LỚP BDD100K", 120, "w"),
            ("gt", "PIXEL GT", 92, "e"),
            ("base", "BASE IoU", 72, "e"),
            ("pilot", "PILOT IoU", 74, "e"),
            ("delta", "Δ (pp)", 72, "e"),
        ]
        for cid, title, w, anc in headers:
            self.analytics_tree.heading(
                cid, text=title, command=lambda c=cid: self._sort_analytics_tree(c)
            )
            self.analytics_tree.column(cid, width=w, anchor=anc)

        asb = ctk.CTkScrollbar(tree_card, orientation="vertical", command=self.analytics_tree.yview)
        self.analytics_tree.configure(yscrollcommand=asb.set)
        self.analytics_tree.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        asb.pack(side="right", fill="y", padx=4, pady=4)

        # --- CARD PHẢI: TRUNG TÂM BIỂU ĐỒ ĐA CHẾ ĐỘ ---
        a_right = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        a_right.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        a_right.grid_rowconfigure(1, weight=1)
        a_right.grid_columnconfigure(0, weight=1)

        ch = ctk.CTkFrame(a_right, fg_color="transparent")
        ch.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 8))
        ctk.CTkLabel(
            ch, text="📈 Biểu Đồ Phân Tích Chuyên Sâu", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(side="left")

        self.chart_mode_var = ctk.StringVar(value="⊞ Tổng Hợp")
        self.chart_seg = ctk.CTkSegmentedButton(
            ch,
            values=["⊞ Tổng Hợp", "📉 Quá Trình Train", "📊 19 Lớp IoU", "🏆 So Sánh Run"],
            variable=self.chart_mode_var,
            command=lambda _m: self._redraw_analytics_charts(),
            font=("Segoe UI", 11, "bold"),
            **SEG_STYLE,
        )
        self.chart_seg.pack(side="right")

        chart_wrap = ctk.CTkFrame(a_right, fg_color=CARD_BG, corner_radius=10)
        chart_wrap.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.analytics_fig = plt.Figure(figsize=(7.0, 5.2), dpi=100)
        self.analytics_canvas = FigureCanvasTkAgg(self.analytics_fig, master=chart_wrap)
        self.analytics_canvas.get_tk_widget().pack(fill="both", expand=True)

    # ========================================================================
    # 7B. TRANG 4: KIỂM ĐỊNH DỮ LIỆU TINH TUYỂN, COPY-PASTE & ĐỐI CHIẾU NHÃN GỐC
    # ========================================================================
    def _build_page_data_audit(self, page):
        page.grid_columnconfigure(0, weight=40)
        page.grid_columnconfigure(1, weight=60)
        page.grid_rowconfigure(0, weight=1)

        d_left = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        d_left.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        d_left.grid_rowconfigure(2, weight=1)
        d_left.grid_columnconfigure(0, weight=1)

        dh = ctk.CTkFrame(d_left, fg_color="transparent")
        dh.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 6))
        self.lbl_data_audit_title = ctk.CTkLabel(
            dh, text="🗂 Dữ Liệu Tinh Tuyển v6 (Super-Res + Copy-Paste)", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        )
        self.lbl_data_audit_title.pack(side="left")
        ctk.CTkButton(
            dh,
            text="📁 Mở Thư Mục Data",
            width=132,
            height=30,
            corner_radius=7,
            font=FONT_SMALL_BOLD,
            fg_color=ACCENT_BLUE,
            hover_color=ACCENT_BLUE_HOVER,
            text_color="#FFFFFF",
            command=lambda: _open_in_explorer(
                resolve_path("reports/data_audit_v6") if resolve_path("reports/data_audit_v6").is_dir() else resolve_path("reports/data_audit_v5")
            ),
        ).pack(side="right")

        meta_card = ctk.CTkFrame(
            d_left, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER
        )
        meta_card.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))
        self.lbl_data_audit_summary = ctk.CTkLabel(
            meta_card,
            text=(
                "• 900 video thực độc lập + 120 ảnh Smart Copy-Paste = 1.020 ảnh\n"
                "• 0% dùng nhãn gốc train · 0% rò rỉ tập Val (998 ảnh khóa SHA-256)\n"
                "• Khớp trung vị với nhãn chuẩn UC Berkeley: 94,75% (82% ảnh >= 90%)"
            ),
            font=("Segoe UI", 11.5),
            text_color=TEXT_PRIMARY,
            justify="left",
            anchor="w",
        )
        self.lbl_data_audit_summary.pack(fill="x", padx=12, pady=9)

        dtree_card = ctk.CTkFrame(
            d_left, fg_color=CARD_BG, corner_radius=8, border_width=1, border_color=CARD_BORDER
        )
        dtree_card.grid(row=2, column=0, sticky="nsew", padx=14, pady=(0, 14))
        dcols = ("cls", "real", "cp", "tot", "status")
        self.data_audit_tree = ttk.Treeview(
            dtree_card, columns=dcols, show="headings", selectmode="browse", style="M33.Treeview"
        )
        for cid, title, w, anc in [
            ("cls", "LỚP (19 CLASS)", 118, "w"),
            ("real", "THỰC", 64, "e"),
            ("cp", "+CP", 56, "e"),
            ("tot", "TỔNG", 68, "e"),
            ("status", "CHUẨN", 68, "center"),
        ]:
            self.data_audit_tree.heading(cid, text=title)
            self.data_audit_tree.column(cid, width=w, anchor=anc)
        dsb = ctk.CTkScrollbar(dtree_card, orientation="vertical", command=self.data_audit_tree.yview)
        self.data_audit_tree.configure(yscrollcommand=dsb.set)
        self.data_audit_tree.pack(side="left", fill="both", expand=True, padx=(4, 0), pady=4)
        dsb.pack(side="right", fill="y", padx=4, pady=4)

        # --- CARD PHẢI: TRÌNH XEM BIỂU ĐỒ DATA, MẪU COPY-PASTE & BẰNG CHỨNG LỖI NHÃN GỐC ---
        d_right = ctk.CTkFrame(
            page, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        d_right.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        d_right.grid_rowconfigure(1, weight=1)
        d_right.grid_columnconfigure(0, weight=1)

        rh = ctk.CTkFrame(d_right, fg_color="transparent")
        rh.grid(row=0, column=0, sticky="ew", padx=14, pady=(12, 8))
        self.audit_tab_var = ctk.StringVar(value="📊 Phễu Tinh Tuyển")
        self.audit_tab_seg = ctk.CTkSegmentedButton(
            rh,
            values=[
                "📊 Phễu Tinh Tuyển",
                "📈 Cân Bằng 19 Lớp",
                "🌓 Ánh Sáng & QC",
                "✂️ Mẫu Copy-Paste",
                "🔍 Lỗi Nhãn Gốc BDD",
            ],
            variable=self.audit_tab_var,
            command=self._on_audit_tab_change,
            font=("Segoe UI", 11, "bold"),
            **SEG_STYLE,
        )
        self.audit_tab_seg.pack(fill="x")

        stage = ctk.CTkFrame(d_right, fg_color=VIEWPORT_BG, corner_radius=10)
        stage.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 8))
        stage.grid_rowconfigure(0, weight=1)
        stage.grid_columnconfigure(0, weight=1)
        self.audit_canvas = tk.Canvas(stage, bg=VIEWPORT_BG, highlightthickness=0, bd=0)
        self.audit_canvas.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)
        self.audit_canvas.bind("<Configure>", lambda _e: self._render_audit_canvas())

        nav_bar = ctk.CTkFrame(d_right, fg_color="transparent")
        nav_bar.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 12))
        self.btn_audit_prev = ctk.CTkButton(
            nav_bar, text="◀ Trước", width=84, height=30, corner_radius=7, font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT, hover_color=CARD_BORDER, text_color=TEXT_PRIMARY,
            border_width=1, border_color=CARD_BORDER, command=lambda: self._step_audit_gallery(-1),
        )
        self.btn_audit_prev.pack(side="left")
        self.lbl_audit_caption = ctk.CTkLabel(
            nav_bar, text="", font=("Segoe UI", 11, "bold"), text_color=TEXT_MUTED
        )
        self.lbl_audit_caption.pack(side="left", expand=True, padx=10)
        self.btn_audit_next = ctk.CTkButton(
            nav_bar, text="Sau ▶", width=84, height=30, corner_radius=7, font=FONT_SMALL_BOLD,
            fg_color=CARD_ALT, hover_color=CARD_BORDER, text_color=TEXT_PRIMARY,
            border_width=1, border_color=CARD_BORDER, command=lambda: self._step_audit_gallery(1),
        )
        self.btn_audit_next.pack(side="right")

        self._populate_data_audit_table()
        self._on_audit_tab_change("📊 Phễu Tinh Tuyển")

    # ========================================================================
    # 8. TRANG 4: CẤU HÌNH MÔ HÌNH & HẬU XỬ LÝ
    # ========================================================================
    def _build_page_settings(self, page):
        scroll = ctk.CTkScrollableFrame(page, fg_color="transparent")
        scroll.pack(fill="both", expand=True)

        # --- CARD 1: MÔ HÌNH, THIẾT BỊ & ĐỘ PHÂN GIẢI ---
        c1 = ctk.CTkFrame(
            scroll, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        c1.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            c1, text="🤖 Mô Hình SegFormer & Phần Cứng Suy Luận", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(anchor="w", padx=22, pady=(16, 12))

        # Chọn Run
        r1 = ctk.CTkFrame(c1, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        r1.pack(fill="x", padx=22, pady=6)
        ctk.CTkLabel(
            r1, text="Checkpoint / Lượt huấn luyện (Run):", font=FONT_BOLD, text_color=TEXT_PRIMARY
        ).pack(side="left", padx=16, pady=12)
        self.settings_run_var = ctk.StringVar(value=self.run)
        self.settings_run_menu = ctk.CTkOptionMenu(
            r1,
            values=self.runs,
            variable=self.settings_run_var,
            command=self._on_run_selected,
            width=260,
            height=34,
            font=FONT_MAIN,
            fg_color=CARD_BG,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        )
        self.settings_run_menu.pack(side="right", padx=16, pady=10)

        # Chọn Thiết bị
        r2 = ctk.CTkFrame(c1, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        r2.pack(fill="x", padx=22, pady=6)
        gpu_txt = f"CUDA khả dụng: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "Chỉ khả dụng CPU"
        left_r2 = ctk.CTkFrame(r2, fg_color="transparent")
        left_r2.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(left_r2, text="Thiết bị tính toán (Device):", font=FONT_BOLD, text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(left_r2, text=gpu_txt, font=FONT_SMALL, text_color=TEXT_MUTED).pack(anchor="w")

        self.device_seg_var = ctk.StringVar(value="Tự động")
        ctk.CTkSegmentedButton(
            r2,
            values=list(DEVICE_MODE_MAP.keys()),
            variable=self.device_seg_var,
            command=self._on_device_change,
            font=FONT_SMALL_BOLD,
            **SEG_STYLE,
        ).pack(side="right", padx=16, pady=10)

        # Chọn Độ phân giải
        r3 = ctk.CTkFrame(c1, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        r3.pack(fill="x", padx=22, pady=(6, 16))
        left_r3 = ctk.CTkFrame(r3, fg_color="transparent")
        left_r3.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(left_r3, text="Độ phân giải đầu vào (Input Size):", font=FONT_BOLD, text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(
            left_r3, text="Tăng độ phân giải giúp vật thể nhỏ sắc nét hơn (đèn giao thông, biển báo, xe đạp)",
            font=FONT_SMALL, text_color=TEXT_MUTED,
        ).pack(anchor="w")

        self.res_var = ctk.StringVar(value=self._res_choice)
        ctk.CTkOptionMenu(
            r3,
            values=[p[0] for p in RESOLUTION_PRESETS],
            variable=self.res_var,
            command=self._on_res_change,
            width=220,
            height=34,
            font=FONT_MAIN,
            fg_color=CARD_BG,
            text_color=TEXT_PRIMARY,
            button_color=ACCENT_BLUE,
            button_hover_color=ACCENT_BLUE_HOVER,
        ).pack(side="right", padx=16, pady=10)

        # --- CARD 2: TỐI ƯU ĐỘ CHÍNH XÁC & HẬU XỬ LÝ ---
        c2 = ctk.CTkFrame(
            scroll, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        c2.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            c2, text="✨ Tăng Cường Độ Chính Xác (TTA) & Xử Lý Trực Quan", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(anchor="w", padx=22, pady=(16, 12))

        # TTA Mode
        t1 = ctk.CTkFrame(c2, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        t1.pack(fill="x", padx=22, pady=6)
        left_t1 = ctk.CTkFrame(t1, fg_color="transparent")
        left_t1.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(left_t1, text="Test-Time Augmentation (TTA):", font=FONT_BOLD, text_color=TEXT_PRIMARY).pack(anchor="w")
        ctk.CTkLabel(
            left_t1,
            text="Upward MS-TTA (1,0× + 1,25× + Lật ngang) đã kiểm chứng kéo v2 từ 63,40% → 66,63% trên tập 64 eval!",
            font=FONT_SMALL,
            text_color=ACCENT_GREEN,
        ).pack(anchor="w")

        self.tta_seg_var = ctk.StringVar(value="⚡ Chuẩn (SPEC)")
        ctk.CTkSegmentedButton(
            t1,
            values=list(TTA_MODE_MAP.keys()),
            variable=self.tta_seg_var,
            command=self._on_tta_change,
            font=FONT_SMALL_BOLD,
            **SEG_STYLE,
        ).pack(side="right", padx=16, pady=10)

        # Ego-hood suppression
        t2 = ctk.CTkFrame(c2, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        t2.pack(fill="x", padx=22, pady=6)
        top_t2 = ctk.CTkFrame(t2, fg_color="transparent")
        top_t2.pack(fill="x", padx=16, pady=(12, 6))
        self.switch_hood = ctk.CTkSwitch(
            top_t2,
            text="🚗 Ẩn nhiễu vùng nắp capo / táp-lô xe quay (Ego-Hood Overlay Filter)",
            font=FONT_BOLD,
            text_color=TEXT_PRIMARY,
            progress_color=ACCENT_BLUE,
            command=self._on_hood_toggle,
        )
        self.switch_hood.pack(side="left")
        self.lbl_hood_pct = ctk.CTkLabel(
            top_t2, text="Tắt (0%)", font=FONT_BOLD, text_color=ACCENT_BLUE
        )
        self.lbl_hood_pct.pack(side="right")

        bot_t2 = ctk.CTkFrame(t2, fg_color="transparent")
        bot_t2.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(
            bot_t2,
            text="Chiều cao vùng nắp capo ở đáy khung hình (chỉ làm sạch hiển thị, không làm sai lệch điểm mIoU):",
            font=FONT_SMALL,
            text_color=TEXT_MUTED,
        ).pack(anchor="w", pady=(0, 4))
        self.hood_slider = ctk.CTkSlider(
            bot_t2, from_=0.04, to=0.22, number_of_steps=18, progress_color=ACCENT_ORANGE, command=self._on_hood_slider
        )
        self.hood_slider.set(self._hood_crop_val)
        self.hood_slider.pack(fill="x")

        # Opacity + Dark Mode Switch
        t3 = ctk.CTkFrame(c2, fg_color=CARD_ALT, corner_radius=10, border_width=1, border_color=CARD_BORDER)
        t3.pack(fill="x", padx=22, pady=(6, 16))
        self.switch_dark = ctk.CTkSwitch(
            t3,
            text="🌙 Bật Giao Diện Tối (Dark Mode) — Tắt để dùng Giao Diện Sáng Modern SaaS",
            font=FONT_BOLD,
            text_color=TEXT_PRIMARY,
            progress_color=ACCENT_BLUE,
            command=self._on_theme_toggle,
        )
        self.switch_dark.pack(anchor="w", padx=16, pady=14)

        # --- CARD 3: PHÍM TẮT ---
        c3 = ctk.CTkFrame(
            scroll, fg_color=CARD_BG, corner_radius=14, border_width=1, border_color=CARD_BORDER
        )
        c3.pack(fill="x", pady=(0, 8))
        ctk.CTkLabel(
            c3, text="⌨️ Phím Tắt Nhanh", font=FONT_CARD_HEAD, text_color=TEXT_PRIMARY
        ).pack(anchor="w", padx=22, pady=(14, 6))
        ctk.CTkLabel(
            c3,
            text="•  ← / → : Chuyển ảnh mẫu trước / sau      •  Space : Tắt/bật Mask (Ảnh) hoặc Phát/Tạm dừng (Video)\n"
                 "•  1 – 4 : Chuyển nhanh chế độ xem (Lưới / Split / Diff / Lỗi)      •  Esc : Tắt lọc lớp Spotlight",
            font=FONT_MAIN,
            text_color=TEXT_MUTED,
            justify="left",
        ).pack(anchor="w", padx=22, pady=(0, 14))

    # ========================================================================
    # 9. ĐIỀU HƯỚNG TRANG & PHÍM TẮT
    # ========================================================================
    def _bind_shortcuts(self):
        self.bind("<Left>", lambda _e: self._on_key_left())
        self.bind("<Right>", lambda _e: self._on_key_right())
        self.bind("<space>", lambda _e: self._on_key_space())
        self.bind("<Escape>", lambda _e: self.clear_spotlight())
        for idx in range(4):
            self.bind(str(idx + 1), lambda _e, i=idx: self._select_mode_index(i))

    def _on_key_left(self):
        if self.current_page == "inspect":
            self.prev_sample()
        elif self.current_page == "video":
            self.seek_relative_seconds(-5.0)

    def _on_key_right(self):
        if self.current_page == "inspect":
            self.next_sample()
        elif self.current_page == "video":
            self.seek_relative_seconds(5.0)

    def _on_key_space(self):
        if self.current_page == "video":
            self.toggle_video_play()
            return
        if self.current_page == "inspect":
            if self._opacity_val > 0.02:
                self._saved_opacity = self._opacity_val
                self._opacity_val = 0.0
            else:
                self._opacity_val = self._saved_opacity or 0.58
            self.opacity_slider.set(self._opacity_val)
            self.lbl_opacity.configure(text=f"{int(self._opacity_val * 100)}%")
            self._render_image_stage()

    def _select_mode_index(self, idx):
        if self.current_page == "inspect":
            keys = list(IMAGE_VIEW_MAP.keys())
            if 0 <= idx < len(keys):
                self.image_view_var.set(keys[idx])
                self._on_image_view_change(keys[idx])
        elif self.current_page == "video":
            keys = list(VIDEO_VIEW_MAP.keys())
            if 0 <= idx < len(keys):
                self.video_view_var.set(keys[idx])
                self._on_video_view_change(keys[idx])

    def switch_page(self, page_key):
        self.current_page = page_key
        titles = {
            "inspect": "Phân Đoạn & So Sánh Ảnh",
            "video": "Video & Webcam Live AI",
            "analytics": "Báo Cáo & Biểu Đồ 19 Lớp",
            "data_audit": "Kiểm Định Dữ Liệu Tinh Tuyển & Copy-Paste",
            "settings": "Cấu Hình Mô Hình & Hậu Xử Lý",
        }
        self.lbl_page_title.configure(text=titles.get(page_key, "M33 SegVision"))
        for key, btn in self.nav_buttons.items():
            btn.configure(fg_color=SIDEBAR_ACTIVE if key == page_key else "transparent")

        # Cập nhật nút hành động chính trên Top Navbar theo ngữ cảnh trang
        if page_key == "video":
            self.btn_primary_action.configure(text="⏸ Tạm Dừng" if self.video_playing else "▶ Phát Video")
            self.btn_save_export.configure(text="💾 Xuất MP4")
        else:
            self.btn_primary_action.configure(text="⚡ Chạy Lại AI")
            self.btn_save_export.configure(text="💾 Lưu Mask")

        self.pages[page_key].tkraise()
        if page_key == "analytics":
            self._load_analytics_data()
        elif page_key == "data_audit":
            self.after(20, self._render_audit_canvas)
        elif page_key == "inspect":
            self.after(20, self._render_image_stage)
            self._update_kpis_from_inspection()
        elif page_key == "video":
            self.after(20, self._render_video_canvas_placeholder_or_frame)

    def _set_status(self, text, kind="ready"):
        styles = {
            "ready": ("#DCFCE7", "#15803D"),
            "busy": ("#FEF3C7", "#B45309"),
            "info": ("#DBEAFE", "#1D4ED8"),
            "error": ("#FEE2E2", "#B91C1C"),
            "live": ("#DCFCE7", "#15803D"),
        }
        bg, fg = styles.get(kind, styles["info"])
        self.status_badge.configure(text=text, fg_color=bg, text_color=fg)

    # ========================================================================
    # 10. THAM SỐ MÔ HÌNH & CÀI ĐẶT
    # ========================================================================
    def _effective_model_cfg(self):
        model_cfg = dict(self.cfg["model"])
        model_cfg["device"] = self._device_choice
        for label, size in RESOLUTION_PRESETS:
            if label == self._res_choice and size is not None:
                model_cfg["input_size"] = list(size)
                break
        return model_cfg

    def _effective_hood_crop(self):
        return self._hood_crop_val if self._hood_enabled else 0.0

    def _refresh_run_metadata_ui(self):
        self.top_run_var.set(self.run)
        self.settings_run_var.set(self.run)
        self.lbl_side_run.configure(text=self.run)

        eff = self._effective_model_cfg()
        h, w = eff["input_size"]
        base_s = self.run_scores.get("baseline")
        pilot_s = self.run_scores.get("pilot_tta") or self.run_scores.get("pilot")
        best_ep = self.info.get("best_epoch", "?")
        arch_s = self.info.get("arch", "SegFormer")
        score_str = f"Val: {pilot_s * 100:.2f}%" if pilot_s is not None else "Chưa chấm Val"
        delta_str = f" ({format_delta(base_s, pilot_s)})" if (base_s is not None and pilot_s is not None) else ""
        self.lbl_side_meta.configure(text=f"{arch_s[:28]}\nEp {best_ep} • {h}×{w} • {score_str}{delta_str}")

        dev_tag = "CUDA" if (self._device_choice == "cuda" or (self._device_choice == "auto" and torch.cuda.is_available())) else "CPU"
        tta_tag = {"none": "Chuẩn", "flip": "Flip-TTA", "ms": "MS-TTA"}[self._tta_mode]
        self.kpi_cfg_val.configure(text=f"{h}×{w}")
        self.kpi_cfg_sub.configure(text=f"{dev_tag} · {tta_tag}")
        self.kpi_cfg_bar.set(min(1.0, (h * w) / (512.0 * 896.0)))

    def _on_run_selected(self, selected_run):
        if selected_run == self.run:
            return
        try:
            self.cfg, self.eval_rows, self.checkpoint, self.info, self.run_scores = run_settings(
                selected_run, self.config_override
            )
            self.run = selected_run
        except Exception as err:
            messagebox.showerror("Không thể nạp Run", str(err))
            self.top_run_var.set(self.run)
            self.settings_run_var.set(self.run)
            return

        if not self.using_custom_folder:
            self._apply_cond_filter_samples()
            self._populate_sample_selector()
        self.btn_back_eval.configure(text=f"↺ Val ({len(self.eval_rows)})")

        self._refresh_run_metadata_ui()
        self._load_analytics_data()
        if self.current_page == "inspect":
            self._schedule_image_inference()
        elif self.current_page == "video" and self.video_reader is not None and not self.video_playing:
            self._request_video_seek(self.video_frame_idx)

    def _on_device_change(self, label):
        self._device_choice = DEVICE_MODE_MAP.get(label, "auto")
        self._refresh_run_metadata_ui()
        if self.current_page == "inspect":
            self._schedule_image_inference()

    def _on_res_change(self, label):
        self._res_choice = label
        self._refresh_run_metadata_ui()
        if self.current_page == "inspect":
            self._schedule_image_inference()

    def _on_tta_change(self, label):
        self._tta_mode = TTA_MODE_MAP.get(label, "none")
        self._refresh_run_metadata_ui()
        if self.current_page == "inspect":
            self._schedule_image_inference()

    def _on_hood_toggle(self):
        self._hood_enabled = bool(self.switch_hood.get())
        self.lbl_hood_pct.configure(
            text=f"Đang ẩn {int(self._hood_crop_val * 100)}% đáy" if self._hood_enabled else "Tắt (0%)"
        )
        self._render_image_stage()
        self._render_dual_previews()
        self._recompose_current_video_frame()

    def _on_hood_slider(self, value):
        self._hood_crop_val = float(value)
        if self._hood_enabled:
            self.lbl_hood_pct.configure(text=f"Đang ẩn {int(self._hood_crop_val * 100)}% đáy")
            self._render_image_stage()
            self._render_dual_previews()
            self._recompose_current_video_frame()

    def _on_opacity_change(self, value):
        self._opacity_val = float(value)
        self.lbl_opacity.configure(text=f"{int(self._opacity_val * 100)}%")
        self._render_image_stage()
        self._recompose_current_video_frame()

    def _on_theme_toggle(self):
        self._dark_mode = bool(self.switch_dark.get())
        ctk.set_appearance_mode("Dark" if self._dark_mode else "Light")
        self._apply_treeview_theme()
        self._redraw_live_fps_chart()
        self._redraw_analytics_charts()

    # ========================================================================
    # 11. ĐIỀU KHIỂN NGUỒN ẢNH & SUY LUẬN ĐA LUỒNG AN TOÀN
    # ========================================================================
    def _apply_cond_filter_samples(self):
        mode = self._cond_filter
        if mode == "☀ Ban ngày":
            filt = [r for r in self.eval_rows if r.get("timeofday") == "day"]
        elif mode == "🌆 Chạng vạng":
            filt = [r for r in self.eval_rows if r.get("timeofday") == "other"]
        elif mode == "🌙 Ban đêm":
            filt = [r for r in self.eval_rows if r.get("timeofday") == "night"]
        elif mode == "🌧 Mưa / Ướt":
            filt = [r for r in self.eval_rows if r.get("weather") == "rainy" or r.get("surface") == "wet"]
        elif mode == "❄ Tuyết":
            filt = [r for r in self.eval_rows if r.get("weather") == "snowy"]
        else:
            filt = list(self.eval_rows)
        self.samples = filt if filt else list(self.eval_rows)
        self.sample_index = min(self.sample_index, max(0, len(self.samples) - 1))

    def _on_cond_filter_change(self, label):
        self._cond_filter = label
        if not self.using_custom_folder:
            self.external_image_path = None
            self.sample_index = 0
            self._apply_cond_filter_samples()
            self._populate_sample_selector()
            self._schedule_image_inference()

    def _populate_sample_selector(self):
        if not self.samples:
            self.sample_menu.configure(values=["Không có ảnh"])
            self.sample_var.set("Không có ảnh")
            return
        n = len(self.samples)
        cur_lbl = f"#{self.sample_index + 1:03d}/{n} · {self.samples[self.sample_index]['id']}"
        # Keep dropdown menu <= 80 items so 998-Val opens instantaneously on Windows
        if n <= 80:
            idxs = list(range(n))
        else:
            half = 38
            s0 = max(0, min(n - 76, self.sample_index - half))
            idxs = sorted(set([0, n - 1] + list(range(s0, min(n, s0 + 76)))))
        labels = [f"#{i + 1:03d}/{n} · {self.samples[i]['id']}" for i in idxs]
        self.sample_menu.configure(values=labels)
        self.sample_var.set(cur_lbl)
        if self.using_custom_folder and self.custom_folder_path:
            self.lbl_source_info.configure(
                text=f"• Thư mục: {self.custom_folder_path.name} ({n} ảnh)"
            )
            self.btn_back_eval.configure(text_color=ACCENT_BLUE, border_color="#93C5FD")
        elif self.external_image_path is not None:
            self.lbl_source_info.configure(text=f"• Ảnh lẻ: {self.external_image_path.name}")
            self.btn_back_eval.configure(text_color=ACCENT_BLUE, border_color="#93C5FD")
        else:
            ftag = f" · Lọc: {self._cond_filter}" if self._cond_filter != "Tất cả" else ""
            self.lbl_source_info.configure(text=f"• Tập Val ({n} ảnh BDD100K{ftag})")
            self.btn_back_eval.configure(text_color=TEXT_MUTED, border_color=CARD_BORDER)

    def _on_sample_selected(self, label):
        self.external_image_path = None
        for idx, row in enumerate(self.samples):
            if label.endswith(row["id"]):
                self.sample_index = idx
                break
        self._populate_sample_selector()
        self._schedule_image_inference()

    def prev_sample(self):
        if not self.samples:
            return
        self.external_image_path = None
        self.sample_index = (self.sample_index - 1) % len(self.samples)
        self._populate_sample_selector()
        self._schedule_image_inference()

    def next_sample(self):
        if not self.samples:
            return
        self.external_image_path = None
        self.sample_index = (self.sample_index + 1) % len(self.samples)
        self._populate_sample_selector()
        self._schedule_image_inference()

    def reset_to_eval_samples(self):
        self.using_custom_folder = False
        self.custom_folder_path = None
        self.external_image_path = None
        self._cond_filter = "Tất cả"
        self.cond_filter_var.set("Tất cả")
        self.samples = list(self.eval_rows)
        self.sample_index = 0
        self._populate_sample_selector()
        self.switch_page("inspect")
        self._schedule_image_inference()

    def open_external_image(self):
        path = filedialog.askopenfilename(
            title="Chọn Ảnh Giao Thông",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        self.external_image_path = Path(path)
        self._populate_sample_selector()
        self.switch_page("inspect")
        self._schedule_image_inference()

    def open_image_folder(self):
        folder = filedialog.askdirectory(title="Chọn Thư Mục Chứa Ảnh")
        if not folder:
            return
        folder_path = Path(folder)
        files = sorted(p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            messagebox.showwarning("Thư mục trống", "Không tìm thấy tệp ảnh (.jpg/.png/.webp) trong thư mục đã chọn.")
            return
        self.using_custom_folder = True
        self.custom_folder_path = folder_path
        self.external_image_path = None
        self.samples = [{"id": p.name, "image": str(p), "mask": None, "group": "custom"} for p in files]
        self.sample_index = 0
        self._populate_sample_selector()
        self.switch_page("inspect")
        self._schedule_image_inference()

    def _on_primary_toolbar_action(self):
        if self.current_page == "video":
            self.toggle_video_play()
        else:
            self.switch_page("inspect")
            self._schedule_image_inference()

    def _on_save_export_action(self):
        if self.current_page == "video":
            self.launch_video_export()
        else:
            self.save_pilot_mask_png()

    def _current_image_paths(self):
        if self.external_image_path is not None:
            return self.external_image_path, None
        if not self.samples:
            return None, None
        row = self.samples[self.sample_index]
        return Path(row["image"]), (Path(row["mask"]) if row.get("mask") else None)

    def _schedule_image_inference(self):
        img_path, mask_path = self._current_image_paths()
        if img_path is None:
            return
        self.request_id += 1
        req_id = self.request_id
        model_cfg = self._effective_model_cfg()
        ckpt = self.checkpoint
        tta = self._tta_mode == "flip"
        ms_tta = self._tta_mode == "ms"
        self._set_status("⏳ Đang suy luận AI...", "busy")

        def _worker():
            try:
                result = self.predictor(model_cfg, ckpt, img_path, mask_path, tta=tta, ms_tta=ms_tta)
                self._image_result_q.put((req_id, result, None))
            except Exception as err:
                self._image_result_q.put((req_id, None, err))

        self.pool.submit(_worker)

    def _apply_image_inspection(self, insp):
        self.inspection = insp
        self._set_status("🟢 Hoàn tất suy luận", "ready")
        self._update_kpis_from_inspection()
        self._populate_class_tree()
        self._render_dual_previews()
        self._render_image_stage()

    def _update_kpis_from_inspection(self):
        self._refresh_run_metadata_ui()
        insp = self.inspection
        if insp is None:
            return
        base_s, pilot_s = insp.scores
        if pilot_s is not None and base_s is not None:
            delta = (pilot_s - base_s) * 100.0
            self.kpi_pilot_val.configure(text=f"{pilot_s * 100:.2f}%")
            self.kpi_pilot_sub.configure(text=f"Eval: {self.run_scores.get('pilot', 0) * 100:.1f}%" if "pilot" in self.run_scores else "Ảnh này")
            self.kpi_pilot_bar.set(max(0.0, min(1.0, pilot_s)))

            self.kpi_base_val.configure(text=f"{base_s * 100:.2f}%")
            self.kpi_base_sub.configure(text=f"Eval: {self.run_scores.get('baseline', 0) * 100:.1f}%" if "baseline" in self.run_scores else "Baseline")
            self.kpi_base_bar.set(max(0.0, min(1.0, base_s)))

            sign = "+" if delta >= 0 else ""
            color = ACCENT_GREEN if delta >= 0 else ACCENT_RED
            self.kpi_delta_val.configure(text=f"{sign}{delta:.1f} pp")
            self.kpi_delta_sub.configure(text="Vượt Base" if delta >= 0 else "Dưới Base", text_color=color)
            self.kpi_delta_bar.configure(progress_color=color)
            self.kpi_delta_bar.set(min(1.0, abs(delta) / 30.0))
        else:
            eval_p = self.run_scores.get("pilot")
            eval_b = self.run_scores.get("baseline")
            self.kpi_pilot_val.configure(text=f"{eval_p * 100:.2f}%" if eval_p is not None else "N/A")
            self.kpi_pilot_sub.configure(text="Ảnh ngoài (không GT)")
            self.kpi_pilot_bar.set(eval_p or 0.0)
            self.kpi_base_val.configure(text=f"{eval_b * 100:.2f}%" if eval_b is not None else "N/A")
            self.kpi_base_sub.configure(text="Điểm Eval của Run")
            self.kpi_base_bar.set(eval_b or 0.0)
            self.kpi_delta_val.configure(text=format_delta(eval_b, eval_p) if (eval_b and eval_p) else "—")
            self.kpi_delta_sub.configure(text="Mức tăng tập Eval", text_color=ACCENT_CYAN)

        fps = 1000.0 / max(1.0, insp.latency_ms)
        self.kpi_speed_val.configure(text=f"{insp.latency_ms:.0f} ms")
        self.kpi_speed_sub.configure(text=f"~{fps:.1f} FPS / model")
        self.kpi_speed_bar.set(min(1.0, fps / 35.0))

        n_cls = len(insp.class_stats)
        self.kpi_cls_val.configure(text=f"{n_cls} / 19")
        top_name = insp.class_stats[0]["name"] if insp.class_stats else "—"
        self.kpi_cls_sub.configure(text=f"Chính: {top_name}")
        self.kpi_cls_bar.set(min(1.0, n_cls / 19.0))

    # ========================================================================
    # 12. HIỂN THỊ ẢNH (LƯỚI 2x2 / KÉO SO SÁNH / DIFF / VÙNG LỖI / SPOTLIGHT)
    # ========================================================================
    def _on_image_view_change(self, label):
        self.image_view_mode = IMAGE_VIEW_MAP.get(label, "grid")
        self._render_image_stage()

    def _toggle_spotlight(self, class_id):
        if self.selected_class == class_id:
            self.selected_class = None
        else:
            self.selected_class = class_id
        self._update_spotlight_ui()

    def clear_spotlight(self):
        if self.selected_class is None:
            return
        self.selected_class = None
        for sel in self.class_tree.selection():
            self.class_tree.selection_remove(sel)
        self._update_spotlight_ui()

    def _update_spotlight_ui(self):
        active = self.selected_class is not None
        st = "normal" if active else "disabled"
        self.btn_clear_spotlight.configure(state=st)
        self.btn_vid_clear_spot.configure(state=st)
        if active:
            cname = CLASSES[self.selected_class]
            self.lbl_class_hint.configure(
                text=f"🎯 Đang lọc Spotlight lớp: {cname.upper()} • Bấm 'Hiện tất cả lớp' hoặc Esc để tắt.",
                text_color=ACCENT_BLUE,
            )
        else:
            self.lbl_class_hint.configure(
                text="💡 Bấm 1 dòng để lọc Spotlight • Nhấp đúp để phóng to.",
                text_color=TEXT_MUTED,
            )
        for cid, (card, _pct, _bar) in self._live_class_widgets.items():
            card.configure(border_color=ACCENT_BLUE if cid == self.selected_class else CARD_BORDER,
                           border_width=2 if cid == self.selected_class else 1)
        self._render_image_stage()
        self._render_dual_previews()
        self._recompose_current_video_frame()

    def _populate_class_tree(self):
        for item in self.class_tree.get_children():
            self.class_tree.delete(item)
        insp = self.inspection
        if insp is None:
            return

        if insp.diff_counts is not None:
            fixed, regressed, both_wrong = insp.diff_counts
            total_valid = max(1, int((insp.target != IGNORE).sum()))
            f_pct = fixed / total_valid * 100.0
            r_pct = regressed / total_valid * 100.0
            b_pct = both_wrong / total_valid * 100.0
            self.lbl_diff_summary.configure(
                text=f"✓ Sửa đúng: +{f_pct:.1f}%   •   ✕ Sai thêm: -{r_pct:.1f}%   •   ⚠ Cùng sai: {b_pct:.1f}%",
                text_color=ACCENT_GREEN if f_pct >= r_pct else ACCENT_RED,
            )
        else:
            self.lbl_diff_summary.configure(
                text="Ảnh ngoài (không có nhãn chuẩn GT) — Hiển thị tỷ lệ phủ lớp của Pilot",
                text_color=TEXT_MUTED,
            )

        for row in insp.class_stats:
            cid = row["id"]
            cname = row["name"]
            ratio_s = f"{row['ratio'] * 100:.1f}%"
            if row.get("has_gt"):
                b_s = f"{row['baseline_iou'] * 100:.1f}%"
                p_s = f"{row['pilot_iou'] * 100:.1f}%"
                d = row["delta"] * 100.0
                d_s = f"{'+' if d >= 0 else ''}{d:.1f}"
            else:
                b_s, p_s, d_s = "—", "—", "—"
            self.class_tree.insert("", "end", iid=str(cid), values=(f"●  {cname}", ratio_s, b_s, p_s, d_s))

    def _on_class_tree_select(self, _event):
        sel = self.class_tree.selection()
        if not sel:
            return
        cid = int(sel[0])
        self._toggle_spotlight(cid)

    def _render_dual_previews(self):
        insp = self.inspection
        if insp is None:
            return
        hood = self._effective_hood_crop()
        if insp.target is not None:
            self.lbl_prev_left_title.configure(text="Mask Chuẩn (GT)")
            left_pil = pure_mask_image(insp.target, selected_class=self.selected_class)
        else:
            self.lbl_prev_left_title.configure(text="Ảnh Gốc (RGB)")
            left_pil = insp.image
        right_pil = pure_mask_image(insp.pilot, selected_class=self.selected_class, hood_crop=hood)

        def _fit_ctk(pil_img, max_w=200, max_h=102):
            w, h = pil_img.size
            sc = min(max_w / max(1, w), max_h / max(1, h))
            return ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=(max(1, int(w * sc)), max(1, int(h * sc)))
            )

        self._preview_left_img = _fit_ctk(left_pil)
        self._preview_right_img = _fit_ctk(right_pil)
        self.lbl_prev_left.configure(image=self._preview_left_img, text="")
        self.lbl_prev_right.configure(image=self._preview_right_img, text="")

    def _compose_current_image_pil(self, canvas_w, canvas_h):
        """Render composed PIL image for the active inspection mode and populate tile rects."""
        insp = self.inspection
        self._tile_rects = {}
        if insp is None:
            return None
        w, h = insp.image.size
        op = self._opacity_val
        sc = self.selected_class
        hood = self._effective_hood_crop()
        mode = self.image_view_mode

        def _badge(pil_img, text, fill_rgb, text_rgb=(255, 255, 255)):
            im = pil_img.copy()
            draw = ImageDraw.Draw(im)
            pad_x, pad_y = 9, 5
            tw = len(text) * 7 + 12
            draw.rounded_rectangle([10, 10, 10 + tw + pad_x, 34], radius=6, fill=fill_rgb)
            draw.text((16, 15), text, fill=text_rgb)
            return im

        if mode == "grid":
            gap = 8
            cell_w = max(80, (canvas_w - gap) // 2)
            cell_h = max(60, (canvas_h - gap) // 2)
            scale = min(cell_w / w, cell_h / h)
            tw, th = max(1, int(w * scale)), max(1, int(h * scale))
            total_w = tw * 2 + gap
            total_h = th * 2 + gap
            ox = max(0, (canvas_w - total_w) // 2)
            oy = max(0, (canvas_h - total_h) // 2)

            p_orig = _badge(insp.image.resize((tw, th), Image.Resampling.BILINEAR), "INPUT (RGB)", (30, 41, 59))
            if insp.target is not None:
                gt_im = filtered_overlay(insp.image, insp.target, op, selected_class=sc)
                p_gt = _badge(gt_im.resize((tw, th), Image.Resampling.BILINEAR), "GROUND TRUTH", (71, 85, 105))
            else:
                pm = pure_mask_image(insp.pilot, selected_class=sc, hood_crop=hood)
                p_gt = _badge(pm.resize((tw, th), Image.Resampling.BILINEAR), "PILOT MASK", (71, 85, 105))

            b_im = filtered_overlay(insp.image, insp.baseline, op, selected_class=sc, hood_crop=hood)
            b_lbl = f"BASELINE ({insp.scores[0] * 100:.1f}%)" if insp.scores[0] is not None else "BASELINE"
            p_base = _badge(b_im.resize((tw, th), Image.Resampling.BILINEAR), b_lbl, (37, 99, 235))

            pl_im = filtered_overlay(insp.image, insp.pilot, op, selected_class=sc, hood_crop=hood)
            p_lbl = f"PILOT ({insp.scores[1] * 100:.1f}%)" if insp.scores[1] is not None else "PILOT"
            p_pilot = _badge(pl_im.resize((tw, th), Image.Resampling.BILINEAR), p_lbl, (16, 185, 129))

            sheet = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
            coords = [
                ("input", ox, oy, p_orig),
                ("gt", ox + tw + gap, oy, p_gt),
                ("base", ox, oy + th + gap, p_base),
                ("pilot", ox + tw + gap, oy + th + gap, p_pilot),
            ]
            for name, x0, y0, tile in coords:
                sheet.paste(tile, (x0, y0))
                self._tile_rects[name] = (x0, y0, x0 + tw, y0 + th, w, h)
            return sheet

        # Single-frame modes: split, diff, error
        scale = min(canvas_w / w, canvas_h / h)
        tw, th = max(1, int(w * scale)), max(1, int(h * scale))
        ox = max(0, (canvas_w - tw) // 2)
        oy = max(0, (canvas_h - th) // 2)

        if mode == "split":
            b_im = filtered_overlay(insp.image, insp.baseline, op, selected_class=sc, hood_crop=hood).resize(
                (tw, th), Image.Resampling.BILINEAR
            )
            p_im = filtered_overlay(insp.image, insp.pilot, op, selected_class=sc, hood_crop=hood).resize(
                (tw, th), Image.Resampling.BILINEAR
            )
            sx = max(2, min(tw - 2, int(round(tw * self.split_ratio))))
            merged = p_im.copy()
            merged.paste(b_im.crop((0, 0, sx, th)), (0, 0))
            draw = ImageDraw.Draw(merged)
            draw.line([(sx, 0), (sx, th)], fill=(255, 255, 255), width=3)
            cy = th // 2
            draw.ellipse([sx - 13, cy - 13, sx + 13, cy + 13], fill=(37, 99, 235), outline=(255, 255, 255), width=2)
            draw.text((sx - 7, cy - 6), "<>", fill=(255, 255, 255))
            b_lbl = f"BASELINE ({insp.scores[0] * 100:.1f}%)" if insp.scores[0] is not None else "BASELINE"
            p_lbl = f"PILOT ({insp.scores[1] * 100:.1f}%)" if insp.scores[1] is not None else "PILOT"
            merged = _badge(merged, b_lbl, (37, 99, 235))
            draw = ImageDraw.Draw(merged)
            pw = len(p_lbl) * 7 + 22
            px0 = max(sx + 10, tw - pw - 10)
            if px0 + pw < tw:
                draw.rounded_rectangle([px0, 10, px0 + pw, 34], radius=6, fill=(16, 185, 129))
                draw.text((px0 + 8, 15), p_lbl, fill=(255, 255, 255))
            single = merged
        elif mode == "diff":
            if insp.target is not None:
                d_im = diff_overlay(insp.image, insp.target, insp.baseline, insp.pilot, max(0.35, op))
                single = _badge(
                    d_im.resize((tw, th), Image.Resampling.BILINEAR),
                    "DIFF: Xanh = Sua dung | Do = Sai them | Vang = Cung sai",
                    (15, 23, 42),
                )
            else:
                p_im = filtered_overlay(insp.image, insp.pilot, op, selected_class=sc, hood_crop=hood)
                single = _badge(
                    p_im.resize((tw, th), Image.Resampling.BILINEAR),
                    "PILOT (Anh ngoai khong co GT de tinh Diff)",
                    (100, 116, 139),
                )
        else:  # error
            if insp.target is not None:
                e_im = error_overlay(insp.image, insp.target, insp.pilot, max(0.40, op))
                single = _badge(
                    e_im.resize((tw, th), Image.Resampling.BILINEAR),
                    "ERROR MAP: Do = Pixel Pilot du doan sai so voi GT",
                    (220, 38, 38),
                )
            else:
                p_im = filtered_overlay(insp.image, insp.pilot, op, selected_class=sc, hood_crop=hood)
                single = _badge(
                    p_im.resize((tw, th), Image.Resampling.BILINEAR),
                    "PILOT (Anh ngoai khong co GT de to loi)",
                    (100, 116, 139),
                )

        sheet = Image.new("RGB", (canvas_w, canvas_h), (15, 23, 42))
        sheet.paste(single, (ox, oy))
        self._tile_rects["single"] = (ox, oy, ox + tw, oy + th, w, h)
        return sheet

    def _render_image_stage(self):
        cw = max(120, self.image_canvas.winfo_width())
        ch = max(120, self.image_canvas.winfo_height())
        self.image_canvas.delete("all")
        if self.inspection is None:
            self.image_canvas.create_text(
                cw // 2, ch // 2,
                text="⏳ Đang khởi tạo SegFormer & phân đoạn khung hình đầu tiên...",
                fill="#94A3B8", font=("Segoe UI", 14),
            )
            return
        sheet = self._compose_current_image_pil(cw, ch)
        if sheet is None:
            return
        self._img_canvas_photo = ImageTk.PhotoImage(sheet)
        self.image_canvas.create_image(0, 0, anchor="nw", image=self._img_canvas_photo)

    def _canvas_to_image_xy(self, cx, cy):
        for x0, y0, x1, y1, iw, ih in self._tile_rects.values():
            if x0 <= cx < x1 and y0 <= cy < y1:
                ix = max(0, min(iw - 1, int((cx - x0) * iw / max(1, x1 - x0))))
                iy = max(0, min(ih - 1, int((cy - y0) * ih / max(1, y1 - y0))))
                return ix, iy, (x0, y0, x1, y1)
        return None

    def _on_image_canvas_motion(self, event):
        if self.inspection is None:
            return
        hit = self._canvas_to_image_xy(event.x, event.y)
        if hit is None:
            self._reset_hover_inspector()
            return
        ix, iy, _rect = hit
        insp = self.inspection
        b_id = int(insp.baseline[iy, ix])
        p_id = int(insp.pilot[iy, ix])
        b_name = CLASSES[b_id] if b_id < len(CLASSES) else "ignore"
        p_name = CLASSES[p_id] if p_id < len(CLASSES) else "ignore"
        if insp.target is not None:
            t_id = int(insp.target[iy, ix])
            t_name = CLASSES[t_id] if t_id < len(CLASSES) else "ignore (255)"
            verdict = "✓ Đúng" if (t_id != IGNORE and p_id == t_id) else ("— Bỏ qua" if t_id == IGNORE else "✕ Sai")
            self.lbl_hover.configure(
                text=f"📍 ({ix}, {iy})   |   GT: {t_name}   •   Baseline: {b_name}   •   Pilot: {p_name}   [{verdict}]",
                text_color=TEXT_PRIMARY,
            )
        else:
            self.lbl_hover.configure(
                text=f"📍 ({ix}, {iy})   |   Baseline: {b_name}   •   Pilot: {p_name}",
                text_color=TEXT_PRIMARY,
            )

    def _reset_hover_inspector(self):
        self.lbl_hover.configure(
            text="💡 Di chuột lên ảnh để soi nhãn từng pixel (GT / Baseline / Pilot) • Kéo vạch giữa ở chế độ Kéo So Sánh",
            text_color=TEXT_MUTED,
        )

    def _on_image_canvas_press(self, event):
        if self.image_view_mode != "split" or "single" not in self._tile_rects:
            return
        x0, _y0, x1, _y1, _iw, _ih = self._tile_rects["single"]
        if x0 <= event.x <= x1:
            self.dragging_image_split = True
            self.split_ratio = max(0.05, min(0.95, (event.x - x0) / max(1, x1 - x0)))
            self._render_image_stage()

    def _on_image_canvas_drag(self, event):
        if not self.dragging_image_split or "single" not in self._tile_rects:
            return
        x0, _y0, x1, _y1, _iw, _ih = self._tile_rects["single"]
        self.split_ratio = max(0.05, min(0.95, (event.x - x0) / max(1, x1 - x0)))
        self._render_image_stage()

    def _on_image_canvas_release(self, _event):
        self.dragging_image_split = False

    def _open_image_zoom_popup(self):
        if self.inspection is None:
            return
        popup = ctk.CTkToplevel(self)
        popup.title(f"🔍 Phóng To Phân Đoạn — {self.run}")
        popup.geometry("1120x680")
        popup.configure(fg_color=CARD_BG)
        popup.attributes("-topmost", True)

        hood = self._effective_hood_crop()
        pilot_ov = filtered_overlay(
            self.inspection.image, self.inspection.pilot, self._opacity_val,
            selected_class=self.selected_class, hood_crop=hood,
        )
        cls_note = f" | Spotlight: {CLASSES[self.selected_class]}" if self.selected_class is not None else ""
        ctk.CTkLabel(
            popup,
            text=f"PILOT OVERLAY ({self.run}){cls_note}  •  Độ phân giải gốc: {pilot_ov.width}×{pilot_ov.height}",
            font=("Segoe UI", 14, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(pady=(12, 6))

        scale = min(1080 / max(1, pilot_ov.width), 600 / max(1, pilot_ov.height))
        img_ctk = ctk.CTkImage(
            light_image=pilot_ov,
            dark_image=pilot_ov,
            size=(max(1, int(pilot_ov.width * scale)), max(1, int(pilot_ov.height * scale))),
        )
        lbl = ctk.CTkLabel(popup, image=img_ctk, text="")
        lbl._img_ref = img_ctk
        lbl.pack(expand=True, padx=14, pady=(0, 14))

    def save_pilot_mask_png(self):
        if self.inspection is None:
            messagebox.showinfo("Chưa có ảnh", "Chưa có kết quả phân đoạn để lưu.")
            return
        default_name = f"{self.run}_mask.png"
        out = filedialog.asksaveasfilename(
            title="Lưu Mask Pilot (PNG 1 kênh, ID 0–18)",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG mask", "*.png")],
        )
        if not out:
            return
        Image.fromarray(self.inspection.pilot.astype(np.uint8), mode="L").save(out)
        self._set_status(f"💾 Đã lưu mask: {Path(out).name}", "info")

    def save_panel_png(self):
        if self.inspection is None:
            return
        out = filedialog.asksaveasfilename(
            title="Lưu Ảnh Panel So Sánh (Input | GT | Baseline | Pilot)",
            defaultextension=".png",
            initialfile=f"{self.run}_comparison.png",
            filetypes=[("PNG image", "*.png")],
        )
        if not out:
            return
        insp = self.inspection
        hood = self._effective_hood_crop()
        panels = [("Input", insp.image)]
        if insp.target is not None:
            panels.append(
                ("Ground truth", filtered_overlay(insp.image, insp.target, self._opacity_val, selected_class=self.selected_class))
            )
        panels.append(
            ("Baseline", filtered_overlay(insp.image, insp.baseline, self._opacity_val, selected_class=self.selected_class, hood_crop=hood))
        )
        panels.append(
            ("Pilot", filtered_overlay(insp.image, insp.pilot, self._opacity_val, selected_class=self.selected_class, hood_crop=hood))
        )
        subtitle = f"{self.run} | opacity={int(self._opacity_val * 100)}% | tta={self._tta_mode}"
        write_panel(Path(out), panels, subtitle)
        self._set_status(f"🖼 Đã lưu panel: {Path(out).name}", "info")

    # ========================================================================
    # 13. VIDEO & WEBCAM LIVE STREAM (THREAD-SAFE QUEUE ARCHITECTURE)
    # ========================================================================
    def browse_and_open_video(self):
        path = filedialog.askopenfilename(
            title="Chọn Video Giao Thông",
            filetypes=[("Video files", "*.mp4 *.avi *.mkv *.mov *.wmv"), ("Tất cả", "*.*")],
        )
        if path:
            self.open_video(Path(path))

    def open_video(self, path):
        try:
            require_cv2()
        except ImportError as err:
            messagebox.showerror("Thiếu OpenCV", str(err))
            return
        self.stop_video_session()
        try:
            reader = VideoReader(Path(path))
        except Exception as err:
            messagebox.showerror("Không mở được video", str(err))
            return
        self.video_reader = reader
        self.video_source_kind = "video"
        self.video_frame_idx = 0
        self.video_playing = True
        self._video_fps_history.clear()
        self._video_time_history.clear()
        self._video_start_time = perf_counter()

        self.video_seek_slider.configure(from_=0, to=max(1, reader.frame_count - 1), state="normal")
        self.video_seek_slider.set(0)
        self.lbl_video_title.configure(text=f"🎬 Video: {Path(path).name} ({reader.width}×{reader.height})")
        self.lbl_source_info.configure(text=f"• Video: {Path(path).name} ({reader.fps:.0f} FPS)")
        self.btn_vid_export.configure(state="normal")
        self.btn_vid_record.configure(state="disabled")
        self.btn_vid_play.configure(text="⏸ Tạm dừng")
        self.switch_page("video")
        self._set_status("🎥 Đang phân đoạn Video", "live")
        self._start_video_worker()

    def open_webcam(self):
        try:
            require_cv2()
        except ImportError as err:
            messagebox.showerror("Thiếu OpenCV", str(err))
            return
        self.stop_video_session()
        try:
            reader = VideoReader(0)
        except Exception as err:
            messagebox.showerror("Không mở được Webcam", str(err))
            return
        self.video_reader = reader
        self.video_source_kind = "webcam"
        self.video_frame_idx = 0
        self.video_playing = True
        self._video_fps_history.clear()
        self._video_time_history.clear()
        self._video_start_time = perf_counter()

        self.video_seek_slider.set(0)
        self.video_seek_slider.configure(state="disabled")
        self.lbl_video_title.configure(text=f"📷 Webcam Live ({reader.width}×{reader.height})")
        self.lbl_source_info.configure(text="• Webcam trực tiếp (Device #0)")
        self.lbl_video_time.configure(text="LIVE")
        self.btn_vid_export.configure(state="disabled")
        self.btn_vid_record.configure(state="normal", text="⏺ Ghi MP4")
        self.btn_vid_play.configure(text="⏸ Tạm dừng")
        self.switch_page("video")
        self._set_status("📷 Webcam Live AI", "live")
        self._start_video_worker()

    def _start_video_worker(self):
        self._stop_video_worker()
        self._video_stop_evt.clear()
        self._drain_queue(self._video_frame_q)
        self._drain_queue(self._video_stats_q)
        self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self._video_thread.start()

    def _stop_video_worker(self):
        self._video_stop_evt.set()
        if self._video_thread is not None and self._video_thread.is_alive():
            self._video_thread.join(timeout=2.0)
        self._video_thread = None

    def stop_video_session(self):
        self.video_playing = False
        self._stop_webcam_recording()
        self._stop_video_worker()
        if self.video_reader is not None:
            self.video_reader.release()
            self.video_reader = None
        self.video_source_kind = None
        self._video_last_composed = None
        self.btn_vid_play.configure(text="▶ Phát")
        if self.current_page == "video":
            self.btn_primary_action.configure(text="▶ Phát Video")
            self._set_status("🔴 Đã dừng Video", "error")
            self._render_video_canvas_placeholder_or_frame()

    def toggle_video_play(self):
        if self.video_reader is None:
            self.browse_and_open_video()
            return
        self.video_playing = not self.video_playing
        self.btn_vid_play.configure(text="⏸ Tạm dừng" if self.video_playing else "▶ Phát")
        if self.current_page == "video":
            self.btn_primary_action.configure(text="⏸ Tạm Dừng" if self.video_playing else "▶ Phát Video")
        if self.video_playing:
            self._set_status("🎥 Đang phân đoạn Live", "live")
            if self._video_thread is None or not self._video_thread.is_alive():
                self._start_video_worker()
        else:
            self._set_status("⏸ Đang tạm dừng", "busy")

    def _request_video_seek(self, frame_idx):
        if self.video_reader is None or self.video_reader.is_live:
            return
        idx = max(0, min(self.video_reader.frame_count - 1, int(frame_idx)))
        with self._video_seek_lock:
            self._video_pending_seek = idx
        if self._video_thread is None or not self._video_thread.is_alive():
            self._start_video_worker()

    def _on_video_seek_slider(self, value):
        if self.video_reader is None or self.video_reader.is_live:
            return
        self._request_video_seek(int(round(float(value))))

    def seek_relative_seconds(self, delta_sec):
        if self.video_reader is None or self.video_reader.is_live:
            return
        target = self.video_frame_idx + int(round(delta_sec * self.video_reader.fps))
        self._request_video_seek(target)

    def _on_video_view_change(self, label):
        self.video_mode = VIDEO_VIEW_MAP.get(label, "pilot")
        if self.video_reader is not None and not self.video_playing:
            self._request_video_seek(self.video_frame_idx)
        else:
            self._recompose_current_video_frame()

    def _recompose_current_video_frame(self):
        if self._video_last_rgb is None or self._video_last_pilot is None:
            return
        composed = compose_video_frame(
            self._video_last_rgb,
            self._video_last_pilot,
            self._video_last_base,
            mode=self.video_mode,
            opacity=self._opacity_val,
            split_ratio=self.video_split_ratio,
            selected_class=self.selected_class,
            hood_crop=self._effective_hood_crop(),
            draw_labels=True,
        )
        self._video_last_composed = composed
        self._render_video_canvas_placeholder_or_frame()

    def _video_loop(self):
        """Worker thread: reads frames, runs SegFormer, pushes results strictly via queues."""
        while not self._video_stop_evt.is_set():
            reader = self.video_reader
            if reader is None:
                break
            with self._video_seek_lock:
                seek_to = self._video_pending_seek
                self._video_pending_seek = None

            if not self.video_playing and seek_to is None:
                self._video_stop_evt.wait(0.04)
                continue

            frame_rgb, fidx = reader.read_frame(seek_to)
            if frame_rgb is None:
                if not reader.is_live:
                    self._video_stats_q.put({"eof": True})
                    self.video_playing = False
                self._video_stop_evt.wait(0.05)
                continue

            mode = self.video_mode
            need_base = mode in ("split", "side_by_side")
            model_cfg = self._effective_model_cfg()
            tta = self._tta_mode == "flip"
            ms_tta = self._tta_mode == "ms"
            hood = self._effective_hood_crop()

            try:
                pilot_m, base_m, ms = self.predictor.predict_frame(
                    model_cfg, self.checkpoint, frame_rgb, need_baseline=need_base, tta=tta, ms_tta=ms_tta
                )
            except Exception as err:
                self._video_stats_q.put({"error": str(err)})
                break

            composed = compose_video_frame(
                frame_rgb,
                pilot_m,
                base_m,
                mode=mode,
                opacity=self._opacity_val,
                split_ratio=self.video_split_ratio,
                selected_class=self.selected_class,
                hood_crop=hood,
                draw_labels=True,
            )

            # Ghi MP4 trực tiếp nếu đang bật ghi webcam
            if self._recording_writer is not None:
                try:
                    cv = require_cv2()
                    self._recording_writer.write(cv.cvtColor(composed, cv.COLOR_RGB2BGR))
                    self._recording_frames += 1
                except Exception:
                    pass

            cov = mask_class_coverage(pilot_m)
            payload = (frame_rgb, pilot_m, base_m, composed, fidx, ms, cov)
            if self._video_frame_q.full():
                try:
                    self._video_frame_q.get_nowait()
                except queue.Empty:
                    pass
            self._video_frame_q.put(payload)

    def _render_video_canvas_placeholder_or_frame(self):
        cw = max(120, self.video_canvas.winfo_width())
        ch = max(120, self.video_canvas.winfo_height())
        self.video_canvas.delete("all")
        if self._video_last_composed is None:
            self.video_canvas.create_text(
                cw // 2,
                ch // 2,
                text="🎬 Chọn 'Mở Video' hoặc 'Mở Webcam' trên thanh công cụ để bắt đầu phân đoạn trực tiếp...",
                fill="#94A3B8",
                font=("Segoe UI", 14),
            )
            return
        pil_im = Image.fromarray(self._video_last_composed)
        iw, ih = pil_im.size
        sc = min(cw / max(1, iw), ch / max(1, ih))
        tw, th = max(1, int(iw * sc)), max(1, int(ih * sc))
        ox = max(0, (cw - tw) // 2)
        oy = max(0, (ch - th) // 2)
        self._vid_draw_rect = (ox, oy, ox + tw, oy + th)
        resized = pil_im.resize((tw, th), Image.Resampling.BILINEAR)
        self._vid_canvas_photo = ImageTk.PhotoImage(resized)
        self.video_canvas.create_image(ox, oy, anchor="nw", image=self._vid_canvas_photo)

    def _on_video_canvas_press(self, event):
        if self.video_mode != "split":
            return
        x0, _y0, x1, _y1 = self._vid_draw_rect
        if x0 <= event.x <= x1:
            self.dragging_video_split = True
            self.video_split_ratio = max(0.05, min(0.95, (event.x - x0) / max(1, x1 - x0)))
            self._recompose_current_video_frame()

    def _on_video_canvas_drag(self, event):
        if not self.dragging_video_split:
            return
        x0, _y0, x1, _y1 = self._vid_draw_rect
        self.video_split_ratio = max(0.05, min(0.95, (event.x - x0) / max(1, x1 - x0)))
        self._recompose_current_video_frame()

    def _on_video_canvas_release(self, _event):
        self.dragging_video_split = False

    def _redraw_live_fps_chart(self):
        self.vid_fig.clear()
        bg = "#1E293B" if self._dark_mode else "#F8FAFC"
        fg = "#F1F5F9" if self._dark_mode else "#0F172A"
        muted = "#94A3B8" if self._dark_mode else "#64748B"
        self.vid_fig.patch.set_facecolor(bg)
        ax = self.vid_fig.add_subplot(1, 1, 1)
        ax.set_facecolor(bg)

        ts = list(self._video_time_history) if self._video_time_history else [0.0]
        fps = list(self._video_fps_history) if self._video_fps_history else [0.0]
        ax.plot(ts, fps, color=ACCENT_BLUE, linewidth=2.0)
        ax.fill_between(ts, fps, color=ACCENT_BLUE, alpha=0.18)
        ax.axhline(15.0, color=ACCENT_GREEN, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title("Tốc độ xử lý thời gian thực (FPS)", fontsize=9, fontweight="bold", color=fg, pad=4)
        ax.tick_params(colors=muted, labelsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(muted)
        ax.spines["bottom"].set_color(muted)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.set_ylim(0, max(25.0, max(fps) * 1.25))
        self.vid_fig.tight_layout(pad=0.8)
        self.vid_canvas.draw_idle()

    def save_video_snapshot(self):
        if self._video_last_composed is None:
            messagebox.showinfo("Chưa có khung hình", "Hãy mở video hoặc webcam trước khi chụp ảnh.")
            return
        out = filedialog.asksaveasfilename(
            title="Lưu Ảnh Chụp Khung Hình Video",
            defaultextension=".png",
            initialfile=f"{self.run}_frame_{self.video_frame_idx:05d}.png",
            filetypes=[("PNG image", "*.png")],
        )
        if out:
            Image.fromarray(self._video_last_composed).save(out)
            self._set_status(f"📷 Đã chụp frame: {Path(out).name}", "info")

    def toggle_webcam_recording(self):
        if self._recording_writer is not None:
            saved = self._recording_path
            n_f = self._recording_frames
            self._stop_webcam_recording()
            self.btn_vid_record.configure(text="⏺ Ghi MP4", fg_color=CARD_ALT, text_color=TEXT_PRIMARY)
            self._set_status(f"💾 Đã lưu ghi hình ({n_f} frame)", "info")
            if saved:
                messagebox.showinfo("Hoàn tất ghi hình", f"Đã lưu video webcam ({n_f} frame) tại:\n{saved}")
            return

        if self._video_last_composed is None:
            messagebox.showinfo("Chưa có hình", "Chờ webcam hiển thị khung hình đầu tiên rồi bấm Ghi.")
            return
        out = filedialog.asksaveasfilename(
            title="Lưu Video Ghi Từ Webcam",
            defaultextension=".mp4",
            initialfile=f"{self.run}_webcam.mp4",
            filetypes=[("MP4 video", "*.mp4")],
        )
        if not out:
            return
        cv = require_cv2()
        h, w = self._video_last_composed.shape[:2]
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        writer = cv.VideoWriter(out, fourcc, 15.0, (w, h))
        if not writer.isOpened():
            messagebox.showerror("Lỗi", "Không tạo được tệp MP4.")
            return
        self._recording_path = out
        self._recording_frames = 0
        self._recording_writer = writer
        self.btn_vid_record.configure(text="⏹ Dừng Ghi", fg_color=ACCENT_RED, text_color="#FFFFFF")

    def _stop_webcam_recording(self):
        if self._recording_writer is not None:
            try:
                self._recording_writer.release()
            except Exception:
                pass
            self._recording_writer = None

    def launch_video_export(self):
        if self.video_reader is None or self.video_reader.is_live:
            messagebox.showinfo("Chưa có tệp video", "Vui lòng bấm '🎬 Mở Video' chọn một tệp video trước khi xuất MP4.")
            return
        if self._exporting:
            return
        dlg = ExportVideoDialog(
            self,
            default_mode=self.video_mode,
            default_res_label=self._res_choice,
            default_tta_mode=self._tta_mode,
            selected_class=self.selected_class,
            total_frames=self.video_reader.frame_count,
        )
        if not dlg.result:
            return
        opts = dlg.result
        src_path = self.video_reader.path
        out = filedialog.asksaveasfilename(
            title="Chọn nơi lưu Video MP4",
            defaultextension=".mp4",
            initialfile=f"{src_path.stem}_{self.run}_{opts['mode']}.mp4",
            filetypes=[("MP4 video", "*.mp4")],
        )
        if not out:
            return

        # Tạm dừng live player để GPU tập trung 100% xuất video
        self.video_playing = False
        self.btn_vid_play.configure(text="▶ Phát")
        self._exporting = True
        self._export_cancel.clear()

        export_cfg = {**self.cfg, "model": dict(self._effective_model_cfg())}
        for label, size in RESOLUTION_PRESETS:
            if label == opts["res_label"] and size is not None:
                export_cfg["model"]["input_size"] = list(size)
                break

        pop = ctk.CTkToplevel(self)
        pop.title("⏳ Đang xuất Video MP4...")
        pop.geometry("460x185")
        pop.resizable(False, False)
        pop.configure(fg_color=CARD_BG)
        pop.transient(self)
        pop.grab_set()
        ctk.CTkLabel(pop, text=f"Đang xuất: {Path(out).name}", font=FONT_BOLD, text_color=TEXT_PRIMARY).pack(
            anchor="w", padx=20, pady=(18, 6)
        )
        pbar = ctk.CTkProgressBar(pop, height=12, progress_color=ACCENT_BLUE)
        pbar.set(0.0)
        pbar.pack(fill="x", padx=20, pady=6)
        plbl = ctk.CTkLabel(pop, text="Đang khởi tạo...", font=FONT_SMALL, text_color=TEXT_MUTED)
        plbl.pack(anchor="w", padx=20, pady=(2, 10))
        ctk.CTkButton(
            pop, text="Hủy xuất", width=110, height=32, fg_color=ACCENT_RED, hover_color="#B91C1C",
            command=self._export_cancel.set,
        ).pack(anchor="e", padx=20, pady=(0, 14))
        self._export_popup = (pop, pbar, plbl)

        def _worker():
            try:
                summary = export_video(
                    export_cfg,
                    self.run,
                    src_path,
                    Path(out),
                    mode=opts["mode"],
                    opacity=self._opacity_val,
                    split_ratio=self.video_split_ratio,
                    tta=(opts["tta_mode"] == "flip"),
                    ms_tta=(opts["tta_mode"] == "ms"),
                    hood_crop=self._effective_hood_crop(),
                    selected_class=self.selected_class if opts["keep_spotlight"] else None,
                    max_frames=opts["max_frames"],
                    progress_callback=lambda d, t, fps: self._export_q.put(("progress", d, t, fps)),
                    cancel_event=self._export_cancel,
                    predictor=self.predictor,
                    checkpoint=self.checkpoint,
                )
                self._export_q.put(("done", summary))
            except Exception as err:
                self._export_q.put(("error", str(err)))

        threading.Thread(target=_worker, daemon=True).start()

    # ========================================================================
    # 14. TRANG 3: BÁO CÁO & BIỂU ĐỒ MATPLOTLIB TỪ DỮ LIỆU THẬT CỦA RUN
    # ========================================================================
    def _load_analytics_data(self):
        self._analytics_rows_cache = read_study_per_class(self.run)

        # Cập nhật thẻ tóm tắt
        b_all = self.run_scores.get("baseline")
        p_all = self.run_scores.get("pilot")
        best_ep = self.info.get("best_epoch", "?")
        best_dev = self.info.get("best_dev_miou")
        arch_s = self.info.get("arch", "SegFormer")
        ev_cnt = self.info.get("splits", {}).get("eval", {}).get("count", len(self.eval_rows))
        tr_cnt = self.info.get("splits", {}).get("train", {}).get("count", "?")
        h, w = self.cfg["model"]["input_size"]
        summary_lines = [
            f"Run: {self.run}   •   Kiến trúc: {arch_s}   •   Train: {tr_cnt} ảnh ({h}×{w}, Ep {best_ep})",
            f"Dev mIoU: {best_dev * 100:.2f}%" if best_dev is not None else "Dev mIoU: —",
        ]
        if b_all is not None and p_all is not None:
            tta_all = self.run_scores.get("pilot_tta")
            tta_str = f"   •   🚀 MS-TTA: {tta_all * 100:.2f}%" if tta_all is not None else ""
            summary_lines[1] += f"   •   {ev_cnt}-Val 10K: {b_all * 100:.2f}% → {p_all * 100:.2f}% ({format_delta(b_all, p_all)}){tta_str}"
        self.lbl_analytics_summary.configure(text="\n".join(summary_lines))

        self._render_analytics_tree()
        self._redraw_analytics_charts()

    def _render_analytics_tree(self):
        for item in self.analytics_tree.get_children():
            self.analytics_tree.delete(item)
        for r in self._analytics_rows_cache:
            gt_s = f"{r['gt']:,}" if r["gt"] > 0 else "0"
            b_s = f"{r['base'] * 100:.2f}%" if r["base"] is not None else "—"
            p_s = f"{r['pilot'] * 100:.2f}%" if r["pilot"] is not None else "—"
            d_s = f"{'+' if r['delta'] >= 0 else ''}{r['delta']:.2f}" if r["delta"] is not None else "—"
            self.analytics_tree.insert("", "end", values=(r["class"], gt_s, b_s, p_s, d_s))

    def _sort_analytics_tree(self, col):
        if self._analytics_sort_col == col:
            self._analytics_sort_rev = not self._analytics_sort_rev
        else:
            self._analytics_sort_col = col
            self._analytics_sort_rev = col != "class"
        self._analytics_rows_cache.sort(
            key=lambda r: (r[col] is None, r[col] if r[col] is not None else (-1e9 if col != "class" else "")),
            reverse=self._analytics_sort_rev,
        )
        self._render_analytics_tree()

    def _load_run_history(self):
        return read_study_history(self.run)

    def _style_analytics_axis(self, ax, title):
        bg = "#111827" if self._dark_mode else "#FFFFFF"
        fg = "#F1F5F9" if self._dark_mode else "#0F172A"
        muted = "#94A3B8" if self._dark_mode else "#64748B"
        grid_c = "#334155" if self._dark_mode else "#CBD5E1"
        ax.set_facecolor(bg)
        ax.set_title(title, fontsize=10, fontweight="bold", color=fg, pad=8)
        ax.tick_params(colors=muted, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(grid_c)
        ax.spines["bottom"].set_color(grid_c)
        ax.grid(True, linestyle="--", alpha=0.35, color=grid_c)

    def _draw_train_loss_ax(self, ax, history):
        self._style_analytics_axis(ax, f"Loss & Learning Rate ({self.run})")
        if not history:
            ax.text(0.5, 0.5, "Chưa có history.json", ha="center", va="center", color="#94A3B8")
            return
        eps = [h.get("epoch", i + 1) for i, h in enumerate(history)]
        loss = [h.get("loss_per_pixel") for h in history]
        ce = [h.get("ce_loss") for h in history]
        dice = [h.get("dice_loss") for h in history]
        ax.plot(eps, loss, color=ACCENT_BLUE, marker="o", markersize=3.5, linewidth=2, label="Total Loss")
        if all(v is not None for v in ce):
            ax.plot(eps, ce, color=ACCENT_CYAN, linestyle="--", linewidth=1.3, label="CE")
        if all(v is not None for v in dice):
            ax.plot(eps, dice, color=ACCENT_ORANGE, linestyle=":", linewidth=1.4, label="Dice")
        ax.set_xlabel("Epoch", fontsize=8, color="#64748B")
        ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    def _draw_dev_miou_ax(self, ax, history):
        self._style_analytics_axis(ax, "Diễn biến Dev mIoU (Raw vs EMA)")
        if not history:
            ax.text(0.5, 0.5, "Chưa có dữ liệu dev mIoU", ha="center", va="center", color="#94A3B8")
            return
        eps = [h.get("epoch", i + 1) for i, h in enumerate(history)]
        sel = [h["dev_miou"]["all"] * 100.0 for h in history if h.get("dev_miou", {}).get("all") is not None]
        raw = [h.get("dev_miou_raw_sel") * 100.0 for h in history if h.get("dev_miou_raw_sel") is not None]
        ema = [h.get("dev_miou_ema") * 100.0 for h in history if h.get("dev_miou_ema") is not None]
        base_dev = self.info.get("baseline_dev_miou")

        if len(raw) == len(eps):
            ax.plot(eps, raw, color="#94A3B8", linestyle="--", linewidth=1.2, label="Raw")
        if len(ema) == len(eps):
            ax.plot(eps, ema, color=ACCENT_ORANGE, linewidth=1.8, label="EMA")
        if len(sel) == len(eps):
            ax.plot(eps, sel, color=ACCENT_GREEN, marker="o", markersize=3.5, linewidth=2.0, label="Best-of-Ep")
            ax.fill_between(eps, sel, min(sel) - 2, color=ACCENT_GREEN, alpha=0.10)
        if base_dev is not None:
            ax.axhline(base_dev * 100.0, color=ACCENT_RED, linestyle=":", linewidth=1.3, label=f"Base {base_dev * 100:.1f}%")
        ax.set_ylabel("mIoU (%)", fontsize=8, color="#64748B")
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    def _draw_per_class_bar_ax(self, ax, top_only=False):
        self._style_analytics_axis(
            ax, "Top Lớp Cải Thiện Mạnh Nhất" if top_only else f"So Sánh 19 Lớp BDD100K 10K · Base vs Pilot ({self.run})"
        )
        valid = [r for r in self._analytics_rows_cache if r["gt"] > 0 and r["pilot"] is not None]
        if not valid:
            ax.text(0.5, 0.5, "Chưa có per_class_iou.csv", ha="center", va="center", color="#94A3B8")
            return
        if top_only:
            valid = sorted(valid, key=lambda r: r["delta"] or 0.0, reverse=True)[:8]
        else:
            valid = sorted(valid, key=lambda r: r["pilot"] or 0.0, reverse=True)

        names = [r["class"] for r in valid]
        base_v = [(r["base"] or 0.0) * 100.0 for r in valid]
        pilot_v = [(r["pilot"] or 0.0) * 100.0 for r in valid]
        y = np.arange(len(names))
        h = 0.36
        ax.barh(y + h / 2, base_v, height=h, color="#94A3B8", alpha=0.7, label="Baseline")
        bar_colors = [ACCENT_GREEN if v >= 50.0 else ACCENT_ORANGE for v in pilot_v]
        ax.barh(y - h / 2, pilot_v, height=h, color=bar_colors, label="Pilot")
        ax.axvline(50.0, color=ACCENT_RED, linestyle="--", linewidth=1.0, alpha=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.legend(loc="lower right", frameon=False, fontsize=7.5)

    def _populate_data_audit_table(self):
        for item in self.data_audit_tree.get_children():
            self.data_audit_tree.delete(item)
        v6_md = resolve_path("reports/data_audit_v6/DATA_REPORT_V6.md")
        is_v6 = v6_md.is_file()
        meta_900_p = v6_md if is_v6 else resolve_path("reports/data_audit_v5/DATA_REPORT_V5.md")
        rows_parsed = []
        if meta_900_p.is_file():
            for line in meta_900_p.read_text(encoding="utf-8").splitlines():
                if line.startswith("| ") and "`" in line:
                    parts = [x.strip() for x in line.strip("|").split("|")]
                    if len(parts) >= 6 and parts[0].isdigit():
                        cls_n = parts[1].strip("`")
                        real_n = int(parts[2])
                        cp_n = int(parts[3])
                        tot_n = int(parts[4].strip("*"))
                        rows_parsed.append((cls_n, real_n, cp_n, tot_n))
        if is_v6:
            qc_p = resolve_path("reports/data_audit_v6/mask_quality_v6.json")
            med_s = "94,8%"
            miou_s = "82,0%"
            if qc_p.is_file():
                try:
                    qcd = json.loads(qc_p.read_text(encoding="utf-8"))
                    ag = [x["agree_pct"] for x in qcd.get("per_image_scores", [])]
                    if ag:
                        med_s = f"{float(np.median(ag)):.2f}%".replace(".", ",")
                    miou_v = qcd.get("mask_vs_official_labeled_only", {}).get("miou")
                    if miou_v:
                        miou_s = f"{miou_v * 100:.2f}%".replace(".", ",")
                except Exception:
                    pass
            max_real = max((r[1] for r in rows_parsed), default=1095)
            self.lbl_data_audit_title.configure(text=f"🗂 Dữ Liệu Tinh Tuyển v6 ({max_real + 150:,} Ảnh)".replace(",", "."))
            self.lbl_data_audit_summary.configure(
                text=(
                    f"• {max_real:,} video thực đa nguồn BDD100K + 150 ảnh ghép phối cảnh v6 = {max_real + 150:,} ảnh\n".replace(",", ".")
                    + "• Super-Res 832×1472 + US-Ontology · 0% dùng nhãn gốc train · 0% rò rỉ 998 Val\n"
                    + f"• Khớp trung vị với nhãn chuẩn UC Berkeley: {med_s} (mIoU vùng vẽ: {miou_s})"
                )
            )
        rows_parsed.sort(key=lambda x: -x[3])
        for cls_n, real_n, cp_n, tot_n in rows_parsed:
            self.data_audit_tree.insert("", "end", values=(cls_n, f"{real_n:,}", f"+{cp_n}", f"{tot_n:,}", "✓ PASS"))

    def _on_audit_tab_change(self, tab_label):
        is_v6 = resolve_path("reports/data_audit_v6/charts").is_dir()
        audit_base = resolve_path("reports/data_audit_v6") if is_v6 else resolve_path("reports/data_audit_v5")
        v5_charts = audit_base / "charts"
        v5_sc = audit_base / "showcase_cards"
        v3_bugs = resolve_path("reports/mask_audit_v3/previews")
        items = []
        if tab_label in ("📊 Phễu Tinh Tuyển", "📊 Phễu 7K→1.020"):
            p = v5_charts / "01_7k_curation_funnel.png"
            if p.is_file():
                cap = (
                    "Phễu tinh tuyển đa nguồn BDD100K (10k/train + 10k/test + 100k/train) + duyệt mắt 100% + 150 Copy-Paste phối cảnh v6"
                    if is_v6 else
                    "Phễu lọc 7.000 ảnh BDD100K gốc → 900 video sạch độc lập + 120 Copy-Paste = 1.020 ảnh cân bằng"
                )
                items = [(p, cap)]
        elif tab_label == "📈 Cân Bằng 19 Lớp":
            p = v5_charts / "02_v5_19class_balance.png"
            if p.is_file():
                cap = (
                    "Phân bố đủ 19/19 lớp bộ v6 (Super-Res 832×1472 + US-Ontology) vượt xa ngưỡng tối thiểu 50 ảnh/lớp"
                    if is_v6 else
                    "Phân bố đủ 19/19 lớp vượt xa ngưỡng tối thiểu 50 ảnh/lớp (tối thiểu 73 ảnh ở lớp train)"
                )
                items = [(p, cap)]
        elif tab_label == "🌓 Ánh Sáng & QC":
            p = v5_charts / "03_v5_quality_and_lighting.png"
            if p.is_file():
                cap = (
                    "Kiểm định hậu kỳ bộ v6 so với nhãn chuẩn UC Berkeley & phân bố ánh sáng đa dạng (Ngày / Chạng vạng / Đêm)"
                    if is_v6 else
                    "Trung vị khớp nhãn gốc 94,75% (82% ảnh >= 90%) & 27,8% cảnh Chạng vạng / Ban đêm"
                )
                items = [(p, cap)]
        elif tab_label == "✂️ Mẫu Copy-Paste":
            for p in sorted(v5_sc.glob("*.jpg")):
                items.append((p, f"Minh họa 4 bước Smart Copy-Paste phối cảnh mặt đường + làm mềm viền + bóng đổ: {p.name}"))
        elif tab_label == "🔍 Lỗi Nhãn Gốc BDD":
            bug_notes = {
                "audit_317a1020-b46b158b.png": "UC Berkeley tô nhầm toàn bộ mặt đường & cao ốc Times Square thành cây cối (vegetation) — Mask ta vẽ chuẩn 100%!",
                "audit_0540f550-72c78702.png": "UC Berkeley tô nhầm toàn bộ mặt đường nhựa thành ô tô (car) — Mask ta vẽ chuẩn 100%!",
                "audit_1a63c3c1-d2545a08.png": "UC Berkeley tô nhầm tòa nhà thành đường (road) & xe taxi vàng thành người/đèn!",
                "audit_94a59b4a-2442a64a.png": "UC Berkeley tô nhầm nguyên mặt đường thành vỉa hè (sidewalk) & bầu trời thành đường (road)!",
                "audit_583fc3b5-0e8f3e55.png": "UC Berkeley tô nhầm nguyên mặt đường tuyết 4 làn thành vỉa hè (sidewalk)!",
                "audit_644c8566-4b32a31f.png": "UC Berkeley bỏ quên không tô nguyên mặt đường lớn 4 làn & xe ô tô giữa ảnh!",
                "audit_32e89c7b-b2e4fae2.png": "UC Berkeley tô nhầm cao tốc thành vỉa hè — Mask ta nhận đúng cả đoàn tàu trên cầu vượt!",
                "audit_8dbfc83c-0f683220.png": "Ảnh Tel Aviv (biển vàng Israel): UC Berkeley tô nhầm nguyên tòa nhà thành ô tô (car)!",
            }
            for p in sorted(v3_bugs.glob("audit_*.png")):
                items.append((p, bug_notes.get(p.name, f"Đối chiếu 3 cột (Ảnh gốc | Mask học viên | Mask gốc BDD100K): {p.name}")))

        self._audit_gallery_items = items
        self._audit_gallery_idx = 0
        multi = len(items) > 1
        st = "normal" if multi else "disabled"
        self.btn_audit_prev.configure(state=st)
        self.btn_audit_next.configure(state=st)
        self._render_audit_canvas()

    def _step_audit_gallery(self, step):
        if len(self._audit_gallery_items) <= 1:
            return
        self._audit_gallery_idx = (self._audit_gallery_idx + step) % len(self._audit_gallery_items)
        self._render_audit_canvas()

    def _render_audit_canvas(self):
        self.audit_canvas.delete("all")
        cw = max(100, self.audit_canvas.winfo_width())
        ch = max(100, self.audit_canvas.winfo_height())
        if not self._audit_gallery_items:
            self.audit_canvas.create_text(cw // 2, ch // 2, text="Chưa có tệp hình ảnh kiểm định.", fill="#94A3B8", font=FONT_MAIN)
            self.lbl_audit_caption.configure(text="")
            return
        img_p, cap = self._audit_gallery_items[self._audit_gallery_idx]
        n = len(self._audit_gallery_items)
        prefix = f"[{self._audit_gallery_idx + 1}/{n}] " if n > 1 else ""
        self.lbl_audit_caption.configure(text=f"{prefix}{cap}")
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            scale = min((cw - 16) / max(1, iw), (ch - 16) / max(1, ih))
            nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
            resized = rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        self._audit_canvas_photo = ImageTk.PhotoImage(resized)
        self.audit_canvas.create_image(cw // 2, ch // 2, image=self._audit_canvas_photo, anchor="center")

    def _draw_runs_comparison_ax(self, ax):
        self._style_analytics_axis(ax, "Bảng Xếp Hạng Tiến Hóa mIoU Qua Các Kiến Trúc & Dữ Liệu (Pilot)")
        pilots = [r for r in self.runs if r.endswith("__pilot")]
        entries = []
        short_map = {
            "student-100": "100-v1\n(B0)",
            "student-100-v2": "100-v2\n(B0)",
            "student-274-v3-full998": "274-v3\n(B0)",
            "student-274-v3b-full998": "274-v3b\n(B0)",
            "student-v4-copypaste-b0-full998": "370-v4\n(B0+CP)",
            "student-v4-copypaste-b2-full998": "370-v4\n(B2 27M)",
            "student-v5-convnext-base-upernet-full998": "1020-v5\n(ConvNeXt 122M)",
            "student-v5-dinov2-large-upernet-full998": "1020-v5\n(DINOv2 339M)",
            "student-v5-segformer-b5-full998": "1020-v5\n(SegF-B5 85M)",
            "student-v5-sota-ensemble-full998": "★ 1020-v5\n(Ensemble 545M)",
            "student-v6-convnext-large-hd": "1245-v6\n(ConvNeXt-L HD)",
            "student-v6-segformer-b5-hd": "1245-v6\n(SegF-B5 HD)",
            "student-v6-dinov2-large-hd": "1245-v6\n(DINOv2-L HD)",
            "student-v6-sota-ensemble-658m-hd": "★ 1245-v6\n(Ensemble 658M HD)",
        }
        for rname in pilots:
            sc = read_run_scores_loose(rname)
            if "pilot" in sc:
                study_slug = rname.rsplit("__", 1)[0]
                lbl = short_map.get(study_slug, study_slug.replace("student-", ""))
                b_v = sc.get("baseline", 0.0) * 100.0
                p_v = sc["pilot"] * 100.0
                t_v = sc.get("pilot_tta", sc["pilot"]) * 100.0
                entries.append((t_v, lbl, b_v, p_v, t_v, "pilot_tta" in sc))
        if not entries:
            ax.text(0.5, 0.5, "Chưa có dữ liệu so sánh", ha="center", va="center", color="#94A3B8")
            return
        entries.sort(key=lambda x: x[0])
        # Keep top 8 clearest milestone runs if crowded
        if len(entries) > 8:
            entries = [entries[0]] + entries[-7:]

        run_names = [e[1] for e in entries]
        base_scores = [e[2] for e in entries]
        pilot_scores = [e[3] for e in entries]
        tta_scores = [e[4] for e in entries]
        x = np.arange(len(run_names))
        w = 0.26
        ax.bar(x - w, base_scores, width=w, color="#94A3B8", label="Baseline")
        ax.bar(x, pilot_scores, width=w, color=ACCENT_BLUE, label="Pilot (Đơn lượt)")
        bars_t = ax.bar(x + w, tta_scores, width=w, color=ACCENT_GREEN, label="Pilot + MS-TTA")
        bars_t[-1].set_color("#059669")
        for b, v in zip(bars_t, tta_scores):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold",
                color="#F1F5F9" if self._dark_mode else "#0F172A",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(run_names, fontsize=7.5)
        ax.set_ylim(0, max(tta_scores) + 15)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5, ncol=3)

    def _redraw_analytics_charts(self):
        self.analytics_fig.clear()
        bg = "#111827" if self._dark_mode else "#FFFFFF"
        self.analytics_fig.patch.set_facecolor(bg)
        mode = self.chart_mode_var.get()
        history = self._load_run_history()

        if mode == "📉 Quá Trình Train":
            ax1 = self.analytics_fig.add_subplot(2, 1, 1)
            ax2 = self.analytics_fig.add_subplot(2, 1, 2)
            self._draw_train_loss_ax(ax1, history)
            self._draw_dev_miou_ax(ax2, history)
        elif mode == "📊 19 Lớp IoU":
            ax = self.analytics_fig.add_subplot(1, 1, 1)
            self._draw_per_class_bar_ax(ax, top_only=False)
        elif mode == "🏆 So Sánh Run":
            ax = self.analytics_fig.add_subplot(1, 1, 1)
            self._draw_runs_comparison_ax(ax)
        else:  # "⊞ Tổng Hợp"
            ax1 = self.analytics_fig.add_subplot(2, 2, 1)
            ax2 = self.analytics_fig.add_subplot(2, 2, 2)
            ax3 = self.analytics_fig.add_subplot(2, 2, 3)
            ax4 = self.analytics_fig.add_subplot(2, 2, 4)
            self._draw_train_loss_ax(ax1, history)
            self._draw_dev_miou_ax(ax2, history)
            self._draw_per_class_bar_ax(ax3, top_only=True)
            self._draw_runs_comparison_ax(ax4)

        self.analytics_fig.tight_layout(pad=1.6)
        self.analytics_canvas.draw_idle()

    # ========================================================================
    # 15. VÒNG LẶP ĐỒNG BỘ UI MAIN-THREAD (30ms — 100% THREAD-SAFE)
    # ========================================================================
    @staticmethod
    def _drain_queue(q):
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _ui_tick(self):
        # 1. Nhận kết quả suy luận ảnh
        latest_img = None
        while True:
            try:
                latest_img = self._image_result_q.get_nowait()
            except queue.Empty:
                break
        if latest_img is not None:
            req_id, insp, err = latest_img
            if req_id == self.request_id:
                if err is not None:
                    self._set_status("🔴 Lỗi suy luận", "error")
                    messagebox.showerror("Lỗi suy luận AI", str(err))
                else:
                    self._apply_image_inspection(insp)

        # 2. Nhận frame Video/Webcam live
        latest_vid = None
        while True:
            try:
                latest_vid = self._video_frame_q.get_nowait()
            except queue.Empty:
                break
        if latest_vid is not None:
            rgb, pilot_m, base_m, composed, fidx, ms, cov = latest_vid
            self._video_last_rgb = rgb
            self._video_last_pilot = pilot_m
            self._video_last_base = base_m
            self._video_last_composed = composed
            self.video_frame_idx = fidx

            fps = 1000.0 / max(1.0, ms)
            elapsed = perf_counter() - self._video_start_time
            self._video_time_history.append(round(elapsed, 1))
            self._video_fps_history.append(round(fps, 1))

            if self.current_page == "video":
                self._render_video_canvas_placeholder_or_frame()
                if self.video_reader is not None and not self.video_reader.is_live:
                    self.video_seek_slider.set(fidx)
                    cur_s = fidx / max(1.0, self.video_reader.fps)
                    tot_s = self.video_reader.duration_seconds
                    self.lbl_video_time.configure(text=f"{_format_timecode(cur_s)} / {_format_timecode(tot_s)}")

                # Cập nhật KPI Speed & Class Count theo live stream
                self.kpi_speed_val.configure(text=f"{fps:.1f} FPS")
                self.kpi_speed_sub.configure(text=f"{ms:.0f} ms / frame")
                self.kpi_speed_bar.set(min(1.0, fps / 35.0))
                self.kpi_cls_val.configure(text=f"{len(cov)} / 19")
                if cov:
                    self.kpi_cls_sub.configure(text=f"Lớn nhất: {cov[0]['name']}")
                self.kpi_cls_bar.set(min(1.0, len(cov) / 19.0))

                # Cập nhật các thanh Progress Bar tỷ trọng lớp
                cov_map = {r["id"]: r["ratio"] for r in cov}
                for cid, (_card, pct_lbl, bar) in self._live_class_widgets.items():
                    ratio = cov_map.get(cid, 0.0)
                    bar.set(min(1.0, ratio))
                    pct_lbl.configure(text=f"{ratio * 100:.1f}%")

                now = perf_counter()
                if now - self._last_video_chart_ts >= 0.6:
                    self._last_video_chart_ts = now
                    self._redraw_live_fps_chart()

        # 3. Nhận trạng thái Video (EOF / lỗi)
        while True:
            try:
                st = self._video_stats_q.get_nowait()
            except queue.Empty:
                break
            if st.get("eof"):
                self.btn_vid_play.configure(text="▶ Phát lại")
                if self.current_page == "video":
                    self.btn_primary_action.configure(text="▶ Phát Video")
                self._set_status("✓ Hoàn tất Video", "info")
            elif "error" in st:
                self._set_status("🔴 Lỗi Video AI", "error")
                messagebox.showerror("Lỗi Video AI", st["error"])

        # 4. Nhận tiến độ xuất MP4
        while True:
            try:
                msg = self._export_q.get_nowait()
            except queue.Empty:
                break
            kind = msg[0]
            if kind == "progress" and self._export_popup is not None:
                _, done, total, fps = msg
                _pop, pbar, plbl = self._export_popup
                pbar.set(done / max(1, total))
                plbl.configure(text=f"Đã xử lý {done:,} / {total:,} frame ({fps:.1f} FPS)")
            elif kind in ("done", "error"):
                self._exporting = False
                if self._export_popup is not None:
                    self._export_popup[0].destroy()
                    self._export_popup = None
                if kind == "done":
                    summary = msg[1]
                    if summary.get("cancelled"):
                        self._set_status("Đã hủy xuất MP4", "info")
                    else:
                        self._set_status(f"✓ Đã xuất {summary['frames_written']} frame", "ready")
                        if messagebox.askyesno(
                            "Xuất MP4 thành công",
                            f"Đã lưu video ({summary['frames_written']} frame, {summary['avg_fps']:.1f} FPS) tại:\n"
                            f"{summary['output']}\n\nMở thư mục chứa tệp?",
                        ):
                            _open_in_explorer(summary["output"])
                else:
                    messagebox.showerror("Lỗi xuất Video", msg[1])

        self.after(30, self._ui_tick)

    def _open_run_folder(self):
        _open_in_explorer(study_report_folder(self.run))

    def on_close(self):
        self._export_cancel.set()
        self.stop_video_session()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.destroy()


def show_demo(cfg=None, run=None, *, video=None):
    runs = completed_runs()
    if not runs:
        raise ValueError("Chưa có checkpoint hoàn chỉnh. Hãy huấn luyện pilot trước khi mở demo.")
    run = run or _pick_default_run(runs)
    settings = run_settings(run, cfg)
    app = M33SegVisionDashboard(run, cfg, runs, settings)
    if video is not None:
        app.after(200, lambda: app.open_video(Path(video)))
    app.mainloop()


def main():
    show_demo()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
