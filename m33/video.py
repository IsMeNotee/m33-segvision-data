"""Video reading, live frame composition, and MP4 export for M33 SegVision."""

import threading
from pathlib import Path
from time import perf_counter

import numpy as np

from .inference import Predictor, overlay_rgb_array
from .study_adapter import load_pilot

try:
    import cv2
except ImportError:
    cv2 = None

VIDEO_MODES = ("pilot", "split", "side_by_side")


def require_cv2():
    if cv2 is None:
        raise ImportError(
            "Thiếu thư viện OpenCV (opencv-python) để xử lý video. Cài đặt bằng: pip install opencv-python"
        )
    return cv2


class VideoReader:
    """Thread-safe OpenCV video/webcam reader with fast sequential decode and random seek."""

    def __init__(self, source):
        cv = require_cv2()
        self.is_live = isinstance(source, int)
        self.source = source
        self.path = None if self.is_live else Path(source)
        self._lock = threading.Lock()
        if self.is_live:
            self.cap = cv.VideoCapture(source, cv.CAP_DSHOW) if hasattr(cv, "CAP_DSHOW") else cv.VideoCapture(source)
            if not self.cap.isOpened():
                self.cap = cv.VideoCapture(source)
        else:
            self.cap = cv.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            label = f"Webcam #{source}" if self.is_live else str(self.path)
            raise ValueError(f"Không mở được nguồn video: {label}")
        self.width = max(1, int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH)))
        self.height = max(1, int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT)))
        raw_fps = float(self.cap.get(cv.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if 1.0 <= raw_fps <= 240.0 else (30.0 if self.is_live else 25.0)
        self.frame_count = 0 if self.is_live else max(1, int(self.cap.get(cv.CAP_PROP_FRAME_COUNT)))
        self.pos = 0

    @property
    def duration_seconds(self):
        if self.is_live:
            return 0.0
        return self.frame_count / max(1.0, self.fps)

    def read_frame(self, index=None):
        cv = require_cv2()
        with self._lock:
            if not self.cap.isOpened():
                return None, self.pos
            if not self.is_live and index is not None:
                index = max(0, min(self.frame_count - 1, int(index)))
                if index != self.pos:
                    self.cap.set(cv.CAP_PROP_POS_FRAMES, index)
                    self.pos = index
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                return None, self.pos
            frame_idx = self.pos
            self.pos += 1
            return cv.cvtColor(bgr, cv.COLOR_BGR2RGB), frame_idx

    def release(self):
        with self._lock:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()


def _draw_badge(rgb, text, x, y, text_color, bg_color, border_color):
    cv = require_cv2()
    font = cv.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.85, rgb.shape[1] / 1800.0))
    thickness = max(1, int(round(scale * 2.2)))
    (tw, th), _ = cv.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 10, 7
    x1, y1 = min(rgb.shape[1] - 1, x + tw + 2 * pad_x), min(rgb.shape[0] - 1, y + th + 2 * pad_y)
    roi = rgb[y:y1, x:x1]
    if roi.size:
        blend = (0.28 * roi.astype(np.float32) + 0.72 * np.array(bg_color, dtype=np.float32)).astype(np.uint8)
        rgb[y:y1, x:x1] = blend
        cv.rectangle(rgb, (x, y), (x1, y1), border_color, 1, cv.LINE_AA)
        cv.putText(rgb, text, (x + pad_x, y + pad_y + th - 1), font, scale, text_color, thickness, cv.LINE_AA)


def compose_video_frame(
    frame_rgb,
    pilot_mask,
    baseline_mask=None,
    *,
    mode="pilot",
    opacity=0.55,
    split_ratio=0.5,
    selected_class=None,
    hood_crop=0.0,
    draw_labels=True,
):
    pilot_ov = overlay_rgb_array(
        frame_rgb, pilot_mask, opacity, selected_class=selected_class, hood_crop=hood_crop
    )
    if mode == "pilot" or baseline_mask is None:
        return pilot_ov

    base_ov = overlay_rgb_array(
        frame_rgb, baseline_mask, opacity, selected_class=selected_class, hood_crop=hood_crop
    )
    h, w = frame_rgb.shape[:2]

    if mode == "split":
        split_x = max(1, min(w - 1, int(round(w * split_ratio))))
        out = pilot_ov.copy()
        out[:, :split_x] = base_ov[:, :split_x]
        if cv2 is not None:
            cv2.line(out, (split_x, 0), (split_x, h), (241, 246, 252), max(2, w // 480))
            if draw_labels:
                _draw_badge(out, "BASELINE", 14, 14, (96, 165, 250), (12, 22, 36), (96, 165, 250))
                pilot_x = max(split_x + 12, w - max(110, w // 9))
                if pilot_x + 80 < w:
                    _draw_badge(out, "PILOT", pilot_x, 14, (45, 212, 191), (12, 32, 36), (45, 212, 191))
        return out

    divider = np.full((h, 4, 3), (38, 53, 74), dtype=np.uint8)
    left = base_ov.copy()
    right = pilot_ov.copy()
    if cv2 is not None and draw_labels:
        _draw_badge(left, "BASELINE", 14, 14, (96, 165, 250), (12, 22, 36), (96, 165, 250))
        _draw_badge(right, "PILOT", 14, 14, (45, 212, 191), (12, 32, 36), (45, 212, 191))
    return np.concatenate([left, divider, right], axis=1)


def export_video(
    cfg,
    run,
    video_path,
    output_path,
    *,
    mode="pilot",
    opacity=0.55,
    split_ratio=0.5,
    tta=False,
    ms_tta=False,
    hood_crop=0.0,
    selected_class=None,
    max_frames=None,
    progress_callback=None,
    cancel_event=None,
    predictor=None,
    checkpoint=None,
):
    cv = require_cv2()
    if mode not in VIDEO_MODES:
        raise ValueError(f"Chế độ video không hợp lệ: {mode}. Chọn trong {VIDEO_MODES}.")
    if checkpoint is None:
        checkpoint, _ = load_pilot(run, cfg)
    model_cfg = cfg["model"]
    engine = predictor or Predictor()
    need_baseline = mode in ("split", "side_by_side")

    reader = VideoReader(video_path)
    total = min(reader.frame_count, max_frames) if max_frames else reader.frame_count
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    out_w = (reader.width * 2 + 4) if mode == "side_by_side" else reader.width
    out_h = reader.height
    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(output_path), fourcc, reader.fps, (out_w, out_h))
    if not writer.isOpened():
        reader.release()
        raise OSError(f"Không tạo được tệp video xuất: {output_path}")

    written = 0
    started = perf_counter()
    cancelled = False
    try:
        for index in range(total):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            frame_rgb, _ = reader.read_frame(index)
            if frame_rgb is None:
                break
            pilot_mask, base_mask, _ = engine.predict_frame(
                model_cfg, checkpoint, frame_rgb, need_baseline=need_baseline, tta=tta, ms_tta=ms_tta
            )
            composed = compose_video_frame(
                frame_rgb,
                pilot_mask,
                base_mask,
                mode=mode,
                opacity=opacity,
                split_ratio=split_ratio,
                selected_class=selected_class,
                hood_crop=hood_crop,
                draw_labels=True,
            )
            writer.write(cv2.cvtColor(composed, cv2.COLOR_RGB2BGR))
            written += 1
            if progress_callback is not None:
                elapsed = max(1e-6, perf_counter() - started)
                progress_callback(written, total, written / elapsed)
    finally:
        writer.release()
        reader.release()
        if cancelled:
            output_path.unlink(missing_ok=True)

    elapsed = perf_counter() - started
    return {
        "output": str(output_path),
        "frames_written": written,
        "total_frames": total,
        "avg_fps": written / max(1e-6, elapsed),
        "elapsed_seconds": round(elapsed, 2),
        "cancelled": cancelled,
    }
