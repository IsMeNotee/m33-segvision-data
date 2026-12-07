"""Condition tag loading & condition-stratified evaluation (Day/Night, Dry/Wet, Weather)."""

import csv
from pathlib import Path

from .config import resolve_path
from .metrics import SegmentationMetrics

TIMEOFDAY_ORDER = ("day", "other", "night", "unknown")
SURFACE_ORDER = ("dry", "wet", "unknown")
WEATHER_ORDER = ("clear", "overcast", "rainy", "snowy", "unknown")

TIMEOFDAY_LABELS = {
    "day": "Ban ngày (day)",
    "other": "Hoàng hôn / Bình minh (other)",
    "night": "Ban đêm (night)",
    "unknown": "Chưa rõ (unknown)",
}

SURFACE_LABELS = {
    "dry": "Đường khô (dry)",
    "wet": "Mưa / Đường ướt / Tuyết (wet)",
    "unknown": "Chưa rõ (unknown)",
}

WEATHER_LABELS = {
    "clear": "Quang đãng (clear)",
    "overcast": "Âm u / Nhiều mây (overcast)",
    "rainy": "Trời mưa (rainy)",
    "snowy": "Có tuyết (snowy)",
    "unknown": "Chưa rõ (unknown)",
}


def load_condition_tags(path="data/metadata/val10k_tags.csv"):
    """Load verified condition tags keyed by lowercase image stem."""
    path = resolve_path(path)
    if not path.is_file():
        return {}
    tags = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            img_id = Path((row.get("image_id") or "").strip()).stem.lower()
            if not img_id:
                continue
            tod = (row.get("timeofday") or "unknown").strip().lower()
            tod = {"daytime": "day", "dawn/dusk": "other", "undefined": "unknown"}.get(tod, tod)
            if tod not in TIMEOFDAY_ORDER:
                tod = "unknown"
            weather = (row.get("weather") or "unknown").strip().lower()
            if weather not in WEATHER_ORDER:
                weather = "unknown"
            surface = (row.get("surface") or "").strip().lower()
            if surface not in SURFACE_ORDER:
                surface = "wet" if weather in ("rainy", "snowy") else ("dry" if weather in ("clear", "overcast") else "unknown")
            tags[img_id] = {
                "timeofday": tod,
                "weather": weather,
                "surface": surface,
                "source": (row.get("source") or "visual_verified").strip(),
            }
    return tags


class ConditionMetricTracker:
    """Tracks confusion matrices simultaneously across All, Time-of-day, Surface, and Weather."""

    def __init__(self, tags_map=None):
        self.tags_map = tags_map or {}
        self.overall = SegmentationMetrics()
        self.by_timeofday = {k: SegmentationMetrics() for k in TIMEOFDAY_ORDER}
        self.by_surface = {k: SegmentationMetrics() for k in SURFACE_ORDER}
        self.by_weather = {k: SegmentationMetrics() for k in WEATHER_ORDER}

    def update(self, image_id, mask, prediction):
        self.overall.update(mask, prediction)
        tag = self.tags_map.get(image_id.lower(), {})
        tod = tag.get("timeofday", "unknown")
        surf = tag.get("surface", "unknown")
        weath = tag.get("weather", "unknown")
        self.by_timeofday[tod if tod in self.by_timeofday else "unknown"].update(mask, prediction)
        self.by_surface[surf if surf in self.by_surface else "unknown"].update(mask, prediction)
        self.by_weather[weath if weath in self.by_weather else "unknown"].update(mask, prediction)

    def summarize(self):
        return {
            "all": self.overall.summarize(),
            "timeofday": {k: m.summarize() for k, m in self.by_timeofday.items()},
            "surface": {k: m.summarize() for k, m in self.by_surface.items()},
            "weather": {k: m.summarize() for k, m in self.by_weather.items()},
        }
