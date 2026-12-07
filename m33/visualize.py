"""Panel export helper compatible with M33 SegVision dashboard."""

from pathlib import Path

from PIL import Image, ImageDraw


def write_panel(path, panels, subtitle):
    width = 360
    height = max(1, round(panels[0][1].height * width / panels[0][1].width))
    canvas = Image.new("RGB", (width * len(panels), height + 56), "#141921")
    draw = ImageDraw.Draw(canvas)
    for index, (title, image) in enumerate(panels):
        base = width * index
        draw.text((base + 12, 9), title, fill="#ffffff")
        canvas.paste(image.resize((width, height), Image.Resampling.LANCZOS), (base, 28))
    draw.text((12, height + 36), subtitle, fill="#cdd8ea")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
