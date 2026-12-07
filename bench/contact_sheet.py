"""Tile each clip's model-input frames into one contact sheet; the single-frame keyframe gets an orange border."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, PAD, HEADER, BORDER = 5, 8, 40, 6


def sheet(clip_dir, mark=None):
    """Tile a clip's frames; with `mark` ("A"/"B") the frames that outline that car (per-car questions)."""
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    rels = meta["frames_mark"][mark] if mark else meta["frames"]
    frames = [Image.open(clip_dir / rel).convert("RGB") for rel in rels]
    w, h = frames[0].size
    rows = -(-len(frames) // COLS)
    out = Image.new("RGB", (COLS * (w + PAD) + PAD, HEADER + rows * (h + PAD) + PAD), "white")
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("arial.ttf", 22)  # has Cyrillic, unlike PIL's built-in font
    except OSError:
        font = ImageFont.load_default(size=22)
    label = meta["label"]
    verdict = f"violation by {label['violator']}" if label["violation"] else "no violation"
    note = f"question about car {mark}" if mark else "orange = frame used for bev_single"
    draw.text((PAD, 8), f"{meta['rule']} / clip '{meta['clip']}' / ground truth: {verdict} / {note}",
              fill="black", font=font)
    for i, (rel, img) in enumerate(zip(rels, frames)):
        x, y = PAD + (i % COLS) * (w + PAD), HEADER + (i // COLS) * (h + PAD)
        out.paste(img, (x, y))
        if not mark and rel == meta["keyframe_single"]:
            draw.rectangle([x, y, x + w - 1, y + h - 1], outline="#ff8c00", width=BORDER)
    path = clip_dir.parent / f"{meta['clip']}_contact{'_mark' + mark if mark else ''}.png"
    out.save(path)
    return path


if __name__ == "__main__":
    scen = Path(__file__).resolve().parent / "scenes" / (sys.argv[1] if len(sys.argv) > 1 else "priority_right")
    for clip_dir in sorted(p for p in scen.iterdir() if p.is_dir()):
        print(sheet(clip_dir))
