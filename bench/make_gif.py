"""Animate a twin pair of scenario clips as one GIF: the violation and compliant clip side by side, at 10 Hz
(the model sees 1 Hz keyframes of the same scenes).

usage: python make_gif.py r000_right r090_left    -> figures/r000_right.gif, figures/r090_left.gif
"""
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import make_priority_right as mp
from scenery import load_scenery

OUT = Path(__file__).resolve().parent / "figures"
STEP_MS, HOLD_MS, PAD, HEADER = 100, 2000, 8, 62


def panel(scenery, tracks, t):
    buf = io.BytesIO()
    mp.render(scenery, {n: tr[t] for n, tr in tracks.items()}, t, buf)
    return Image.open(buf).convert("RGB")


def gif(scenery, pair, font):
    rot, side = int(pair[1:4]), pair.split("_")[1]
    twins = {twin: mp.tracks_for(side, twin, rot) for twin in mp.TWINS}
    yielder = mp.SIDES[side]["yields"]
    other = "B" if yielder == "A" else "A"
    title = f"ПДР 16.12: {other} is on {yielder}'s right, so {yielder} must give way"
    frames = []
    for t in sorted(twins["viol"]["A"]):
        panels = [panel(scenery, tracks, t) for tracks in twins.values()]
        w, h = panels[0].size
        out = Image.new("RGB", (len(panels) * (w + PAD) + PAD, HEADER + h + PAD), "white")
        draw = ImageDraw.Draw(out)
        draw.text((PAD, 6), title, fill="black", font=font)
        for i, (twin, img) in enumerate(zip(twins, panels)):
            lab = mp.label(side, twin)
            verdict = f"violation by {lab['violator']}" if lab["violation"] else "no violation"
            x = PAD + i * (w + PAD)
            draw.text((x, 34), f"{pair}_{twin}: {verdict}", fill="black", font=font)
            out.paste(img, (x, HEADER))
        frames.append(out)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{pair}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=[STEP_MS] * (len(frames) - 1) + [HOLD_MS])
    return path


if __name__ == "__main__":
    scenery = load_scenery(mp.SCENERY)
    try:
        font = ImageFont.truetype("arial.ttf", 20)  # has Cyrillic, unlike PIL's built-in font
    except OSError:
        font = ImageFont.load_default(size=20)
    for pair in sys.argv[1:] or ["r000_right"]:
        print(gif(scenery, pair, font))
