"""Variant "real": every frame composited from a photo-real empty junction (gen_realistic.py plate) and top-down car
photos (gen_realistic.py sprites), each car pasted at its exact position and heading from tracks.json with a soft
shadow, so nothing is invented and frames do not flicker. The time label, the north mark and a small letter tag
beside each car are drawn on top, like a tracker's overlay. CPU only.

usage: python composite_real.py --plate PLATE.png --red SPRITE.png --blue SPRITE.png [--clips ...] [--clean]
Frames go to scenes/priority_right/<clip>/variants/real/tNN.png (448 px), or variants/real_clean without overlays.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_priority_right import CAR_LEN, FRAME_TIMES, IMG_PX, OUT as SCENES, VIEW


def place(plate, sprite, st, ppm):
    """Paste `sprite` (front pointing up) onto `plate` at state `st`, with a soft shadow; ppm = pixels per metre."""
    w, h = sprite.size
    scale = CAR_LEN * ppm / h
    car = sprite.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    car = car.rotate(st["yaw"] - 90, resample=Image.BICUBIC, expand=True)
    cx, cy = (st["x"] + VIEW) * ppm, (VIEW - st["y"]) * ppm
    alpha = car.getchannel("A")
    shadow = Image.new("RGBA", car.size, (0, 0, 0, 0))
    shadow.putalpha(alpha.point(lambda v: int(v * 0.5)).filter(ImageFilter.GaussianBlur(0.25 * ppm)))
    off = (round(cx - car.width / 2), round(cy - car.height / 2))
    plate.alpha_composite(shadow, (off[0] + round(0.35 * ppm), off[1] + round(0.45 * ppm)))
    plate.alpha_composite(car, off)


def overlay(img, t, cars):
    """Time label, north mark and letter tags, at the sizes the other variants use (scaled to the image)."""
    s = img.width / IMG_PX
    face = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    d = ImageDraw.Draw(img)
    for xy, text, font, anchor in (((4 * s, 4 * s), f"t = {t:.1f} s", ImageFont.truetype(face, round(13 * s)), "la"),
                                   ((img.width - 4 * s, 4 * s), "N↑", ImageFont.truetype(face, round(13 * s)), "ra")):
        box = d.textbbox((xy[0] + (4 * s if anchor == "la" else -4 * s), xy[1] + 3 * s), text, font=font, anchor=anchor)
        d.rectangle((box[0] - 4 * s, box[1] - 3 * s, box[2] + 4 * s, box[3] + 3 * s), fill="white", outline="black")
        d.text((xy[0] + (4 * s if anchor == "la" else -4 * s), xy[1] + 3 * s), text, fill="black", font=font, anchor=anchor)
    tag_font = ImageFont.truetype(bold, round(12 * s))
    for name, (px, py) in cars.items():
        # up and to the right of the car, flipped to the other side where that would leave the picture
        x = px + 14 * s if px + 26 * s < img.width else px - 14 * s
        y = py - 14 * s if py - 26 * s > 0 else py + 14 * s
        box = d.textbbox((x, y), name, font=tag_font, anchor="mm")
        d.rectangle((box[0] - 3 * s, box[1] - 2 * s, box[2] + 3 * s, box[3] + 2 * s), fill="white", outline="black")
        d.text((x, y), name, fill="black", font=tag_font, anchor="mm")


def load_sprite(path):
    """A cut-out car with its edge pulled in and softened, so no grey fringe of its old background shows."""
    img = Image.open(path).convert("RGBA")
    img.putalpha(img.getchannel("A").filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.2)))
    return img


def compose(plate, sprites, states, t, view=VIEW, px=IMG_PX, overlays=True):
    """One frame: the cars pasted onto `plate` (a photo of the 60 m junction) at their states, cropped to +-`view` m
    and scaled to `px` pixels, with the time label, north mark and letter tags on top unless `overlays` is False."""
    canvas = plate.copy()
    ppm = plate.width / (2 * VIEW)
    cars = {}
    for name, st in states.items():
        if abs(st["x"]) <= VIEW + CAR_LEN and abs(st["y"]) <= VIEW + CAR_LEN:
            place(canvas, sprites[name], st, ppm)
            if abs(st["x"]) <= view and abs(st["y"]) <= view:  # tag cars whose centre is in view
                cars[name] = ((st["x"] + view) / (2 * view) * px, (view - st["y"]) / (2 * view) * px)
    lo, hi = (VIEW - view) * ppm, (VIEW + view) * ppm
    img = canvas.crop((round(lo), round(lo), round(hi), round(hi))).convert("RGB").resize((px, px), Image.LANCZOS)
    if overlays:
        overlay(img, t, cars)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plate", required=True)
    ap.add_argument("--red", required=True)
    ap.add_argument("--blue", required=True)
    ap.add_argument("--clips", nargs="+", default=["all"])
    ap.add_argument("--clean", action="store_true", help="no overlays (variants/real_clean)")
    ap.add_argument("--view", type=float, default=VIEW, help="half-width shown in metres (cropped from the plate, still "
                    "448 px): 17 gives variants/real34")
    args = ap.parse_args()
    plate = Image.open(args.plate).convert("RGBA")
    sprites = {"A": load_sprite(args.red), "B": load_sprite(args.blue)}
    clips = sorted(p for p in SCENES.iterdir() if p.is_dir()) if args.clips == ["all"] else [SCENES / c for c in args.clips]
    for clip in clips:
        tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        variant = "real" + ("" if args.view == VIEW else str(round(2 * args.view)))
        dst = clip / "variants" / (variant + "_clean" if args.clean else variant)
        dst.mkdir(parents=True, exist_ok=True)
        for t in FRAME_TIMES:
            states = {name: tr[f"{t:.1f}"] for name, tr in tracks.items()}
            compose(plate, sprites, states, t, args.view, IMG_PX, not args.clean).save(dst / f"t{int(t):02d}.png")
        print(clip.name, flush=True)


if __name__ == "__main__":
    main()
