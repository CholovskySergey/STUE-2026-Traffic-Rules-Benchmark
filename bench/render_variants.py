"""Render the 16 clips in other drawing styles, to test what the models can see (perception probe, round vis1).

The scenery file make_priority_right.py draws from is on the laptop only, so the static background is rebuilt from
the clips themselves: scenes/priority_right_bg_896.png is the per-pixel median of all 208 frames at 896 px (cars
move, so the median is the empty junction), with the time label and north mark painted over. Cars, labels and
trails are drawn on top with make_priority_right's geometry. Variant "base" redraws the current look, as a check.

Variants (why: at 448 px one visual token covers about 28 x 28 px, a car is 13 x 33 px and its windscreen stripe
4 px, so a car is 1-2 tokens and its front is below the patch size):
  base   the current look: 60 m view, rectangle with a windscreen stripe
  zoom   40 m view, so everything is 1.5x larger
  arrow  each car drawn as an arrow pointing where it drives (no stripe)
  trail  fading dots behind each car: its positions over the last 3 s, one per 0.5 s
  all    zoom + arrow + trail
Frames go to scenes/priority_right/<clip>/variants/<variant>/tNN.png (meta.json is not touched).
usage: python render_variants.py [--variants zoom arrow trail all] [--px 448]
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon
from PIL import Image

from make_priority_right import CAR_LEN, CAR_WID, COLORS, FRAME_TIMES, IMG_PX, KEYFRAME_SINGLE, OUT, VIEW, car_polygon

BG = OUT.parent / "priority_right_bg_896.png"
VARIANTS = {
    "base": {"view": VIEW, "car": "rect", "trail": False},
    "zoom": {"view": 20.0, "car": "rect", "trail": False},
    "arrow": {"view": VIEW, "car": "arrow", "trail": False},
    "trail": {"view": VIEW, "car": "rect", "trail": True},
    "all": {"view": 20.0, "car": "arrow", "trail": True},
    # cropped tighter at the same 448 px (34 m across: the tightest view that keeps the stop lines and most of a
    # car waiting at one; cars enter the view about 2.5 s into a clip)
    "zoom34": {"view": 17.0, "car": "rect", "trail": False},
    "all34": {"view": 17.0, "car": "arrow", "trail": True},
    # the scene turned 45 degrees either way, so only the compass rose tells where north is (42 m across, so
    # compare with zoom, 40 m north-up)
    "rot45": {"view": VIEW, "car": "rect", "trail": False, "rotate": 45},
    "rot315": {"view": VIEW, "car": "rect", "trail": False, "rotate": -45},
    # made by gen_qwen_image.py --sequence (Qwen-Image-2.1 edits each original frame into an aerial photo), not here
    "photo": {"view": VIEW, "car": "photo", "trail": False},
    # photo with the frames that failed the car check redone (gen_qwen_image.py --fix)
    "photo2": {"view": VIEW, "car": "photo", "trail": False},
    # made by composite_real.py (photo-real plate and car photos from gen_realistic.py, cars at their exact poses)
    "real": {"view": VIEW, "car": "real", "trail": False},
    "real34": {"view": 17.0, "car": "real", "trail": False},
}
DRAWN = [v for v in VARIANTS if not v.startswith(("photo", "real"))]
# how a prompt describes the drawing (the open questions get none of it)
HINTS = {
    "rect": "Each car's front is marked by a light-blue stripe (its windscreen).",
    "arrow": "Each car is drawn as an arrow whose point is the car's front.",
    "trail": "Fading dots behind each car mark where it was during the last 3 seconds, one dot per half second.",
    "photo": "The cars are seen from above; each car's front is the end with its windscreen and headlights.",
    "real34": ("The cars are seen from above; each car's front is the end with its windscreen and headlights. A small "
               "tag beside each car gives its letter."),
    "real": ("The cars are seen from above; each car's front is the end with its windscreen and headlights. A small "
             "tag beside each car gives its letter."),
}
TRAIL_S, TRAIL_STEP = 3.0, 0.5
NOSE = 1.8  # m: length of an arrow car's pointed front


def hint(variant):
    spec = VARIANTS[variant]
    return " ".join([HINTS[spec["car"]]] + ([HINTS["trail"]] if spec["trail"] else []))


def background(view, px):
    """The empty junction cropped to +-`view` m and scaled to `px`, as RGBA."""
    bg = Image.open(BG).convert("RGBA")
    lo, hi = (VIEW - view) / (2 * VIEW) * bg.width, (VIEW + view) / (2 * VIEW) * bg.width
    return bg.crop((round(lo), round(lo), round(hi), round(hi))).resize((px, px), Image.LANCZOS)


def arrow_polygon(state):
    yaw = math.radians(state["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    L, W = CAR_LEN / 2, CAR_WID / 2
    local = ((L, 0), (L - NOSE, W), (-L, W), (-L, -W), (L - NOSE, -W))
    return [(state["x"] + lx * c - ly * s, state["y"] + lx * s + ly * c) for lx, ly in local]


def compass_rose(img, t, deg, corner="top-right", rose=True):
    """The time label (top left) and a compass rose (top right, or `corner`) drawn on a frame whose scene is turned
    by `deg` degrees counterclockwise: an arrow to north with N at its tip, and E, S, W at the other three points."""
    from matplotlib import font_manager
    from PIL import ImageDraw, ImageFont

    s = img.width / IMG_PX
    face = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    d = ImageDraw.Draw(img)
    text, font = f"t = {t:.1f} s", ImageFont.truetype(face, round(13 * s))
    box = d.textbbox((8 * s, 7 * s), text, font=font)
    d.rectangle((4 * s, 4 * s, box[2] + 4 * s, box[3] + 4 * s), fill="white", outline="black")
    d.text((8 * s, 7 * s), text, fill="black", font=font)
    if not rose:  # the time label only (counterfactual frames without a compass)
        return
    r = 32 * s
    cx = r + 5 * s if corner.endswith("left") else img.width - r - 5 * s
    cy = r + 5 * s if corner.startswith("top") else img.height - r - 5 * s
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill="white", outline="black", width=max(1, round(s)))
    th = math.radians(deg)
    north, east = (-math.sin(th), -math.cos(th)), (math.cos(th), -math.sin(th))  # image x right, y down

    def at(v, k):
        return cx + v[0] * k * r, cy + v[1] * k * r

    tip, tail = at(north, 0.5), at(north, -0.35)
    side = (north[1], -north[0])
    d.line((tail, tip), fill="black", width=max(2, round(2 * s)))
    d.polygon([at(north, 0.62), (tip[0] + side[0] * 0.16 * r, tip[1] + side[1] * 0.16 * r),
               (tip[0] - side[0] * 0.16 * r, tip[1] - side[1] * 0.16 * r)], fill="#c8102e")
    for v, letter, size, f in ((north, "N", 14, bold), (east, "E", 10, face), ((-north[0], -north[1]), "S", 10, face),
                               ((-east[0], -east[1]), "W", 10, face)):
        k = 0.8 if letter == "N" else 0.78
        d.text(at(v, k), letter, fill="#c8102e" if letter == "N" else "black",
               font=ImageFont.truetype(f, round(size * s)), anchor="mm")


def render_rotated(states, history, t, path, spec, px):
    """The scene turned by spec["rotate"] degrees counterclockwise, so north is no longer up: drawn at sqrt(2) times
    the size without labels, turned, and cropped to the middle (which the 60 m drawing covers entirely: 42 m across,
    cars visible out to 30 m along each road); then the time label and a compass rose are drawn on top, upright."""
    big = math.ceil(px * math.sqrt(2) / 2) * 2
    scene = render(states, history, t, None, {**spec, "rotate": 0, "osd": False}, big)
    lo = (big - px) // 2
    img = scene.rotate(spec["rotate"], resample=Image.BICUBIC).crop((lo, lo, lo + px, lo + px))
    compass_rose(img, t, spec["rotate"], spec.get("rose", "top-right"))
    if path:
        img.save(path)
    return img


def render(states, history, t, path, spec, px):
    """One frame of a variant, saved to `path` (if given) and returned."""
    if spec.get("rotate"):
        return render_rotated(states, history, t, path, spec, px)
    view = spec["view"]
    scale = VIEW / view  # zoomed views draw text on the cars larger, with the cars
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100 * px / IMG_PX)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)

    def visible(st):
        return abs(st["x"]) <= view + CAR_LEN / 2 and abs(st["y"]) <= view + CAR_LEN / 2

    for name, state in states.items():
        if spec["trail"]:
            for k in range(1, int(TRAIL_S / TRAIL_STEP) + 1):
                past = history[name].get(f"{t - k * TRAIL_STEP:.1f}")
                if past is None or not visible(past):
                    continue
                ax.add_patch(Circle((past["x"], past["y"]), 0.95 - 0.07 * k, fc=COLORS[name], ec="none",
                                    alpha=0.95 - 0.1 * k, zorder=2))
        if not visible(state):
            continue
        yaw = math.radians(state["yaw"])
        if spec["car"] == "arrow":
            ax.add_patch(MplPolygon(arrow_polygon(state), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
            back = 0.9  # the letter sits on the body, behind the point
        else:
            ax.add_patch(MplPolygon(car_polygon(state), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
            ax.add_patch(MplPolygon(car_polygon(state, length=0.5, width=1.5, offset=1.75), closed=True, fc="#cfe8ff",
                                    ec="none", zorder=4))
            back = 0.4
        ax.text(state["x"] - back * math.cos(yaw), state["y"] - back * math.sin(yaw), name, color="white",
                fontsize=10 * scale, fontweight="bold", ha="center", va="center", zorder=5)
    if spec.get("osd", True):
        ax.text(-view + 1 / scale, view - 1.5 / scale, f"t = {t:.1f} s", fontsize=10, va="top",
                bbox=dict(fc="white", ec="black", lw=0.5))
        ax.text(view - 1.5 / scale, view - 1.5 / scale, "N↑", fontsize=10, ha="right", va="top",
                bbox=dict(fc="white", ec="black", lw=0.5))
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.canvas.draw()
    layer = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)
    image = Image.alpha_composite(background(view, px), layer).convert("RGB")
    if path:
        image.save(path)
    return image


def render_clip(job):
    clip_dir, variants, px = job
    tracks = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8"))
    for variant in variants:
        sub = clip_dir / "variants" / (variant if px == IMG_PX else f"{variant}_{px}")
        sub.mkdir(parents=True, exist_ok=True)
        for t in FRAME_TIMES:
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            render(states, tracks, t, sub / f"t{int(t):02d}.png", VARIANTS[variant], px)
    return clip_dir.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=DRAWN, choices=DRAWN)
    ap.add_argument("--px", type=int, default=IMG_PX)
    ap.add_argument("--scenes", default=str(OUT), help="clip folders to draw (e.g. scenes/twins); default the 16 clips")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    jobs = [(c, args.variants, args.px) for c in sorted(p for p in Path(args.scenes).iterdir() if p.is_dir())
            if (c / "tracks.json").exists()]
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for name in pool.imap_unordered(render_clip, jobs):
                print(name, flush=True)
    else:
        for job in jobs:
            print(render_clip(job), flush=True)


if __name__ == "__main__":
    main()
