"""Small controlled perception tests on single rendered frames with one-word answers (a second GPU process next
to the probe, or the CPU). Each test varies one thing about the drawing and asks about one fact:

  heading  idea 1, the car picture: which way is the red/blue car facing? Cars drawn as the current rectangle with
           a windscreen stripe, as an arrow, or as a finer top-down car (windscreen, rear window, headlights,
           taillights); 60 m or 40 m view; with or without a sentence saying how the front is drawn.
  osd      idea 3, the on-screen display: read the time label, the letter on the red car, or the direction of the
           north arrow, with fonts from 5 to 20 pt, normal or bold, and random times, letters and arrow directions.
  ground   the model's own grounding format: bounding boxes of the red and blue car, scored by IoU with the truth.
  side     reference frame: seen from one driver, is the other car on the left or right? Scored by the direction
           the asked-about driver drives in the image (up, down, left, right).
Frames come from the clips' own tracks (render_variants.py drawing); results go to results/research/<run>__<tag>.jsonl.

usage: python research_probe.py r1 --model qwen3vl8b [--tests heading osd ground side] [--device cuda|cpu]
"""
import argparse
import json
import math
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon
from PIL import Image

from make_priority_right import CAR_LEN, CAR_WID, COLORS, IMG_PX, OUT as SCENES, VIEW, car_polygon
from render_variants import HINTS, arrow_polygon, background

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "research"
COLOR_NAME = {"A": "red", "B": "blue"}
COMPASS = {0: "east", 90: "north", 180: "west", 270: "south"}
SCREEN = {0: "right", 90: "up", 180: "left", 270: "down"}  # where a heading points in a north-up image
HINTS = {**HINTS, "sprite": "Each car is drawn from above with its windscreen and headlights at the front and its "
                            "rear window and red taillights at the back.",
         "tag": "Each car carries a tag with its letter and an arrow showing the direction its front points."}
GLYPH = {0: "→", 90: "↑", 180: "←", 270: "↓"}
# new tokens for the one-word answers. Until 2026-11-01 this was 12, which cut off chattier answers before the
# word (Ministral in r3 scale and r4 ego_osd, Qwen3-VL-32B in r3 scale); those rows were rerun with 64
ONE_WORD_MAX = 64


def local(state, pts):
    yaw = math.radians(state["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    return [(state["x"] + lx * c - ly * s, state["y"] + lx * s + ly * c) for lx, ly in pts]


def sprite_parts(state, color):
    """A finer top-down car: (polygon, face colour, edge colour) from back to front layer."""
    L, W = CAR_LEN / 2, CAR_WID / 2
    body = [(L - 0.35, W), (L, W - 0.35), (L, -W + 0.35), (L - 0.35, -W), (-L + 0.25, -W), (-L, -W + 0.25),
            (-L, W - 0.25), (-L + 0.25, W)]
    windscreen = [(L - 0.95, 0.75), (L - 0.95, -0.75), (L - 1.6, -0.62), (L - 1.6, 0.62)]
    rear = [(-L + 0.75, 0.62), (-L + 0.75, -0.62), (-L + 0.35, -0.68), (-L + 0.35, 0.68)]
    lights = [([(L - 0.18, y0), (L, y0), (L, y1), (L - 0.18, y1)], "#fff3a0") for y0, y1 in ((0.45, 0.8), (-0.8, -0.45))]
    tails = [([(-L, y0), (-L + 0.14, y0), (-L + 0.14, y1), (-L, y1)], "#3a0000") for y0, y1 in ((0.45, 0.82), (-0.82, -0.45))]
    mirrors = [([(L - 1.1, W), (L - 1.25, W + 0.28), (L - 1.4, W)], "#222222"),
               ([(L - 1.1, -W), (L - 1.25, -W - 0.28), (L - 1.4, -W)], "#222222")]
    parts = [(body, color, "black"), (windscreen, "#cfe8ff", "#334455"), (rear, "#8fa8bc", "#334455")]
    return [(local(state, p), fc, ec) for p, fc, ec in parts] + [(local(state, p), fc, "none") for p, fc in lights + tails + mirrors]


def draw(states, t, spec, letters=None, px=IMG_PX):
    """One frame: spec = {view, car: rect|arrow|sprite, time_pt, north_pt, letter_pt, bold, north: up|right|down|left,
    time_text}; letters overrides the car letters."""
    view = spec.get("view", VIEW)
    scale = VIEW / view
    weight = "bold" if spec.get("bold") else "normal"
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100 * px / IMG_PX)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)
    for name, st in states.items():
        if abs(st["x"]) > view + CAR_LEN / 2 or abs(st["y"]) > view + CAR_LEN / 2:
            continue
        car = spec.get("car", "rect")
        if car == "arrow":
            ax.add_patch(MplPolygon(arrow_polygon(st), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
            back = 0.9
        elif car == "sprite":
            for z, (poly, fc, ec) in enumerate(sprite_parts(st, COLORS[name])):
                ax.add_patch(MplPolygon(poly, closed=True, fc=fc, ec=ec, lw=0.6 if ec != "none" else 0, zorder=3 + 0.01 * z))
            back = 0.25
        else:
            ax.add_patch(MplPolygon(car_polygon(st), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
            ax.add_patch(MplPolygon(car_polygon(st, length=0.5, width=1.5, offset=1.75), closed=True, fc="#cfe8ff",
                                    ec="none", zorder=4))
            back = 0.4
        yaw = math.radians(st["yaw"])
        ax.text(st["x"] - back * math.cos(yaw), st["y"] - back * math.sin(yaw), (letters or {}).get(name, name),
                color="white", fontsize=spec.get("letter_pt", 10) * scale, fontweight="bold", ha="center", va="center",
                zorder=5)
        if car == "tag":  # text that names the direction: letter + arrow glyph in a box beside the car
            side = 1 if st["yaw"] in (0, 180) else 0  # beside a horizontal car above it, beside a vertical one to its right
            ax.text(st["x"] + (1 - side) * 3.6, st["y"] + side * 3.0, f"{name}{GLYPH[st['yaw']]}", fontsize=10 * scale,
                    fontweight="bold", ha="center", va="center", zorder=6,
                    bbox=dict(fc="white", ec="black", lw=0.6, boxstyle="round,pad=0.2"))
    arrow = {"up": "↑", "right": "→", "down": "↓", "left": "←"}[spec.get("north", "up")]
    ax.text(-view + 1 / scale, view - 1.5 / scale, spec.get("time_text", f"t = {t:.1f} s"), fontsize=spec.get("time_pt", 10),
            fontweight=weight, va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.text(view - 1.5 / scale, view - 1.5 / scale, "N" + arrow, fontsize=spec.get("north_pt", 10), fontweight=weight,
            ha="right", va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.canvas.draw()
    layer = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)
    return Image.alpha_composite(background(view, px), layer).convert("RGB")


def bbox_px(state, view, px=IMG_PX, car="rect"):
    pts = arrow_polygon(state) if car == "arrow" else car_polygon(state)
    xs = [(x + view) / (2 * view) * px for x, _ in pts]
    ys = [(view - y) / (2 * view) * px for _, y in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def clips():
    for d in sorted(p for p in SCENES.iterdir() if p.is_dir()):
        yield d, json.loads((d / "meta.json").read_text(encoding="utf-8")), json.loads((d / "tracks.json").read_text(encoding="utf-8"))


def inside(st, lim):
    return abs(st["x"]) <= lim and abs(st["y"]) <= lim


# ---------- tests: each yields (condition, item id, image, question, truth, max_new_tokens) ----------

def test_heading():
    for d, meta, tracks in clips():
        for t in (3.0, 5.0, 7.0, 9.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            askable = [n for n, st in states.items() if inside(st, 17.0)]
            for car in ("rect", "arrow", "sprite", "tag"):
                for view in (VIEW, 20.0):
                    img = draw(states, t, {"view": view, "car": car})
                    for n in askable:
                        for hinted in (False, True):
                            q = ("A bird's-eye view of a road junction, seen from straight above; north is up. "
                                 + (HINTS[car] + " " if hinted else "")
                                 + f"Which compass direction is the {COLOR_NAME[n]} car facing, i.e. where does its "
                                   "front point? Answer with one word: north, east, south or west.")
                            cond = f"{car}|{'zoom' if view != VIEW else 'base'}|{'hint' if hinted else 'nohint'}"
                            yield cond, f"{d.name}@{t}:{n}", img, q, COMPASS[states[n]["yaw"]], ONE_WORD_MAX


def test_osd():
    rng = random.Random(7)
    d = SCENES / "r000_left_viol"
    tracks = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
    letters_pool = "ABCDEFGHKMNPRSTUVXYZ"
    for kind in ("time", "letter", "north"):
        for pt in (5, 7, 10, 14, 20):
            for bold in (False, True):
                for i in range(24):
                    t = rng.choice([3.0, 4.0, 5.0, 6.0])
                    states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
                    spec = {"bold": bold, "north": rng.choice(["up", "right", "down", "left"])}
                    value = round(rng.randrange(0, 241) / 20, 1)
                    letters = {"A": rng.choice(letters_pool), "B": rng.choice(letters_pool)}
                    spec["time_text"] = f"t = {value:.1f} s"
                    spec[f"{kind}_pt"] = pt
                    img = draw(states, t, spec, letters=letters)
                    if kind == "time":
                        q, truth = ("What time is written in the label in the top-left corner of the image? "
                                    "Answer with the number of seconds only, for example 7.5."), f"{value:.1f}"
                    elif kind == "letter":
                        q, truth = "Which letter is written on the red car? Answer with the letter only.", letters["A"]
                    else:
                        q, truth = ("The box in the top-right corner shows the letter N and an arrow. Which way does "
                                    "that arrow point: up, down, left or right? Answer with one word."), spec["north"]
                    yield f"{kind}|{pt}pt|{'bold' if bold else 'normal'}", f"{kind}{i}", img, q, truth, ONE_WORD_MAX


def test_ground():
    for d, meta, tracks in clips():
        for t in (3.0, 6.0, 9.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            for view in (VIEW, 20.0):
                vis = {n: st for n, st in states.items() if inside(st, view - CAR_LEN / 2)}
                if len(vis) < 2:
                    continue
                img = draw(states, t, {"view": view})
                truth = {COLOR_NAME[n]: bbox_px(st, view) for n, st in vis.items()}
                q = ("Locate the red car and the blue car in this image. Output their bounding boxes as JSON: "
                     '[{"label": "red car", "bbox_2d": [x1, y1, x2, y2]}, {"label": "blue car", "bbox_2d": [x1, y1, x2, y2]}]')
                yield f"{'zoom' if view != VIEW else 'base'}", f"{d.name}@{t}", img, q, json.dumps(truth), 120


def test_side():
    for d, meta, tracks in clips():
        for t in (2.0, 3.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            img = draw(states, t, {"view": VIEW})
            b_side = meta["side"]  # B approaches from A's left or right
            for asked, other, truth in (("A", "B", b_side), ("B", "A", "left" if b_side == "right" else "right")):
                q = ("A bird's-eye view of a road junction, seen from straight above; north is up. " + HINTS["rect"]
                     + f" Both cars are driving towards the junction. Seen from the driver's seat of the "
                       f"{COLOR_NAME[asked]} car (car {asked}), does the {COLOR_NAME[other]} car (car {other}) approach "
                       "from the left or from the right? Answer with one word: left or right.")
                drives = SCREEN[states[asked]["yaw"]]
                yield f"driver drives {drives}", f"{d.name}@{t}:{asked}", img, q, truth, ONE_WORD_MAX


def test_relation():
    """The plain image relation, without any driver's view: is the blue car left/right of (above/below) the red
    car in the picture? Separates seeing where two things are from taking a driver's perspective (test side)."""
    for d, meta, tracks in clips():
        for t in (2.0, 3.0, 5.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            a, b = states["A"], states["B"]
            if not (inside(a, VIEW - 2) and inside(b, VIEW - 2)):
                continue
            img = draw(states, t, {"view": VIEW})
            if abs(a["x"] - b["x"]) >= 4:
                yield "left or right", f"{d.name}@{t}", img, ("In this image, is the blue car to the left or to the right "
                      "of the red car? Answer with one word: left or right."), "right" if b["x"] > a["x"] else "left", ONE_WORD_MAX
            if abs(a["y"] - b["y"]) >= 4:
                yield "above or below", f"{d.name}@{t}", img, ("In this image, is the blue car above or below the red car? "
                      "Answer with one word: above or below."), "above" if b["y"] > a["y"] else "below", ONE_WORD_MAX


def test_photo():
    """Idea 2's payoff: the same heading and image-relation questions on a clip's schematic frame and on its
    Qwen-Image-2.1 photo version (gen_qwen_image.py, "clean" = no text), at the same moment. Photos in which the
    generator lost a car (colour check) are left out, together with their schematic pair."""
    gen = OUT / "qwen_image"
    results = json.loads((gen / "results.json").read_text(encoding="utf-8")) if (gen / "results.json").exists() else []
    kept = {r["file"]: all(c["kept"] for c in r["cars"].values()) and len(r["cars"]) == 2 for r in results}
    for f in sorted(gen.glob("*_clean.png")):
        if not kept.get(f.name):
            continue
        clip, t = f.name.split("_t")[0], float(f.name.split("_t")[1].split("_")[0])
        tracks = json.loads((SCENES / clip / "tracks.json").read_text(encoding="utf-8"))
        states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
        photo = Image.open(f).convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
        schematic = Image.open(SCENES / clip / "frames" / f"t{int(t):02d}.png").convert("RGB")
        a, b = states["A"], states["B"]
        for kind, img in (("schematic", schematic), ("photo", photo)):
            for n in ("A", "B"):
                yield f"{kind}|heading", f"{clip}@{t}:{n}", img, (
                    "A bird's-eye view of a road junction, seen from straight above; north is up. Which compass "
                    f"direction is the {COLOR_NAME[n]} car facing, i.e. where does its front point? Answer with one "
                    "word: north, east, south or west."), COMPASS[states[n]["yaw"]], ONE_WORD_MAX
            if abs(a["x"] - b["x"]) >= 4:
                yield f"{kind}|relation", f"{clip}@{t}:x", img, ("In this image, is the blue car to the left or to the "
                      "right of the red car? Answer with one word: left or right."), "right" if b["x"] > a["x"] else "left", ONE_WORD_MAX
            if abs(a["y"] - b["y"]) >= 4:
                yield f"{kind}|relation", f"{clip}@{t}:y", img, ("In this image, is the blue car above or below the red "
                      "car? Answer with one word: above or below."), "above" if b["y"] > a["y"] else "below", ONE_WORD_MAX


CORNER = {45: "top-left", 135: "bottom-left", 225: "bottom-right", 315: "top-right"}  # where north points


def test_compass():
    """Only the compass rose says where north is: frames turned by 45, 135, 225 or 315 degrees (render_variants),
    against the same moments north-up at the same scale (zoom, 40 m). Asks toward which corner north points (turned
    frames), which compass direction each car faces, and which road arm each car is on."""
    from make_priority_right import where
    from render_variants import VARIANTS as DRAWINGS, render

    up = "A bird's-eye view of a road junction, seen from straight above; north is up. "
    turned = ("A bird's-eye view of a road junction, seen from straight above. The picture is not north-up: the compass "
              "in the top-right corner shows which way north is. ")
    for d, meta, tracks in clips():
        for t in (3.0, 5.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            for deg in (0, 45, 135, 225, 315):
                spec = dict(DRAWINGS["zoom"]) if deg == 0 else {**DRAWINGS["rot45"], "rotate": deg}
                img = render(states, tracks, t, None, spec, IMG_PX)
                cond, intro = ("north-up", up) if deg == 0 else (f"turned {deg}", turned)
                intro += HINTS["rect"] + " "
                if deg:
                    yield f"{cond}|compass", f"{d.name}@{t}", img, intro + (
                        "Toward which corner of the picture does north point: top-left, top-right, bottom-left or "
                        "bottom-right? Answer with the corner only."), CORNER[deg], ONE_WORD_MAX
                for n in ("A", "B"):
                    st = states[n]
                    if not inside(st, 19.0):  # visible in the north-up 40 m view as well
                        continue
                    yield f"{cond}|heading", f"{d.name}@{t}:{n}", img, intro + (
                        f"Which compass direction is the {COLOR_NAME[n]} car facing, i.e. where does its front point? "
                        "Answer with one word: north, east, south or west."), COMPASS[st["yaw"]], ONE_WORD_MAX
                    w = where(st)
                    if w.startswith("on the"):
                        yield f"{cond}|arm", f"{d.name}@{t}:{n}", img, intro + (
                            f"On which road arm is the {COLOR_NAME[n]} car: the north, east, south or west arm? Answer "
                            "with one word."), w.split()[2], ONE_WORD_MAX


def test_compass2():
    """The compass reading of test_compass without its confound: there the rose sits in the top-right corner, and a
    model answering where the compass is says "top-right" whatever the needle shows. Here the rose is in the
    bottom-left corner."""
    from render_variants import VARIANTS as DRAWINGS, render

    for d, meta, tracks in clips():
        for t in (3.0, 5.0):
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            for deg in (45, 135, 225, 315):
                img = render(states, tracks, t, None, {**DRAWINGS["rot45"], "rotate": deg, "rose": "bottom-left"}, IMG_PX)
                yield f"turned {deg}|compass", f"{d.name}@{t}", img, (
                    "A bird's-eye view of a road junction, seen from straight above. The picture is not north-up: the "
                    "compass in the bottom-left corner shows which way north is. Toward which corner of the picture "
                    "does north point: top-left, top-right, bottom-left or bottom-right? Answer with the corner only."), \
                    CORNER[deg], ONE_WORD_MAX


REALISTIC = OUT / "realistic"


def test_scale():
    """Crop and resolution together: the car-heading question with the scene cropped to +-30, +-17 or +-12 m and drawn
    at 448, 672 or 896 px (672 and 896 are multiples of both 28 and 32, the Qwen patch grids), as the schematic and
    as the realistic composite (composite_real.py). Only cars within +-9.5 m, in view in every crop, are asked about.
    The 7th field of each job is the image size, which the processor's pixel budget follows."""
    from composite_real import compose, load_sprite
    from render_variants import HINTS as DRAWING_HINTS, VARIANTS as DRAWINGS, render

    plate = Image.open(REALISTIC / "plate_Qwen-Image-2.1-Turbo_s0.png").convert("RGBA")
    sprites = {"A": load_sprite(REALISTIC / "sprite_red_Qwen-Image-2.1-Turbo_s1.png"),
               "B": load_sprite(REALISTIC / "sprite_blue_Qwen-Image-2.1-Turbo_s0.png")}
    for view in (30.0, 17.0, 12.0):
        for px in (448, 672, 896):
            for drawing in ("schematic", "real"):
                for d, meta, tracks in clips():
                    for t in (4.0, 5.0, 6.0, 7.0, 8.0):
                        states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
                        ask = [n for n, st in states.items() if inside(st, 9.5)]
                        if not ask:
                            continue
                        if drawing == "schematic":
                            img, hint = render(states, tracks, t, None, {**DRAWINGS["zoom"], "view": view}, px), HINTS["rect"]
                        else:
                            img, hint = compose(plate, sprites, states, t, view, px), DRAWING_HINTS["real"]
                        for n in ask:
                            yield f"{drawing}|{round(2 * view)} m|{px} px", f"{d.name}@{t}:{n}", img, (
                                f"A bird's-eye view of a road junction, seen from straight above; north is up. {hint} "
                                f"Which compass direction is the {COLOR_NAME[n]} car facing, i.e. where does its front "
                                "point? Answer with one word: north, east, south or west."), COMPASS[states[n]["yaw"]], ONE_WORD_MAX, px


def test_pointing():
    """test_scale's question in image terms, without compass directions: which way does the car's front point in the
    picture (up, down, left, right)? Separates seeing which end is the front from turning that into a compass
    direction. The smallest and the largest car of test_scale: 60 m at 448 px and 24 m at 896 px."""
    for cond, item, img, q, truth, max_new, px in test_scale():
        drawing, view, size = cond.split("|")
        if (view, size) not in (("60 m", "448 px"), ("24 m", "896 px")):
            continue
        color = "red" if item.endswith(":A") else "blue"
        q = q.split(" Which compass direction")[0].replace("; north is up.", ".") + (
            f" In the picture, which way does the {color} car's front point: up, down, left or right? Answer with one word.")
        yaw = {c: y for y, c in COMPASS.items()}[truth]  # the compass truth back to a heading, then to the picture
        yield cond, item, img, q, SCREEN[yaw], max_new, px


def test_ego_osd():
    """test_osd for windscreen views (render_ego.py): read the time (bottom left), the speed (bottom right) or the
    letter tag above the car, at overlay scales 0.4 to 2.2 (9 to 48 px text at 1600 px width), with random values;
    schematic and plate ground, views with the other car in sight at t = 1.5 and 2 s, full 1600 x 900 frames."""
    from render_ego import osd, render, scenes

    rng = random.Random(11)
    pool = "ABCDEFGHKMNPRSTUVXYZ"
    bases = []
    for clip, ego, t, alone, must_yield in scenes():
        if must_yield and t in (1.5, 2.0):
            tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
            for drawing in ("schematic", "plate"):
                img, box, _ = render(tracks, ego, t, drawing)
                bases.append((drawing, f"{clip.name}@{t}:{ego}", img, box))
    for kind in ("time", "speed", "tag"):
        for scale in (0.4, 0.6, 1.0, 1.5, 2.2):
            for drawing, item, base, box in bases:
                img = base.copy()
                t, kmh, letter = round(rng.randrange(0, 241) / 20, 1), rng.randrange(5, 90), rng.choice(pool)
                osd(img, t, kmh / 3.6, {letter: box}, scale)
                q, truth = {"time": ("What time is written in the label in the bottom-left corner? Answer with the number "
                                     "of seconds only, for example 7.5.", f"{t:.1f}"),
                            "speed": ("What speed is written in the box in the bottom-right corner? Answer with the number "
                                      "of km/h only.", f"{kmh}"),
                            "tag": ("Which letter is written in the small tag above the car? Answer with the letter only.",
                                    letter)}[kind]
                yield f"{kind}|x{scale}|{drawing}", item, img, q, truth, ONE_WORD_MAX, 1200


TESTS = {"heading": test_heading, "osd": test_osd, "ground": test_ground, "side": test_side, "relation": test_relation,
         "photo": test_photo, "compass": test_compass, "compass2": test_compass2, "scale": test_scale,
         "pointing": test_pointing, "ego_osd": test_ego_osd}


def score(test, answer, truth, model_tag):
    a = answer.strip().lower()
    if test in ("compass", "compass2") and truth in CORNER.values():
        m = re.search(r"\b(top|upper|bottom|lower)[\s-]*(left|right)\b", a)
        said = f"{'top' if m.group(1) in ('top', 'upper') else 'bottom'}-{m.group(2)}" if m else None
        return {"ok": said == truth, "said": said}
    if test == "photo":  # heading or relation questions, told apart by the truth
        test = "heading" if truth in COMPASS.values() else "relation"
    if test in ("compass", "scale"):  # heading and arm questions: a compass word
        test = "heading"
    if test == "heading":
        m = re.search(r"\b(north|east|south|west)\b", a)
        return {"ok": bool(m) and m.group(1) == truth, "said": m.group(1) if m else None}
    if test in ("side", "relation", "pointing"):
        m = re.search(r"\b(left|right|above|below|up|down)\b", a)
        return {"ok": bool(m) and m.group(1) == truth, "said": m.group(1) if m else None}
    if test == "ego_osd":
        test = "osd"
    if test == "osd":
        if truth[0].isdigit():
            m = re.search(r"\d+(?:\.\d+)?", a)
            return {"ok": bool(m) and abs(float(m.group()) - float(truth)) < 1e-6, "said": m.group() if m else None}
        if truth in ("up", "down", "left", "right"):
            m = re.search(r"\b(up|down|left|right)\b", a)
            return {"ok": bool(m) and m.group(1) == truth, "said": m.group(1) if m else None}
        m = re.search(r"\b([a-z])\b", a)
        return {"ok": bool(m) and m.group(1).upper() == truth, "said": m.group(1).upper() if m else None}
    # ground: IoU per car; Qwen3-VL answers in 0-1000 relative coordinates, Qwen2.5-VL in pixels
    truth = json.loads(truth)
    rel = any(k in model_tag for k in ("qwen3", "qwen36", "internvl"))  # these answer in 0-1000 coordinates
    boxes = {}
    for m in re.finditer(r'"label"\s*:\s*"([^"]+)"[^\]]*?"bbox_2d"\s*:\s*\[([^\]]+)\]', answer):
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(2))][:4]
        if len(nums) == 4:
            boxes["red" if "red" in m.group(1).lower() else "blue" if "blue" in m.group(1).lower() else m.group(1)] = \
                [v * IMG_PX / 1000 for v in nums] if rel else nums
    out = {}
    for color, tb in truth.items():
        b = boxes.get(color)
        if not b:
            out[color] = None
            continue
        ix = max(0, min(b[2], tb[2]) - max(b[0], tb[0])) * max(0, min(b[3], tb[3]) - max(b[1], tb[1]))
        union = (b[2] - b[0]) * (b[3] - b[1]) + (tb[2] - tb[0]) * (tb[3] - tb[1]) - ix
        centre = math.dist(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), ((tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2))
        out[color] = {"iou": round(ix / union, 3) if union > 0 else 0.0, "centre_px": round(centre, 1)}
    ok = all(v and v["iou"] >= 0.3 for v in out.values())
    return {"ok": ok, "boxes": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tests", nargs="+", default=list(TESTS), choices=list(TESTS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import torch

    import run_vlm as rv
    from common import MODELS
    from prompts import NATIVE

    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = OUT / "images" / args.run
    out_path = OUT / f"{args.run}__{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["test"], r["condition"], r["item"]) for r in map(json.loads, out_path.read_text(encoding="utf-8").splitlines())}
    log = (OUT / f"{args.run}.log").open("a", encoding="utf-8")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    fmt = NATIVE.get(args.model, "plain")
    if args.device == "cuda":
        while torch.cuda.mem_get_info()[0] < 24 * 2 ** 30:  # the probe round on the same GPU keeps its share
            time.sleep(15)
        model, processor = rv.load(MODELS[args.model], "bf16")
    else:  # fp32: this CPU has no native bf16, which runs about 5x slower emulated
        from transformers import AutoModelForImageTextToText, AutoProcessor
        torch.set_num_threads(64)
        model = AutoModelForImageTextToText.from_pretrained(MODELS[args.model], dtype=torch.float32).eval()
        pixels = IMG_PX * IMG_PX
        processor = AutoProcessor.from_pretrained(MODELS[args.model], size={"shortest_edge": pixels, "longest_edge": pixels})
        processor.tokenizer.padding_side = "left"
    torch.backends.cuda.enable_math_sdp(False)
    say(f"== {args.model} {datetime.now().isoformat(timespec='seconds')} {args.device}, format {fmt}, tests {args.tests}")
    with out_path.open("a", encoding="utf-8") as out:
        for test in args.tests:
            start, n = time.time(), 0
            pending = []

            def flush():
                items = [([{"type": "image"}, {"type": "text", "text": job[3]}], [job[2]], None) for job in pending]
                px = pending[0][6] if len(pending[0]) > 6 else IMG_PX  # a batch holds one image size
                t0 = time.time()
                answers = rv.generate_batch(model, processor, items, max(p[5] for p in pending), fmt, px)
                per = (time.time() - t0) / len(pending)
                for (cond, item, img, q, truth, *_), (ans, n_in, n_out, err) in zip(pending, answers):
                    (img_dir / test).mkdir(parents=True, exist_ok=True)
                    name = re.sub(r"[^\w.@-]+", "_", f"{cond}__{item}") + ".png"
                    if not (img_dir / test / name).exists():
                        img.save(img_dir / test / name)
                    row = {"run": args.run, "model": args.model, "test": test, "condition": cond, "item": item,
                           "question": q, "truth": truth, "answer": ans, **score(test, ans, truth, args.model),
                           "image": f"{test}/{name}", "input_tokens": n_in, "output_tokens": n_out,
                           "seconds": round(per, 3), "error": err}
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                pending.clear()

            for job in TESTS[test]():
                if (test, job[0], job[1]) in done:
                    continue
                if pending and (job[6:] or [IMG_PX]) != (pending[-1][6:] or [IMG_PX]):
                    flush()  # a new image size
                pending.append(job)
                n += 1
                if len(pending) == args.batch:
                    flush()
            if pending:
                flush()
            say(f"{test}: {n} queries in {(time.time() - start) / 60:.1f} min")
    say(f"done {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
