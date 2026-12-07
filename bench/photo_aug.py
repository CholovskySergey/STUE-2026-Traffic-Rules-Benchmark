"""Photo-real augmentation with weather and local specifics (final round, 2026-11-08), label-preserving: only the
look of the junction changes, the road users keep their exact simulated positions and headings.

  plates    (GPU, diffusers venv) Qwen-Image-2.1 edits the empty schematic junction (scenes/priority_right_bg_896.png)
            into an aerial photo under each CONDITION, two seeds each, into results/research/photo_aug/plate_<cond>_s<k>.png
  verify    (CPU) the geometry check of the pipeline's verification stage: the kerb and lane edges of the schematic
            junction are compared with the edges of each plate (share of schematic edge pixels with a plate edge
            within 3 px at 896 px); the better seed of each condition is kept if it reaches MIN_SCORE, else the
            condition is dropped. Writes results/research/photo_aug/verify.json
  compose   (CPU) every frame of the 16 clips composited from the kept plate and the car photos at the cars' exact
            poses (composite_real.place), then the condition's photometric effect (rain streaks, haze, night
            darkening with headlight beams, snowfall), then the tracker overlay (time, north mark, letter tags) on top,
            into scenes/priority_right/<clip>/variants/real_<cond>/
usage: python photo_aug.py plates [--conditions ...]      (in /workspace/diff/bin/python)
       python photo_aug.py verify
       python photo_aug.py compose
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "research" / "photo_aug"
BG = ROOT / "scenes" / "priority_right_bg_896.png"
SPRITES = ROOT / "results" / "research" / "realistic"
MIN_SCORE = 0.5
GEOM = ("Make this a real aerial photograph, not a rendering or a diagram: a drone hovering about 60 m above a "
        "four-way intersection, camera pointing straight down. Keep the road geometry exactly: the four road arms, every "
        "lane line, the median strips, every stop line, the kerbs and the sidewalks stay exactly where they are, at the "
        "same scale. Replace the four flat green corner squares with real corner plots seen from above; nothing grows "
        "over or covers the roads. ")
END = "The roads are empty: no vehicles, no people. Add no other objects on the roads. Remove all text, letters and labels."
CONDITIONS = {
    # weather and light, in a generic European town
    "sunny": "A European town on a sunny late morning: weathered dark-grey asphalt, slightly worn white road paint, "
             "concrete kerbs, grey paving stones, trees and lawns in the corner plots, soft shadows from the upper left. ",
    "rain": "A European town during heavy rain on an overcast afternoon: dark wet asphalt with reflections and puddles, "
            "wet glossy paving stones, dull flat light, no shadows, dark-green wet trees in the corner plots. ",
    "fog": "A European town in thick morning fog: everything pale and low in contrast, a grey-white haze over the whole "
           "scene, the road markings faint but still visible, trees in the corner plots fading into the mist. ",
    "night": "A European town at night: the scene lit only by orange sodium street lamps at the corners, dark asphalt, "
             "the white road markings dimly visible, deep shadows in the corner plots. ",
    "snow": "A European town in winter after snowfall: snow on the sidewalks, the corner plots and the median strips, "
            "the driving lanes cleared but wet and slushy with grey tyre tracks, the white road markings partly "
            "visible, bare trees. ",
    # local specifics (the same universal rules; only the look changes)
    "eastern": "An old Eastern European city centre: the roads paved with worn granite setts (cobblestones), narrow "
               "sidewalks of old concrete slabs with cracks, painted kerbs, chestnut trees and the roofs of old "
               "apartment blocks in the corner plots, overcast daylight. ",
    "suburb_us": "A North American suburb on a sunny afternoon: wide light-grey concrete roads with expansion joints, "
                 "the lane markings kept where they are, wide concrete sidewalks, green lawns, driveways and the roofs "
                 "of detached houses in the corner plots, strong sunlight. ",
}


# ---------------------------------------------------------------- generation (GPU)
def plates(conditions, seeds, size):
    import torch
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.enable_tiling()
    OUT.mkdir(parents=True, exist_ok=True)
    bg = Image.open(BG).convert("RGBA")
    for cond in conditions:
        for k in range(seeds):
            t0 = time.time()
            img = pipe(prompt=GEOM + CONDITIONS[cond] + END, image=bg, width=size, height=size, use_kv_cache=True,
                       generator=torch.Generator("cpu").manual_seed(101 + k)).images[0].convert("RGB")
            img.save(OUT / f"plate_{cond}_s{k}.png")
            print(cond, k, f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- verification (CPU)
def edges(img, px=896):
    """Binary edge map: gradient magnitude of the grey image above its 85th percentile."""
    a = np.asarray(img.convert("L").resize((px, px), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.2)), dtype=float)
    gx, gy = np.zeros_like(a), np.zeros_like(a)
    gx[:, 1:-1], gy[1:-1, :] = a[:, 2:] - a[:, :-2], a[2:, :] - a[:-2, :]
    mag = np.hypot(gx, gy)
    return mag > max(np.percentile(mag, 85), 8.0)


def dilate(mask, r):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def geometry_score(plate):
    ref = edges(Image.open(BG))
    got = dilate(edges(plate), 3)
    return float((ref & got).sum() / max(ref.sum(), 1))


def verify():
    res = {}
    for cond in CONDITIONS:
        scores = {p.name: round(geometry_score(Image.open(p)), 3) for p in sorted(OUT.glob(f"plate_{cond}_s*.png"))}
        if not scores:
            continue
        best = max(scores, key=scores.get)
        res[cond] = {"scores": scores, "kept": best if scores[best] >= MIN_SCORE else None}
        print(cond, scores, "->", res[cond]["kept"], flush=True)
    (OUT / "verify.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- photometric effects and compositing (CPU)
def darken_sprite(sprite, f):
    a = np.asarray(sprite).astype(float)
    a[..., :3] *= f
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def effect(img, cond, states, ppm, rng):
    """The condition's photometric effect on a composited 60 m frame (before cropping and overlays)."""
    if cond == "rain":
        a = np.asarray(img).astype(float)
        a[..., :3] = a[..., :3] * 0.82 + 8
        img = Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for _ in range(int(img.width * img.height / 2500)):
            x, y = rng.uniform(0, img.width), rng.uniform(0, img.height)
            ln = rng.uniform(8, 20) * img.width / 2048
            d.line((x, y, x + 0.25 * ln, y + ln), fill=(220, 225, 235, 110), width=max(1, round(img.width / 1400)))
        return Image.alpha_composite(img, layer.filter(ImageFilter.GaussianBlur(0.6)))
    if cond == "fog":
        haze = Image.new("RGBA", img.size, (205, 208, 212, 255))
        return Image.blend(img.filter(ImageFilter.GaussianBlur(1.0)), haze, 0.42)
    if cond == "night":
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for st in states.values():  # two headlight beams ahead of each car: 9 m long, widening
            yaw = math.radians(st["yaw"])
            fx, fy = math.cos(yaw), math.sin(yaw)
            lx, ly = -fy, fx
            for side in (-0.6, 0.6):
                x0, y0 = st["x"] + 2.2 * fx + side * lx, st["y"] + 2.2 * fy + side * ly
                pts = [(x0, y0), (x0 + 9 * fx + (side + 1.2 * np.sign(side)) * lx, y0 + 9 * fy + (side + 1.2 * np.sign(side)) * ly),
                       (x0 + 9 * fx + (side - 0.4 * np.sign(side)) * lx, y0 + 9 * fy + (side - 0.4 * np.sign(side)) * ly)]
                d.polygon([((px + 30) * ppm, (30 - py) * ppm) for px, py in pts], fill=(255, 240, 190, 70))
        return Image.alpha_composite(img, layer.filter(ImageFilter.GaussianBlur(0.5 * ppm)))
    if cond == "snow":
        layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        for _ in range(int(img.width * img.height / 3000)):
            x, y, r = rng.uniform(0, img.width), rng.uniform(0, img.height), rng.uniform(0.6, 1.8) * img.width / 2048
            d.ellipse((x - r, y - r, x + r, y + r), fill=(250, 250, 255, 170))
        return Image.alpha_composite(img, layer)
    return img


def compose_all():
    from composite_real import load_sprite, overlay, place
    from make_priority_right import FRAME_TIMES, IMG_PX, VIEW

    kept = {c: v["kept"] for c, v in json.loads((OUT / "verify.json").read_text(encoding="utf-8")).items() if v["kept"]}
    if "fog" not in kept and "sunny" in kept:
        # both generated fog plates failed the geometry check (fog washes out the kerbs), so fog is made the classic
        # way: the verified sunny plate under a photometric haze (effect "fog")
        kept["fog"] = kept["sunny"]
    base = {"A": load_sprite(SPRITES / "sprite_red_Qwen-Image-2.1-Turbo_s0.png"),
            "B": load_sprite(SPRITES / "sprite_blue_Qwen-Image-2.1-Turbo_s0.png")}
    for cond, plate_name in kept.items():
        src = OUT / plate_name if (OUT / plate_name).exists() else (OUT / plate_name).with_suffix(".jpg")
        plate = Image.open(src).convert("RGBA").resize((2048, 2048), Image.LANCZOS)
        ppm = plate.width / (2 * VIEW)
        sprites = {n: darken_sprite(s, 0.45) for n, s in base.items()} if cond == "night" else base
        for clip in sorted(p for p in SCENES.iterdir() if p.is_dir()):
            tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
            dst = clip / "variants" / f"real_{cond}"
            dst.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(abs(hash((cond, clip.name))) % 2 ** 32)
            for t in FRAME_TIMES:
                states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
                canvas = plate.copy()
                cars = {}
                for n, st in states.items():
                    if abs(st["x"]) <= VIEW + 4.5 and abs(st["y"]) <= VIEW + 4.5:
                        place(canvas, sprites[n], st, ppm)
                        if abs(st["x"]) <= VIEW and abs(st["y"]) <= VIEW:
                            cars[n] = ((st["x"] + VIEW) / (2 * VIEW) * IMG_PX, (VIEW - st["y"]) / (2 * VIEW) * IMG_PX)
                canvas = effect(canvas, cond, {n: s for n, s in states.items() if n in cars}, ppm, rng)
                img = canvas.convert("RGB").resize((IMG_PX, IMG_PX), Image.LANCZOS)
                overlay(img, t, cars)
                img.save(dst / f"t{int(t):02d}.png")
        print(cond, "composited", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plates", "verify", "compose"])
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--size", type=int, default=2048)
    args = ap.parse_args()
    if args.mode == "plates":
        plates(args.conditions, args.seeds, args.size)
    elif args.mode == "verify":
        verify()
    else:
        compose_all()


if __name__ == "__main__":
    main()
