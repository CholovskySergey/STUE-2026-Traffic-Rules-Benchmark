"""Idea 2: use a scenario frame as the condition of an image generator, to see whether a photo-like render keeps
what the benchmark needs (where each car is, its colour, which way it faces). CPU only (the GPU runs the probes).

  img2img   SD-Turbo starts from the frame itself and repaints it as a photo (strength = how much it may change)
  canny     SD 1.5 + ControlNet on the frame's edges: the geometry is fixed, the look comes from the prompt
Each output is checked for a red and a blue blob near the true car centres. Images and a sheet go to
results/research/gen/.

usage: python gen_condition.py [--clips r000_left_viol r090_right_viol] [--t 5]     (run with a diffusers venv)
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "research" / "gen"
PROMPT = ("aerial drone photograph looking straight down at a four-way road intersection, asphalt, white lane "
          "markings, sidewalks, grass, one red car and one blue car on the road, photorealistic, sharp, high detail")
NEGATIVE = "blurry, text, watermark, extra cars, people"
VIEW, PX = 30.0, 512


def car_centres(clip, t):
    tracks = json.loads((SCENES / clip / "tracks.json").read_text(encoding="utf-8"))
    out = {}
    for name, tr in tracks.items():
        st = tr[f"{t:.1f}"]
        if abs(st["x"]) <= VIEW and abs(st["y"]) <= VIEW:
            out[name] = ((st["x"] + VIEW) / (2 * VIEW) * PX, (VIEW - st["y"]) / (2 * VIEW) * PX, st["yaw"])
    return out


def blob_check(img, centres):
    """For each car: is there a blob of its colour within 3 m (25 px) of its true centre, and how far is the
    colour's centre of mass from it?"""
    a = np.asarray(img.convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    masks = {"A": (r > 140) & (r > g + 60) & (r > b + 60), "B": (b > 110) & (b > r + 40) & (b > g + 10)}
    out = {}
    for name, (cx, cy, _) in centres.items():
        ys, xs = np.nonzero(masks[name])
        near = (xs - cx) ** 2 + (ys - cy) ** 2 <= 25 ** 2
        out[name] = {"pixels_near": int(near.sum()), "pixels_total": int(len(xs)),
                     "kept": bool(near.sum() >= 30)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=["r000_left_viol", "r090_right_viol"])
    ap.add_argument("--t", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=96)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    from diffusers import AutoPipelineForImage2Image, ControlNetModel, StableDiffusionControlNetPipeline
    import cv2

    results = []
    i2i = AutoPipelineForImage2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32)
    cn = ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_canny", torch_dtype=torch.float32)
    cpipe = StableDiffusionControlNetPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=cn,
                                                             torch_dtype=torch.float32, safety_checker=None)
    for clip in args.clips:
        frame = Image.open(SCENES / clip / "frames_896" / f"t{int(args.t):02d}.png").convert("RGB").resize((PX, PX), Image.LANCZOS)
        centres = car_centres(clip, args.t)
        frame.save(OUT / f"{clip}_t{int(args.t)}_input.png")
        runs = []
        for strength in (0.35, 0.5, 0.7):
            g = torch.Generator().manual_seed(0)
            t0 = time.time()
            img = i2i(PROMPT, image=frame, strength=strength, num_inference_steps=max(2, math.ceil(1 / strength)),
                      guidance_scale=0.0, generator=g).images[0]
            runs.append((f"img2img s={strength}", img, time.time() - t0))
        edges = cv2.Canny(np.asarray(frame), 80, 160)
        cond = Image.fromarray(np.stack([edges] * 3, axis=-1))
        cond.save(OUT / f"{clip}_t{int(args.t)}_canny.png")
        g = torch.Generator().manual_seed(0)
        t0 = time.time()
        img = cpipe(PROMPT, negative_prompt=NEGATIVE, image=cond, num_inference_steps=20, guidance_scale=7.0,
                    generator=g).images[0]
        runs.append(("controlnet canny", img, time.time() - t0))
        for name, img, secs in runs:
            fname = f"{clip}_t{int(args.t)}_{name.replace(' ', '_').replace('=', '')}.png"
            img.save(OUT / fname)
            check = blob_check(img, centres)
            results.append({"clip": clip, "t": args.t, "method": name, "seconds": round(secs, 1), "file": fname, "cars": check})
            print(f"{clip} {name:18s} {secs:6.1f} s  " + "  ".join(
                f"{n}: {'kept' if c['kept'] else 'LOST'} ({c['pixels_near']} px near truth, {c['pixels_total']} total)"
                for n, c in check.items()), flush=True)
        # sheet: input | img2img x3 | controlnet, true car centres marked with rings
        tiles = [frame] + [im for _, im, _ in runs]
        sheet = Image.new("RGB", (len(tiles) * (PX + 8), PX), "white")
        for k, tile in enumerate(tiles):
            tile = tile.copy()
            d = ImageDraw.Draw(tile)
            for n, (cx, cy, _) in centres.items():
                d.ellipse((cx - 25, cy - 25, cx + 25, cy + 25), outline="yellow", width=2)
            sheet.paste(tile, (k * (PX + 8), 0))
        sheet.save(OUT / f"{clip}_t{int(args.t)}_sheet.png")
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
