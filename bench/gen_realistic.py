"""More realistic frames with Qwen-Image-2.1 (prototype). Three parts:

  edit     a richer "real drone photograph" instruction on whole frames (cars included): weathered asphalt, faded
           paint, kerbs and paving, trees and rooftops in the corners, sunlight and shadows; the road geometry and
           the two cars stay, no other vehicles, no text
  plate    the same instruction on the empty junction (scenes/priority_right_bg_896.png): one photo background that
           every clip and frame can share
  sprites  top-down photos of a red and a blue car on a flat grey background, cut out, for compositing onto the
           plate at each car's exact position and heading (so nothing is invented and frames do not flicker)
Output: results/research/realistic/.

usage: python gen_realistic.py edit --clips r090_right_viol --t 5 --seeds 2
       python gen_realistic.py plate --seeds 4
       python gen_realistic.py sprites --seeds 3
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "research" / "realistic"
SIZE = 2048
REAL = ("Make this a real aerial photograph, not a rendering or a diagram: a drone hovering about 60 m above a four-way "
        "intersection in a European town on a sunny late morning, camera pointing straight down. Keep the road "
        "geometry exactly: the four road arms, every lane line, the median strips, every stop line, the kerbs and the "
        "sidewalks stay exactly where they are, at the same scale. Give everything real surfaces: weathered dark-grey "
        "asphalt with repaired patches, fine cracks, oil stains and faint tyre marks; slightly worn white road paint; "
        "concrete kerbs; sidewalks of grey paving stones with drain grates and a few manhole covers. Replace the four "
        "flat green corner squares with real corner plots seen from above: trees with full leafy canopies, small "
        "lawns, hedges, garden paths and the edges of house rooftops; nothing grows over or covers the roads. "
        "Natural sunlight from the upper left with soft realistic shadows of trees and kerbs, natural colours, "
        "slight photographic grain. ")
CARS = ("Keep exactly the two cars, the red car and the blue car, at exactly the same positions, sizes and "
        "orientations as in the diagram, as real cars seen from above with glossy paint, glass, wheels showing at the "
        "sides and their own small shadows; each car's front is at the end with its light-blue windscreen stripe. ")
NO_CARS = "The roads are empty: no vehicles. "
END = "Add no other vehicles, people or objects on the roads. Remove all text, letters and labels."
SPRITE = ("A real high-resolution photograph of a single {colour} compact hatchback car seen exactly from straight above "
          "(a drone looking straight down), the car's front pointing to the top of the image, centred, filling about "
          "two thirds of the image height, on a perfectly plain flat uniform medium-grey background with no shadow, "
          "no ground texture and no other objects; glossy {colour} paint, dark glass windscreen, rear window and "
          "sunroof, side mirrors, natural daylight.")


def load(model):
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()  # small on the GPU: probe rounds share it
    pipe.vae.enable_tiling()
    return pipe


def run(pipe, prompt, image, seed, size=SIZE):
    kw = {"image": image.convert("RGBA")} if image is not None else {}
    return pipe(prompt=prompt, width=size, height=size, use_kv_cache=True,
                generator=torch.Generator("cpu").manual_seed(seed), **kw).images[0].convert("RGB")


def cut_out(img):
    """The car on a flat grey background: alpha from the distance to the background colour (sampled at the
    borders), cleaned and cropped to the car."""
    a = np.asarray(img).astype(float)
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(a - bg, axis=2)
    alpha = np.clip((dist - 12) / 20, 0, 1)
    ys, xs = np.nonzero(alpha > 0.5)
    box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    rgba = np.dstack([a, alpha * 255]).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA").crop(box)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["edit", "plate", "sprites"])
    ap.add_argument("--clips", nargs="+", default=["r090_right_viol"])
    ap.add_argument("--t", type=float, default=5.0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--model", default="Qwen/Qwen-Image-2.1-Turbo")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pipe = load(args.model)
    tag = args.model.split("/")[-1]
    log = []
    if args.mode == "edit":
        for clip in args.clips:
            frame = Image.open(SCENES / clip / "frames_896" / f"t{int(args.t):02d}.png").convert("RGB")
            for seed in range(args.seeds):
                t0 = time.time()
                img = run(pipe, REAL + CARS + END, frame, 7 + seed)
                img.save(OUT / f"edit_{clip}_t{int(args.t)}_{tag}_s{seed}.png")
                log.append({"mode": "edit", "clip": clip, "seed": seed, "seconds": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
    elif args.mode == "plate":
        bg = Image.open(SCENES.parent / "priority_right_bg_896.png").convert("RGB")
        for seed in range(args.seeds):
            t0 = time.time()
            img = run(pipe, REAL + NO_CARS + END, bg, 11 + seed)
            img.save(OUT / f"plate_{tag}_s{seed}.png")
            log.append({"mode": "plate", "seed": seed, "seconds": round(time.time() - t0, 1)})
            print(log[-1], flush=True)
    else:
        for colour in ("red", "blue"):
            for seed in range(args.seeds):
                t0 = time.time()
                img = run(pipe, SPRITE.format(colour=colour), None, 21 + seed, size=1024)
                img.save(OUT / f"sprite_{colour}_{tag}_s{seed}_raw.png")
                cut_out(img).save(OUT / f"sprite_{colour}_{tag}_s{seed}.png")
                log.append({"mode": "sprite", "colour": colour, "seed": seed, "seconds": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
    with (OUT / "log.jsonl").open("a", encoding="utf-8") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
