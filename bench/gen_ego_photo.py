"""Variant "ego_photo": the windscreen views of render_ego.py (plate ground) edited into real dash-camera photographs
with Qwen-Image-2.1-Turbo. The edit gets the view without overlays and an instruction that names exactly the car in
view (or says the roads are empty); the time, speed and letter tag are drawn afterwards by render_ego.osd at the car's
true place. A check looks for the car's colour around its projected box; a failing edit is retried with new seeds.

usage: python gen_ego_photo.py        (a venv with CUDA torch and diffusers; waits for free GPU memory)
Images: scenes/priority_right/<clip>/ego/photo_<ego>_t<t>[_alone].png; log in results/research/ego_photo.json.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from render_ego import H, W, osd, render, scenes

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results" / "research" / "ego_photo.json"
COLOUR = {"A": "red", "B": "blue"}
BASE = ("Turn this rendered front-camera view into a real photograph taken by a car's front dash camera while driving "
        "towards a four-way intersection in a European town on a sunny day. Keep the exact road geometry and "
        "perspective: the lane lines, the stop line, the kerbs, the sidewalks and the crossing road stay exactly where "
        "they are, and the horizon stays at the same height. Replace the flat surroundings with a real town: trees, "
        "low houses, hedges and fences behind the sidewalks, a real sky. There are no traffic signs, no traffic "
        "lights and no writing anywhere. ")


def prompt(other, box):
    if box is None:
        return BASE + "The roads are empty: there are no vehicles and no people anywhere."
    side = "to the right" if (box[0] + box[2]) / 2 > W / 2 else "to the left"
    return BASE + (f"Keep exactly one car: the {COLOUR[other]} car on the crossing road ahead {side}, at exactly the same "
                   "position, size and orientation, as a real car of that colour seen from the side, with its "
                   "headlights at the front. Add no other vehicles and no people.")


def check(img, other, box):
    """Pixels of the car's colour inside its (widened) box, against all such pixels in the lower half of the picture."""
    a = np.asarray(img.convert("HSV")).astype(int)
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    masks = {"A": ((h < 12) | (h > 243)) & (s > 120) & (v > 80), "B": (h > 140) & (h < 180) & (s > 110) & (v > 60)}
    if box is None:
        return {"ok": True}
    m = masks[other]
    x0, y0, x1, y1 = (int(box[0] - 30), int(box[1] - 30), int(box[2] + 30), int(box[3] + 30))
    inside = int(m[max(0, y0):y1, max(0, x0):x1].sum())
    area = (box[2] - box[0]) * (box[3] - box[1])
    return {"ok": bool(inside >= 0.15 * area), "inside": inside, "box_area": round(float(area))}


def main():
    from diffusers import QwenImage21Pipeline

    while torch.cuda.mem_get_info()[0] < 24 * 2 ** 30:  # the probe rounds share the GPU
        time.sleep(15)
    pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    log = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []
    for clip, ego, t, alone, must_yield in scenes():
        out = clip / "ego" / f"photo_{ego}_t{t:.1f}{'_alone' if alone else ''}.png"
        if out.exists():
            continue
        tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        view, box, states = render(tracks, ego, t, "plate", other_too=not alone)
        other = "B" if ego == "A" else "A"
        best = None
        for seed in range(3):
            t0 = time.time()
            img = pipe(prompt=prompt(other, box), image=view.convert("RGBA"), width=1600, height=896, use_kv_cache=True,
                       generator=torch.Generator("cpu").manual_seed(31 + seed)).images[0].convert("RGB").resize((W, H), Image.LANCZOS)
            result = check(img, other, box)
            if best is None or (result["ok"] and not best[1]["ok"]):
                best = (img, result, seed, round(time.time() - t0, 1))
            if result["ok"]:
                break
        img, result, seed, secs = best
        osd(img, t, states[ego]["v"], {other: box} if box else {}, 1.0)
        img.save(out)
        log.append({"clip": clip.name, "ego": ego, "t": t, "alone": alone, "seed": seed, "seconds": secs, **result})
        print(f"{clip.name} {ego} t={t} {'alone ' if alone else ''}seed {seed}: {'ok' if result['ok'] else 'CAR NOT FOUND'} ({secs} s)",
              flush=True)
        LOG.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print("EGO_PHOTO_DONE", flush=True)


if __name__ == "__main__":
    main()
