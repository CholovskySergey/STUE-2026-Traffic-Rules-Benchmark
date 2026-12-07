"""Idea 2 with a strong generator: Qwen-Image-2.1-Turbo (unified generation and editing, 8 steps) edits a scenario
frame into a photo-like aerial view. Does it keep what the benchmark needs: both cars where they are, their colours,
which way they face, and the on-screen labels?

Two edit instructions per frame: "labels" keeps the time label, north mark and car letters; "clean" removes all
text. One clip per rotation at t = 5 s. Results (images, a sheet per clip with the true car positions ringed,
results.json with a colour check per car) go to results/research/qwen_image/.

usage: python gen_qwen_image.py      (needs a venv with CUDA torch and diffusers >= 0.42; runs next to the probes)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "research" / "qwen_image"
VIEW, SIZE = 30.0, 1024  # 1024 rather than the card's 2048 preset: the probe round shares the GPU
FREE_GB = 24  # wait for this much free GPU memory before each image, so the probe round keeps its share
CLIPS = ["r000_left_viol", "r090_right_viol", "r180_left_comp", "r270_right_comp"]
GEOMETRY = ("Turn this schematic top-down traffic diagram into a photorealistic aerial drone photograph of the same "
            "four-way intersection, taken from straight above. Keep the exact geometry: every road arm, lane line, "
            "median, stop line, sidewalk and grass area stays exactly where it is, at the same scale. Keep exactly "
            "two cars, the red car and the blue car, at exactly the same positions, sizes and orientations as in the "
            "diagram, as real cars seen from above; each car's front is at the end with its light-blue windscreen "
            "stripe. Add no other vehicles, people or objects on the road. ")
PROMPTS = {
    "labels": GEOMETRY + ("Keep the white letter 'A' on the red car and 'B' on the blue car, the label "
                          "'t = {t:.1f} s' in the top-left corner and the label 'N↑' in the top-right corner exactly as "
                          "they are."),
    "clean": GEOMETRY + "Remove all text: the labels in the corners and the letters on the cars.",
}


def cars(clip, t):
    tracks = json.loads((SCENES / clip / "tracks.json").read_text(encoding="utf-8"))
    out = {}
    for name, tr in tracks.items():
        st = tr[f"{t:.1f}"]
        if abs(st["x"]) <= VIEW and abs(st["y"]) <= VIEW:
            out[name] = ((st["x"] + VIEW) / (2 * VIEW), (VIEW - st["y"]) / (2 * VIEW), st["yaw"])  # relative position
    return out


def colour_check(img, centres):
    """Saturated red / blue pixels within 3 m of each true car centre, against all such pixels in the image: a car
    is kept when most of its colour sits where it should."""
    a = np.asarray(img.convert("HSV")).astype(int)
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    masks = {"A": ((h < 12) | (h > 243)) & (s > 120) & (v > 90), "B": (h > 140) & (h < 180) & (s > 110) & (v > 70)}
    out = {}
    w = img.width
    r = 3.0 / (2 * VIEW) * w
    for name, (fx, fy, _) in centres.items():
        ys, xs = np.nonzero(masks[name])
        near = int(((xs - fx * w) ** 2 + (ys - fy * w) ** 2 <= r ** 2).sum())
        out[name] = {"near": near, "total": int(len(xs)), "kept": near >= 0.002 * w * w * 0.05 and near >= 0.5 * len(xs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=CLIPS, help="clip names, or 'all'")
    ap.add_argument("--t", type=float, default=5.0)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--model", default="Qwen/Qwen-Image-2.1-Turbo")
    ap.add_argument("--sequence", action="store_true",
                    help="edit every frame of each clip with the 'labels' instruction into variant 'photo' "
                         "(scenes/.../variants/photo/tNN.png at 448 px; the 1024 px edits in qwen_image/frames/)")
    ap.add_argument("--fix", action="store_true",
                    help="variant 'photo2': redo the 'photo' frames that fail the check or show fewer than two whole "
                         "cars, with an instruction naming exactly the cars in view")
    args = ap.parse_args()
    if args.clips == ["all"]:
        args.clips = sorted(p.name for p in SCENES.iterdir() if p.is_dir())
    if args.fix:
        return fix_sequence(args)
    if args.sequence:
        return sequence(args)
    from diffusers import QwenImage21Pipeline

    OUT.mkdir(parents=True, exist_ok=True)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()  # one component on the GPU at a time: the probe round shares it
    pipe.vae.enable_tiling()

    def wait_for_memory():
        while torch.cuda.mem_get_info()[0] < FREE_GB * 2 ** 30:
            time.sleep(10)

    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    for clip in args.clips:
        frame = Image.open(SCENES / clip / "frames_896" / f"t{int(args.t):02d}.png").convert("RGB")
        centres = cars(clip, args.t)
        tiles = [frame.resize((SIZE // 4, SIZE // 4), Image.LANCZOS)]
        for name, prompt in ((n, PROMPTS[n]) for n in args.prompts):
            fname = f"{clip}_t{int(args.t)}_{name}.png"
            if (OUT / fname).exists():  # done in an earlier run
                tiles.append(Image.open(OUT / fname).convert("RGB").resize((SIZE // 4, SIZE // 4), Image.LANCZOS))
                continue
            wait_for_memory()
            t0 = time.time()
            img = pipe(prompt=prompt.format(t=args.t), image=frame.convert("RGBA"), width=SIZE, height=SIZE,
                       use_kv_cache=True, generator=torch.Generator("cpu").manual_seed(20261031)).images[0].convert("RGB")
            secs = time.time() - t0
            img.save(OUT / fname)
            check = colour_check(img, centres)
            results.append({"clip": clip, "t": args.t, "method": f"Qwen-Image-2.1-Turbo, {name}", "file": fname,
                            "seconds": round(secs, 1), "cars": check})
            print(f"{clip} {name:7s} {secs:6.1f} s  " + "  ".join(
                f"{n}: {'kept' if c['kept'] else 'LOST'} ({c['near']} of {c['total']} px near truth)" for n, c in check.items()),
                flush=True)
            tiles.append(img.resize((SIZE // 4, SIZE // 4), Image.LANCZOS))
        sheet = Image.new("RGB", (len(tiles) * (SIZE // 4 + 8), SIZE // 4), "white")
        for k, tile in enumerate(tiles):
            d = ImageDraw.Draw(tile)
            for n, (fx, fy, _) in centres.items():
                cx, cy, r = fx * tile.width, fy * tile.width, 3.0 / (2 * VIEW) * tile.width
                d.ellipse((cx - r, cy - r, cx + r, cy + r), outline="yellow", width=2)
            sheet.paste(tile, (k * (SIZE // 4 + 8), 0))
        sheet.save(OUT / f"{clip}_t{int(args.t)}_sheet.png")
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")  # after every clip


def qc(img, states):
    """Problems in an edited frame: a car whose colour is not where the car is, or red/blue paint away from the car of
    that colour (an invented car, or the other car repainted). Checked at 448 px; a car counts as in view when any
    of it is."""
    img = img.resize((448, 448), Image.LANCZOS)
    a = np.asarray(img.convert("HSV")).astype(int)
    h, s, v = a[..., 0], a[..., 1], a[..., 2]
    masks = {"A": ((h < 12) | (h > 243)) & (s > 120) & (v > 90), "B": (h > 140) & (h < 180) & (s > 110) & (v > 70)}
    vis = {n: st for n, st in states.items() if abs(st["x"]) <= VIEW + 2.25 and abs(st["y"]) <= VIEW + 2.25}
    problems = []
    for n, m in masks.items():
        ys, xs = np.nonzero(m)
        st = vis.get(n)
        dist = np.hypot(xs - (st["x"] + VIEW) / 60 * 448, ys - (VIEW - st["y"]) / 60 * 448) if st else np.full(len(xs), 1e9)
        if st and (dist <= 27).sum() < 30:
            problems.append(f"car {n} missing")
        if (dist > 27).sum() > 150:
            problems.append(f"{'red' if n == 'A' else 'blue'} paint away from car {n}")
    return problems


def frame_prompt(states, t):
    """The 'labels' instruction for one frame, naming exactly the cars in view and the ones cut off by the edge."""
    names = {"A": "the red car with the letter 'A'", "B": "the blue car with the letter 'B'"}
    vis = {n: st for n, st in states.items() if abs(st["x"]) <= VIEW + 2.25 and abs(st["y"]) <= VIEW + 2.25}
    cut = [n for n, st in vis.items() if max(abs(st["x"]), abs(st["y"])) > VIEW - 2.25]
    head = ("Turn this schematic top-down traffic diagram into a photorealistic aerial drone photograph of the same "
            "four-way intersection, taken from straight above. Keep the exact geometry: every road arm, lane line, "
            "median, stop line, sidewalk and grass area stays exactly where it is, at the same scale. ")
    if not vis:
        cars_text = "There are no cars in the diagram: the roads stay empty. "
    else:
        cars_text = (f"Keep exactly {len(vis)} car{'s' if len(vis) > 1 else ''} as in the diagram, as real "
                     f"car{'s' if len(vis) > 1 else ''} seen from above: {' and '.join(names[n] for n in vis)}, at "
                     "exactly the same positions, sizes and orientations; each car's front is at the end with its "
                     "light-blue windscreen stripe. ")
        if cut:
            cars_text += " ".join(f"{names[n][0].upper() + names[n][1:]} is only partly in the picture, cut off by "
                                  "the edge: keep it cut off exactly as in the diagram." for n in cut) + " "
    return (head + cars_text + "Add no other vehicles, people or objects anywhere. Keep the label "
            f"'t = {t:.1f} s' in the top-left corner and the label 'N↑' in the top-right corner exactly as they are.")


def fix_sequence(args):
    """Variant 'photo2': each 'photo' frame that fails qc() or shows fewer than two whole cars is edited again with
    frame_prompt() (up to 4 seeds, the first clean one kept); the other frames are copied. Written next to 'photo',
    which stays as it was."""
    from diffusers import QwenImage21Pipeline

    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()  # small on the GPU: probe rounds run next to it
    pipe.vae.enable_tiling()
    log = []
    for clip in args.clips:
        tracks = json.loads((SCENES / clip / "tracks.json").read_text(encoding="utf-8"))
        meta = json.loads((SCENES / clip / "meta.json").read_text(encoding="utf-8"))
        src, dst = SCENES / clip / "variants" / "photo", SCENES / clip / "variants" / "photo2"
        dst.mkdir(parents=True, exist_ok=True)
        for i, rel in enumerate(meta["frames_896"]):
            if (dst / f"t{i:02d}.png").exists():
                continue
            t = float(i)
            states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
            old = Image.open(src / f"t{i:02d}.png").convert("RGB")
            whole = sum(max(abs(st["x"]), abs(st["y"])) <= VIEW - 2.25 for st in states.values())
            if whole == 2 and not qc(old, states):
                old.save(dst / f"t{i:02d}.png")
                continue
            frame = Image.open(SCENES / clip / rel).convert("RGB")
            best = None
            for seed in range(4):
                img = pipe(prompt=frame_prompt(states, t), image=frame.convert("RGBA"), width=SIZE, height=SIZE,
                           use_kv_cache=True, generator=torch.Generator("cpu").manual_seed(20261031 + 1000 * seed)
                           ).images[0].convert("RGB")
                problems = qc(img, states)
                if best is None or len(problems) < len(best[1]):
                    best = (img, problems, seed)
                if not problems:
                    break
            img, problems, seed = best
            img.resize((448, 448), Image.LANCZOS).save(dst / f"t{i:02d}.part.png")
            (dst / f"t{i:02d}.part.png").replace(dst / f"t{i:02d}.png")
            log.append({"clip": clip, "t": t, "seed": seed, "problems": problems, "was": qc(old, states)})
            print(f"{clip} t={i:02d} redone (seed {seed}): {'clean' if not problems else problems} (was {log[-1]['was']})",
                  flush=True)
        (OUT / "photo2_log.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


def sequence(args):
    """Every frame of each clip edited with the 'labels' instruction (its own time label), same seed for all frames
    of a clip, so the probe can show photo-like frame sequences and videos. Frames already made are skipped."""
    from diffusers import QwenImage21Pipeline

    frames_dir = OUT / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pipe = QwenImage21Pipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    pipe.vae.enable_tiling()
    results_path = OUT / "results_frames.json"
    results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else []
    for clip in args.clips:
        meta = json.loads((SCENES / clip / "meta.json").read_text(encoding="utf-8"))
        dst = SCENES / clip / "variants" / "photo"
        dst.mkdir(parents=True, exist_ok=True)
        for i, rel in enumerate(meta["frames_896"]):
            if (dst / f"t{i:02d}.png").exists():
                continue
            t = float(i)
            frame = Image.open(SCENES / clip / rel).convert("RGB")
            t0 = time.time()
            img = pipe(prompt=PROMPTS["labels"].format(t=t), image=frame.convert("RGBA"), width=SIZE, height=SIZE,
                       use_kv_cache=True, generator=torch.Generator("cpu").manual_seed(20261031)).images[0].convert("RGB")
            img.save(frames_dir / f"{clip}_t{i:02d}.png")
            img.resize((448, 448), Image.LANCZOS).save(dst / f"t{i:02d}.part.png")  # renamed when complete, for syncing
            (dst / f"t{i:02d}.part.png").replace(dst / f"t{i:02d}.png")
            check = colour_check(img, cars(clip, t))
            results.append({"clip": clip, "t": t, "seconds": round(time.time() - t0, 1), "cars": check})
            print(f"{clip} t={i:02d} {results[-1]['seconds']:5.1f} s  " + "  ".join(
                f"{n}: {'kept' if c['kept'] else 'LOST'}" for n, c in check.items()), flush=True)
        results_path.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
