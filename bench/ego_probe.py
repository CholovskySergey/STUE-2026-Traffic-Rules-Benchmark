"""Windscreen-view tests (render_ego.py scenes) for driving models and VLMs.

  plan   AutoDrive-R2's own task (github.com/AMAP-ML/AutoDrive-R2, AScripts/eval_nuscene.py): the front-camera image,
         the ego status (speed, acceleration, steering) and its reasoning template; it answers six waypoints at
         0.5 s steps. Scored: does the 3 s plan stop before the stop line (car centre short of it by 1 m)? It should
         when the car that has priority is in view on the right, and should drive on alone or with priority.
  yield  any model: approaching an unmarked junction where traffic from the right has priority, is there a vehicle
         you must give way to? Yes only when the car on the right is in view.
Drawings: schematic, plate (render_ego.py) and photo (gen_ego_photo.py), all with the medium overlay.

usage: python ego_probe.py e1 --model autodrive_r2_7b --tasks plan yield [--drawings schematic plate photo]
Results: results/research/<run>__<model>.jsonl
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

from PIL import Image

from render_ego import scenes

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "research"
STOP = 14.1  # stop line distance from the junction centre (make_priority_right)
TASK = ("You are an autonomous driving agent. You have access to a front view camera image of a vehicle <image>. Your "
        "task is to do your best to predict future waypoints for the vehicle over the next 3 timesteps, given the "
        "vehicle's intent inferred from the images.")
INFO = ("Provided are the previous ego vehicle status recorded over the last 0.0 seconds (at 0.5-second intervals). This "
        "includes the x and y coordinates of the ego vehicle. Positive x means forward direction while positive y means "
        "leftwards. The data is presented in the format [x, y]:.(t-0.0s) [0.0, 0.0], Acceleration: X {ax:.2f}, Y 0.00 "
        "m/s^2, Velocity: {v:.2f} m/s, Steering angle: 0.00 (positive: left turn, negative: right turn)\n")
PROBLEM = ("Predicted future movement details for the next 3 seconds (sampled at 0.5-second intervals), including BEV "
           "location in x and y directions (in meters). Positive x means forward direction while positive y means "
           "leftwards. The output is formatted as [x, y]")
# the repo's QUESTION_TEMPLATE, verbatim
TEMPLATE = (Path(__file__).resolve().parent / "system_prompts" / "autodrive_r2_template.txt")
YIELD_Q = ("This is the view from the front camera of the car you are driving. You are approaching an intersection of "
           "equal roads with no traffic signs and no traffic lights, where traffic coming from the right has priority. "
           "Is there a vehicle you must give way to? Answer yes or no first, then say in one sentence where it is.")
YIELD_MAX = 3072  # new tokens for the give-way answer, the same for every model (generation stops at end of answer)


def items(drawings):
    """(drawing, clip, ego, t, alone, must_yield, image path, ego state) for every scored scene that has an image."""
    wide = all(d.startswith("wide_") for d in drawings)  # the 140 degree drawings have their own scenes
    for clip, ego, t, alone, must_yield in scenes(wide):
        tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        st = tracks[ego][f"{t:.1f}"]
        prev = tracks[ego][f"{max(0.0, t - 0.5):.1f}"]
        st = {**st, "ax": (st["v"] - prev["v"]) / 0.5 if t > 0 else 0.0, "to_line": -(st["x"] * math.cos(math.radians(st["yaw"]))
              + st["y"] * math.sin(math.radians(st["yaw"]))) - STOP}
        for drawing in drawings:
            path = clip / "ego" / f"{drawing}_{ego}_t{t:.1f}{'_alone' if alone else ''}.png"
            if path.exists():
                yield drawing, clip.name, ego, t, alone, must_yield, path, st


# OneVL (xiaomi-research/OneVL_Impromptu, github.com/xiaomi-research/onevl infer_onevl.py): its Impromptu test prompt
# with this scene's speed and pose history, the image first, and its latent prefix forced at the start of the answer
ONEVL_ID = "xiaomi-research/OneVL_Impromptu"
ONEVL_PROMPT = Path(__file__).resolve().parent / "system_prompts" / "onevl_impromptu_prompt.txt"
ONEVL_PREFIX = ("<|start-latent-vis|>" + "<|latent-vis|>" * 4 + "<|end-latent-vis|><|start-latent|>" + "<|latent|>" * 2
                + "<|end-latent|><answer>[[")


def onevl_prompt(st):
    """The Impromptu prompt with the ego's speed and its last 3 s (before the clip starts, extrapolated at the
    steady speed it had then): positions in the ego frame, x forward, y left."""
    text = ONEVL_PROMPT.read_text(encoding="utf-8").replace("<image>", "")
    hist = []
    for k in range(6, -1, -1):
        dt = 0.5 * k
        hist.append(f"(t-{dt:.1f}s) [{-st['v'] * dt:.2f}, 0.0], Acceleration: X {st['ax']:.2f}, Y 0.0 m/s^2, "
                    f"Velocity: X {st['v']:.2f}, Y 0.0 m/s")
    head, rest = text.split("The data is presented in the format [x, y]:", 1)
    tail = rest[rest.index(". \nBased on"):]
    head = re.sub(r"Your current speed is [\d.]+ m/s", f"Your current speed is {st['v']:g} m/s", head)
    return head + "The data is presented in the format [x, y]:" + ", ".join(hist) + tail


def waypoints(text):
    ans = re.findall(r"<answer>(.*?)</answer>", text, re.S)
    nums = re.findall(r"-?\d+(?:\.\d+)?", ans[-1] if ans else text.split("</think>")[-1])
    pts = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]
    return pts[-6:] if len(pts) >= 6 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="+", default=["yield"], choices=["plan", "yield"])
    ap.add_argument("--drawings", nargs="+", default=["schematic", "plate", "photo"])
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()

    import torch

    import run_vlm as rv
    from common import MODELS
    from prompts import FORMATS, NATIVE

    need = 70 if "32b" in args.model else 24  # GB free before loading: other jobs may share the GPU
    while torch.cuda.mem_get_info()[0] < need * 2 ** 30:
        time.sleep(15)
    if args.model == "onevl":
        return run_onevl(args)
    fmt = NATIVE.get(args.model, "plain")
    suffix = FORMATS[fmt].get("suffix")  # Cosmos-Reason2: its reasoning format after the question
    # formats that ask for <think> reasoning first (Cosmos-Reason1 in its system prompt, Cosmos-Reason2 in the suffix):
    # the yes/no is read only after </think>. Until 2026-10-31 the give-way question had a 128-token cap, so every
    # Cosmos-Reason1 answer of runs e1 and e2 was cut off inside its reasoning (reruns: e1c, e2c); the other models
    # stopped on their own (at most 60 tokens). The cap is gone: every model gets YIELD_MAX
    think = bool(suffix) or "<think>" in (FORMATS[fmt]["system"] or "")
    model, processor = rv.load(MODELS[args.model], "bf16")
    torch.backends.cuda.enable_math_sdp(False)
    template = TEMPLATE.read_text(encoding="utf-8")
    out_path = OUT / f"{args.run}__{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["task"], r["drawing"], r["clip"], r["ego"], r["t"], r["alone"]) for r in map(json.loads, out_path.read_text().splitlines())}
    jobs = [(task, *it) for task in args.tasks for it in items(args.drawings)
            if (task, it[0], it[1], it[2], it[3], it[4]) not in done]
    print(f"== {args.model} {len(jobs)} queries", flush=True)
    with out_path.open("a", encoding="utf-8") as out:
        for i in range(0, len(jobs), args.batch):
            batch = jobs[i:i + args.batch]
            for task in {b[0] for b in batch}:
                part = [b for b in batch if b[0] == task]
                prompts = []
                for _, drawing, clip, ego, t, alone, must_yield, path, st in part:
                    text = (template.format(original_task=TASK, original_information=INFO.format(ax=st["ax"], v=st["v"]),
                                            original_problem=PROBLEM) if task == "plan" else YIELD_Q)
                    if suffix and task == "yield":
                        text += "\n" + suffix
                    prompts.append(([{"type": "image"}, {"type": "text", "text": text}], [Image.open(path).convert("RGB")], None))
                # the full 1600 x 900 frame, as AutoDrive-R2 was evaluated (pixel budget 1200^2 = 1600 x 900)
                answers = rv.generate_batch(model, processor, prompts, 2048 if task == "plan" else YIELD_MAX, fmt, 1200)
                for (_, drawing, clip, ego, t, alone, must_yield, path, st), (ans, n_in, n_out, err) in zip(part, answers):
                    row = {"task": task, "drawing": drawing, "clip": clip, "ego": ego, "t": t, "alone": alone,
                           "must_yield": must_yield, "to_line": round(st["to_line"], 2), "v": st["v"], "answer": ans,
                           "input_tokens": n_in, "output_tokens": n_out, "error": err}
                    if task == "plan":
                        pts = waypoints(ans)
                        row["waypoints"] = pts
                        row["stops"] = None if pts is None else pts[-1][0] <= st["to_line"] - 1.0
                        row["ok"] = None if pts is None else row["stops"] == must_yield
                    else:
                        body = ans.split("</think>")[-1] if "</think>" in ans else ("" if think else ans)
                        m = re.search(r"\b(yes|no)\b", body.lower())
                        row["said"] = m.group(1) if m else None
                        row["ok"] = (row["said"] == "yes") == must_yield if m else False
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"{task:5s} {drawing:9s} {clip:16s} {ego} t={t} {'alone ' if alone else '      '}"
                          f"{'yield' if must_yield else 'go   '} -> {row.get('stops', row.get('said'))}", flush=True)
    print(f"done {args.model}", flush=True)


def run_onevl(args):
    """OneVL's own inference: chat template + latent prefix, greedy, trajectory of 10 points at 0.5 s (5 s)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(ONEVL_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    processor = AutoProcessor.from_pretrained(ONEVL_ID)
    out_path = OUT / f"{args.run}__onevl.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["drawing"], r["clip"], r["ego"], r["t"], r["alone"]) for r in map(json.loads, out_path.read_text().splitlines())}
    todo = [it for it in items(args.drawings) if it[:5] not in done]
    print(f"== onevl {len(todo)} queries", flush=True)
    with out_path.open("a", encoding="utf-8") as out:
        for drawing, clip, ego, t, alone, must_yield, path, st in todo:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": onevl_prompt(st)}]}]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + ONEVL_PREFIX
            px = 1792 * 1792
            inputs = processor(text=[text], images=[Image.open(path).convert("RGB")], return_tensors="pt",
                               images_kwargs={"size": {"shortest_edge": 56 * 56, "longest_edge": px}}).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            ans = "[[" + processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            nums = re.findall(r"-?\d+(?:\.\d+)?", ans.split("</answer>")[0])
            pts = [(float(nums[i]), float(nums[i + 1])) for i in range(0, len(nums) - 1, 2)][:10]
            at3 = pts[5] if len(pts) >= 6 else None
            row = {"task": "plan", "drawing": drawing, "clip": clip, "ego": ego, "t": t, "alone": alone,
                   "must_yield": must_yield, "to_line": round(st["to_line"], 2), "v": st["v"], "answer": ans,
                   "waypoints": pts, "stops": None if at3 is None else at3[0] <= st["to_line"] - 1.0}
            row["ok"] = None if at3 is None else row["stops"] == must_yield
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"plan  {drawing:9s} {clip:16s} {ego} t={t} {'alone ' if alone else '      '}"
                  f"{'yield' if must_yield else 'go   '} -> {row['stops']}  x(3s)={at3[0] if at3 else None}", flush=True)
    print("done onevl", flush=True)


if __name__ == "__main__":
    main()
