"""Perception probe: what do the models see in the scenario images, before any rule or verdict is asked for?

Four questions per clip, none naming a rule:
  open_frame  "describe this image" on the single keyframe (no hints at all)
  open_seq    "describe what happens" on the 13 frames (bev_seq) and on the video (bev_video)
  json_frame  the keyframe: cars, their colours and labels, which arm each is on, which way it faces
  json_seq    the frames / video: where each car comes from, where it drives, whether it stops, which car enters
              the junction first, and whether B comes from A's left or right
The structured answers are scored against the clip's transcript by probe_score.py. Each model gets its own input
format (system prompt, video fps, media placement, chat template) as in the native rounds; the questions are the
same for all. Results: results/probe/<run>__<tag>.jsonl (kept apart from the benchmark results).

Drawing variants (--variants): "orig" the clips' own 448 px frames, "orig896" their 896 px frames, or a style from
render_variants.py (zoom, arrow, trail, all); the structured questions describe the drawing that is shown.
Extra video inputs, asked where they apply: bev_video_x2 gives a Qwen model whose format runs at 1 fps every frame
twice (Qwen merges each pair of consecutive frames into one temporal patch, so at 1 fps two different seconds share
a token); bev_video_hi gives Gemma 4 280 tokens per video frame instead of its default 70.

usage: python probe_see.py see1 --models qwen25vl3b qwen3vl2b ...     (rows already answered are skipped)
       python probe_see.py vis1 --models qwen3vl8b --variants orig zoom all --questions json_frame json_seq
"""
import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "probe"

INTRO_FRAME = "A bird's-eye view of a road scene, seen from straight above; north is up."
INTRO_SEQ = "{n} bird's-eye-view frames of a road scene, seen from straight above, in time order, one per second; north is up."
INTRO_VIDEO = "A bird's-eye-view video of a road scene, seen from straight above, at 1 frame per second ({s} s); north is up."
FRONT = "Each car's front is marked by a light-blue stripe (its windscreen)."
NOT_NORTH_UP = ". The picture is not north-up: the compass in the top-right corner shows which way north is."


def orient(text, variant):
    """An intro for a variant: turned variants (render_variants "rotate") replace "north is up" by the compass."""
    from render_variants import VARIANTS

    return text.replace("; north is up.", NOT_NORTH_UP) if VARIANTS.get(variant, {}).get("rotate") else text
QUESTIONS = {
    "open_frame": "Describe in detail what you see in this image.",
    "open_seq": "Describe in detail what you see and what happens over time.",
    "json_frame": (
        "Look at the image and answer only from what you see. Describe the scene briefly, then end with exactly one "
        "line of the form\n"
        'JSON: {"layout": "<the road layout in a few words>", "number_of_cars": <integer>, "cars": [{"label": '
        '"<letter written on the car, or null>", "color": "<colour>", "location": "north arm" or "east arm" or '
        '"south arm" or "west arm" or "junction centre", "facing": "north" or "east" or "south" or "west"}]}'),
    "json_seq": (
        "Look at the recording and answer only from what you see. Describe briefly what each car does, then end "
        "with exactly one line of the form\n"
        'JSON: {"cars": [{"label": "A" or "B", "color": "<colour>", "comes_from": "north" or "east" or "south" or '
        '"west", "drives_towards": "north" or "east" or "south" or "west", "stops_before_junction": true or '
        'false}], "first_into_junction": "A" or "B", "b_relative_to_a": "left" or "right"}\n'
        "comes_from is the road arm the car arrives on, drives_towards the compass direction it moves in, "
        "first_into_junction the car that enters the central junction area first, and b_relative_to_a whether, "
        "while car A approaches the junction, car B approaches from car A's left or from car A's right, as seen by "
        "car A's driver."),
}
# question -> the input conditions it is asked on
PLAN = {"open_frame": ["bev_single"], "open_seq": ["bev_seq", "bev_video"],
        "json_frame": ["bev_single"], "json_seq": ["bev_seq", "bev_video"]}
VIDEO_CONDITIONS = ("bev_video", "bev_video_x2", "bev_video_hi")
# output limit per input format: room for the thinking that Cosmos-Reason1 and Qwen3.6 do by default
MAX_NEW = {"cosmos_reason1": 2048, "qwen3_6": 4096}
MAX_NEW_DEFAULT = 1024


def extra_video(tag, fmt):
    """The extra video conditions that apply to a model in its format."""
    from common import MODELS
    from prompts import FORMATS

    qwen25 = "Qwen2.5-VL" in MODELS[tag]  # its 1 fps format merges two different seconds into one patch
    return (["bev_video_x2"] if qwen25 and FORMATS[fmt]["fps"] == 1 else []) + (["bev_video_hi"] if fmt == "gemma4" else [])


def condition_format(fmt, condition):
    """The input format a condition runs in: bev_video_x2 doubles the frame rate (every frame shown twice),
    bev_video_hi raises Gemma 4's tokens per video frame; both are registered in prompts.FORMATS on first use."""
    from prompts import FORMATS

    if condition == "bev_video_x2":
        name = fmt + "+x2"
        FORMATS.setdefault(name, {**FORMATS[fmt], "fps": 2 * FORMATS[fmt]["fps"]})
        return name
    if condition == "bev_video_hi":
        name = fmt + "+v280"
        FORMATS.setdefault(name, {**FORMATS[fmt], "video_tokens": 280})
        return name
    return fmt


def frame_set(meta, variant):
    """(frame paths, keyframe path, frame width in px) of a clip in a drawing variant."""
    key = meta["frames"].index(meta["keyframe_single"])
    if variant == "orig":
        frames, px = meta["frames"], 448
    elif variant == "orig896":
        frames, px = meta["frames_896"], 896
    else:
        frames, px = [f"variants/{variant}/t{i:02d}.png" for i in range(len(meta["frames"]))], 448
    return frames, frames[key], px


def hint(variant):
    from render_variants import hint as variant_hint

    return FRONT if variant in ("orig", "orig896") else variant_hint(variant)


def build(question, condition, clip_dir, meta, fmt, variant="orig"):
    from PIL import Image

    from prompts import FORMATS, video_frames

    content, images, video = [], [], None
    media_first = FORMATS[fmt].get("media_first")

    def text(s):
        content.append({"type": "text", "text": s})

    def frame(rel, label=None):
        if label and not media_first:
            text(label)
        images.append(Image.open(clip_dir / rel).convert("RGB"))
        content.append({"type": "image"})

    note = "" if question.startswith("open") else " " + hint(variant)
    frames, keyframe, _ = frame_set(meta, variant)
    if condition == "bev_single":
        text(("" if question == "open_frame" else orient(INTRO_FRAME, variant) + note + "\n"))
        frame(keyframe)
        text("\n")
    elif condition == "bev_seq":
        text(orient(INTRO_SEQ.format(n=len(frames)), variant) + note + "\n")
        for i, rel in enumerate(frames):
            frame(rel, f"t = {i} s:")
        text("\n")
    else:
        text(orient(INTRO_VIDEO.format(s=len(frames) - 1), variant) + note + "\n")
        video = video_frames(clip_dir, frames, fmt)
        content.append({"type": "video"})
        text("\n")
    text(QUESTIONS[question])
    content = [c for c in content if c["type"] != "text" or c["text"]]
    if media_first:
        content = [c for c in content if c["type"] != "text"] + [c for c in content if c["type"] == "text"]
    return content, images, video


def parse_json(answer):
    """The last JSON object in the answer, after any thinking; None if there is none."""
    answer = answer.split("</think>")[-1]
    for m in reversed(list(re.finditer(r"\{", answer))):
        depth = 0
        for j in range(m.start(), len(answer)):
            depth += {"{": 1, "}": -1}.get(answer[j], 0)
            if depth == 0:
                try:
                    obj = json.loads(answer[m.start():j + 1])
                except json.JSONDecodeError:
                    break
                if isinstance(obj, dict) and ("cars" in obj or "number_of_cars" in obj):
                    return obj
                break
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--clips", nargs="+", default=["*"])
    ap.add_argument("--questions", nargs="+", default=list(QUESTIONS), choices=list(QUESTIONS))
    ap.add_argument("--variants", nargs="+", default=["orig"], help="orig, orig896 or a render_variants.py style")
    ap.add_argument("--open-variants", nargs="+", help="variants the open questions are asked on (default: all)")
    args = ap.parse_args()
    open_variants = args.open_variants or args.variants

    import torch

    import run_vlm as rv
    from common import BATCH_CAPS, MODELS, conditions_for
    from prompts import NATIVE

    OUT.mkdir(parents=True, exist_ok=True)
    log = (OUT / f"{args.run}.log").open("a", encoding="utf-8")

    def say(line):
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    clips = sorted({d for pat in args.clips for d in SCENES.glob(pat) if d.is_dir()})
    for tag in args.models:
        out_path = OUT / f"{args.run}__{tag}.jsonl"
        done = set()
        if out_path.exists():
            for line in out_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if not r.get("error"):
                    done.add((r["clip"], r["question"], r["condition"], r.get("variant", "orig")))
        fmt = NATIVE.get(tag, "plain")
        plan = {q: PLAN[q] + (extra_video(tag, fmt) if q.startswith("json") and "bev_video" in PLAN[q] else [])
                for q in PLAN}
        jobs = [(v, q, c, d) for v in args.variants for q in args.questions
                if not q.startswith("open") or v in open_variants
                for c in conditions_for(tag, plan[q]) for d in clips if (d.name, q, c, v) not in done]
        if not jobs:
            say(f"== {tag}: nothing left to do")
            continue
        max_new = MAX_NEW.get(fmt, MAX_NEW_DEFAULT)
        say(f"== {tag} {datetime.now().isoformat(timespec='seconds')} format {fmt}, up to {max_new} new tokens, "
            f"{len(jobs)} queries")
        start = time.time()
        model, processor = rv.load(MODELS[tag], "bf16")
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(not tag.startswith("cosmos"))
        groups = {}
        for job in jobs:
            groups.setdefault(job[:3], []).append(job[3])
        with out_path.open("a", encoding="utf-8") as out:
            for (variant, q, cond), dirs in groups.items():
                cfmt = condition_format(fmt, cond)
                px = frame_set(json.loads((dirs[0] / "meta.json").read_text(encoding="utf-8")), variant)[2]
                kind = "bev_video" if cond in VIDEO_CONDITIONS else cond
                cap = BATCH_CAPS.get(kind + ("_896" if px == 896 else ""), BATCH_CAPS.get(kind, 8))
                for i in range(0, len(dirs), cap):
                    batch = dirs[i:i + cap]
                    metas = [json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in batch]
                    items = [build(q, kind, d, m, cfmt, variant) for d, m in zip(batch, metas)]
                    t0 = time.time()
                    answers = rv.generate_batch(model, processor, items, max_new, cfmt, px)
                    per = (time.time() - t0) / len(batch)
                    for d, (ans, n_in, n_out, err) in zip(batch, answers):
                        parsed = parse_json(ans) if q.startswith("json") else None
                        row = {"run": args.run, "model": tag, "format": cfmt, "variant": variant, "clip": d.name,
                               "question": q, "condition": cond, "answer": ans, "parsed": parsed,
                               "input_tokens": n_in, "output_tokens": n_out, "seconds": round(per, 2), "error": err,
                               "finished": datetime.now().isoformat(timespec="seconds")}
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                        say(f"{d.name:16s} {variant:7s} {q:10s} {cond:12s} in={n_in:5d} out={n_out:5d} {per:5.1f}s/query"
                            + (f" parsed={'yes' if parsed else 'NO'}" if q.startswith("json") else "")
                            + (f" ERROR {err}" if err else ""))
        say(f"done {tag} in {(time.time() - start) / 60:.1f} min")
        model = processor = None
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
