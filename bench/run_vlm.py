"""Ask one VLM about scenario clips under several prompt variants and input conditions.

usage: python run_vlm.py --model Qwen/Qwen2.5-VL-7B-Instruct --tag qwen25vl7b --run dev1 \
           --prompts p0 p1 --clips "r000_*" --conditions transcript bev_seq --batch-size 4
Queries run in batches of one input condition; a batch that runs out of memory is split in half, down to
single queries. Rows already in the output file are skipped, so a crashed run can simply be restarted.
serve.py reuses load(), plan_jobs() and run_jobs() to keep one model loaded across rounds.
"""
import argparse
import fnmatch
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import (AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, StoppingCriteria,
                          StoppingCriteriaList)

from common import BATCH_CAPS, CONDITIONS, MODELS, PROCESSOR_FROM, PROCESSOR_KWARGS, conditions_for, frame_px
from prompts import CAR_PROMPTS, FORMATS, PROMPTS, build, input_format

ROOT = Path(__file__).resolve().parent
IMG_PX = 448


def parse_answer(text, opens_think=False):
    """The JSON inside the last <answer>...</answer> or after the last 'FINAL:' if there is one, else the last JSON
    object with a 'violation' key. Only the text after the thinking counts: an answer cut off before </think> has
    no verdict, even if its unfinished thinking drafts one. `opens_think`: the prompt itself opened the thinking
    block (Qwen3.6's chat template), so the answer carries no <think> tag of its own."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif opens_think or "<think>" in text:
        return None
    tagged = re.findall(r"<answer>(.*?)(?:</answer>|$)", text, re.S)
    chunks = tagged[-1:] + ([text.rsplit("FINAL:", 1)[1]] if "FINAL:" in text else []) + [text]
    for chunk in chunks:
        for match in reversed(re.findall(r"\{[^{}]*\}", chunk)):
            try:
                ans = json.loads(match)
            except json.JSONDecodeError:
                continue
            if "violation" in ans or "violated" in ans:
                return ans
    return None


def is_correct_car(ans, label, car):
    """Per-car question: did `car` violate? Right when the yes/no matches the ground truth for that car."""
    truth = label["violation"] and label["violator"] == car
    return ans is not None and isinstance(ans.get("violated"), bool) and ans["violated"] == truth


def is_correct(ans, label):
    # an abstention ("violation": null) counts as wrong, not as "no violation"
    if ans is None or not isinstance(ans.get("violation"), bool) or ans["violation"] != label["violation"]:
        return False
    return not label["violation"] or str(ans.get("violator")).upper() == label["violator"]


def load(model_id, quant):
    quant_cfg = None
    if quant == "8bit":
        quant_cfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
    elif quant == "4bit":
        quant_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16,
                                       llm_int8_skip_modules=["visual", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, quantization_config=quant_cfg, device_map={"": 0})
    source = PROCESSOR_FROM.get(model_id, model_id)
    processor = AutoProcessor.from_pretrained(source, **PROCESSOR_KWARGS.get(source, {}))
    if is_qwen(processor):  # pin every 448 px frame to 16 x 16 visual tokens
        pixels = IMG_PX * IMG_PX
        processor = AutoProcessor.from_pretrained(source, size={"shortest_edge": pixels, "longest_edge": pixels})
        processor.video_processor.size = {"shortest_edge": pixels, "longest_edge": pixels}
    # other families keep their own image handling: InternVL 448 px tiles, Gemma 4 a fixed token budget,
    # Pixtral (Ministral) the image's own size
    processor.tokenizer.padding_side = "left"  # batched generation pads on the left
    return model.eval(), processor


class LoopStop(StoppingCriteria):
    """Ends an answer once its last tokens are one block of at least 16 tokens repeated three times in a row. Under
    greedy decoding such a loop does not break: none of Qwen3-VL-2B's 16 answers that ran past 4096 tokens reached a
    verdict, all of them repeating one chunk 8-37 times, at over 2 minutes per query. Answers that do not loop are
    not affected; looping ones end without a verdict either way, only sooner."""

    def __init__(self, prompt_len, every=32, min_period=16, window=480):
        self.prompt_len, self.every, self.min_period, self.window = prompt_len, every, min_period, window
        self.done = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.done is None:
            self.done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 3 * self.min_period or n % self.every:
            return self.done
        tail = input_ids[:, -min(n, self.window):]
        for p in range(self.min_period, tail.shape[1] // 3 + 1):
            a, b, c = tail[:, -p:], tail[:, -2 * p:-p], tail[:, -3 * p:-2 * p]
            self.done |= ((a == b) & (b == c)).all(dim=1)
        return self.done


def is_qwen(processor):
    """Qwen2-VL, Qwen2.5-VL (also Cosmos-Reason1, AutoDrive-R2) and Qwen3-VL-style (Qwen3-VL, Qwen3.5/3.6) processors,
    which budget pixels rather than resizing to a fixed size."""
    return type(processor).__name__.startswith(("Qwen2VL", "Qwen2_5_VL", "Qwen3VL"))


def video_args(processor, videos, fps, px):
    """Processor arguments for lists of `px`-wide frames at `fps`. Sizes are passed with the call, since the size
    given when the processor was loaded wins over its attribute. Qwen2.5-VL budgets pixels per frame and takes the
    frame rate from frame metadata: given only an `fps` argument, it ignores it, assumes 24 fps and spaces the
    frame pairs 0.083 s apart in its temporal position ids, so that 6 of a 13 s clip's 7 pairs got the same time
    position (fixed 2026-10-31; earlier bev_video answers of Qwen2.5-VL, Cosmos-Reason1 and AutoDrive-R2 had it).
    Qwen3-VL-style processors (Qwen3-VL, Qwen3.5/3.6) budget pixels for the whole clip (frames x height x width)
    and need frame metadata to write each frame's timestamp into the prompt; without it they assume 24 fps and
    label a 13 s clip 0.0-0.5 s. Gemma 4 would sample 32 frames from a clip; it gets all of ours at their rate
    (at its own video budget of 70 tokens per frame). InternVL takes every frame as one 448 px tile."""
    name = type(processor.video_processor).__name__
    metadata = [{"fps": float(fps), "total_num_frames": len(v), "frames_indices": list(range(len(v))),
                 "duration": len(v) / fps} for v in videos]
    if name.startswith("Gemma4"):
        return {"videos": videos, "do_sample_frames": False, "video_metadata": metadata}
    if name.startswith("InternVL"):
        return {"videos": videos}
    if not name.startswith("Qwen3VL"):
        return {"videos": videos, "do_sample_frames": False, "video_metadata": metadata,
                "videos_kwargs": {"size": {"shortest_edge": px * px, "longest_edge": px * px}}}
    pixels = px * px * len(videos[0])  # a batch holds one condition, so every clip has the same frame count
    return {"videos": videos, "do_sample_frames": False, "video_metadata": metadata,
            "videos_kwargs": {"size": {"shortest_edge": pixels, "longest_edge": pixels}}}


def generate_batch(model, processor, items, max_new_tokens, fmt="plain", px=IMG_PX):
    """items: [(content, images, video)] in input format `fmt`, with frames `px` pixels wide; returns [(answer,
    input_tokens, output_tokens, error)] in order."""
    spec = FORMATS[fmt]
    system = [{"role": "system", "content": [{"type": "text", "text": spec["system"]}]}] if spec["system"] else []
    texts, images, videos = [], [], []
    for content, imgs, vid in items:
        texts.append(processor.apply_chat_template(system + [{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True, **spec["template"]))
        images += imgs
        if vid:
            videos.append(vid)
    extra = video_args(processor, videos, spec["fps"], px) if videos else {}
    if videos and spec.get("video_tokens"):  # Gemma 4: visual tokens per video frame (70 unless a format sets it)
        extra.setdefault("videos_kwargs", {})["max_soft_tokens"] = spec["video_tokens"]
    if images and is_qwen(processor):
        extra["images_kwargs"] = {"size": {"shortest_edge": px * px, "longest_edge": px * px}}
    penalty = {"repetition_penalty": spec["repetition_penalty"]} if spec["repetition_penalty"] else {}
    inputs, results, n_in = None, None, [0] * len(items)
    try:
        inputs = processor(text=texts, images=images or None, padding=True, return_tensors="pt", **extra).to(model.device)
        n_in = [int(n) for n in inputs["attention_mask"].sum(dim=1)]
        width = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            # use_cache: AutoDrive-R2's generation_config switches the KV cache off, which made it about 20x slower
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                                       stopping_criteria=StoppingCriteriaList([LoopStop(width)]), **penalty)
        new = generated[:, width:]
        answers = processor.batch_decode(new, skip_special_tokens=True)
        pad = processor.tokenizer.pad_token_id
        results = [(a, i, int((row != pad).sum()), None) for a, i, row in zip(answers, n_in, new)]
        generated = new = None
    except Exception as exc:  # noqa: BLE001 - out of memory also arrives as AcceleratorError from library calls
        oom = isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc)
        error = "cuda_oom" if oom else f"runtime: {type(exc).__name__}: {exc}"[:200]
    inputs = None
    torch.cuda.empty_cache()
    if results is not None:
        return results
    if len(items) > 1:  # split the batch, down to single queries
        half = len(items) // 2
        return (generate_batch(model, processor, items[:half], max_new_tokens, fmt, px)
                + generate_batch(model, processor, items[half:], max_new_tokens, fmt, px))
    if error.startswith("runtime") and not torch.backends.cuda.math_sdp_enabled():
        torch.backends.cuda.enable_math_sdp(True)  # one query fits in memory even on the math kernel
        try:
            return generate_batch(model, processor, items, max_new_tokens, fmt, px)
        finally:
            torch.backends.cuda.enable_math_sdp(False)
    return [("", n_in[0], 0, error)]


def no_power_throttling():
    """Opt out of Windows power throttling (EcoQoS): after standby it slowed generation about 20x."""
    if sys.platform != "win32":
        return
    import ctypes

    class PowerThrottling(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k32 = ctypes.windll.kernel32
    state = PowerThrottling(1, 0x1, 0x0)  # control execution speed throttling, and switch it off
    k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))  # 4 = ProcessPowerThrottling
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS


def results_path(scenario, run, tag):
    return ROOT / "results" / f"{scenario}__{run}__{tag}.jsonl"


def read_done(out_path):
    """Keys of queries already answered; failed ones are left out so they are retried."""
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["clip"], r["prompt"], r["condition"], r.get("target")))
    return done


def plan_jobs(scenario, clips, prompts, conditions, done, batch_size):
    """Queries still to run, ordered so that a batch holds one condition and the clips stay in order:
    clips are taken in chunks of `batch_size`, and inside a chunk the jobs are grouped by condition."""
    scen_dir = ROOT / "scenes" / scenario
    clip_dirs = sorted(p for p in scen_dir.iterdir() if p.is_dir() and any(fnmatch.fnmatch(p.name, g) for g in clips))
    jobs = []
    for i, clip_dir in enumerate(clip_dirs):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        for prompt in prompts:
            for condition in conditions:
                for target in (("A", "B") if prompt in CAR_PROMPTS else (None,)):
                    if (meta["clip"], prompt, condition, target) not in done:
                        jobs.append({"chunk": i // batch_size, "clip_dir": clip_dir, "meta": meta, "prompt": prompt,
                                     "condition": condition, "target": target})
    jobs.sort(key=lambda j: (j["chunk"], conditions.index(j["condition"]), j["prompt"]))  # stable: clip order kept
    batches, current = [], []
    for job in jobs:
        cap = min(batch_size, BATCH_CAPS.get(job["condition"], batch_size))
        if current and (len(current) >= cap or (job["chunk"], job["condition"]) !=
                        (current[0]["chunk"], current[0]["condition"])):
            batches.append(current)
            current = []
        current.append(job)
    return batches + ([current] if current else [])


def run_jobs(model, processor, model_id, quant, scenario, run, tag, batches, max_new_tokens, deadline, say=print,
             style="plain"):
    """Answer every batch and append one result row per query; stops before a batch once `deadline` has passed.
    style "native" gives the model its own input format (prompts.NATIVE), "plain" the uniform one."""
    fmt = input_format(tag, style)
    max_new_tokens = FORMATS[fmt]["max_new_tokens"] or max_new_tokens
    probe = processor.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": "?"}]}],
                                          tokenize=False, add_generation_prompt=True, **FORMATS[fmt]["template"])
    opens_think = probe.rstrip().endswith("<think>")
    say(f"input format {fmt}, up to {max_new_tokens} new tokens{', thinking opened by the template' if opens_think else ''}")
    out_path = results_path(scenario, run, tag)
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("a", encoding="utf-8") as out:
        for batch in batches:
            if deadline and datetime.now() >= deadline:
                say("deadline reached")
                return
            start = time.time()
            items = [build(j["prompt"], j["condition"], j["clip_dir"], j["meta"], j["target"], fmt) for j in batch]
            answers = generate_batch(model, processor, items, max_new_tokens, fmt, frame_px(batch[0]["condition"]))
            seconds = round((time.time() - start) / len(batch), 1)
            for job, (answer, n_in, n_out, error) in zip(batch, answers):
                meta, target, parsed = job["meta"], job["target"], parse_answer(answer, opens_think)
                row = {
                    "model": model_id, "quant": quant, "format": fmt, "scenario": scenario, "run": run,
                    "prompt": job["prompt"],
                    "clip": meta["clip"], "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"],
                    "condition": job["condition"], "target": target, "label": meta["label"], "parsed": parsed,
                    "correct": is_correct_car(parsed, meta["label"], target) if target else is_correct(parsed, meta["label"]),
                    "input_tokens": n_in, "output_tokens": n_out, "error": error, "batch": len(batch),
                    "seconds": seconds, "finished": datetime.now().isoformat(timespec="seconds"), "answer": answer,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                say(f"{meta['clip']:16s} {job['prompt']}{target or ''} {job['condition']:18s} "
                    f"correct={row['correct']!s:5s} parsed={parsed} in={n_in} out={n_out} "
                    f"{seconds}s/query (batch {len(batch)}) {error or ''}")
    say(f"results -> {out_path}")


def main():
    no_power_throttling()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", required=True, help="name of this experiment round, e.g. dev1 or test")
    ap.add_argument("--quant", choices=["bf16", "8bit", "4bit"], default="4bit")
    ap.add_argument("--scenario", default="priority_right")
    ap.add_argument("--prompts", nargs="+", default=["p0"], choices=PROMPTS)
    ap.add_argument("--clips", nargs="+", default=["*"], help="glob patterns on clip names")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16, help="upper limit; BATCH_CAPS lowers it per condition")
    ap.add_argument("--deadline", help="local ISO time after which no new batch starts")
    ap.add_argument("--style", choices=["plain", "native"], default="plain",
                    help="native: the model's own input format from its model card (prompts.NATIVE)")
    ap.add_argument("--sdp", choices=["auto", "mem_efficient", "no_cudnn"], default="auto",
                    help="mem_efficient disables the math attention kernel, whose L x L matrices run out of memory; "
                         "no_cudnn disables cuDNN attention, which fails on some Cosmos frame batches")
    args = ap.parse_args()
    deadline = datetime.fromisoformat(args.deadline) if args.deadline else None
    torch.backends.cuda.enable_math_sdp(args.sdp != "mem_efficient")
    torch.backends.cuda.enable_cudnn_sdp(args.sdp != "no_cudnn")

    done = read_done(results_path(args.scenario, args.run, args.tag))
    batches = plan_jobs(args.scenario, args.clips, args.prompts, conditions_for(args.tag, args.conditions), done,
                        args.batch_size)
    model, processor = load(args.model, args.quant)
    run_jobs(model, processor, args.model, args.quant, args.scenario, args.run, args.tag, batches,
             args.max_new_tokens, deadline, say=lambda s: print(s, flush=True), style=args.style)


if __name__ == "__main__":
    main()
