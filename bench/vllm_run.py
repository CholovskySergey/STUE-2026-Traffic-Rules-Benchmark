"""Run the bench's queries on vLLM (final round, 2026-11-08): the same prompts, chat templates and scoring as the
transformers harness, for models too big or too slow for it (Qwen3-VL-235B-A22B on 4 GPUs, Qwen3.6-27B, which needs
the linear-attention kernels) and to run several models side by side. Greedy decoding as everywhere; no video input
(frames only), so the bev_video conditions are not part of vLLM rounds. Each row records "backend": "vllm".

Job sets (--sets, any of):
  reason:facts,flip,car3,ctl            reason_probe.py's tests  -> results/research/<run>__<tag>.jsonl
  final:aug,cx                          final_tests.py's tests   -> results/research/<run>__<tag>.jsonl
  round:<run>:<style>:<prompts>:<conds>  benchmark rounds (prompts.build) -> results/priority_right__<run>__<tag>.jsonl
                                        e.g. round:uni1:plain:u0,u2,u7:transcript,bev_seq,bev_seq_transcript,blind
usage: python vllm_run.py --tag qwen3vl235b --tp 4 --run fin1 --sets reason:facts,flip,car3,ctl final:aug,cx
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def round_jobs(spec, tag):
    """[(key, meta-ish row fields, build)] for a benchmark round spec run:style:prompts:conditions."""
    from prompts import build, input_format

    run, style, prompts, conds, *rest = spec.split(":")
    scenes = rest[0] if rest else "priority_right"  # e.g. "twins": the held-out pairs of make_twin_clips.py
    fmt = input_format(tag, style)
    out = []
    for clip_dir in sorted(p for p in (ROOT / "scenes" / scenes).iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        for prompt in prompts.split(","):
            for cond in conds.split(","):
                if cond == "blind" and clip_dir.name != "r000_right_viol":
                    continue  # the blind prompt is the same for every clip: asked once per prompt
                def b(prompt=prompt, cond=cond, clip_dir=clip_dir, meta=meta):
                    content, images, video = build(prompt, cond, clip_dir, meta, None, fmt)
                    assert video is None
                    return content, images
                out.append({"kind": "round", "run": run, "fmt": fmt, "prompt": prompt, "condition": cond, "meta": meta,
                            "clip_dir": clip_dir, "build": b})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", default="fin1", help="run name of the probe-style results")
    ap.add_argument("--sets", nargs="+", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=0, help="output limit (0: by format and model)")
    ap.add_argument("--chunk", type=int, default=96, help="queries per generate call (results are written per chunk)")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--card-sampling", action="store_true",
                    help="sample with the model card's generation_config (temperature, top_p, top_k) and a fixed seed "
                         "instead of greedy decoding: reasoning models loop under greedy decoding (70 of 96 greedy "
                         "Qwen3-VL-8B-Thinking answers ran to the 12,288-token cap), and their cards advise against it")
    ap.add_argument("--format", default="", help="force this input format (prompts.FORMATS) for every job, e.g. "
                    "qwen3_6_nothink")
    ap.add_argument("--max-num-seqs", type=int, default=0, help="concurrent sequences (0: vLLM's default); hybrid "
                    "linear-attention models such as Qwen3.6 keep a state per sequence and need fewer")
    args = ap.parse_args()

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from common import MODELS
    from final_tests import aug_jobs, cx_jobs, score_any
    from prompts import FORMATS, NATIVE
    from reason_probe import jobs_for, parse as parse_json
    from run_vlm import is_correct, parse_answer

    model_id = MODELS[args.tag]
    probe_fmt = NATIVE.get(args.tag, "plain")
    jobs = []
    for s in args.sets:
        kind, _, rest = s.partition(":")
        if kind == "reason":
            for test, clip, level, truth, build in jobs_for(rest.split(",")):
                jobs.append({"kind": "probe", "test": test, "clip": clip, "level": level, "truth": truth, "build": build,
                             "fmt": probe_fmt})
        elif kind == "final":
            parts = rest.split(",")
            found = (aug_jobs() if "aug" in parts else []) + (cx_jobs() if "cx" in parts else [])
            for test, clip, level, truth, build in found:
                jobs.append({"kind": "probe", "test": test, "clip": clip, "level": level, "truth": truth, "build": build,
                             "fmt": probe_fmt})
        elif kind == "round":
            jobs += round_jobs(rest, args.tag)
    # skip what is already answered
    probe_out = ROOT / "results" / "research" / f"{args.run}__{args.tag}.jsonl"
    done = set()
    if probe_out.exists():
        done |= {("probe", r["test"], r["clip"], r["level"]) for r in map(json.loads, probe_out.read_text().splitlines())
                 if not r.get("error")}
    for run in {j["run"] for j in jobs if j["kind"] == "round"}:
        p = ROOT / "results" / f"priority_right__{run}__{args.tag}.jsonl"
        if p.exists():
            done |= {("round", run, r["clip"], r["prompt"], r["condition"]) for r in map(json.loads, p.read_text().splitlines())
                     if not r.get("error")}

    def key(j):
        return (("probe", j["test"], j["clip"], j["level"]) if j["kind"] == "probe"
                else ("round", j["run"], j["meta"]["clip"], j["prompt"], j["condition"]))
    jobs = [j for j in jobs if key(j) not in done]
    if args.format:
        for j in jobs:
            j["fmt"] = args.format
            if j["kind"] == "round":  # rebuild the round prompt in the forced format
                from prompts import build as _build
                meta, prompt, cond, clip_dir = j["meta"], j["prompt"], j["condition"], j["clip_dir"]
                j["build"] = (lambda prompt=prompt, cond=cond, clip_dir=clip_dir, meta=meta, f=args.format:
                              _build(prompt, cond, clip_dir, meta, None, f)[:2])
    print(f"== {args.tag} ({model_id}) {len(jobs)} queries", flush=True)
    if not jobs:
        return

    processor = AutoProcessor.from_pretrained(model_id)
    # our frames are at most 896 px square: capping the processor there changes none of them (as in run_vlm.load,
    # which pins 448/896 px frames to their own size) but keeps vLLM's memory profiling from assuming 16 MP images
    # (Cosmos-Reason1/2 are Qwen2.5-VL / Qwen3-VL fine-tunes with the same image processors)
    mm_kwargs = ({"size": {"shortest_edge": 3136, "longest_edge": 896 * 896}}
                 if model_id.startswith("Qwen/") or "Cosmos-Reason" in model_id else None)
    # Mistral repos (Ministral-3): vLLM requires the mistral_common tokenizer, which does not read the [IMG] placeholders
    # of a pre-rendered HF chat template, so their prompts go through llm.chat (messages with the frames as images, in
    # the order of the content list; the official Mistral format). The 16-clip round used the HF template instead.
    use_chat = model_id.startswith("mistralai/")
    tok_mode = {"tokenizer_mode": "mistral"} if use_chat else {}
    llm = LLM(model=model_id, tensor_parallel_size=args.tp, max_model_len=args.max_model_len, **tok_mode,
              gpu_memory_utilization=args.gpu_util, limit_mm_per_prompt={"image": 14, "video": 0},
              mm_processor_kwargs=mm_kwargs, enable_prefix_caching=True, seed=0,
              **({"max_num_seqs": args.max_num_seqs} if args.max_num_seqs else {}))
    thinking = ("Thinking" in model_id or probe_fmt == "qwen3_6") and args.format != "qwen3_6_nothink"
    decoding = {"temperature": 0.0}
    if args.card_sampling:
        from transformers import GenerationConfig
        gc = GenerationConfig.from_pretrained(model_id)
        decoding = {"temperature": gc.temperature, "top_p": gc.top_p, "top_k": gc.top_k, "seed": 0}
    print("decoding", decoding, flush=True)

    def max_new(fmt, kind):
        if args.max_new:
            return args.max_new
        if thinking:
            return 12288
        if kind == "round":
            return FORMATS[fmt]["max_new_tokens"] or 2048
        return 3072 if FORMATS[fmt].get("suffix") else 2048

    def prompt_text(content, fmt):
        spec = FORMATS[fmt]
        system = [{"role": "system", "content": [{"type": "text", "text": spec["system"]}]}] if spec["system"] else []
        return processor.apply_chat_template(system + [{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True, **spec["template"])

    def chat_messages(content, images, fmt):
        import base64
        import io
        spec, it, parts = FORMATS[fmt], iter(images), []
        for c in content:
            if c["type"] == "text":
                parts.append({"type": "text", "text": c["text"]})
            else:
                buf = io.BytesIO()
                next(it).save(buf, format="PNG")
                parts.append({"type": "image_url",
                              "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}})
        system = [{"role": "system", "content": spec["system"]}] if spec["system"] else []
        return system + [{"role": "user", "content": parts}]

    opens = {}
    for fmt in {j["fmt"] for j in jobs}:
        opens[fmt] = prompt_text([{"type": "text", "text": "?"}], fmt).rstrip().endswith("<think>")
    t_start = time.time()
    for i in range(0, len(jobs), args.chunk):
        chunk = jobs[i:i + args.chunk]
        reqs, params = [], []
        for j in chunk:
            content, images = j["build"]()
            fmt = j["fmt"]
            suffix = FORMATS[fmt].get("suffix")
            # the format's suffix (only cosmos_reason2 has one: its card's reasoning format) ends every prompt; rounds
            # with it start in the revision round tw1, so no earlier round row changes
            if suffix:
                content[-1] = {"type": "text", "text": content[-1]["text"] + "\n" + suffix}
            if use_chat:
                reqs.append(chat_messages(content, images, fmt))
            else:
                req = {"prompt": prompt_text(content, fmt)}
                if images:
                    req["multi_modal_data"] = {"image": images}
                reqs.append(req)
            pen = FORMATS[fmt]["repetition_penalty"]
            params.append(SamplingParams(**decoding, max_tokens=max_new(fmt, j["kind"]),
                                         **({"repetition_penalty": pen} if pen else {})))
        t0 = time.time()
        outs = llm.chat(reqs, params, use_tqdm=False) if use_chat else llm.generate(reqs, params, use_tqdm=False)
        secs = round((time.time() - t0) / len(chunk), 2)
        for j, o in zip(chunk, outs):
            ans = o.outputs[0].text
            n_in, n_out = len(o.prompt_token_ids), len(o.outputs[0].token_ids)
            hit_cap = o.outputs[0].finish_reason == "length"
            if j["kind"] == "probe":
                p = parse_json(ans) if not (opens[j["fmt"]] and "</think>" not in ans) else None
                row = {"test": j["test"], "clip": j["clip"], "level": j["level"], "truth": j["truth"], "parsed": p,
                       "answer": ans, "input_tokens": n_in, "output_tokens": n_out, "error": None, "hit_cap": hit_cap,
                       "backend": "vllm", "model": model_id, "format": j["fmt"], "seconds": secs,
                       "decoding": "card" if args.card_sampling else "greedy"}
                if p:
                    try:
                        row.update(score_any(j["test"], p, j["truth"]) if j["test"] != "ctl" else {
                            "control_ok": str(p.get("control", "")).lower() == j["truth"]["control"],
                            "give_way_ok": p.get("must_give_way") == j["truth"]["must_give_way"],
                            "verdict_ok": bool(p.get("violation")) == j["truth"]["violation"] and (
                                not j["truth"]["violation"] or p.get("violator") == j["truth"]["violator"])})
                    except (AttributeError, TypeError) as exc:
                        row["score_error"] = str(exc)[:200]
                path = probe_out
            else:
                meta = j["meta"]
                parsed = parse_answer(ans, opens[j["fmt"]])
                row = {"model": model_id, "quant": "fp8" if "FP8" in model_id else "bf16", "format": j["fmt"],
                       "scenario": "priority_right", "run": j["run"], "prompt": j["prompt"], "clip": meta["clip"],
                       "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"],
                       "seed": meta.get("seed"), "pair": meta.get("pair"),
                       "condition": j["condition"], "target": None, "label": meta["label"], "parsed": parsed,
                       "correct": is_correct(parsed, meta["label"]), "input_tokens": n_in, "output_tokens": n_out,
                       "error": None, "hit_cap": hit_cap, "batch": len(chunk), "seconds": secs, "backend": "vllm",
                       "decoding": "card" if args.card_sampling else "greedy",
                       "finished": datetime.now().isoformat(timespec="seconds"), "answer": ans}
                path = ROOT / "results" / f"priority_right__{j['run']}__{args.tag}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{min(i + args.chunk, len(jobs))}/{len(jobs)} done, {secs}s/query in this chunk, "
              f"{(time.time() - t_start) / 60:.1f} min total", flush=True)
    print(f"done {args.tag}", flush=True)
    # vLLM's engine and worker processes can outlive the main process (keeping the GPU and the log pipe), so end them
    try:
        import psutil
        for child in psutil.Process().children(recursive=True):
            child.kill()
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


if __name__ == "__main__":
    main()
