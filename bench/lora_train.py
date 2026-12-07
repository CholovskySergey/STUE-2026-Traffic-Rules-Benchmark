"""Fine-tuning check: is the benchmark learnable from its own input at all? If a small VLM fine-tuned on randomised
clips of the same junction (make_train_clips.py) solves the held-out benchmark clips, the zero-shot failures are
failures of the models, not of an input that lacks the needed information; if it also fails, the setup itself is
suspect. Controls make the check falsifiable:
  shuffled labels   the same clips with the training answers permuted: must stay at chance on the benchmark
  shuffled frames   the benchmark clips with their 13 frames put in a random order (time labels kept in place):
                    a model that reads the order of events must drop to chance there
  held-out rotation train on rotations 0, 90 and 180 only and score rotation 270 apart: geometry it never saw
LoRA (r 16, alpha 32) on the language model's attention and MLP projections of Qwen3-VL-2B; the vision tower stays
frozen. Prompt: the benchmark's own u2 prompt on input bev_seq (448 px frames, format "plain", built by prompts.build);
target: a short worked answer ending in the FINAL line (make_train_clips.worked_answer).

usage: python lora_train.py train <name> [--rotations 0 90 180 270] [--shuffle-labels] [--epochs 2]
       python lora_train.py eval <name or "base"> [--sets bench bench_shuf test car3] [--force]
       (adapters and scores in results/lora/<name>/)
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/peft_pkgs")  # peft lives outside the pinned venv

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "scenes" / "train_priority_right"
SETS = {"bench": ROOT / "scenes" / "priority_right", "bench_shuf": ROOT / "scenes" / "priority_right",
        "test": ROOT / "scenes" / "test_priority_right", "car3": ROOT / "scenes" / "priority_right3"}
OUT = ROOT / "results" / "lora"
BASE = "qwen3vl2b"
TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def clip_dirs(root):
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists())


def three_car(content):
    """The u2 bev_seq prompt for the three-car clips: the same text with car C (green) added."""
    out = []
    for c in content:
        if c["type"] == "text":
            t = c["text"].replace("Two cars take part: car A is the RED car labelled 'A', car B is the BLUE car "
                                  "labelled 'B'.", "Three cars take part: car A is the RED car labelled 'A', car B is "
                                  "the BLUE car labelled 'B', car C is the GREEN car labelled 'C'.")
            t = t.replace("did car A (red) or car B (blue) break", "did car A (red), car B (blue) or car C (green) break")
            t = t.replace('"violator": "A" or "B" or null', '"violator": "A" or "B" or "C" or null')
            c = {**c, "text": t}
        out.append(c)
    return out


def item(clip_dir, set_name="bench", seed=0):
    from prompts import build

    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    content, images, _ = build("u2", "bev_seq", clip_dir, meta, fmt="plain")
    if set_name == "car3":
        content = three_car(content)
        assert "car C is the GREEN car" in "".join(c.get("text", "") for c in content)
    if set_name == "bench_shuf":  # same prompt, frames in a random order
        order = list(range(len(images)))
        random.Random(f"{seed}{clip_dir.name}").shuffle(order)
        images = [images[i] for i in order]
    return meta, content, images


def train(args):
    import torch
    from peft import LoraConfig, get_peft_model

    import run_vlm as rv
    from common import MODELS
    from prompts import SYSTEM_PLAIN

    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    clips = [p for p in clip_dirs(TRAIN) if int(p.name[1:4]) in args.rotations]
    metas = {p: json.loads((p / "meta.json").read_text(encoding="utf-8")) for p in clips}
    targets = {p: metas[p]["target"] for p in clips}
    if args.shuffle_labels:  # the answers permuted over the clips: inputs and answers no longer belong together
        perm = list(clips)
        random.Random(args.seed).shuffle(perm)
        targets = {p: metas[q]["target"] for p, q in zip(clips, perm)}
    model, processor = rv.load(MODELS[BASE], "bf16")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS))
    model.print_trainable_parameters()
    end = "<|im_end|>"

    class Clips(torch.utils.data.Dataset):
        def __len__(self):
            return len(clips)

        def __getitem__(self, i):
            p = clips[i]
            _, content, images = item(p)
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PLAIN}]},
                    {"role": "user", "content": content}]
            prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = processor(text=[prompt + targets[p] + end], images=images, return_tensors="pt",
                            images_kwargs={"size": {"shortest_edge": 448 * 448, "longest_edge": 448 * 448}})
            n_target = len(processor.tokenizer(targets[p] + end, add_special_tokens=False)["input_ids"])
            labels = enc["input_ids"].clone()
            labels[:, :-n_target] = -100
            enc["labels"] = labels
            return dict(enc)

    rng = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(Clips(), batch_size=None, shuffle=True, num_workers=8, generator=rng,
                                         persistent_workers=True)
    first = Clips()[0]
    kept = first["input_ids"][0][first["labels"][0] != -100]
    print("target tokens of the first clip:", repr(processor.tokenizer.decode(kept)), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = math.ceil(len(clips) * args.epochs / args.accum)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm))))
    model.train()
    log = (out / "train.log").open("a", encoding="utf-8")
    t0, step, seen, running = time.time(), 0, 0, []
    for epoch in range(args.epochs):
        for batch in loader:
            batch = {k: v.to(model.device) for k, v in batch.items()}
            loss = model(**batch).loss / args.accum
            loss.backward()
            running.append(loss.item() * args.accum)
            seen += 1
            if seen % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or step == steps:
                    msg = (f"epoch {epoch} step {step}/{steps} loss {sum(running) / len(running):.4f} "
                           f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s")
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()
                    running = []
    model.save_pretrained(out)
    (out / "train_config.json").write_text(json.dumps({
        "base": MODELS[BASE], "clips": len(clips), "rotations": args.rotations, "shuffle_labels": args.shuffle_labels,
        "epochs": args.epochs, "lr": args.lr, "accum": args.accum, "seed": args.seed, "lora": {"r": 16, "alpha": 32,
        "dropout": 0.05, "targets": TARGETS}, "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    print(f"saved {out}", flush=True)


def evaluate(args):
    import torch

    import run_vlm as rv
    from common import MODELS

    model, processor = rv.load(MODELS[BASE], "bf16")
    if args.name != "base":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, OUT / args.name).merge_and_unload().eval()
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    max_new = 1536 if args.name == "base" else 512
    summary = {}
    adapter = out / "adapter_model.safetensors"
    for set_name in args.sets:
        done = out / f"eval_{set_name}.jsonl"
        if not args.force and done.exists() and (args.name == "base" or done.stat().st_mtime > adapter.stat().st_mtime):
            print(f"{set_name}: already scored (--force to redo)", flush=True)
            continue
        rows = []
        dirs = clip_dirs(SETS[set_name])
        for i in range(0, len(dirs), 8):
            part = [item(d, set_name) for d in dirs[i:i + 8]]
            answers = rv.generate_batch(model, processor, [(c, im, None) for _, c, im in part], max_new, "plain", 448)
            for d, (meta, _, _), (ans, n_in, n_out, err) in zip(dirs[i:i + 8], part, answers):
                parsed = rv.parse_answer(ans)
                rows.append({"set": set_name, "clip": d.name, "rotation": meta.get("rotation"),
                             "kind": meta.get("kind", meta.get("twin")), "label": meta["label"], "parsed": parsed,
                             "correct": rv.is_correct(parsed, meta["label"]), "answer": ans, "output_tokens": n_out,
                             "error": err})
        with (out / f"eval_{set_name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        by_rot = {}
        for r in rows:
            by_rot.setdefault(r["rotation"], []).append(r["correct"])
        summary[set_name] = {"correct": sum(r["correct"] for r in rows), "n": len(rows),
                             "parsed": sum(r["parsed"] is not None for r in rows),
                             "by_rotation": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_rot.items())}}
        print(set_name, summary[set_name], flush=True)
        torch.cuda.empty_cache()
    old = json.loads((out / "eval_summary.json").read_text()) if (out / "eval_summary.json").exists() else {}
    (out / "eval_summary.json").write_text(json.dumps({**old, **summary}, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("name")
    ap.add_argument("--rotations", type=int, nargs="+", default=[0, 90, 180, 270])
    ap.add_argument("--shuffle-labels", action="store_true")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="eval: score sets that were already scored again")
    ap.add_argument("--sets", nargs="+", default=["bench", "bench_shuf", "test", "car3"], choices=list(SETS))
    args = ap.parse_args()
    train(args) if args.mode == "train" else evaluate(args)


if __name__ == "__main__":
    main()
