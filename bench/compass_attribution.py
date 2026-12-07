"""Does a model look at the compass? Three kinds of evidence for one Qwen-family model on the turned frames
(render_variants "rotate"), each asked two questions:
  arm     "On which road arm is the red car?" needs the compass, since the picture is not north-up
  corner  "Toward which corner does north point?" reads the compass itself (the positive control)

1. attention: from the position that produces the answer to the image tokens, per layer (heads averaged): the
   share on the compass rose's tokens, on car A's and on car B's, against their share of the image ("enrichment" =
   attention share / area share; 1 = no more than an average image token)
2. gradient saliency: |gradient x input| of the answer's log-probability on each image patch, summed per token
3. counterfactual compass (the causal test): the same scene with the needle pointing to each of the four diagonals,
   or no compass. Probabilities of the four answers are scored by teacher forcing; a model that uses the compass must
   move its answer with the needle, one that ignores it gives the same distribution whatever the needle shows.

usage: python compass_attribution.py --model qwen3vl8b     (results: results/research/attribution/<model>.json, sheets)
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image, ImageDraw

from make_priority_right import OUT as SCENES, where
from render_variants import VARIANTS, compass_rose, render

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "research" / "attribution"
PX = 448
DIAGONALS = (45, 135, 225, 315)
CORNER = {45: "top-left", 135: "bottom-left", 225: "bottom-right", 315: "top-right"}
INTRO = ("A bird's-eye view of a road junction, seen from straight above. The picture is not north-up: the compass in "
         "the top-right corner shows which way north is. Each car's front is marked by a light-blue stripe (its "
         "windscreen). ")
QUESTIONS = {
    "arm": (INTRO + "On which road arm is the red car: the north, east, south or west arm? Answer with one word.",
            ["north", "east", "south", "west"]),
    "corner": (INTRO + "Toward which corner of the picture does north point: top-left, top-right, bottom-left or "
                       "bottom-right? Answer with the corner only.", ["top-left", "top-right", "bottom-left", "bottom-right"]),
}


def frame(states, tracks, t, deg, needle):
    """The scene turned by `deg`, with the compass needle at `needle` degrees (None: no compass)."""
    big = math.ceil(PX * math.sqrt(2) / 2) * 2
    scene = render(states, tracks, t, None, {**VARIANTS["rot45"], "rotate": 0, "osd": False}, big)
    lo = (big - PX) // 2
    img = scene.rotate(deg, resample=Image.BICUBIC).crop((lo, lo, lo + PX, lo + PX))
    compass_rose(img, t, needle if needle is not None else 0, rose=needle is not None)
    return img


def car_pixel(st, deg):
    """Where a car's centre lands in a frame turned by `deg` (image x right, y down)."""
    big = math.ceil(PX * math.sqrt(2) / 2) * 2
    dx, dy = (st["x"] + 30) / 60 * big - big / 2, (30 - st["y"]) / 60 * big - big / 2
    th = math.radians(deg)
    return PX / 2 + dx * math.cos(th) + dy * math.sin(th), PX / 2 - dx * math.sin(th) + dy * math.cos(th)


def load(tag, device="cuda"):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from common import MODELS

    mid = MODELS[tag]
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                                                        device_map={"": 0 if device == "cuda" else "cpu"},
                                                        attn_implementation="eager").eval()
    model.requires_grad_(False)
    pixels = PX * PX
    proc = AutoProcessor.from_pretrained(mid, size={"shortest_edge": pixels, "longest_edge": pixels})
    proc.tokenizer.padding_side = "right"
    return model, proc


def encode(proc, img, question, answer=None, system=None):
    msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + \
           [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return text + (answer or "")


def answer_probs(model, proc, img, question, candidates, system):
    """Probability of each candidate answer (teacher forced, casing variants summed), renormalised over candidates."""
    variants = [(c, v) for c in candidates for v in dict.fromkeys((c, c.capitalize(), c.replace("-", " "),
                                                                   c.replace("-", " ").capitalize()))]
    prompt = encode(proc, img, question, system=system)
    n_prompt = proc(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    texts = [prompt + v for _, v in variants]
    inp = proc(text=texts, images=[img] * len(texts), return_tensors="pt", padding=True).to(model.device)
    with torch.inference_mode():
        logp = torch.log_softmax(model(**inp).logits.float(), dim=-1)
    scores = {}
    for k, (c, _) in enumerate(variants):
        ids = inp["input_ids"][k]
        end = int(inp["attention_mask"][k].sum())
        lp = sum(logp[k, i - 1, ids[i]].item() for i in range(n_prompt, end))
        scores[c] = np.logaddexp(scores.get(c, -np.inf), lp)
    z = np.logaddexp.reduce(list(scores.values()))
    return {c: float(np.exp(s - z)) for c, s in scores.items()}


def maps(model, proc, img, question, answer, system):
    """Attention (per layer, heads averaged) and gradient saliency on the image-token grid, at the position that
    produces `answer`'s first token."""
    prompt = encode(proc, img, question, system=system)
    inp = proc(text=[prompt], images=[img], return_tensors="pt").to(model.device)
    grid = inp["image_grid_thw"][0].tolist()
    h, w = grid[1] // 2, grid[2] // 2
    img_pos = (inp["input_ids"][0] == model.config.image_token_id).nonzero().flatten()
    assert len(img_pos) == h * w, (len(img_pos), h, w)
    with torch.inference_mode():
        out = model(**inp, output_attentions=True)
    att = torch.stack([a[0, :, -1, :].float().mean(0) for a in out.attentions])  # layers x keys
    att_img = att[:, img_pos]
    att_img = (att_img / att_img.sum(1, keepdim=True)).cpu().numpy().reshape(len(att), h, w)
    target = proc.tokenizer(answer.capitalize(), add_special_tokens=False)["input_ids"][0]
    pv = inp["pixel_values"].detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(**{**inp, "pixel_values": pv}).logits[0, -1].float()
        torch.log_softmax(logits, -1)[target].backward()
    sal = (pv.grad * pv).detach().abs().sum(1).float().reshape(h * w, 4).sum(1).cpu().numpy().reshape(h, w)
    return att_img, sal / sal.sum(), h, w


def region_masks(h, w, st_a, st_b, deg):
    tok = PX / w
    centres = np.stack(np.meshgrid((np.arange(w) + 0.5) * tok, (np.arange(h) + 0.5) * tok), -1)  # (h, w, 2) x, y
    r, cx, cy = 32, PX - 32 - 5, 32 + 5  # the rose, as compass_rose draws it at 448 px
    rose = (np.abs(centres[..., 0] - cx) <= r + tok / 2) & (np.abs(centres[..., 1] - cy) <= r + tok / 2)
    out = {"compass": rose}
    for name, st in (("car A", st_a), ("car B", st_b)):
        px, py = car_pixel(st, deg)
        out[name] = np.hypot(centres[..., 0] - px, centres[..., 1] - py) <= max(tok, 26)
    return out


def overlay(img, grid, title):
    g = grid / grid.max()
    heat = Image.fromarray((g * 255).astype(np.uint8)).resize(img.size, Image.NEAREST)
    red = Image.new("RGB", img.size, (255, 0, 0))
    out = Image.composite(red, img.convert("RGB"), heat.point(lambda v: int(v * 0.75)))
    ImageDraw.Draw(out).text((6, img.height - 16), title, fill="white")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl8b")
    ap.add_argument("--t", type=float, default=3.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N clips only (a smoke test)")
    args = ap.parse_args()
    from prompts import FORMATS, NATIVE

    while args.device == "cuda" and torch.cuda.mem_get_info()[0] < 26 * 2 ** 30:  # a probe round may share the GPU
        time.sleep(15)
    OUT.mkdir(parents=True, exist_ok=True)
    system = FORMATS[NATIVE.get(args.model, "plain")]["system"]
    model, proc = load(args.model, args.device)
    rows, sheet_tiles = [], []
    for d in sorted(p for p in SCENES.iterdir() if p.is_dir())[:args.limit]:
        tracks = json.loads((d / "tracks.json").read_text(encoding="utf-8"))
        states = {n: tr[f"{args.t:.1f}"] for n, tr in tracks.items()}
        arm = where(states["A"])
        if not arm.startswith("on the"):
            continue
        truth = {"arm": arm.split()[2]}
        for deg in DIAGONALS:
            truth["corner"] = CORNER[deg]
            base = frame(states, tracks, args.t, deg, deg)
            for q, (question, cands) in QUESTIONS.items():
                probs = {str(n): answer_probs(model, proc, frame(states, tracks, args.t, deg, n), question, cands, system)
                         for n in (*DIAGONALS, None)}
                answer = max(probs[str(deg)], key=probs[str(deg)].get)
                att, sal, h, w = maps(model, proc, base, question, answer, system)
                masks = region_masks(h, w, states["A"], states["B"], deg)
                row = {"clip": d.name, "deg": deg, "question": q, "truth": truth[q], "answer": answer, "probs": probs,
                       "attention": {k: att[:, m].sum(1).tolist() for k, m in masks.items()},
                       "saliency": {k: float(sal[m].sum()) for k, m in masks.items()},
                       "area": {k: float(m.mean()) for k, m in masks.items()}}
                rows.append(row)
                if d.name == "r000_left_viol":
                    late = att[len(att) // 2:].mean(0)
                    sheet_tiles += [overlay(base, late, f"{q}, {deg} deg: attention"), overlay(base, sal, f"{q}, {deg} deg: gradient")]
                print(f"{d.name} turned {deg:3d} {q:6s} answer {answer:12s} truth {truth[q]:12s} "
                      f"compass attn x{np.mean(row['attention']['compass'][len(att) // 2:]) / row['area']['compass']:.1f} "
                      f"grad x{row['saliency']['compass'] / row['area']['compass']:.1f}", flush=True)
    (OUT / f"{args.model}.json").write_text(json.dumps(rows), encoding="utf-8")
    if sheet_tiles:
        sheet = Image.new("RGB", (4 * PX, (len(sheet_tiles) + 3) // 4 * PX), "white")
        for i, tile in enumerate(sheet_tiles):
            sheet.paste(tile, ((i % 4) * PX, (i // 4) * PX))
        sheet.save(OUT / f"{args.model}_maps.png")
    summarise(rows, args.model)


def summarise(rows, tag):
    """Mean enrichment of attention (late layers) and saliency per region, and the counterfactual test."""
    out = {}
    for q in QUESTIONS:
        rs = [r for r in rows if r["question"] == q]
        if not rs:
            continue
        n_layers = len(rs[0]["attention"]["compass"])
        res = {}
        for region in ("compass", "car A", "car B"):
            res[region] = {
                "attention_late_x": float(np.mean([np.mean(r["attention"][region][n_layers // 2:]) / r["area"][region] for r in rs])),
                "attention_by_layer_x": [float(np.mean([r["attention"][region][l] / r["area"][region] for r in rs])) for l in range(n_layers)],
                "gradient_x": float(np.mean([r["saliency"][region] / r["area"][region] for r in rs]))}
        # counterfactual: does the answer follow the needle? For each scene, the answer each needle implies
        moved, follows, tv = 0, 0, []
        for r in rs:
            dists = {n: r["probs"][str(n)] for n in (*DIAGONALS, None)}
            tops = {n: max(p, key=p.get) for n, p in dists.items()}
            moved += len(set(tops[n] for n in DIAGONALS)) > 1
            base = dists[r["deg"]]
            tv += [0.5 * sum(abs(base[c] - dists[n][c]) for c in base) for n in (*DIAGONALS, None) if n != r["deg"]]
            if q == "corner":
                follows += sum(tops[n] == CORNER[n] for n in DIAGONALS)
        res["counterfactual"] = {"scenes": len(rs), "answer_changes_with_needle": moved,
                                 "mean_total_variation": float(np.mean(tv)), "max_total_variation": float(np.max(tv))}
        if q == "corner":
            res["counterfactual"]["answer_matches_needle"] = f"{follows} of {4 * len(rs)}"
        res["accuracy_true_needle"] = float(np.mean([r["answer"] == r["truth"] for r in rs]))
        out[q] = res
    (OUT / f"{tag}_summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for q, res in out.items():
        print(f"\n## {q}: accuracy with the true needle {res['accuracy_true_needle']:.0%}")
        for region in ("compass", "car A", "car B"):
            print(f"  {region:8s} attention (late layers) x{res[region]['attention_late_x']:.2f} of its area share, "
                  f"gradient x{res[region]['gradient_x']:.2f}")
        print("  counterfactual:", res["counterfactual"])


if __name__ == "__main__":
    main()
