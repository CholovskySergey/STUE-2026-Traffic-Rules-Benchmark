"""Accuracy per (model, prompt) x condition from results/<scenario>__<run>__*.jsonl.

usage: python summarize.py dev1 [--clips "r000_*"] [--errors]
"""
import argparse
import fnmatch
import json
from collections import defaultdict
from pathlib import Path

from common import CONDITIONS


def said(p):
    if p is None:
        return "unparsed"
    if "violated" in p:
        return "says violated" if p["violated"] is True else "says complied" if p["violated"] is False else "abstain"
    if not isinstance(p.get("violation"), bool):
        return "abstain"
    return f"blames {p.get('violator')}" if p["violation"] else "no violation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--scenario", default="priority_right")
    ap.add_argument("--clips", nargs="+", default=["*"])
    ap.add_argument("--errors", action="store_true", help="also list every wrong answer")
    args = ap.parse_args()

    files = sorted((Path(__file__).parent / "results").glob(f"{args.scenario}__{args.run}__*.jsonl"))
    rows = [json.loads(line) for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if any(fnmatch.fnmatch(r["clip"], g) for g in args.clips)]
    rows = list({(r["model"], r["prompt"], r["condition"], r["clip"], r.get("target")): r
                 for r in rows}.values())  # retries win
    cols = sorted({(r["model"].split("/")[-1], r["prompt"]) for r in rows})
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    acc = defaultdict(lambda: [0, 0])
    for r in rows:
        for key in ((r["model"].split("/")[-1], r["prompt"], r["condition"]), (r["model"].split("/")[-1], r["prompt"], "all")):
            acc[key][0] += r["correct"]
            acc[key][1] += 1

    print("| condition | " + " | ".join(f"{m} {p}" for m, p in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for cond in conds + ["all"]:
        cells = [f"{acc[(m, p, cond)][0]}/{acc[(m, p, cond)][1]}" if acc[(m, p, cond)][1] else "-" for m, p in cols]
        print(f"| {cond} | " + " | ".join(cells) + " |")
    clips = {r["clip"]: r["label"] for r in rows}
    no_viol = sum(not lab["violation"] for lab in clips.values())
    print(f"\n{len(clips)} clips; always answering 'no violation' would score {no_viol}/{len(clips)} per condition.")

    per_car = [r for r in rows if r.get("target")]
    if per_car:  # per-car prompts: a clip counts as right only when both cars' answers are right
        both = defaultdict(list)
        for r in per_car:
            both[(r["model"].split("/")[-1], r["prompt"], r["condition"], r["clip"])].append(r["correct"])
        clip_acc = defaultdict(lambda: [0, 0])
        for (m, p, c, _), oks in both.items():
            if len(oks) == 2:
                clip_acc[(m, p, c)][0] += all(oks)
                clip_acc[(m, p, c)][1] += 1
        print("\nPer-car prompts, clip level (both cars right; table above counts single car questions):")
        for (m, p, c), (k, n) in sorted(clip_acc.items()):
            print(f"  {m} {p} {c}: {k}/{n}")

    if args.errors:
        print()
        for r in sorted(rows, key=lambda r: (r["model"], r["prompt"], r["condition"], r["clip"])):
            if not r["correct"]:
                truth = f"violation by {r['label']['violator']}" if r["label"]["violation"] else "no violation"
                print(f"{r['model'].split('/')[-1]:24s} {r['prompt']} {r['condition']:18s} {r['clip']:16s} "
                      f"said {said(r['parsed']):13s} truth {truth}{' ' + r['error'] if r.get('error') else ''}")


if __name__ == "__main__":
    main()
