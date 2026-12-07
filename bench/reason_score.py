"""Summary tables of reason_probe.py runs (and the fine-tuning check, lora_train.py).

usage: python reason_score.py q1 q2 [--lora]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "results" / "research"
LORA = ROOT / "results" / "lora"
ORDER = {"transcript": 0, "facts": 1, "sides": 2, "yielder": 3, "base": 0, "all": 1, "all_transcript": 2,
         "stop_arms": 0, "stop_road": 1, "off_told": 2}


def table(run):
    for path in sorted(RESEARCH.glob(f"{run}__*.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        groups = defaultdict(list)
        for r in rows:
            cars = "3 cars" if "3car" in r["clip"] else "2 cars"
            groups[(r["test"], cars, r["level"])].append(r)
        print(f"### {path.stem.split('__')[1]}  ({run})")
        print(f"  {'test':5s} {'clips':6s} {'level':15s} {'n':>3s} {'json':>5s} {'control':>8s} {'give way':>9s} "
              f"{'order':>6s} {'verdict':>8s}")
        for (test, cars, level), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], ORDER.get(kv[0][2], 9))):
            def frac(key):
                if not any(key in r for r in rs):
                    return "-"
                return f"{sum(bool(r.get(key)) for r in rs)}"
            print(f"  {test:5s} {cars:6s} {level:15s} {len(rs):3d} {sum(r['parsed'] is not None for r in rs):5d} "
                  f"{frac('control_ok'):>8s} {frac('give_way_ok'):>9s} {frac('order_ok'):>6s} {frac('verdict_ok'):>8s}")


def lora():
    print("### fine-tuning check (Qwen3-VL-2B, LoRA; benchmark prompt u2, input bev_seq)")
    for d in sorted(p for p in LORA.iterdir() if (p / "eval_summary.json").exists()):
        s = json.loads((d / "eval_summary.json").read_text())
        cfg = json.loads((d / "train_config.json").read_text()) if (d / "train_config.json").exists() else {}
        print(f"  {d.name:11s} " + "  ".join(f"{k} {v['correct']}/{v['n']} (json {v['parsed']}) {v['by_rotation']}"
                                             for k, v in s.items())
              + (f"   [train: {cfg.get('clips')} clips, rotations {cfg.get('rotations')}, "
                 f"{cfg.get('epochs')} ep, shuffled {cfg.get('shuffle_labels')}]" if cfg else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--lora", action="store_true")
    args = ap.parse_args()
    for run in args.runs:
        table(run)
    if args.lora:
        lora()


if __name__ == "__main__":
    main()
