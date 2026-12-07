"""Summarise research_probe.py results: share right per test and condition.
usage: python research_score.py r1"""
import collections
import json
import statistics
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "research"


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "r1"
    for f in sorted(OUT.glob(f"{run}__*.jsonl")):
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        print(f"#### {f.stem}")
        for test in dict.fromkeys(r["test"] for r in rows):
            by = collections.defaultdict(list)
            for r in rows:
                if r["test"] == test:
                    by[r["condition"]].append(r)
            print(f"## {test}")
            for cond, rs in sorted(by.items()):
                line = f"  {cond:28s} n={len(rs):4d} right={sum(r['ok'] for r in rs) / len(rs):5.0%}"
                if test == "ground":
                    boxes = [b for r in rs for b in r["boxes"].values() if b]
                    line += (f"  median IoU {statistics.median(b['iou'] for b in boxes):.2f}, median centre error "
                             f"{statistics.median(b['centre_px'] for b in boxes):.0f} px") if boxes else ""
                else:
                    said = collections.Counter(r["said"] for r in rs)
                    line += f"  said: {dict(said.most_common(5))}"
                print(line)


if __name__ == "__main__":
    main()
