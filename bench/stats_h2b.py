"""H2b, as pre-registered in results/revision/hypotheses.md: confirmatory replication of the Facts -> + Sides step for
Gemma-4-E4B and Q2.5-32B on 160 new twin clips (seeds 5-9, run tw2). Exact two-sided McNemar on the paired clips,
Holm over the two models, alpha 0.05; confirmed for a model if Holm p < 0.05 and b > c. The tw1 post-hoc result
(seeds 0-4) is printed beside it as exploratory.

usage: python stats_h2b.py [--out results/revision/stats_h2b.md]
"""
import argparse
import json
from pathlib import Path

from stats_old import mcnemar, wilson
from stats_rev import RES, SHORT, holm

MODELS = ["gemma4_e4b", "qwen25vl32b"]
LEVELS = [("transcript", "Transcript"), ("facts", "Facts"), ("sides", "+ Sides"), ("yielder", "+ Yields")]


def ladder(run, tag):
    f = RES / "research" / f"{run}__{tag}.jsonl"
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {(r["level"], r["clip"]): r for r in rows if r.get("test") == "tfacts" and not r.get("error")}


def mc(by):
    clips = sorted({c for (lv, c) in by if lv == "facts"} & {c for (lv, c) in by if lv == "sides"})
    f = {c: bool(by[("facts", c)].get("verdict_ok")) for c in clips}
    s = {c: bool(by[("sides", c)].get("verdict_ok")) for c in clips}
    b = sum(s[c] and not f[c] for c in clips)
    c_ = sum(f[c] and not s[c] for c in clips)
    return len(clips), sum(f.values()), sum(s.values()), b, c_, mcnemar(b, c_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_h2b.md"))
    args = ap.parse_args()
    md = ["# H2b: replication of the Facts -> + Sides step on new clips (seeds 5-9, run tw2)", "",
          "Pre-registered in results/revision/hypotheses.md before the run. Exact two-sided McNemar, Holm over the two "
          "models, alpha 0.05; confirmed if Holm p < 0.05 and b > c. b: clips right only with + Sides; c: right only "
          "with Facts.", "", "## Facts ladder (verdict [95% CI]; must give way)", "",
          "| model | clips | " + " | ".join(l for _, l in LEVELS) + " |", "|---|---|" + "---|" * len(LEVELS)]
    tests = {}
    for tag in MODELS:
        by = ladder("tw2", tag)
        cells = []
        for key, _ in LEVELS:
            rs = [r for (lv, _), r in by.items() if lv == key]
            n, kv, kg = len(rs), sum(bool(r.get("verdict_ok")) for r in rs), sum(bool(r.get("give_way_ok")) for r in rs)
            lo, hi = wilson(kv, n)
            cells.append(f"{kv / n:.0%} [{lo:.0%}, {hi:.0%}]; {kg / n:.0%}")
        n = len({c for (_, c) in by})
        md.append(f"| {SHORT[tag]} | {n} | " + " | ".join(cells) + " |")
        tests[tag] = mc(by)
    adj = holm({t: v[5] for t, v in tests.items()})
    md += ["", "## H2b test", "", "| model | facts | + sides | b / c | p | Holm p | confirmed | tw1 (seeds 0-4, exploratory) |",
           "|---|---|---|---|---|---|---|---|"]
    for tag, (n, kf, ks, b, c_, p) in tests.items():
        n1, kf1, ks1, b1, c1, p1 = mc(ladder("tw1", tag))
        ok = adj[tag] < 0.05 and b > c_
        md.append(f"| {SHORT[tag]} | {kf / n:.0%} | {ks / n:.0%} | {b} / {c_} | {p:.2g} | {adj[tag]:.2g} | "
                  f"{'yes' if ok else 'no'} | {kf1 / n1:.0%} -> {ks1 / n1:.0%}, {b1} / {c1}, p {p1:.2g} |")
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
