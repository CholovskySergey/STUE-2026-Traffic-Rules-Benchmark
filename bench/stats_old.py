"""Uncertainty of the submitted paper's 16-clip results (revision, 2026-11-29): which claims survive at this size.

Main round (Table 2): a model's answers pool 16 clips x 3 prompts x several inputs, so they are not independent.
Intervals therefore come from a bootstrap over the 8 minimal pairs (rotation x side; both twins and every prompt and
input of a pair stay together), 10,000 resamples, percentile 95%. Paired model comparisons resample the same pairs
for both models. Facts ladder (Table 3): one answer per clip and level, so Wilson intervals over the 16 clips,
exact binomial tests against 50%, and exact McNemar tests between levels.

usage: python stats_old.py [--out results/revision/stats_old.md]
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from final_score import NAMES, RES, rows

B = 10_000
MAIN_RUN = {"nat1", "uni1"}  # Table 2: native format where the model has one (nat1), else uniform (uni1)


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)  # clamped: rounding gave -0% at k = 0


def binom_tail(k, n, p=0.5):
    """P(X >= k) for X ~ Bin(n, p)."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def mcnemar(b, c):
    """Exact two-sided McNemar p from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def main_rows():
    """tag -> rows of the Table 2 round (nat1 if the model has it, else uni1), blind and video excluded."""
    by = defaultdict(dict)
    for f in sorted(RES.glob("priority_right__*__*.jsonl")):
        run, tag = f.stem.split("__")[1:]
        if run not in MAIN_RUN:
            continue
        rs = {(r["prompt"], r["condition"], r["clip"]): r for r in rows(f) if not r.get("error")}
        rs = [r for r in rs.values() if r["condition"] != "blind" and "video" not in r["condition"]]
        if rs:
            by[tag][run] = rs
    return {tag: (runs.get("nat1") or runs["uni1"]) for tag, runs in by.items()}


def pair_key(r):
    return (r["rotation"], r["side"])


def metrics(rs):
    """acc, twin-pair acc, acc right, acc left over a list of rows (pairs complete per prompt and condition)."""
    acc = sum(bool(r["correct"]) for r in rs) / len(rs)
    tw = defaultdict(dict)
    for r in rs:
        tw[(r["prompt"], r["condition"], r["rotation"], r["side"])][r["twin"]] = bool(r["correct"])
    full = [v for v in tw.values() if len(v) == 2]
    pair = sum(all(v.values()) for v in full) / max(1, len(full))
    side = {s: [bool(r["correct"]) for r in rs if r["side"] == s] for s in ("right", "left")}
    return {"acc": acc, "pair": pair, "right": sum(side["right"]) / max(1, len(side["right"])),
            "left": sum(side["left"]) / max(1, len(side["left"]))}


def boot(groups, fn, rng):
    """Percentile 95% interval of fn(resampled rows), resampling whole groups."""
    keys = list(groups)
    vals = []
    for _ in range(B):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in groups[k]]
        vals.append(fn(sample))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1], vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_old.md"))
    args = ap.parse_args()
    rng = random.Random(0)
    md = ["# Uncertainty of the 16-clip results (submitted paper)", "",
          "Bootstrap over the 8 minimal pairs, 10,000 resamples, 95% percentile intervals. "
          "P(>50%): share of resamples with accuracy above 50%.", "",
          "## Table 2 (main round)", "",
          "| model | n answers | acc [95% CI] | P(acc > 50%) | twin pair [95% CI] | right - left [95% CI] |",
          "|---|---|---|---|---|---|"]
    data = main_rows()
    summary = {}
    for tag in [t for t in NAMES if t in data]:
        rs = data[tag]
        groups = defaultdict(list)
        for r in rs:
            groups[pair_key(r)].append(r)
        m = metrics(rs)
        lo, hi, vals = boot(groups, lambda s: metrics(s)["acc"], rng)
        p_above = sum(v > 0.5 for v in vals) / B
        plo, phi, _ = boot(groups, lambda s: metrics(s)["pair"], rng)
        glo, ghi, _ = boot(groups, lambda s: (lambda m: m["right"] - m["left"])(metrics(s)), rng)
        summary[tag] = {**m, "acc_ci": (lo, hi), "pair_ci": (plo, phi), "gap_ci": (glo, ghi), "p_above_50": p_above}
        md.append(f"| {NAMES[tag]} | {len(rs)} | {m['acc']:.0%} [{lo:.0%}, {hi:.0%}] | {p_above:.3f} | "
                  f"{m['pair']:.0%} [{plo:.0%}, {phi:.0%}] | {m['right'] - m['left']:+.0%} [{glo:+.0%}, {ghi:+.0%}] |")

    # paired comparisons of the screening set's small-sample claims
    md += ["", "## Small-sample comparisons of the screening set (paired bootstrap over the same 8 pairs)", "",
           "| comparison | metric | difference [95% CI] | interval excludes 0 |", "|---|---|---|---|"]
    comps = [("qwen3vl235b", "qwen3vl32b", "acc"), ("cosmosreason1_7b", "qwen25vl7b", "acc"),
             ("qwen3vl8b", "qwen3vl2b", "pair"), ("qwen3vl32b", "qwen3vl8b", "pair"),
             ("qwen3vl235b", "qwen3vl32b", "pair"), ("qwen25vl32b", "qwen25vl7b", "pair")]
    for a, b, met in comps:
        if a not in data or b not in data:
            continue
        ga, gb = defaultdict(list), defaultdict(list)
        for r in data[a]:
            ga[pair_key(r)].append(r)
        for r in data[b]:
            gb[pair_key(r)].append(r)
        keys = sorted(set(ga) & set(gb))
        diffs = []
        for _ in range(B):
            ks = rng.choices(keys, k=len(keys))
            sa = [r for k in ks for r in ga[k]]
            sb = [r for k in ks for r in gb[k]]
            diffs.append(metrics(sa)[met] - metrics(sb)[met])
        diffs.sort()
        d = metrics(data[a])[met] - metrics(data[b])[met]
        lo, hi = diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]
        md.append(f"| {NAMES[a]} - {NAMES[b]} | {met} | {d:+.0%} [{lo:+.0%}, {hi:+.0%}] | "
                  f"{'yes' if lo > 0 or hi < 0 else 'no'} |")

    # facts ladder (two-car clips): one answer per clip and level
    md += ["", "## Table 3 (facts ladder, 16 two-car clips; verdict)", "",
           "| model | level | correct | acc [Wilson 95%] | exact p (acc > 50%) |", "|---|---|---|---|---|"]
    ladder = defaultdict(dict)
    two_car = {p.name for p in (RES.parent / "scenes" / "priority_right").iterdir() if p.is_dir()}
    for f in sorted((RES / "research").glob("*__*.jsonl")):
        run, tag = f.stem.split("__")
        if run not in ("fin1", "q1", "q2"):
            continue
        for r in rows(f):
            if r.get("test") != "facts" or r.get("error") or r["clip"] not in two_car:
                continue
            ladder[tag][(r["level"], r["clip"])] = bool(r.get("verdict_ok"))
    mcn = []
    for tag in [t for t in NAMES if t in ladder]:
        for level in ("transcript", "facts", "sides", "yielder"):
            v = [ok for (lv, _), ok in ladder[tag].items() if lv == level]
            if not v:
                continue
            k, n = sum(v), len(v)
            lo, hi = wilson(k, n)
            md.append(f"| {NAMES[tag]} | {level} | {k}/{n} | {k / n:.0%} [{lo:.0%}, {hi:.0%}] | {binom_tail(k, n):.4f} |")
        f_ = {c: ok for (lv, c), ok in ladder[tag].items() if lv == "facts"}
        s_ = {c: ok for (lv, c), ok in ladder[tag].items() if lv == "sides"}
        common = sorted(set(f_) & set(s_))
        if common:
            b = sum(s_[c] and not f_[c] for c in common)
            c_ = sum(f_[c] and not s_[c] for c in common)
            mcn.append(f"| {NAMES[tag]} | {b} | {c_} | {mcnemar(b, c_):.4f} |")
    md += ["", "Facts -> + Sides (exact McNemar; b: right only with sides, c: right only with facts)", "",
           "| model | b | c | p |", "|---|---|---|---|"] + mcn
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    (Path(args.out).with_suffix(".json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
