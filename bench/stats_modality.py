"""Exploratory (post hoc, not in hypotheses.md): do models prefer an input modality, and does the preference differ
between models, or between a domain fine-tune and its base? Revision round tw1, 160 clips / 80 pairs, all 14 models.

Because a constant answer gains verdict accuracy on some inputs (always 'no violation' scores 50%), preference is
judged on twin-pair success (both items of a minimal pair right), which a constant answer never reaches; verdict
accuracy is shown beside it.
- Within a model: Cochran's Q over the three inputs (paired by pair, or by clip for verdicts), df = 2.
- Between models: the difference between two inputs (e.g. pole - transcript) per model, with a bootstrap interval
  over pairs, and, for two models, the difference of those differences (bootstrap over the same pairs).

usage: python stats_modality.py [--out results/revision/stats_modality.md]
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from stats_rev import MODELS, RES, SHORT, pair_of

INPUTS = {"transcript": "Transcript", "bev_seq": "Bird's-eye", "pole_pole6": "Pole camera"}
B = 10_000


def load(tag):
    rows = [json.loads(l) for l in (RES / f"priority_right__tw1__{tag}.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {}
    for r in rows:
        if r["condition"] in INPUTS and not r.get("error"):
            out[(r["condition"], r["clip"])] = r
    return out


def pair_success(rows, cond):
    by = defaultdict(dict)
    for (c, clip), r in rows.items():
        if c == cond:
            by[pair_of(clip)][r["twin"]] = bool(r["correct"])
    return {p: all(v.values()) for p, v in by.items() if len(v) == 2}


def cochran_q(table):
    """table: list of rows, each a list of 0/1 over k conditions. Returns (Q, p) with df = k - 1."""
    k = len(table[0])
    cols = [sum(r[j] for r in table) for j in range(k)]
    rows = [sum(r) for r in table]
    n = sum(rows)
    den = k * n - sum(x * x for x in rows)
    if den == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * sum(c * c for c in cols) - n * n) / den
    p = math.exp(-q / 2) if k == 3 else float("nan")  # chi-square survival with 2 df
    return q, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_modality.md"))
    args = ap.parse_args()
    rng = random.Random(0)
    data = {t: load(t) for t in MODELS}
    ps = {t: {c: pair_success(data[t], c) for c in INPUTS} for t in MODELS}
    pairs = sorted(set.intersection(*[set(ps[t][c]) for t in MODELS for c in INPUTS]))
    md = ["# Do models prefer an input modality? (exploratory, post hoc)", "",
          f"Twin-pair success on {len(pairs)} pairs (verdict accuracy on the 160 clips in brackets). Cochran's Q over the "
          "three inputs, df = 2. Differences: bootstrap 95% interval over pairs (10,000 resamples).", "",
          "| model | transcript | bird's-eye | pole camera | best input | Cochran Q, p (pairs) | Cochran Q, p (verdicts) | "
          "pole - transcript [95% CI] | bird's-eye - transcript [95% CI] |", "|---|---|---|---|---|---|---|---|---|"]
    diffs = {}
    for t in MODELS:
        vals = {c: sum(ps[t][c][p] for p in pairs) / len(pairs) for c in INPUTS}
        clips = sorted({cl for (_, cl) in data[t]})
        acc = {c: sum(bool(data[t][(c, cl)]["correct"]) for cl in clips if (c, cl) in data[t]) / len(clips) for c in INPUTS}
        qp, pp = cochran_q([[int(ps[t][c][p]) for c in INPUTS] for p in pairs])
        qv, pv = cochran_q([[int(bool(data[t][(c, cl)]["correct"])) for c in INPUTS] for cl in clips
                            if all((c, cl) in data[t] for c in INPUTS)])
        best = max(INPUTS, key=lambda c: vals[c])

        def boot(a, b):
            vs = []
            for _ in range(B):
                s = rng.choices(pairs, k=len(pairs))
                vs.append(sum(ps[t][a][p] - ps[t][b][p] for p in s) / len(s))
            vs.sort()
            return sum(ps[t][a][p] - ps[t][b][p] for p in pairs) / len(pairs), vs[int(.025 * B)], vs[int(.975 * B) - 1]

        d_pole, d_bev = boot("pole_pole6", "transcript"), boot("bev_seq", "transcript")
        diffs[t] = (d_pole, d_bev)
        f = lambda d: f"{d[0] * 100:+.0f} [{d[1] * 100:+.0f}, {d[2] * 100:+.0f}]"
        md.append(f"| {SHORT[t]} | {vals['transcript']:.0%} ({acc['transcript']:.0%}) | {vals['bev_seq']:.0%} ({acc['bev_seq']:.0%}) | "
                  f"{vals['pole_pole6']:.0%} ({acc['pole_pole6']:.0%}) | {INPUTS[best]} | {qp:.1f}, {pp:.2g} | {qv:.1f}, {pv:.2g} | "
                  f"{f(d_pole)} | {f(d_bev)} |")

    def did(a, b, x, y):
        """(x - y) of model a minus (x - y) of model b, on twin pairs, with a bootstrap interval over the same pairs."""
        g = lambda t, s: sum(ps[t][x][p] - ps[t][y][p] for p in s) / len(s)
        est = g(a, pairs) - g(b, pairs)
        vs = []
        for _ in range(B):
            s = rng.choices(pairs, k=len(pairs))
            vs.append(g(a, s) - g(b, s))
        vs.sort()
        return est, vs[int(.025 * B)], vs[int(.975 * B) - 1]

    md += ["", "## Do two models differ in which input suits them? (difference of differences, twin pairs)", "",
           "| contrast | models | difference of differences [95% CI] | interval excludes 0 |", "|---|---|---|---|"]
    contrasts = [("pole_pole6", "transcript", "internvl3_8b", "qwen3vl235b"), ("pole_pole6", "transcript", "internvl3_8b", "qwen3vl8b"),
                 ("bev_seq", "transcript", "qwen36_27b", "qwen3vl235b"), ("bev_seq", "transcript", "qwen3vl2b", "gemma4_e4b"),
                 # vanilla vs fine-tuned: does the fine-tune shift the preference towards images?
                 ("bev_seq", "transcript", "cosmosreason2_8b", "qwen3vl8b"), ("pole_pole6", "transcript", "cosmosreason2_8b", "qwen3vl8b"),
                 ("bev_seq", "transcript", "cosmosreason1_7b", "qwen25vl7b"), ("pole_pole6", "transcript", "cosmosreason1_7b", "qwen25vl7b")]
    for x, y, a, b in contrasts:
        est, lo, hi = did(a, b, x, y)
        md.append(f"| ({INPUTS[x]} - {INPUTS[y]}) | {SHORT[a]} minus {SHORT[b]} | {est * 100:+.0f} pts [{lo * 100:+.0f}, {hi * 100:+.0f}] | "
                  f"{'yes' if lo > 0 or hi < 0 else 'no'} |")
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
