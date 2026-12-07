"""Input-format round tw2 / tw2u: H7-H10 exactly as pre-registered in results/revision/hypotheses.md (written before
the round). 160 clips of seeds 5-9 = 80 minimal pairs; primary metric twin-pair success (both items of a pair
right), with verdict accuracy and the unparsable share beside it.

  H7  per model, Cochran's Q over T, F, FT, P, D on twin-pair success (df 4), Holm over the 14 models
  H8  differences of differences on twin pairs: C1 (P-T) InternVL3-8B - Q3-8B, C2 (P-T) InternVL3-8B - Q3-235B,
      C3 (F-T) Q3.6-27B - Q3-235B; bootstrap 95% CI over pairs and a one-sided sign-flip permutation p
      (10,000 flips of the per-pair difference), Holm over the three
  H9  wildcard input = each model's best twin-pair input on tw1 (seeds 0-4) among T, F, P; its score on tw2.
      (a) Kendall tau-b between the wildcard ranking and the T-only ranking < 1, bootstrap CI over pairs excluding 1
      (b) InternVL3-8B in the top three by wildcard score and in the bottom half by T alone
  H10 for the 8 models with a native format: F (native) vs F_u (uniform), exact McNemar on twin-pair success and on
      parsable answers, Holm over the 8 within each
  Exploratory: FT - T and D - F per model (twin pairs, bootstrap CI)

usage: python stats_fmt.py [--out results/revision/stats_fmt.md]
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from final_score import verdict_of
from stats_old import mcnemar, wilson
from stats_rev import MODELS, RES, SHORT, holm, pair_of

INPUTS = {"transcript": "T", "bev_seq": "F", "bev_seq_transcript": "FT", "pole_pole6": "P", "bevv_all": "D"}
HAS_NATIVE = ["qwen3vl2b", "qwen3vl8b", "qwen3vl32b", "qwen3vl235b", "cosmosreason1_7b", "cosmosreason2_8b",
              "gemma4_e4b", "ministral3_8b"]
B = 10_000


def load(run, tag):
    f = RES / f"priority_right__{run}__{tag}.jsonl"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if not r.get("error"):
            out[(r["condition"], r["clip"])] = r  # one row per (input, clip); a repeated row replaces the earlier
    return out


def pair_succ(rows, cond):
    by = defaultdict(dict)
    for (c, clip), r in rows.items():
        if c == cond:
            by[pair_of(clip)][r["twin"]] = bool(r["correct"])
    return {p: int(all(v.values())) for p, v in by.items() if len(v) == 2}


def chi2_sf(x, df):
    """Survival function of the chi-square distribution for even df (2 or 4 here)."""
    k = df // 2
    return math.exp(-x / 2) * sum((x / 2) ** i / math.factorial(i) for i in range(k))


def cochran_q(table):
    k = len(table[0])
    cols = [sum(r[j] for r in table) for j in range(k)]
    rows = [sum(r) for r in table]
    n = sum(rows)
    den = k * n - sum(x * x for x in rows)
    if den == 0:
        return 0.0, 1.0
    q = (k - 1) * (k * sum(c * c for c in cols) - n * n) / den
    return q, chi2_sf(q, k - 1)


def kendall_tau_b(a, b):
    keys = list(a)
    conc = disc = ta = tb = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            da, db = a[keys[i]] - a[keys[j]], b[keys[i]] - b[keys[j]]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif da * db > 0:
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + ta) * (conc + disc + tb))
    return (conc - disc) / den if den else 0.0


def rank_of(scores, tag):
    """1 = best; ties share the best rank of their group."""
    return 1 + sum(v > scores[tag] for v in scores.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_fmt.md"))
    args = ap.parse_args()
    rng = random.Random(0)
    tw2 = {t: load("tw2", t) for t in MODELS}
    tw2u = {t: load("tw2u", t) for t in MODELS}
    tw1 = {t: load("tw1", t) for t in MODELS}
    ps = {t: {c: pair_succ(tw2[t], c) for c in INPUTS} for t in MODELS}
    pairs = sorted(set.intersection(*[set(ps[t][c]) for t in MODELS for c in INPUTS]))
    md = ["# Input-format round tw2: H7-H10 (pre-registered)", "",
          f"{len(pairs)} minimal pairs (160 clips, seeds 5-9). Cells: twin-pair success (verdict accuracy; unparsable "
          "share). T transcript, F bird's-eye frames, FT frames + transcript, P pole camera, D heading-explicit "
          "drawing (arrows, trails, 40 m view), F_u bird's-eye frames in the uniform format.", ""]

    # ---- overview + H7
    md += ["## Overview and H7 (does the input matter within each model?)", "",
           "| model | T | F | FT | P | D | F_u | best | Cochran Q (df 4) | p | Holm p |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    h7 = {}
    rows_md = {}
    for t in MODELS:
        cells = {}
        for c, short in INPUTS.items():
            rs = [r for (cc, _), r in tw2[t].items() if cc == c]
            acc = sum(bool(r["correct"]) for r in rs) / len(rs)
            unp = sum(verdict_of(r["parsed"]) is None for r in rs) / len(rs)
            cells[short] = f"{sum(ps[t][c][p] for p in pairs) / len(pairs):.0%} ({acc:.0%}; {unp:.0%})"
        fu = ""
        if tw2u[t]:
            pu = pair_succ(tw2u[t], "bev_seq")
            rs = list(tw2u[t].values())
            fu = (f"{sum(pu.get(p, 0) for p in pairs) / len(pairs):.0%} ({sum(bool(r['correct']) for r in rs) / len(rs):.0%}; "
                  f"{sum(verdict_of(r['parsed']) is None for r in rs) / len(rs):.0%})")
        q, p = cochran_q([[ps[t][c][pp] for c in INPUTS] for pp in pairs])
        h7[t] = p
        best = max(INPUTS, key=lambda c: sum(ps[t][c][pp] for pp in pairs))
        rows_md[t] = (cells, fu, INPUTS[best], q, p)
    h7a = holm(h7)
    for t, (cells, fu, best, q, p) in rows_md.items():
        md.append(f"| {SHORT[t]} | " + " | ".join(cells[s] for s in INPUTS.values()) + f" | {fu or '–'} | {best} | {q:.1f} | "
                  f"{p:.2g} | {h7a[t]:.2g} |")
    md.append(f"\nH7: input matters (Holm p < 0.05) for {sum(v < 0.05 for v in h7a.values())} of {len(h7a)} models.")

    # ---- H8
    def did_series(a, b, x, y):
        return [(ps[a][x][p] - ps[a][y][p]) - (ps[b][x][p] - ps[b][y][p]) for p in pairs]

    md += ["", "## H8 (do models differ in which input suits them?)", "",
           "| contrast | models | difference of differences [95% CI] | one-sided permutation p | Holm p | supported |",
           "|---|---|---|---|---|---|"]
    contrasts = {"C1": ("pole_pole6", "transcript", "internvl3_8b", "qwen3vl8b"),
                 "C2": ("pole_pole6", "transcript", "internvl3_8b", "qwen3vl235b"),
                 "C3": ("bev_seq", "transcript", "qwen36_27b", "qwen3vl235b")}
    h8, h8rows = {}, {}
    for name, (x, y, a, b) in contrasts.items():
        d = did_series(a, b, x, y)
        est = sum(d) / len(d)
        boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(B))
        nz = [v for v in d if v != 0]
        obs = sum(nz)
        ge = sum(sum(v if rng.random() < 0.5 else -v for v in nz) >= obs for _ in range(B))
        p = (ge + 1) / (B + 1)
        h8[name] = p
        h8rows[name] = (x, y, a, b, est, boots[int(.025 * B)], boots[int(.975 * B) - 1], p)
    h8a = holm(h8)
    for name, (x, y, a, b, est, lo, hi, p) in h8rows.items():
        md.append(f"| {name}: ({INPUTS[x]} - {INPUTS[y]}) | {SHORT[a]} minus {SHORT[b]} | {est * 100:+.0f} pts "
                  f"[{lo * 100:+.0f}, {hi * 100:+.0f}] | {p:.2g} | {h8a[name]:.2g} | {'yes' if h8a[name] < 0.05 and est > 0 else 'no'} |")

    # ---- H9
    wild = {}
    for t in MODELS:
        p1 = {c: pair_succ(tw1[t], c) for c in ("transcript", "bev_seq", "pole_pole6")}
        acc1 = {c: sum(bool(r["correct"]) for (cc, _), r in tw1[t].items() if cc == c) for c in p1}
        wild[t] = max(p1, key=lambda c: (sum(p1[c].values()), acc1[c], -list(p1).index(c)))
    score_w = lambda s: {t: sum(ps[t][wild[t]][p] for p in s) / len(s) for t in MODELS}
    score_t = lambda s: {t: sum(ps[t]["transcript"][p] for p in s) / len(s) for t in MODELS}
    sw, st = score_w(pairs), score_t(pairs)
    tau = kendall_tau_b(sw, st)
    taus = []
    for _ in range(2000):
        s = rng.choices(pairs, k=len(pairs))
        taus.append(kendall_tau_b(score_w(s), score_t(s)))
    taus.sort()
    lo, hi = taus[50], taus[1949]
    rw, rt = rank_of(sw, "internvl3_8b"), rank_of(st, "internvl3_8b")
    md += ["", "## H9 (does a single fixed input misrank? the wildcard measure)", "",
           "Wildcard input chosen on tw1 (seeds 0-4); scores on tw2 (seeds 5-9).", "",
           "| model | wildcard input (from tw1) | wildcard score | rank | transcript-only score | rank |", "|---|---|---|---|---|---|"]
    for t in sorted(MODELS, key=lambda t: -sw[t]):
        md.append(f"| {SHORT[t]} | {INPUTS[wild[t]]} | {sw[t]:.0%} | {rank_of(sw, t)} | {st[t]:.0%} | {rank_of(st, t)} |")
    md += ["", f"(a) Kendall tau-b, wildcard vs transcript-only ranking: {tau:.2f} [95% CI {lo:.2f}, {hi:.2f}] -> "
               f"{'supported' if hi < 1 else 'not supported'} (interval excludes 1: {hi < 1}).",
           f"(b) InternVL3-8B: rank {rw} by wildcard score (top three: {rw <= 3}), rank {rt} of {len(MODELS)} by transcript "
           f"alone (bottom half: {rt > len(MODELS) / 2}) -> {'supported' if rw <= 3 and rt > len(MODELS) / 2 else 'not supported'}."]

    # ---- H10
    md += ["", "## H10 (native vs uniform prompt format, bird's-eye frames)", "",
           "| model | pairs native / uniform | McNemar b / c | p | Holm p | parsable native / uniform | McNemar b / c | p | Holm p |",
           "|---|---|---|---|---|---|---|---|---|"]
    h10p, h10f, rows10 = {}, {}, {}
    for t in HAS_NATIVE:
        pn, pu = ps[t]["bev_seq"], pair_succ(tw2u[t], "bev_seq")
        keys = sorted(set(pn) & set(pu))
        b1 = sum(pn[k] and not pu[k] for k in keys); c1 = sum(pu[k] and not pn[k] for k in keys)
        clips = sorted({cl for (c, cl) in tw2[t] if c == "bev_seq"} & {cl for (c, cl) in tw2u[t]})
        okn = {cl: verdict_of(tw2[t][("bev_seq", cl)]["parsed"]) is not None for cl in clips}
        oku = {cl: verdict_of(tw2u[t][("bev_seq", cl)]["parsed"]) is not None for cl in clips}
        b2 = sum(okn[c] and not oku[c] for c in clips); c2 = sum(oku[c] and not okn[c] for c in clips)
        h10p[t], h10f[t] = mcnemar(b1, c1), mcnemar(b2, c2)
        rows10[t] = (sum(pn[k] for k in keys) / len(keys), sum(pu[k] for k in keys) / len(keys), b1, c1,
                     sum(okn.values()) / len(clips), sum(oku.values()) / len(clips), b2, c2)
    a1, a2 = holm(h10p), holm(h10f)
    for t, (sn, su, b1, c1, fn, fu_, b2, c2) in rows10.items():
        md.append(f"| {SHORT[t]} | {sn:.0%} / {su:.0%} | {b1} / {c1} | {h10p[t]:.2g} | {a1[t]:.2g} | {fn:.0%} / {fu_:.0%} | "
                  f"{b2} / {c2} | {h10f[t]:.2g} | {a2[t]:.2g} |")

    # ---- exploratory
    md += ["", "## Exploratory: FT - T and D - F (twin pairs, bootstrap 95% CI; no test)", "",
           "| model | FT - T | D - F |", "|---|---|---|"]
    for t in MODELS:
        cells = []
        for x, y in (("bev_seq_transcript", "transcript"), ("bevv_all", "bev_seq")):
            d = [ps[t][x][p] - ps[t][y][p] for p in pairs]
            bs = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(2000))
            cells.append(f"{sum(d) / len(d) * 100:+.0f} [{bs[50] * 100:+.0f}, {bs[1949] * 100:+.0f}]")
        md.append(f"| {SHORT[t]} | " + " | ".join(cells) + " |")
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
