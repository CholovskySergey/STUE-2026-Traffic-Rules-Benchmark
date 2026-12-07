"""Sensitivity check (2026-12-07): the two clips of a minimal pair are related
observations. Every inference of draft v12 that used the clip as the unit is recomputed here with the minimal pair as
the unit, next to the published clip-level value. Post-hoc; the pre-registered analysis (hypotheses.md) used clips.

Why pairs are the right cluster: make_twin_clips.py draws every pair separately (rng 1000+seed, one draw per
rotation x side x k), so pairs are independent draws; the generator seed is only the random stream, not a cluster.
Decoding is greedy, so the only randomness is the draw of items.

Pair-level methods (n = 80 pairs; k_i = right clips in pair i, 0..2):
  accuracy CI       percentile bootstrap over pairs (10,000), and Wilson with the Rao-Scott effective n = n / deff,
                    deff = var(pair means) / n_pairs / (p(1 - p) / n_clips); for pairs deff = 1 + rho (intra-pair corr.)
  accuracy > 50%    exact sign test of pairs with both twins right (k = 2) against both wrong (k = 0), one-sided:
                    mean accuracy - 0.5 = (P(k=2) - P(k=0)) / 2, so H0 accuracy = 50% <=> P(k=2) = P(k=0)
  paired comparison clustered McNemar (Durkalski et al. 2003): d_i = sum over the pair of (x_a - x_b); exact sign-flip
                    permutation p (two-sided, enumerated exactly) and the Durkalski chi-square (sum d)^2 / sum d^2
  side gap          exact permutation test of the side labels over pairs (each pair has one side), statistic = right
                    clips in the B-on-right pairs, one-sided right > left
Holm families as published: 42 Acc cells (Table 2), 42 facts-ladder cells, H3 (18), H2 (6), H2 exploratory (8), H2b (2), H4 (6),
H5 (12, scale tests already pair-level), H10 parsable (8).

usage: python stats_pairunit.py [--out results/revision/stats_pairunit.md]
"""
import argparse
import json
import math
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from final_score import verdict_of
from stats_fmt import HAS_NATIVE, load as load_run
from stats_old import binom_tail, mcnemar, wilson
from stats_rev import CORE, EXTENSION, MODELS, RES, SHORT, fisher_greater, holm, load, pair_of

CONDS = {"transcript": "T", "bev_seq": "F", "pole_pole6": "P"}
LADDER = {"facts": "Facts", "sides": "Sides", "yielder": "Yields"}
B = 10_000
RNG = np.random.default_rng(0)


def by_pair(x):
    """clip -> bool  =>  pair -> list of bools (complete pairs only)."""
    g = defaultdict(list)
    for clip, v in x.items():
        g[pair_of(clip)].append(bool(v))
    return {p: v for p, v in g.items() if len(v) == 2}


def acc_cell(x):
    """x: clip -> correct. Clip-level and pair-level accuracy inference."""
    n, k = len(x), sum(map(bool, x.values()))
    p = k / n
    lo, hi = wilson(k, n)
    g = by_pair(x)
    ks = np.array([sum(v) for v in g.values()])
    npairs = len(ks)
    n2, n1, n0 = int((ks == 2).sum()), int((ks == 1).sum()), int((ks == 0).sum())
    boots = np.sort(ks[RNG.integers(0, npairs, (B, npairs))].sum(1) / (2 * npairs))
    blo, bhi = boots[int(0.025 * B)], boots[int(0.975 * B) - 1]
    var_c = ks.var(ddof=1) / 4 / npairs
    var_s = p * (1 - p) / n
    deff = var_c / var_s if var_s > 0 else float("nan")
    if deff > 1e-9:
        rlo, rhi = wilson(p * n / deff, n / deff)
    else:
        rlo = rhi = p
    return dict(n=n, k=k, acc=p, lo=lo, hi=hi, p_clip=binom_tail(k, n, 0.5),
                pairs=npairs, n2=n2, n1=n1, n0=n0, p_pair=binom_tail(n2, n2 + n0, 0.5) if n2 + n0 else 1.0,
                blo=float(blo), bhi=float(bhi), deff=deff, rlo=rlo, rhi=rhi)


def signflip_exact(d):
    """Exact two-sided sign-flip p for integer per-pair differences d_i in {-2..2}."""
    a1 = sum(abs(v) == 1 for v in d)
    a2 = sum(abs(v) == 2 for v in d)
    s_obs = abs(sum(d))
    tot = 2 ** (a1 + a2)
    p = 0
    for i in range(a1 + 1):
        for j in range(a2 + 1):
            s = (2 * i - a1) + 2 * (2 * j - a2)
            if abs(s) >= s_obs:
                p += comb(a1, i) * comb(a2, j)
    return min(1.0, p / tot)


def paired(xa, xb):
    """xa, xb: clip -> correct on the same clips. Clip McNemar vs clustered (pair) McNemar."""
    common = sorted(set(xa) & set(xb))
    b = sum(xa[c] and not xb[c] for c in common)
    c_ = sum(xb[c] and not xa[c] for c in common)
    ga, gb = by_pair({c: xa[c] for c in common}), by_pair({c: xb[c] for c in common})
    keys = sorted(set(ga) & set(gb))
    d = [sum(ga[k]) - sum(gb[k]) for k in keys]
    s, s2 = sum(d), sum(v * v for v in d)
    chi = s * s / s2 if s2 else 0.0
    da = np.array([sum(ga[k]) for k in keys]); db = np.array([sum(gb[k]) for k in keys])
    idx = RNG.integers(0, len(keys), (B, len(keys)))
    diff = np.sort((da[idx].sum(1) - db[idx].sum(1)) / (2 * len(keys)))
    return dict(n=len(common), a=sum(xa[c] for c in common) / len(common), b_acc=sum(xb[c] for c in common) / len(common),
                b=b, c=c_, p_clip=mcnemar(b, c_), pairs=len(keys),
                d_pos=sum(v > 0 for v in d), d_neg=sum(v < 0 for v in d), d_zero=sum(v == 0 for v in d),
                p_pair=signflip_exact(d), chi=chi, p_durk=math.erfc(math.sqrt(chi / 2)),
                blo=float(diff[int(0.025 * B)]), bhi=float(diff[int(0.975 * B) - 1]))


def side_gap(x):
    """x: clip -> correct; side from the clip id. Fisher on clips vs exact permutation of side labels over pairs."""
    side = lambda c: "right" if "_right_" in c else "left"
    a = sum(v for c, v in x.items() if side(c) == "right"); nr = sum(side(c) == "right" for c in x)
    cc = sum(v for c, v in x.items() if side(c) == "left"); nl = sum(side(c) == "left" for c in x)
    p_clip = fisher_greater(a, nr - a, cc, nl - cc)
    g = by_pair(x)
    ks = {p: sum(v) for p, v in g.items()}
    right = [p for p in ks if "_right_" in p]
    t_obs = sum(ks[p] for p in right)
    cnt = [sum(v == j for v in ks.values()) for j in (0, 1, 2)]
    m, N = len(right), len(ks)
    num = 0
    for x1 in range(min(cnt[1], m) + 1):
        for x2 in range(min(cnt[2], m - x1) + 1):
            x0 = m - x1 - x2
            if x0 > cnt[0] or x1 + 2 * x2 < t_obs:
                continue
            num += comb(cnt[0], x0) * comb(cnt[1], x1) * comb(cnt[2], x2)
    return dict(right=a / nr, left=cc / nl, p_clip=p_clip, p_pair=num / comb(N, m))


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_pairunit.md"))
    args = ap.parse_args()
    rnd, probe = load()
    clip = lambda tag, cond: {cl: bool(r["correct"]) for (c, cl), r in rnd[tag].items() if c == cond}
    lad = lambda tag, lv: {cl: bool(r.get("verdict_ok")) for (l, cl), r in probe[tag].items() if l == lv}
    md = ["# Sensitivity check: minimal pair as the statistical unit (post-hoc)", "",
          "Published = clip as the unit (n = 160): Wilson interval, exact one-sided binomial against 50%, exact McNemar, "
          "Fisher. Pair = minimal pair as the unit (n = 80): bootstrap interval over pairs (10,000), Rao-Scott Wilson "
          "(n / deff), exact sign test of both-right against both-wrong pairs, clustered McNemar (exact sign-flip "
          "over pairs; Durkalski chi-square), exact permutation of side labels over pairs. Holm within the published "
          "families. Twin-pair accuracy, the scale tests (H5a), H7-H9 and all bootstrap differences already used pairs "
          "and are unchanged.", ""]
    out = {}

    # ---- Table 2 accuracy cells and facts ladder: two families of 42
    def block(title, cells):
        res = {k: acc_cell(x) for k, x in cells.items()}
        hc = holm({k: v["p_clip"] for k, v in res.items()})
        hp = holm({k: v["p_pair"] for k, v in res.items()})
        md.extend([f"## {title}", "",
                   "| model | input | acc | clip Wilson 95% | pair bootstrap 95% | Rao-Scott 95% | deff | pairs 2/1/0 right | "
                   "Holm p clip | Holm p pair | bold clip / pair |", "|---|---|---|---|---|---|---|---|---|---|---|"])
        flips, deffs, widths = [], [], []
        for (tag, cond), v in res.items():
            bc, bp = hc[(tag, cond)] < 0.05, hp[(tag, cond)] < 0.05
            if bc != bp:
                flips.append(f"{SHORT[tag]} {cond}")
            if v["deff"] == v["deff"]:
                deffs.append(v["deff"])
            widths.append(max(v["acc"] - v["blo"], v["bhi"] - v["acc"]))
            md.append(f"| {SHORT[tag]} | {cond} | {v['acc']:.0%} | {v['lo']:.0%}–{v['hi']:.0%} | {v['blo']:.0%}–{v['bhi']:.0%} | "
                      f"{v['rlo']:.0%}–{v['rhi']:.0%} | {v['deff']:.2f} | {v['n2']}/{v['n1']}/{v['n0']} | "
                      f"{fmt_p(hc[(tag, cond)])} | {fmt_p(hp[(tag, cond)])} | {'B' if bc else '-'} / {'B' if bp else '-'} |")
            out[f"{title}|{tag}|{cond}"] = {**v, "holm_clip": hc[(tag, cond)], "holm_pair": hp[(tag, cond)]}
        md.extend(["", f"Bold cells: clip {sum(h < 0.05 for h in hc.values())}, pair {sum(h < 0.05 for h in hp.values())}; "
                   f"changed: {', '.join(flips) or 'none'}. deff {min(deffs):.2f}–{max(deffs):.2f} "
                   f"(median {sorted(deffs)[len(deffs) // 2]:.2f}); largest pair-bootstrap half-width "
                   f"±{max(widths) * 100:.0f} points (clip Wilson: ±{max((v['hi'] - v['lo']) / 2 for v in res.values()) * 100:.0f}).", ""])
        return res

    block("Table 2 accuracy (T, F, P; Holm over 42)", {(t, c): clip(t, c) for t in MODELS for c in CONDS})
    block("Table 2 facts ladder (Holm over 42)", {(t, lv): lad(t, lv) for t in MODELS for lv in LADDER})

    # ---- H3 side gap
    md.extend(["## Side gap (H3: core models x T/F/P, Holm over 18; extension models unadjusted)", "",
               "| model | input | right | left | p clip (Fisher) | p pair (perm.) | Holm clip | Holm pair |",
               "|---|---|---|---|---|---|---|---|"])
    h3 = {(t, c): side_gap(clip(t, c)) for t in CORE for c in CONDS}
    h3c, h3p = holm({k: v["p_clip"] for k, v in h3.items()}), holm({k: v["p_pair"] for k, v in h3.items()})
    for (t, c), v in h3.items():
        md.append(f"| {SHORT[t]} | {c} | {v['right']:.0%} | {v['left']:.0%} | {fmt_p(v['p_clip'])} | {fmt_p(v['p_pair'])} | "
                  f"{fmt_p(h3c[(t, c)])} | {fmt_p(h3p[(t, c)])} |")
        out[f"H3|{SHORT[t]}|{c}"] = {**v, "holm_clip": h3c[(t, c)], "holm_pair": h3p[(t, c)]}
    for t in ("qwen25vl32b", "gemma4_e4b"):
        v = side_gap(clip(t, "transcript"))
        md.append(f"| {SHORT[t]} | transcript | {v['right']:.0%} | {v['left']:.0%} | {fmt_p(v['p_clip'])} | {fmt_p(v['p_pair'])} | – | – |")

    # ---- paired comparisons
    def fam(title, comps, extra_holm=None):
        res = {k: paired(a, b) for k, (a, b) in comps.items()}
        pc = {k: v["p_clip"] for k, v in res.items()}
        pp = {k: v["p_pair"] for k, v in res.items()}
        if extra_holm:
            pc.update(extra_holm); pp.update(extra_holm)
        hc, hp = holm(pc), holm(pp)
        md.extend(["", f"## {title}", "",
                   "| comparison | a | b | a - b [pair bootstrap 95%] | McNemar b / c (clips) | pairs +/0/- | p clip | p pair "
                   "(exact) | p Durkalski | Holm clip | Holm pair |", "|---|---|---|---|---|---|---|---|---|---|---|"])
        for k, v in res.items():
            md.append(f"| {k} | {v['a']:.0%} | {v['b_acc']:.0%} | {(v['a'] - v['b_acc']) * 100:+.0f} [{v['blo'] * 100:+.0f}, "
                      f"{v['bhi'] * 100:+.0f}] | {v['b']} / {v['c']} | {v['d_pos']}/{v['d_zero']}/{v['d_neg']} | "
                      f"{fmt_p(v['p_clip'])} | {fmt_p(v['p_pair'])} | {fmt_p(v['p_durk'])} | {fmt_p(hc[k])} | {fmt_p(hp[k])} |")
            out[f"{title}|{k}"] = {**v, "holm_clip": hc[k], "holm_pair": hp[k]}

    fam("H2: Facts -> + Sides (core, Holm over 6)",
        {f"{SHORT[t]}": (lad(t, "sides"), lad(t, "facts")) for t in CORE})
    fam("H2 exploratory: the 8 other models (tw1, Holm over 8, as in Table S6)",
        {f"{SHORT[t]}": (lad(t, "sides"), lad(t, "facts")) for t in EXTENSION})

    def lad2(tag, lv):
        f = RES / "research" / f"tw2__{tag}.jsonl"
        rs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        return {r["clip"]: bool(r.get("verdict_ok")) for r in rs if r.get("test") == "tfacts" and not r.get("error")
                and r["level"] == lv}
    fam("H2b: replication on seeds 5-9 (Holm over 2)",
        {f"{SHORT[t]}": (lad2(t, "sides"), lad2(t, "facts")) for t in ("gemma4_e4b", "qwen25vl32b")})
    fam("H4: pole camera vs bird's-eye frames (core, Holm over 6)",
        {f"{SHORT[t]}": (clip(t, "pole_pole6"), clip(t, "bev_seq")) for t in CORE})
    # H5: the nine scale tests were on twin pairs already; their published p-values stay in the Holm family
    scale_p = {}
    for line in (RES / "revision" / "stats_rev.md").read_text(encoding="utf-8").splitlines():
        if "| pair |" in line and " vs " in line:
            cells = [x.strip() for x in line.strip("|").split("|")]
            scale_p[f"{cells[0]} {cells[1]} (pairs, unchanged)"] = float(cells[7].split()[0])
    fam("H5: Cosmos-R2 vs Q3-8B (Holm over 12 incl. the 9 pair-level scale tests)",
        {f"Cosmos-R2 vs Q3-8B {c}": (clip("cosmosreason2_8b", c), clip("qwen3vl8b", c)) for c in CONDS}, scale_p)
    fam("H6 exploratory: 75 vs 15 deg elevation (unadjusted)",
        {f"{SHORT[t]}": (clip(t, "pole_el75"), clip(t, "pole_el15"))
         for t in MODELS if any(c == "pole_el15" for (c, _) in rnd[t])})

    # H10: parsable answers, native vs uniform (bird's-eye frames, tw2 / tw2u)
    comps = {}
    for t in HAS_NATIVE:
        n_, u_ = load_run("tw2", t), load_run("tw2u", t)
        clips = sorted({cl for (c, cl) in n_ if c == "bev_seq"} & {cl for (c, cl) in u_})
        comps[SHORT[t]] = ({cl: verdict_of(n_[("bev_seq", cl)]["parsed"]) is not None for cl in clips},
                           {cl: verdict_of(u_[("bev_seq", cl)]["parsed"]) is not None for cl in clips})
    fam("H10: parsable answers, native vs uniform (Holm over 8)", comps)

    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
