"""Scores of the revision round tw1 (160 twin clips, 80 pairs, 5 generator seeds), following
results/revision/hypotheses.md, which was written before the round ran.

Units: clips are the unit for verdict accuracy (160) and pairs for twin-pair accuracy (80). The pairs are independent
random draws, so both get Wilson intervals and exact binomial tests. Paired comparisons (two inputs or two models on
the same items) use exact McNemar tests at the same unit, with a bootstrap interval over pairs for the difference
(10,000 resamples). Holm correction within each hypothesis family. Unparsable answers count as wrong.

usage: python stats_rev.py [--out results/revision/stats_rev.md]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from final_score import NAMES, RES, rows, verdict_of
from stats_old import binom_tail, mcnemar, wilson

CORE = ["qwen3vl2b", "qwen3vl8b", "qwen3vl32b", "qwen36_27b", "qwen3vl235b", "cosmosreason2_8b"]  # tested (H1-H5)
# the other Table 2 models on the same clips (H100 lanes, run_rev_h100.sh): intervals only, no hypothesis tests
EXTENSION = ["qwen25vl3b", "qwen25vl7b", "qwen25vl32b", "internvl3_2b", "internvl3_8b", "gemma4_e4b", "ministral3_8b",
             "cosmosreason1_7b"]
MODELS = CORE + EXTENSION
SHORT = {"qwen3vl2b": "Q3-2B", "qwen3vl8b": "Q3-8B", "qwen3vl32b": "Q3-32B", "qwen36_27b": "Q3.6-27B",
         "qwen3vl235b": "Q3-235B", "cosmosreason2_8b": "Cosmos-R2", "qwen25vl3b": "Q2.5-3B", "qwen25vl7b": "Q2.5-7B",
         "qwen25vl32b": "Q2.5-32B", "internvl3_2b": "InternVL3-2B", "internvl3_8b": "InternVL3-8B",
         "gemma4_e4b": "Gemma-4-E4B", "ministral3_8b": "Ministral-3-8B", "cosmosreason1_7b": "Cosmos-R1"}
CONDS = {"transcript": "Transcript", "bev_seq": "Bird's-eye frames", "pole_pole6": "Pole camera"}
IMAGE_CONDS = ["bev_seq", "pole_pole6"]
LEVELS = ["transcript", "facts", "sides", "yielder"]
B = 10_000


def pair_of(clip):
    return clip.rsplit("_", 1)[0]  # s<seed>_r<rot>_<side>_p<k>


def holm(ps):
    """Holm-adjusted p-values for a dict name -> p."""
    order = sorted(ps, key=ps.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * ps[k]))
        out[k] = running
    return out


def fisher_greater(a, b, c, d):
    """One-sided Fisher exact p for the 2x2 table [[a, b], [c, d]] (rows: right / left; cols: correct / wrong),
    alternative: the first row's success rate is higher."""
    from math import comb
    n1, n2, k = a + b, c + d, a + c
    total = comb(n1 + n2, k)
    return sum(comb(n1, x) * comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / total


def load():
    rnd, probe = {}, {}
    for tag in MODELS:
        f = RES / f"priority_right__tw1__{tag}.jsonl"
        if f.exists():
            rs = {(r["condition"], r["clip"]): r for r in rows(f) if not r.get("error")}
            rnd[tag] = {k: v for k, v in rs.items()}
        f = RES / "research" / f"tw1__{tag}.jsonl"
        if f.exists():
            probe[tag] = {(r["level"], r["clip"]): r for r in rows(f) if not r.get("error") and r.get("test") == "tfacts"}
    return rnd, probe


def boot_diff(pairs, fa, fb, rng):
    """95% bootstrap interval over pairs of fa(sample) - fb(sample); fa/fb take a list of pair ids."""
    vals = []
    for _ in range(B):
        s = rng.choices(pairs, k=len(pairs))
        vals.append(fa(s) - fb(s))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "revision" / "stats_rev.md"))
    args = ap.parse_args()
    rng = random.Random(0)
    rnd, probe = load()
    md = ["# Revision round tw1: 160 twin clips (80 pairs, 5 seeds)", "",
          "Wilson 95% intervals; exact one-sided binomial p against 50% (always 'no violation'), 33% (random verdict) "
          "and, for pairs, 11%. Holm-adjusted p in brackets where a hypothesis family is tested. Hypotheses H1-H5 "
          "cover the six core models only (pre-registered); the other models are listed with intervals only.", ""]
    summary = {"models": {}, "tests": []}  # tests: one record per hypothesis test, for the results page

    # ---------------- H1 + main table
    md += ["## Verdict and twin-pair accuracy", "",
           "| model | input | n | acc [95% CI] | p > 50% [Holm] | p > 33% | pair (n) [95% CI] | p pair > 11% | "
           "B right / left | says none | unparsed | per seed mean ± SD |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    h1 = {}
    cells = []
    for tag in MODELS:
        if tag not in rnd:
            continue
        for cond in CONDS:
            rs = [r for (c, _), r in rnd[tag].items() if c == cond]
            if not rs:
                continue
            n, k = len(rs), sum(bool(r["correct"]) for r in rs)
            byp = defaultdict(dict)
            for r in rs:
                byp[pair_of(r["clip"])][r["twin"]] = bool(r["correct"])
            full = [v for v in byp.values() if len(v) == 2]
            kp, npairs = sum(all(v.values()) for v in full), len(full)
            side = {s: [bool(r["correct"]) for r in rs if r["side"] == s] for s in ("right", "left")}
            seeds = defaultdict(list)
            for r in rs:
                seeds[r.get("seed", int(r["clip"][1]))].append(bool(r["correct"]))
            sa = [sum(v) / len(v) for v in seeds.values()]
            mean = sum(sa) / len(sa)
            sd = (sum((x - mean) ** 2 for x in sa) / max(1, len(sa) - 1)) ** 0.5
            p50, p33 = binom_tail(k, n, 0.5), binom_tail(k, n, 1 / 3)
            pp = binom_tail(kp, npairs, 1 / 9) if npairs else float("nan")
            if cond in IMAGE_CONDS and tag in CORE:
                h1[(tag, cond)] = p50
            cells.append((tag, cond, n, k, kp, npairs, side, rs, p50, p33, pp, mean, sd, len(sa)))
    h1_adj = holm(h1) if h1 else {}
    for tag, cond, n, k, kp, npairs, side, rs, p50, p33, pp, mean, sd, nseeds in cells:
        lo, hi = wilson(k, n)
        plo, phi = wilson(kp, npairs) if npairs else (float("nan"),) * 2
        none = sum(verdict_of(r["parsed"]) == "none" for r in rs) / n
        unp = sum(verdict_of(r["parsed"]) is None for r in rs) / n
        r_acc = sum(side["right"]) / max(1, len(side["right"]))
        l_acc = sum(side["left"]) / max(1, len(side["left"]))
        adj = f" [{h1_adj[(tag, cond)]:.3f}]" if (tag, cond) in h1_adj else ""
        md.append(f"| {SHORT[tag]} | {CONDS[cond]} | {n} | {k / n:.0%} [{lo:.0%}, {hi:.0%}] | {p50:.3f}{adj} | {p33:.3f} | "
                  f"{kp / max(1, npairs):.0%} ({npairs}) [{plo:.0%}, {phi:.0%}] | {pp:.3f} | {r_acc:.0%} / {l_acc:.0%} | "
                  f"{none:.0%} | {unp:.0%} | {mean:.0%} ± {sd:.0%} ({nseeds}) |")
        summary["models"].setdefault(tag, {})[cond] = {
            "n": n, "acc": k / n, "acc_ci": [lo, hi], "p_gt_50": p50, "p_gt_50_holm": h1_adj.get((tag, cond)),
            "p_gt_33": p33, "pairs": npairs, "pair_acc": kp / max(1, npairs), "pair_ci": [plo, phi], "p_pair_gt_11": pp,
            "right": r_acc, "left": l_acc, "none": none, "unparsed": unp, "seed_mean": mean, "seed_sd": sd}

    # ---------------- H3: side asymmetry (Fisher, one-sided right > left)
    h3 = {}
    for tag in [t for t in CORE if t in rnd]:
        for cond in CONDS:
            rs = [r for (c, _), r in rnd[tag].items() if c == cond]
            if not rs:
                continue
            a = sum(bool(r["correct"]) for r in rs if r["side"] == "right")
            nr = sum(r["side"] == "right" for r in rs)
            c_ = sum(bool(r["correct"]) for r in rs if r["side"] == "left")
            nl = sum(r["side"] == "left" for r in rs)
            h3[(tag, cond)] = (fisher_greater(a, nr - a, c_, nl - c_), a, nr, c_, nl)
    h3_adj = holm({k: v[0] for k, v in h3.items()})
    md += ["", "## H3: accuracy with B on A's right vs left (Fisher exact, one-sided)", "",
           "| model | input | right | left | p [Holm] |", "|---|---|---|---|---|"]
    for (tag, cond), (p, a, nr, c_, nl) in h3.items():
        md.append(f"| {SHORT[tag]} | {CONDS[cond]} | {a}/{nr} ({a / nr:.0%}) | {c_}/{nl} ({c_ / nl:.0%}) | {p:.4f} [{h3_adj[(tag, cond)]:.4f}] |")
        summary["tests"].append({"h": "H3", "test": "B on A's right vs left (Fisher, one-sided)", "model": tag,
                                 "input": cond, "metric": "verdict", "a": a / nr, "b": c_ / nl, "ci": None,
                                 "counts": f"{a}/{nr} vs {c_}/{nl}", "p": p, "p_holm": h3_adj[(tag, cond)]})

    # ---------------- H4: pole camera vs bird's-eye (McNemar on clips, bootstrap over pairs)
    md += ["", "## H4: pole camera vs bird's-eye frames (same clips)", "",
           "| model | bird's-eye | pole | pole - bird's-eye [95% CI] | McNemar b / c | p [Holm] |", "|---|---|---|---|---|---|"]
    h4 = {}
    h4_rows = {}
    for tag in [t for t in CORE if t in rnd]:
        bev = {cl: bool(r["correct"]) for (c, cl), r in rnd[tag].items() if c == "bev_seq"}
        pole = {cl: bool(r["correct"]) for (c, cl), r in rnd[tag].items() if c == "pole_pole6"}
        common = sorted(set(bev) & set(pole))
        if not common:
            continue
        b = sum(pole[c] and not bev[c] for c in common)
        c_ = sum(bev[c] and not pole[c] for c in common)
        pairs = sorted({pair_of(c) for c in common})
        bypair = defaultdict(list)
        for c in common:
            bypair[pair_of(c)].append(c)
        acc = lambda d: (lambda s: sum(d[c] for p in s for c in bypair[p]) / sum(len(bypair[p]) for p in s))
        lo, hi = boot_diff(pairs, acc(pole), acc(bev), rng)
        h4[tag] = mcnemar(b, c_)
        h4_rows[tag] = (sum(bev[c] for c in common) / len(common), sum(pole[c] for c in common) / len(common), lo, hi, b, c_)
    h4_adj = holm(h4) if h4 else {}
    for tag, (ab, ap_, lo, hi, b, c_) in h4_rows.items():
        md.append(f"| {SHORT[tag]} | {ab:.0%} | {ap_:.0%} | {ap_ - ab:+.0%} [{lo:+.0%}, {hi:+.0%}] | {b} / {c_} | "
                  f"{h4[tag]:.4f} [{h4_adj[tag]:.4f}] |")
        summary["tests"].append({"h": "H4", "test": "Pole camera vs bird's-eye frames (McNemar)", "model": tag,
                                 "input": "pole_pole6 vs bev_seq", "metric": "verdict", "a": ap_, "b": ab, "ci": [lo, hi],
                                 "counts": f"{b} / {c_}", "p": h4[tag], "p_holm": h4_adj[tag]})

    # ---------------- H2 + facts ladder
    md += ["", "## Facts ladder on the twins (text only, 160 clips)", "",
           "| model | level | verdict [95% CI] | must give way [95% CI] | p verdict > 50% |", "|---|---|---|---|---|"]
    h2 = {}
    for tag in MODELS:
        if tag not in probe:
            continue
        for level in LEVELS:
            rs = [r for (lv, _), r in probe[tag].items() if lv == level]
            if not rs:
                continue
            n = len(rs)
            kv = sum(bool(r.get("verdict_ok")) for r in rs)
            kg = sum(bool(r.get("give_way_ok")) for r in rs)
            (vlo, vhi), (glo, ghi) = wilson(kv, n), wilson(kg, n)
            md.append(f"| {SHORT[tag]} | {level} | {kv / n:.0%} [{vlo:.0%}, {vhi:.0%}] | {kg / n:.0%} [{glo:.0%}, {ghi:.0%}] | "
                      f"{binom_tail(kv, n):.4f} |")
            summary["models"].setdefault(tag, {})[f"tfacts_{level}"] = {"n": n, "verdict": kv / n, "give_way": kg / n,
                                                                        "verdict_ci": [vlo, vhi], "give_way_ci": [glo, ghi]}
        f_ = {cl: bool(r.get("verdict_ok")) for (lv, cl), r in probe[tag].items() if lv == "facts"}
        s_ = {cl: bool(r.get("verdict_ok")) for (lv, cl), r in probe[tag].items() if lv == "sides"}
        common = sorted(set(f_) & set(s_))
        if common and tag in CORE:
            b = sum(s_[c] and not f_[c] for c in common)
            c_ = sum(f_[c] and not s_[c] for c in common)
            h2[tag] = (mcnemar(b, c_), b, c_, sum(f_[c] for c in common) / len(common), sum(s_[c] for c in common) / len(common))
    h2_adj = holm({k: v[0] for k, v in h2.items()}) if h2 else {}
    md += ["", "H2: Facts -> + Sides (verdict; exact McNemar on the same clips)", "",
           "| model | facts | + sides | b / c | p [Holm] |", "|---|---|---|---|---|"]
    for tag, (p, b, c_, fa, sa) in h2.items():
        md.append(f"| {SHORT[tag]} | {fa:.0%} | {sa:.0%} | {b} / {c_} | {p:.4f} [{h2_adj[tag]:.4f}] |")
        summary["tests"].append({"h": "H2", "test": "Facts -> + Sides, verdict (McNemar)", "model": tag, "input": "text",
                                 "metric": "verdict", "a": sa, "b": fa, "ci": None, "counts": f"{b} / {c_}", "p": p,
                                 "p_holm": h2_adj[tag]})

    # ---------------- H5: scale and domain (pair-level McNemar + bootstrap interval of the difference)
    def pair_success(tag, cond):
        byp = defaultdict(dict)
        for (c, cl), r in rnd.get(tag, {}).items():
            if c == cond:
                byp[pair_of(cl)][r["twin"]] = bool(r["correct"])
        return {p: all(v.values()) for p, v in byp.items() if len(v) == 2}

    def clip_success(tag, cond):
        return {cl: bool(r["correct"]) for (c, cl), r in rnd.get(tag, {}).items() if c == cond}

    md += ["", "## H5: scale (twin pairs) and domain fine-tuning (verdict), same items", "",
           "| comparison | input | metric | a | b | a - b [95% CI] | McNemar b / c | p [Holm] |", "|---|---|---|---|---|---|---|---|"]
    comps = [("qwen3vl8b", "qwen3vl2b", "pair"), ("qwen3vl32b", "qwen3vl8b", "pair"), ("qwen3vl235b", "qwen3vl32b", "pair"),
             ("cosmosreason2_8b", "qwen3vl8b", "acc")]
    h5, h5_rows = {}, {}
    for a, b_, met in comps:
        for cond in CONDS:
            if met == "pair":
                sa, sb = pair_success(a, cond), pair_success(b_, cond)
                keys = sorted(set(sa) & set(sb))
                units = {k: [k] for k in keys}
            else:
                sa, sb = clip_success(a, cond), clip_success(b_, cond)
                keys = sorted(set(sa) & set(sb))
                units = defaultdict(list)
                for k in keys:
                    units[pair_of(k)].append(k)
            if not keys:
                continue
            nb = sum(sa[k] and not sb[k] for k in keys)
            nc = sum(sb[k] and not sa[k] for k in keys)
            plist = sorted(units)
            f = lambda d: (lambda s: sum(d[k] for p in s for k in units[p]) / sum(len(units[p]) for p in s))
            lo, hi = boot_diff(plist, f(sa), f(sb), rng)
            name = (a, b_, cond)
            h5[name] = mcnemar(nb, nc)
            h5_rows[name] = (met, sum(sa[k] for k in keys) / len(keys), sum(sb[k] for k in keys) / len(keys), lo, hi, nb, nc)
    h5_adj = holm(h5) if h5 else {}
    for (a, b_, cond), (met, va, vb, lo, hi, nb, nc) in h5_rows.items():
        md.append(f"| {SHORT[a]} vs {SHORT[b_]} | {CONDS[cond]} | {met} | {va:.0%} | {vb:.0%} | {va - vb:+.0%} [{lo:+.0%}, {hi:+.0%}] | "
                  f"{nb} / {nc} | {h5[(a, b_, cond)]:.4f} [{h5_adj[(a, b_, cond)]:.4f}] |")
        summary["tests"].append({"h": "H5", "test": f"{SHORT[a]} vs {SHORT[b_]} (McNemar)", "model": a, "model_b": b_,
                                 "input": cond, "metric": "twin pair" if met == "pair" else "verdict", "a": va, "b": vb,
                                 "ci": [lo, hi], "counts": f"{nb} / {nc}", "p": h5[(a, b_, cond)],
                                 "p_holm": h5_adj[(a, b_, cond)]})

    # ---------------- H6 (exploratory, added after H1-H5): camera elevation sweep el15..el75 and bird's-eye (90 deg)
    def logit_slope(xs, ys, iters=25):
        """Slope of a logistic regression of y (0/1) on x, by Newton's method (per 10 degrees)."""
        import math
        b0 = b1 = 0.0
        for _ in range(iters):
            g0 = g1 = h00 = h01 = h11 = 0.0
            for x, y in zip(xs, ys):
                p = 1 / (1 + math.exp(-(b0 + b1 * x)))
                w = p * (1 - p)
                g0 += y - p; g1 += (y - p) * x
                h00 += w; h01 += w * x; h11 += w * x * x
            det = h00 * h11 - h01 * h01
            if abs(det) < 1e-12:
                break
            b0 += (h11 * g0 - h01 * g1) / det
            b1 += (-h01 * g0 + h00 * g1) / det
        return b1

    ELEV = [(15, "pole_el15"), (30, "pole_el30"), (45, "pole_el45"), (60, "pole_el60"), (75, "pole_el75"), (90, "bev_seq")]
    swept = [t for t in MODELS if t in rnd and any(c == "pole_el15" for (c, _) in rnd[t])]
    if swept:
        md += ["", "## H6 (exploratory): camera elevation, 40 m from the junction centre; 90 deg = bird's-eye frames", "",
               "| model | " + " | ".join(f"{e} deg" for e, _ in ELEV) + " | 15 vs 75 deg: McNemar b / c, p | "
               "logistic slope per 10 deg [95% CI] |", "|---" * (len(ELEV) + 3) + "|"]
        for tag in swept:
            cells_e, data_e = [], {}
            for e, cond in ELEV:
                v = {cl: bool(r["correct"]) for (c, cl), r in rnd[tag].items() if c == cond}
                data_e[e] = v
                k, n = sum(v.values()), len(v)
                lo, hi = wilson(k, n)
                cells_e.append(f"{k / max(1, n):.0%} [{lo:.0%}, {hi:.0%}]" if n else "–")
            common = sorted(set(data_e[15]) & set(data_e[75]))
            b = sum(data_e[75][c] and not data_e[15][c] for c in common)
            c_ = sum(data_e[15][c] and not data_e[75][c] for c in common)
            pts = [(e / 10, data_e[e][cl], pair_of(cl)) for e, _ in ELEV for cl in data_e[e]]
            slope = logit_slope([p[0] for p in pts], [p[1] for p in pts])
            bypair = defaultdict(list)
            for p in pts:
                bypair[p[2]].append(p)
            pairs = list(bypair)
            boots = []
            for _ in range(2000):
                s = [p for q in rng.choices(pairs, k=len(pairs)) for p in bypair[q]]
                boots.append(logit_slope([p[0] for p in s], [p[1] for p in s], iters=12))
            boots.sort()
            md.append(f"| {SHORT[tag]} | " + " | ".join(cells_e) + f" | {b} / {c_}, {mcnemar(b, c_):.4f} | "
                      f"{slope:+.2f} [{boots[50]:+.2f}, {boots[1949]:+.2f}] |")
            summary["models"].setdefault(tag, {})["elevation"] = {
                str(e): {"n": len(data_e[e]), "acc": sum(data_e[e].values()) / max(1, len(data_e[e])),
                         "ci": list(wilson(sum(data_e[e].values()), len(data_e[e])))} for e, _ in ELEV}
            summary["tests"].append({"h": "H6", "test": "15 vs 75 deg elevation (McNemar)", "model": tag,
                                     "input": "pole_el75 vs pole_el15", "metric": "verdict",
                                     "a": sum(data_e[75][c] for c in common) / len(common),
                                     "b": sum(data_e[15][c] for c in common) / len(common), "ci": None,
                                     "counts": f"{b} / {c_}", "p": mcnemar(b, c_), "p_holm": None})
            summary["tests"].append({"h": "H6", "test": "Logistic slope per 10 deg, 15-90 deg", "model": tag,
                                     "input": "elevation", "metric": "slope", "a": None, "b": None, "slope": slope,
                                     "ci": [boots[50], boots[1949]], "counts": "", "p": None, "p_holm": None})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
