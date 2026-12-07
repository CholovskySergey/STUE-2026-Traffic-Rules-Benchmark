"""Data of the viewer's Revision tab (viewer/revision.json): the scored revision round tw1 (stats_rev.py ->
results/revision/stats_rev.json) and, for comparison, the submitted 16-clip round (stats_old.py ->
results/revision/stats_old.json). Percentages are rounded to whole points, as in the paper; p-values to 4 decimals.

usage: python export_revision.py      (after python stats_rev.py and python stats_old.py)
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from stats_rev import CONDS, CORE, MODELS, SHORT

ROOT = Path(__file__).resolve().parent
REV = ROOT / "results" / "revision"
LEVELS = [("transcript", "Transcript"), ("facts", "Facts"), ("sides", "+ Sides"), ("yielder", "+ Yields")]
TEST_INPUTS = {"pole_pole6 vs bev_seq": "Pole camera vs bird's-eye frames", "pole_el75 vs pole_el15": "75° vs 15° elevation",
               "text": "Text (facts ladder)", "elevation": "15–90° elevation"}


def pct(x):
    return None if x is None else round(100 * x)


def p4(x):
    return None if x is None else round(x, 4)


def main():
    rev = json.loads((REV / "stats_rev.json").read_text(encoding="utf-8"))
    old = json.loads((REV / "stats_old.json").read_text(encoding="utf-8"))
    out = {"exported": datetime.now(timezone.utc).isoformat(timespec="seconds"), "core": [SHORT[t] for t in CORE],
           "main": [], "ladder": [], "elevation": [], "tests": [], "submitted": []}
    for tag in MODELS:
        m = rev["models"].get(tag, {})
        group = "core" if tag in CORE else "extension"
        for cond, label in CONDS.items():
            c = m.get(cond)
            if not c:
                continue
            out["main"].append({
                "model": SHORT[tag], "group": group, "input": label, "n": c["n"],
                "acc": pct(c["acc"]), "acc_lo": pct(c["acc_ci"][0]), "acc_hi": pct(c["acc_ci"][1]),
                "p_gt_50": p4(c["p_gt_50"]), "p_gt_50_holm": p4(c["p_gt_50_holm"]), "p_gt_33": p4(c["p_gt_33"]),
                "pairs": c["pairs"], "pair": pct(c["pair_acc"]), "pair_lo": pct(c["pair_ci"][0]),
                "pair_hi": pct(c["pair_ci"][1]), "p_pair_gt_11": p4(c["p_pair_gt_11"]),
                "right": pct(c["right"]), "left": pct(c["left"]), "says_none": pct(c["none"]),
                "unparsed": pct(c["unparsed"]), "seed_mean": pct(c["seed_mean"]), "seed_sd": pct(c["seed_sd"])})
        for key, label in LEVELS:
            c = m.get(f"tfacts_{key}")
            if c:
                out["ladder"].append({"model": SHORT[tag], "group": group, "level": label, "n": c["n"],
                                      "verdict": pct(c["verdict"]), "verdict_lo": pct(c["verdict_ci"][0]),
                                      "verdict_hi": pct(c["verdict_ci"][1]), "give_way": pct(c["give_way"]),
                                      "give_way_lo": pct(c["give_way_ci"][0]), "give_way_hi": pct(c["give_way_ci"][1])})
        for e, c in (m.get("elevation") or {}).items():
            out["elevation"].append({"model": SHORT[tag], "elevation": int(e), "n": c["n"], "acc": pct(c["acc"]),
                                     "acc_lo": pct(c["ci"][0]), "acc_hi": pct(c["ci"][1])})
    for t in rev["tests"]:
        ci = t.get("ci")
        diff = None if t.get("a") is None or t.get("b") is None else t["a"] - t["b"]
        out["tests"].append({
            "hypothesis": t["h"], "test": t["test"], "model": SHORT.get(t["model"], t["model"]),
            "input": CONDS.get(t["input"], TEST_INPUTS.get(t["input"], t["input"])), "metric": t["metric"], "a": pct(t.get("a")), "b": pct(t.get("b")),
            "diff": pct(diff) if diff is not None else None,
            "slope": round(t["slope"], 2) if t.get("slope") is not None else None,
            "ci_lo": (round(ci[0], 2) if t.get("slope") is not None else pct(ci[0])) if ci else None,
            "ci_hi": (round(ci[1], 2) if t.get("slope") is not None else pct(ci[1])) if ci else None,
            "counts": t.get("counts", ""), "p": p4(t.get("p")), "p_holm": p4(t.get("p_holm"))})
    names = {"qwen25vl3b": "Q2.5-3B", "qwen25vl7b": "Q2.5-7B", "qwen25vl32b": "Q2.5-32B", "qwen3vl2b": "Q3-2B",
             "qwen3vl8b": "Q3-8B", "qwen3vl32b": "Q3-32B", "qwen3vl235b": "Q3-235B", "qwen36_27b": "Q3.6-27B",
             "internvl3_2b": "InternVL3-2B", "internvl3_8b": "InternVL3-8B", "gemma4_e4b": "Gemma-4-E4B",
             "ministral3_8b": "Ministral-3-8B", "cosmosreason1_7b": "Cosmos-R1"}
    for tag, c in old.items():
        out["submitted"].append({"model": names.get(tag, tag), "acc": pct(c["acc"]), "acc_lo": pct(c["acc_ci"][0]),
                                 "acc_hi": pct(c["acc_ci"][1]), "pair": pct(c["pair"]), "pair_lo": pct(c["pair_ci"][0]),
                                 "pair_hi": pct(c["pair_ci"][1]), "gap": pct(c["right"] - c["left"]),
                                 "gap_lo": pct(c["gap_ci"][0]), "gap_hi": pct(c["gap_ci"][1]),
                                 "p_above_50": round(c["p_above_50"], 3)})
    (ROOT / "viewer" / "revision.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in out.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
