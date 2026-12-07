"""Tables of the final round (2026-11-08) from every result file: benchmark rounds (uni1, nat1, blind1), the facts
ladder, the counterfactual rule, three-car and control tests (reason_probe runs q1/q2 on transformers, fin1 on vLLM),
the label-aware augmentations (aug) and the complex series (cx). Prints markdown and writes results/final_summary.json.

usage: python final_score.py [--md results/final_tables.md]
"""
import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
NAMES = {"qwen25vl3b": "Qwen2.5-VL-3B", "qwen25vl7b": "Qwen2.5-VL-7B", "qwen25vl32b": "Qwen2.5-VL-32B",
         "qwen3vl2b": "Qwen3-VL-2B", "qwen3vl8b": "Qwen3-VL-8B", "qwen3vl32b": "Qwen3-VL-32B",
         "qwen3vl235b": "Qwen3-VL-235B-A22B", "qwen3vl8b_think": "Qwen3-VL-8B-Thinking",
         "qwen3vl32b_think": "Qwen3-VL-32B-Thinking", "qwen36_27b": "Qwen3.6-27B", "internvl3_2b": "InternVL3-2B",
         "internvl3_8b": "InternVL3-8B", "gemma4_e4b": "Gemma-4-E4B", "ministral3_8b": "Ministral-3-8B",
         "cosmosreason1_7b": "Cosmos-Reason1-7B", "cosmosreason2_8b": "Cosmos-Reason2-8B",
         "autodrive_r2_7b": "AutoDrive-R2-7B"}
ORDER = list(NAMES)
SWAP = {"A": "B", "B": "A"}


def rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "–"


def verdict_of(p):
    if not isinstance(p, dict):
        return None
    v = p.get("violation")
    if v is True or str(v).lower() == "true":
        return "V:" + str(p.get("violator")).upper()
    if v is False or str(v).lower() == "false":
        return "none"
    return None


# ---------------------------------------------------------------- benchmark rounds
def rounds():
    out = {}
    for f in sorted(glob.glob(str(RES / "priority_right__*__*.jsonl"))):
        run, tag = Path(f).stem.split("__")[1:]
        if run not in ("uni1", "nat1", "blind1"):
            continue
        rs = {(r["prompt"], r["condition"], r["clip"]): r for r in rows(f) if not r.get("error")}
        rs = list(rs.values())
        if run == "blind1" or all(r["condition"] == "blind" for r in rs):
            out.setdefault(tag, {})["blind"] = {r["prompt"]: verdict_of(r["parsed"]) for r in rs if r["condition"] == "blind"}
            if run == "blind1":
                continue
        main = [r for r in rs if r["condition"] != "blind" and "video" not in r["condition"]]
        if not main:
            continue
        n = len(main)
        acc = sum(bool(r["correct"]) for r in main)
        pairs = defaultdict(dict)
        rot = defaultdict(list)
        for r in main:
            pairs[(r["prompt"], r["condition"], r["rotation"], r["side"])][r["twin"]] = r
            rot[(r["prompt"], r["condition"], r["side"], r["twin"])].append(r)
        full_pairs = [v for v in pairs.values() if len(v) == 2]
        full_rot = [v for v in rot.values() if len(v) == 4]
        side = {s: [r for r in main if r["side"] == s] for s in ("right", "left")}
        blind = [r for r in rs if r["condition"] == "blind"]
        if blind:
            out.setdefault(tag, {})["blind"] = {r["prompt"]: verdict_of(r["parsed"]) for r in blind}
        out.setdefault(tag, {})[run] = {
            "n": n, "acc": acc / n,
            "pair": sum(all(bool(x["correct"]) for x in v.values()) for v in full_pairs) / max(1, len(full_pairs)),
            "rot4": sum(all(bool(x["correct"]) for x in v) for v in full_rot) / max(1, len(full_rot)),
            "right": sum(bool(r["correct"]) for r in side["right"]) / max(1, len(side["right"])),
            "left": sum(bool(r["correct"]) for r in side["left"]) / max(1, len(side["left"])),
            "no_violation": sum(verdict_of(r["parsed"]) == "none" for r in main) / n,
            "blames_A": sum(verdict_of(r["parsed"]) == "V:A" for r in main) / n,
            "unparsed": sum(verdict_of(r["parsed"]) is None for r in main) / n,
            "backend": main[0].get("backend", "transformers"),
            "by_condition": {c: sum(bool(r["correct"]) for r in main if r["condition"] == c)
                             / max(1, sum(r["condition"] == c for r in main)) for c in sorted({r["condition"] for r in main})},
        }
    return out


# ---------------------------------------------------------------- reason_probe-style tests
def probe_rows():
    """{tag: [rows]} from q1/q2 (transformers) and fin1 (vLLM); later files win per (test, clip, level)."""
    out = defaultdict(dict)
    for run in ("q1", "q2", "fin1"):
        for f in sorted(glob.glob(str(RES / "research" / f"{run}__*.jsonl"))):
            tag = Path(f).stem.split("__")[1]
            for r in rows(f):
                if r.get("error"):
                    continue
                out[tag][(r["test"], r["clip"], r["level"])] = r
    return {t: list(v.values()) for t, v in out.items()}


def count(rs, key):
    return sum(bool(r.get(key)) for r in rs), len(rs)


def ladder(pr):
    out = {}
    for tag, rs in pr.items():
        for level in ("transcript", "facts", "sides", "yielder"):
            two = [r for r in rs if r["test"] == "facts" and r["level"] == level and "3car" not in r["clip"]]
            three = [r for r in rs if r["test"] == "facts" and r["level"] == level and "3car" in r["clip"]]
            if two:
                out.setdefault(tag, {})[level] = {"2car_gw": count(two, "give_way_ok"), "2car_verdict": count(two, "verdict_ok"),
                                                  "3car_gw": count(three, "give_way_ok"), "3car_verdict": count(three, "verdict_ok")}
        for level in ("facts", "sides"):
            fl = [r for r in rs if r["test"] == "flip" and r["level"] == level]
            if fl:
                out.setdefault(tag, {})[f"flip_{level}"] = {"gw": count(fl, "give_way_ok"), "verdict": count(fl, "verdict_ok")}
        for level in ("base", "all", "all_transcript"):
            c3 = [r for r in rs if r["test"] == "car3" and r["level"] == level]
            if c3:
                out.setdefault(tag, {})[f"car3_{level}"] = {"gw": count(c3, "give_way_ok"), "order": count(c3, "order_ok"),
                                                            "verdict": count(c3, "verdict_ok")}
        for level in ("stop_arms", "stop_road", "off_told"):
            ct = [r for r in rs if r["test"] == "ctl" and r["level"] == level]
            if ct:
                out.setdefault(tag, {})[f"ctl_{level}"] = {"gw": count(ct, "give_way_ok"), "verdict": count(ct, "verdict_ok")}
    return out


def aug(pr):
    out = {}
    for tag, rs in pr.items():
        a = [r for r in rs if r["test"] == "aug"]
        if not a:
            continue
        by = defaultdict(dict)
        for r in a:
            by[r["level"]][r["clip"]] = r
        res = {}
        for level, d in sorted(by.items()):
            res[level] = {k: count(list(d.values()), k + "_ok") for k in ("give_way", "order", "verdict")}

        def gw(r):
            p = r.get("parsed") if r else None
            return str(p.get("must_give_way")).upper() if isinstance(p, dict) else None
        for base, other, kind in (("orig_seq", "swap_seq", "swap"), ("orig_txt", "swap_txt", "swap"),
                                  ("orig_seq", "flip_seq", "flip")):
            follow = stick = n = 0
            for clip, r0 in by.get(base, {}).items():
                r1 = by.get(other, {}).get(clip)
                g0, g1 = gw(r0), gw(r1)
                if g0 not in ("A", "B") or g1 not in ("A", "B"):
                    continue
                n += 1
                follow += g1 == SWAP[g0]  # swap: the same car under its new letter; flip: the other car
                stick += g1 == g0
            res[f"{base}->{other}"] = {"follows": follow, "same_letter": stick, "n": n}
        orig = by.get("orig_seq", {})
        for level, d in by.items():
            if level.startswith("photo_"):
                same = sum(verdict_of(d[c].get("parsed")) == verdict_of(orig[c].get("parsed")) for c in d if c in orig)
                res[level]["same_verdict_as_orig"] = (same, sum(c in orig for c in d))
        out[tag] = res
    return out


def cx(pr):
    out = {}
    for tag, rs in pr.items():
        c = [r for r in rs if r["test"] == "cx"]
        if not c:
            continue
        res = {}
        for series in ("two", "dist", "cyc", "ped"):
            for level in ("all_transcript", "facts", "sides"):
                part = [r for r in c if f"_{series}_" in r["clip"] and r["level"] == level]
                if part:
                    res[f"{series}/{level}"] = {"gw": count(part, "give_way_ok"),
                                                "order": count([r for r in part if "order_ok" in r], "order_ok"),
                                                "verdict": count(part, "verdict_ok"), "n": len(part)}
        out[tag] = res
    return out


def fmt_c(c):
    return f"{c[0]}/{c[1]}" if c[1] else "–"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default=str(RES / "final_tables.md"))
    args = ap.parse_args()
    R = rounds()
    pr = probe_rows()
    L, A, C = ladder(pr), aug(pr), cx(pr)
    md = ["# Final round tables (generated by final_score.py)", ""]
    md += ["## Benchmark rounds (two-car clips, frames and transcript inputs, no video)", "",
           "| model | run | n | acc | twin pair | all 4 rot. | B right / left | says none | blames A | unparsed | blind answer (u0/u2/u7) | backend |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in [t for t in ORDER if t in R]:
        for run in ("uni1", "nat1"):
            d = R[tag].get(run)
            if not d:
                continue
            bl = R[tag].get("blind", {})
            md.append(f"| {NAMES[tag]} | {run} | {d['n']} | {d['acc']:.0%} | {d['pair']:.0%} | {d['rot4']:.0%} | "
                      f"{d['right']:.0%} / {d['left']:.0%} | {d['no_violation']:.0%} | {d['blames_A']:.0%} | "
                      f"{d['unparsed']:.0%} | {' / '.join(str(bl.get(p, '–')) for p in ('u0', 'u2', 'u7'))} | {d['backend']} |")
    md += ["", "## Facts ladder (text only): who gives way / verdict", "",
           "| model | transcript 2 cars | facts | sides | yielder | transcript 3 cars | facts | sides | yielder | flip facts | flip sides |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in [t for t in ORDER if t in L and "facts" in L[t]]:
        d = L[tag]
        cells = [f"{fmt_c(d[l]['2car_gw'])} / {fmt_c(d[l]['2car_verdict'])}" if l in d else "–" for l in ("transcript", "facts", "sides", "yielder")]
        cells += [f"{fmt_c(d[l]['3car_gw'])} / {fmt_c(d[l]['3car_verdict'])}" if l in d else "–" for l in ("transcript", "facts", "sides", "yielder")]
        cells += [f"{fmt_c(d[l]['gw'])} / {fmt_c(d[l]['verdict'])}" if l in d else "–" for l in ("flip_facts", "flip_sides")]
        md.append(f"| {NAMES[tag]} | " + " | ".join(cells) + " |")
    md += ["", "## Three-car images and control ladder: who gives way / entry order / verdict", "",
           "| model | 3 cars base | all | all + transcript | stop signs (arms) | stop signs (road) | lights off told |", "|---|---|---|---|---|---|---|"]
    for tag in [t for t in ORDER if t in L and any(k.startswith(("car3", "ctl")) for k in L[t])]:
        d = L[tag]
        cells = [f"{fmt_c(d[k]['gw'])} / {fmt_c(d[k]['order'])} / {fmt_c(d[k]['verdict'])}" if k in d else "–"
                 for k in ("car3_base", "car3_all", "car3_all_transcript")]
        cells += [f"{fmt_c(d[k]['gw'])} / {fmt_c(d[k]['verdict'])}" if k in d else "–" for k in ("ctl_stop_arms", "ctl_stop_road", "ctl_off_told")]
        md.append(f"| {NAMES[tag]} | " + " | ".join(cells) + " |")
    md += ["", "## Augmentations (16 two-car clips): who gives way / who went first / verdict", ""]
    levels = ["orig_seq", "swap_seq", "flip_seq", "orig_txt", "swap_txt"] + [f"photo_{c}" for c in
                                                                              ("sunny", "rain", "fog", "night", "snow", "eastern", "suburb_us")]
    md += ["| model | " + " | ".join(levels) + " |", "|---" * (len(levels) + 1) + "|"]
    for tag in [t for t in ORDER if t in A]:
        d = A[tag]
        md.append(f"| {NAMES[tag]} | " + " | ".join(
            f"{fmt_c(d[l]['give_way'])} / {fmt_c(d[l]['order'])} / {fmt_c(d[l]['verdict'])}" if l in d else "–" for l in levels) + " |")
    md += ["", "Letter tracking (who gives way, clips with an A/B answer in both): follows the car or the rule / keeps the same letter", "",
           "| model | swap (frames) | swap (transcript) | rule flip (frames) | photo: same verdict as schematic (sunny, rain, fog, night, snow, eastern, suburb_us) |", "|---|---|---|---|---|"]
    for tag in [t for t in ORDER if t in A]:
        d = A[tag]
        cells = [f"{d[k]['follows']} / {d[k]['same_letter']} (n={d[k]['n']})" if k in d else "–"
                 for k in ("orig_seq->swap_seq", "orig_txt->swap_txt", "orig_seq->flip_seq")]
        cells.append(", ".join(fmt_c(d[f"photo_{c}"]["same_verdict_as_orig"]) if f"photo_{c}" in d else "–"
                               for c in ("sunny", "rain", "fog", "night", "snow", "eastern", "suburb_us")))
        md.append(f"| {NAMES[tag]} | " + " | ".join(cells) + " |")
    md += ["", "## Complex series: who gives way / who went first / verdict", ""]
    keys = [f"{s}/{l}" for s in ("two", "dist", "cyc", "ped") for l in ("all_transcript", "facts", "sides")]
    md += ["| model | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for tag in [t for t in ORDER if t in C]:
        d = C[tag]
        md.append(f"| {NAMES[tag]} | " + " | ".join(
            f"{fmt_c(d[k]['gw'])} / {fmt_c(d[k]['order'])} / {fmt_c(d[k]['verdict'])}" if k in d else "–" for k in keys) + " |")
    text = "\n".join(md)
    Path(args.md).write_text(text, encoding="utf-8")
    (RES / "final_summary.json").write_text(json.dumps({"rounds": R, "ladder": L, "aug": A, "cx": C}, indent=1,
                                                       default=list), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
