"""Score the structured answers of a perception probe (probe_see.py) against each clip's transcript.

usage: python probe_score.py see1          -> per-model table of what the models get right
Ground truth: json_frame from the keyframe's transcript line (both cars' arm and heading), json_seq from the whole
transcript (arrival arm, heading, which car stops, which enters the junction first) and meta.json's side (B on A's
left or right).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "probe"
COLORS = {"A": "red", "B": "blue"}


def truth(clip):
    d = SCENES / clip
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    lines = [l for l in (d / "transcript_v1.txt").read_text(encoding="utf-8").splitlines() if l.startswith("t=")]
    key_t = int(re.search(r"t(\d+)", meta["keyframe_single"]).group(1))
    cars = {}
    for car in "AB":
        states = []
        for l in lines:
            part = l.split(f"| {car}: ")[1].split(" | ")[0]
            if part.startswith("out of view"):
                states.append(None)
                continue
            heading = re.search(r"heading (\w+)", part).group(1)
            where = "junction centre" if "inside the junction" in part else re.search(r"on the (\w+) arm", part).group(1) + " arm"
            states.append({"heading": heading, "where": where, "stopped": "stopped" in part})
        seen = [s for s in states if s]
        entered = next(i for i, s in enumerate(states) if s and s["where"] == "junction centre")
        cars[car] = {"comes_from": seen[0]["where"].split()[0], "drives_towards": seen[0]["heading"],
                     "stops": any(s["stopped"] for s in seen), "entered": entered, "key": states[key_t]}
    first = min("AB", key=lambda c: cars[c]["entered"])
    return {"cars": cars, "first": first, "side": meta["side"]}


def norm(v):
    return str(v).strip().lower().replace("the ", "") if v is not None else None


def find_car(parsed, car):
    """The car entry for `car`: matched by label, else by colour."""
    entries = [c for c in parsed.get("cars") or [] if isinstance(c, dict)]
    for c in entries:
        if norm(c.get("label")) == car.lower():
            return c
    for c in entries:
        if COLORS[car] in (norm(c.get("color")) or ""):
            return c
    return None


def score(row, t):
    """{check: True/False} for one parsed answer."""
    p = row["parsed"] or {}
    s = {"parsed": bool(row["parsed"])}
    if row["question"] == "json_frame":
        s["two_cars"] = p.get("number_of_cars") == 2
        for car in "AB":
            c, k = find_car(p, car), t["cars"][car]["key"]
            s[f"{car}_found"] = c is not None
            s[f"{car}_location"] = bool(c) and norm(c.get("location")) == k["where"]
            s[f"{car}_facing"] = bool(c) and norm(c.get("facing")) == k["heading"]
    else:
        for car in "AB":
            c, k = find_car(p, car), t["cars"][car]
            s[f"{car}_comes_from"] = bool(c) and norm(c.get("comes_from")) == k["comes_from"]
            s[f"{car}_towards"] = bool(c) and norm(c.get("drives_towards")) == k["drives_towards"]
            s[f"{car}_stops"] = bool(c) and c.get("stops_before_junction") is k["stops"]
        s["first_in"] = norm(p.get("first_into_junction")) == t["first"].lower()
        s["b_side"] = norm(p.get("b_relative_to_a")) == t["side"]
    return s


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "see1"
    truths = {}
    table = defaultdict(lambda: defaultdict(list))  # (model, variant, question, condition) -> check -> [bool]
    latest = {}
    for f in sorted(OUT.glob(f"{run}__*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            latest[(r["model"], r.get("variant", "orig"), r["question"], r["condition"], r["clip"])] = r
    for r in latest.values():
        if not r["question"].startswith("json") or r.get("error"):
            continue
        t = truths.setdefault(r["clip"], truth(r["clip"]))
        for k, v in score(r, t).items():
            table[(r["model"], r.get("variant", "orig"), r["question"], r["condition"])][k].append(v)
    for q in ("json_frame", "json_seq"):
        keys = [k for k in table if k[2] == q]
        if not keys:
            continue
        checks = list(table[keys[0]])
        print(f"\n{q}: share of the 16 clips right (chance: arms/headings 25%, A/B and left/right 50%)")
        print(f"{'model':18s} {'variant':8s} {'input':12s} " + " ".join(f"{c[:11]:>11s}" for c in checks))
        for k in sorted(keys):
            row = table[k]
            print(f"{k[0]:18s} {k[1]:8s} {k[3]:12s} " + " ".join(f"{100 * sum(row[c]) / len(row[c]):10.0f}%" for c in checks))


if __name__ == "__main__":
    main()
