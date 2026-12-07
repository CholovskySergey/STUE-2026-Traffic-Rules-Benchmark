"""Where does the verdict break? Three tests, each answer ending in one JSON line (who must give way, who entered the
junction first, the verdict), scored against the clips' tracks and labels:
  facts  text only, a ladder of givens on the two-car clips (16) and the three-car clips (12, make_priority_right3.py):
           transcript  the tracker output (positions, headings, speeds, arms once per second), as in round uni1
           facts       the events in words: each car's arm and heading, when it slowed and stopped, when it entered
                       the junction
           sides       facts + for each pair of cars whether their paths cross and who approaches from whose right
           yielder     sides + which car must give way to which, so only the order of events is left to judge
  car3   the three-car clips as 13 images: the clips' own drawing ("base", 60 m), variant "all" (40 m, arrow cars,
         trails) and "all" with the transcript
  ctl    the junction-control ladder's stop-sign and dark-light frames (make_control_variants.py, as in control_probe
         run c1) with the control given as text: the arms the stop signs stand on, the car whose road they are on,
         or that the lights are switched off
  flip   the facts and sides levels on the two-car clips under a counterfactual rule, priority to the LEFT (the
         car that sees the other on its left gives way): the right answers flip, so a model that applies the stated
         rule flips with them and one that falls back on the familiar rule does not
Rules as in prompt u2 (universal wording).

usage: python reason_probe.py q1 --model qwen3vl8b [--tests facts car3 ctl flip]   (results/research/<run>__<model>.jsonl)
"""
import argparse
import json
import re
import time
from itertools import combinations
from pathlib import Path

from PIL import Image

from make_priority_right import COMPASS, JUNCTION, where
from prompts import CONTEXT_U0, CONTEXT_U1, FORMATS, RULES_U2
from render_variants import hint

ROOT = Path(__file__).resolve().parent
SCENES2 = ROOT / "scenes" / "priority_right"
SCENES3 = ROOT / "scenes" / "priority_right3"
OUT = ROOT / "results" / "research"
LEVELS = ("transcript", "facts", "sides", "yielder")
CAR3_INPUTS = {"base": ("frames", "base", 60), "all": ("variants/all", "all", 40),
               "all_transcript": ("variants/all", "all", 40)}
CTL_GIVEN = ("stop_arms", "stop_road", "off_told")
RULES_LEFT = (RULES_U2.replace("Priority to the right", "Priority to the left")
              .replace("approaching from the right", "approaching from the left")
              .replace("on their RIGHT must wait", "on their @ must wait").replace("on their LEFT has priority",
                                                                               "on their RIGHT has priority")
              .replace("on their @ must wait", "on their LEFT must wait"))
assert RULES_LEFT.count("left") == 2 and "LEFT must wait" in RULES_LEFT and "RIGHT has priority" in RULES_LEFT
COLOR = {"A": "red", "B": "blue", "C": "green"}
ARM_VEC = {"east": (1, 0), "north": (0, 1), "west": (-1, 0), "south": (0, -1)}
HEAD_VEC = {"east": (1, 0), "north": (0, 1), "west": (-1, 0), "south": (0, -1)}
OPPOSITE = {"east": "west", "west": "east", "north": "south", "south": "north"}
ASK = "Explain briefly (under 200 words), then end with exactly one line of the form\n"
JSON2 = ('JSON: {"must_give_way": "A" or "B", "entered_first": "A" or "B", "violation": true or false, '
         '"violator": "A" or "B" or null}')
JSON3 = ('JSON: {"must_give_way": {"A": "B" or "C" or null, "B": "A" or "C" or null, "C": "A" or "B" or null}, '
         '"entered_order": [the three letters in the order the cars entered the junction], "violation": true or false, '
         '"violator": "A" or "B" or "C" or null}\n'
         'where must_give_way gives, for each car, the car it must give way to (null if it must give way to nobody).')
QUESTION2 = "Question: did car A (red) or car B (blue) break a traffic rule in this recording? "
QUESTION3 = "Question: did car A (red), car B (blue) or car C (green) break a traffic rule in this recording? "


def events(tracks):
    """Per car: approach arm, heading, when it starts braking, its stop interval (or None) and when its centre
    enters the junction square; from the 0.1 s tracks."""
    ev = {}
    for name, h in tracks.items():
        ts = sorted(h, key=float)
        first = h[ts[0]]
        stopped = [float(t) for t in ts if h[t]["v"] < 0.1]
        slow = next((float(t) for t in ts if h[t]["v"] < first["v"] - 0.05), None)
        ev[name] = {"arm": where(first).split(" arm")[0].replace("on the ", ""), "heading": COMPASS[first["yaw"]],
                    "slow": slow, "stop": (min(stopped), max(stopped)) if stopped else None,
                    "enter": next(float(t) for t in ts if abs(h[t]["x"]) <= JUNCTION and abs(h[t]["y"]) <= JUNCTION)}
    return ev


def crosses(ev, a, b):
    return HEAD_VEC[ev[a]["heading"]] not in (HEAD_VEC[ev[b]["heading"]],
                                               tuple(-c for c in HEAD_VEC[ev[b]["heading"]]))


def on_right(ev, me, other):
    """Does `other` approach from `me`'s right? (the right of a car heading d is (d_y, -d_x))"""
    dx, dy = HEAD_VEC[ev[me]["heading"]]
    ax, ay = ARM_VEC[ev[other]["arm"]]
    return ax * dy - ay * dx > 0


def gives_way(ev):
    """Car -> the car it must give way to by the right-hand rule (None: nobody)."""
    out = {n: None for n in ev}
    for a, b in combinations(sorted(ev), 2):
        if crosses(ev, a, b):
            if on_right(ev, a, b):
                out[a] = b
            elif on_right(ev, b, a):
                out[b] = a
    return out


def facts_text(ev, level):
    lines = ["Facts from the recording (exact):"]
    for n, e in ev.items():
        s = (f"- Car {n} ({COLOR[n]}) approaches on the {e['arm']} arm, heading {e['heading']}, and drives straight "
             "across. ")
        if e["stop"]:
            s += (f"It slows down from t = {e['slow']:.1f} s, is stopped at its stop line from t = {e['stop'][0]:.1f} s "
                  f"to t = {e['stop'][1]:.1f} s, then moves off and enters the junction at t = {e['enter']:.1f} s.")
        else:
            s += f"It keeps its speed and enters the junction at t = {e['enter']:.1f} s."
        lines.append(s)
    if level in ("sides", "yielder"):
        for a, b in combinations(sorted(ev), 2):
            if not crosses(ev, a, b):
                lines.append(f"- Cars {a} and {b} drive in opposite directions on the same road, so their paths do "
                             "not cross.")
                continue
            side = {True: "right", False: "left"}
            lines.append(f"- The paths of cars {a} and {b} cross. Seen from car {a}'s driver, car {b} approaches from "
                         f"the {side[on_right(ev, a, b)]}; seen from car {b}'s driver, car {a} approaches from the "
                         f"{side[on_right(ev, b, a)]}.")
    if level == "yielder":
        gw = gives_way(ev)
        lines.append("- So, by the rules: " + "; ".join(
            f"car {n} must give way to car {gw[n]}" if gw[n] else f"car {n} must give way to nobody" for n in sorted(gw))
            + ".")
    return "\n".join(lines)


def context_text(n_cars):
    return CONTEXT_U0 if n_cars == 2 else CONTEXT_U0.replace("Two cars, labelled A and B, take part.",
                                                             "Three cars, labelled A, B and C, take part.")


def context_images(variant, view):
    cars = ("Three cars take part: car A is the RED car labelled 'A', car B is the BLUE car labelled 'B', car C is the "
            "GREEN car labelled 'C'. " + hint(variant))
    out = CONTEXT_U1.replace("The view covers 60 m x 60 m", f"The view covers {view} m x {view} m")
    out = out.replace("Two cars take part: car A is the RED car labelled 'A', car B is the BLUE car labelled 'B'. "
                      "The light-blue stripe on each car is its windscreen, so it marks the front of the car.", cars)
    assert "Three cars" in out and f"{view} m x {view} m" in out
    return out


def entered_groups(ev):
    """The cars grouped by entry time, in order (cars entering together form one group)."""
    times = sorted({e["enter"] for e in ev.values()})
    return [sorted(n for n, e in ev.items() if e["enter"] == t) for t in times]


def norm(x):
    x = None if x is None else str(x).strip().strip("'\"").upper()
    return None if x in (None, "", "NULL", "NONE", "NOBODY") else x


def score(p, truth):
    """Scores of a parsed answer against truth {must_give_way, order (groups), violation, violator}."""
    out = {}
    gw = p.get("must_give_way")
    if isinstance(truth["must_give_way"], dict):
        gw = gw if isinstance(gw, dict) else {}
        out["give_way_ok"] = all(norm(gw.get(n)) == truth["must_give_way"][n] for n in truth["must_give_way"])
        order = [norm(c) for c in p.get("entered_order") or []]
        flat = [c for g in truth["order"] for c in g]
        ok = sorted(order) == sorted(flat)
        pos = 0
        for g in truth["order"]:  # each group's cars must fill the next places, in any order within the group
            ok = ok and sorted(order[pos:pos + len(g)]) == g
            pos += len(g)
        out["order_ok"] = ok
    else:
        out["give_way_ok"] = norm(gw) == truth["must_give_way"]
        out["order_ok"] = norm(p.get("entered_first")) == truth["order"][0][0]
    viol = p.get("violation")
    viol = viol if isinstance(viol, bool) else str(viol).lower() == "true"
    out["verdict_ok"] = viol == truth["violation"] and (not truth["violation"] or norm(p.get("violator")) == truth["violator"])
    return out


def parse(ans):
    m = re.findall(r"\{(?:[^{}]|\{[^{}]*\})*\}", ans.split("</think>")[-1])
    for s in reversed(m):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            continue
    return None


def clip_info(clip_dir):
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    tracks = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8"))
    ev = events(tracks)
    gw = gives_way(ev)
    lab = meta["label"]
    if "must_give_way" in meta:  # three cars
        assert {n: gw[n] for n in meta["must_give_way"]} == meta["must_give_way"] and gw["B"] is None, clip_dir
        truth_gw = gw
    else:
        yielder = "A" if meta["side"] == "right" else "B"
        assert gw[yielder] and not gw["AB".replace(yielder, "")], clip_dir
        truth_gw = yielder
    truth = {"must_give_way": truth_gw, "order": entered_groups(ev), "violation": lab["violation"],
             "violator": lab["violator"]}
    return meta, ev, truth


def jobs_for(tests):
    """(test, clip, level, truth, build) per query; build() returns (content, images)."""
    jobs = []
    roots = ([("facts", SCENES2), ("facts", SCENES3)] if "facts" in tests else []) + (
        [("tfacts", ROOT / "scenes" / "twins")] if "tfacts" in tests else [])  # tfacts: make_twin_clips.py's pairs
    if roots:
        for test, root in roots:
            for clip_dir in sorted(p for p in root.iterdir() if p.is_dir()):
                meta, ev, truth = clip_info(clip_dir)
                n = len(ev)
                for level in LEVELS:
                    def build(clip_dir=clip_dir, ev=ev, n=n, level=level):
                        body = ("Object tracker output, one line per second:\n"
                                + (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8")
                                if level == "transcript" else facts_text(ev, level))
                        q = (QUESTION2 + ASK + JSON2) if n == 2 else (QUESTION3 + ASK + JSON3)
                        text = context_text(n) + "\n\n" + RULES_U2 + "\n\n" + body + "\n\n" + q
                        return [{"type": "text", "text": text}], []
                    jobs.append((test, clip_dir.name, level, truth, build))
    if "car3" in tests:
        for clip_dir in sorted(p for p in SCENES3.iterdir() if p.is_dir()):
            meta, ev, truth = clip_info(clip_dir)
            for inp, (sub, variant, view) in CAR3_INPUTS.items():
                def build(clip_dir=clip_dir, inp=inp, sub=sub, variant=variant, view=view):
                    content = [{"type": "text", "text": context_images(variant, view) + "\n\n" + RULES_U2 + "\n\n"
                                + "13 bird's-eye-view frames in time order, one per second:\n"}]
                    images = []
                    for t in range(13):
                        content += [{"type": "text", "text": f"t = {t} s:"}, {"type": "image"}]
                        images.append(Image.open(clip_dir / sub / f"t{t:02d}.png").convert("RGB"))
                    tail = ""
                    if inp == "all_transcript":
                        tail = ("\nObject tracker output, one line per second:\n"
                                + (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8") + "\n")
                    content.append({"type": "text", "text": tail + "\n" + QUESTION3 + ASK + JSON3})
                    return content, images
                jobs.append(("car3", clip_dir.name, inp, truth, build))
    if "ctl" in tests:
        from control_probe import QUESTION, SUB
        ctl_truth = json.loads((SCENES2 / "control_truth.json").read_text(encoding="utf-8"))
        for clip_dir in sorted(p for p in SCENES2.iterdir() if p.is_dir()):
            meta, ev, _ = clip_info(clip_dir)
            yielder = "A" if meta["side"] == "right" else "B"
            priority = "B" if yielder == "A" else "A"
            arm = ev[priority]["arm"]
            for given in CTL_GIVEN:
                level = "lights_off" if given == "off_told" else "stop"
                if given == "stop_arms":
                    note = f"Given: stop signs stand at the stop lines of the {arm} and {OPPOSITE[arm]} arms."
                elif given == "stop_road":
                    note = (f"Given: stop signs stand at the stop lines of the road car {priority} drives on (the "
                            f"{arm} and {OPPOSITE[arm]} arms); the other road has none.")
                else:
                    note = "Given: the traffic lights at this junction are switched off (all signal heads are dark)."

                def build(clip_dir=clip_dir, level=level, note=note):
                    content = [{"type": "text", "text": "13 bird's-eye-view frames of a road junction, seen from "
                                "straight above, in time order, one per second; north is up. Each car's front is "
                                "marked by a light-blue stripe (its windscreen).\n"}]
                    images = []
                    for t in range(13):
                        content += [{"type": "text", "text": f"t = {t} s:"}, {"type": "image"}]
                        images.append(Image.open(clip_dir / "variants" / SUB[level] / f"t{t:02d}.png").convert("RGB"))
                    content.append({"type": "text", "text": "\n" + note + "\n" + QUESTION})
                    return content, images
                jobs.append(("ctl", clip_dir.name, given, ctl_truth[clip_dir.name][level], build))
    if "flip" in tests:
        for clip_dir in sorted(p for p in SCENES2.iterdir() if p.is_dir()):
            meta, ev, truth = clip_info(clip_dir)
            right_yielder = truth["must_give_way"]
            left_yielder = "B" if right_yielder == "A" else "A"
            # the labels flip: where the right-hand yielder waited (comp), the left-hand yielder went first and made
            # it stop (a violation by the left-hand yielder); where the right-hand yielder went first (viol), the
            # left-hand yielder braked for it (no violation)
            viol = not truth["violation"]
            flipped = {"must_give_way": left_yielder, "order": truth["order"], "violation": viol,
                       "violator": left_yielder if viol else None}
            for level in ("facts", "sides"):
                def build(ev=ev, level=level):
                    text = (context_text(2) + "\n\n" + RULES_LEFT + "\n\n" + facts_text(ev, level) + "\n\n"
                            + QUESTION2 + ASK + JSON2)
                    return [{"type": "text", "text": text}], []
                jobs.append(("flip", clip_dir.name, level, flipped, build))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tests", nargs="+", default=["facts", "car3", "ctl"], choices=["facts", "car3", "ctl", "flip"])
    args = ap.parse_args()
    import torch

    import run_vlm as rv
    from common import MODELS
    from prompts import NATIVE

    need = 70 if "32b" in args.model else 24  # GB free before loading: other jobs may share the GPU
    while torch.cuda.mem_get_info()[0] < need * 2 ** 30:
        time.sleep(15)
    fmt = NATIVE.get(args.model, "plain")
    suffix = FORMATS[fmt].get("suffix")
    out_path = OUT / f"{args.run}__{args.model}.jsonl"
    done = set()
    if out_path.exists():
        done = {(r["test"], r["clip"], r["level"]) for r in map(json.loads, out_path.read_text().splitlines())
                if not r.get("error")}
    jobs = [j for j in jobs_for(args.tests) if j[:3] not in done]
    print(f"== {args.model} ({fmt}) {len(jobs)} queries", flush=True)
    model, processor = rv.load(MODELS[args.model], "bf16")
    max_new = 3072 if suffix else 1536
    with out_path.open("a", encoding="utf-8") as out:
        for test in ("facts", "flip", "car3", "ctl"):
            part = [j for j in jobs if j[0] == test]
            size = 8 if test in ("facts", "flip") else 4
            for i in range(0, len(part), size):
                batch = part[i:i + size]
                items = []
                for *_, build in batch:
                    content, images = build()
                    if suffix:
                        content[-1] = {"type": "text", "text": content[-1]["text"] + "\n" + suffix}
                    items.append((content, images, None))
                answers = rv.generate_batch(model, processor, items, max_new, fmt, 448)
                for (test_, clip, level, truth, _), (ans, n_in, n_out, err) in zip(batch, answers):
                    p = parse(ans)
                    row = {"test": test_, "clip": clip, "level": level, "truth": truth, "parsed": p, "answer": ans,
                           "input_tokens": n_in, "output_tokens": n_out, "error": err}
                    if p:
                        try:
                            row.update(score(p, truth) if test_ != "ctl" else {
                                "control_ok": str(p.get("control", "")).lower() == truth["control"],
                                "give_way_ok": p.get("must_give_way") == truth["must_give_way"],
                                "verdict_ok": bool(p.get("violation")) == truth["violation"] and (
                                    not truth["violation"] or p.get("violator") == truth["violator"])})
                        except (AttributeError, TypeError) as exc:  # a JSON of the wrong shape
                            row["score_error"] = str(exc)[:200]
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"{test_:5s} {clip:18s} {level:14s} " + (" ".join(
                        f"{k[:-3]} {row.get(k)}" for k in ("control_ok", "give_way_ok", "order_ok", "verdict_ok")
                        if k in row) if p else "NO JSON" + (f" ({err})" if err else "")), flush=True)
    print(f"done {args.model}", flush=True)


if __name__ == "__main__":
    main()
