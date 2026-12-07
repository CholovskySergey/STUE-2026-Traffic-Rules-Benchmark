"""Randomised two-car training clips for the fine-tuning check (lora_train.py): is the benchmark learnable at all?

Same junction, the same eight approach pairs (A from the base arm, B from its right or left, four rotations) and the
same drawing as the benchmark (render_variants "base", 448 px, A red, B blue), but every clip draws its own cruise
speeds (4.5-8 m/s), start distances, braking and pulling-away rates and timing, and the car that gives way either
stops at its stop line or only slows down. Three kinds:
  comp   the car without priority (the yielder) brakes and lets the other car cross first: no violation
  viol   the yielder keeps going and crosses first, so the car with priority has to brake or stop: violation
  clear  both keep their speed and pass the crossing point at least 2.5 s apart: nobody is forced, no violation
Each clip is simulated at 0.01 s and rejected if the cars would overlap at the crossing point, if braking was not
actually needed (in comp and viol the braking car would otherwise have reached the crossing point within 1 s of
the other), or if the second car does not enter the junction by t = 12 s. The label comes from the simulation.
Also written: a short worked answer (geometry, who entered first, verdict, FINAL line) used as the training target.

usage: python make_train_clips.py [--n 960] [--seed 0] [--workers 48] [--out scenes/train_priority_right]
       (a held-out test set: --n 96 --seed 1 --out scenes/test_priority_right)
"""
import argparse
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path

import make_priority_right as mpr
from make_priority_right import DT_SIM, FRAME_TIMES, KEYFRAME_SINGLE, ROTATIONS, SIDES, STOP_S, T_END, rotate

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "scenes" / "train_priority_right"
OCCUPY = 3.75  # m along the path either side of the crossing point (half a car length + half a car width + margin)


def profile(v0, s_init, mode, a_brake, a_acc, v_min=0.0, release=None):
    """Arc position s(t) and speed v(t) every 0.1 s. mode "cruise"; "stop": brake to a stop with the front at the
    stop line, wait until `release`, pull away; "slow": brake to v_min before the stop line, roll at v_min until
    `release`, speed up again."""
    s, v, t, phase = s_init, v0, 0.0, "cruise"
    samples = {}
    step = round(0.1 / DT_SIM)
    for i in range(int(round(T_END / DT_SIM)) + 1):
        if i % step == 0:
            samples[round(t, 1)] = (s, v)
        if phase == "cruise" and mode == "stop" and STOP_S - s <= v * v / (2 * a_brake):
            phase = "brake"
        if phase == "cruise" and mode == "slow" and STOP_S - 3.0 - s <= (v * v - v_min * v_min) / (2 * a_brake):
            phase = "brake"
        if phase == "brake" and mode == "stop":
            remaining = max(STOP_S - s, 1e-6)
            v = max(v - (v * v / (2 * remaining)) * DT_SIM, 0.0)
            if v < 0.05:
                v, phase = 0.0, "wait"
        elif phase == "brake":
            v = max(v - a_brake * DT_SIM, v_min)
            if v <= v_min:
                phase = "wait"
        elif phase == "wait" and t >= release:
            phase = "accelerate"
        elif phase == "accelerate":
            v = min(v + a_acc * DT_SIM, v0)
        s += v * DT_SIM
        t += DT_SIM
    return samples


def interval(samples, s_c):
    """(first, last) time the car is within OCCUPY of the crossing point (None if never by T_END)."""
    ts = [t for t, (s, _) in samples.items() if abs(s - s_c) <= OCCUPY]
    return (min(ts), max(ts)) if ts else None


def geometry(side, rot):
    """Per car: start, direction (rotated) and arc position of the crossing point."""
    g = {}
    for name in ("A", "B"):
        (x0, y0), (dx, dy) = SIDES[side][name]
        g[name] = {"start": rotate(x0, y0, rot), "dir": rotate(dx, dy, rot)}
    # the crossing point: A's x (or y) line meets B's line; solve start_A + a dir_A = start_B + b dir_B
    (ax, ay), (adx, ady) = g["A"]["start"], g["A"]["dir"]
    (bx, by), (bdx, bdy) = g["B"]["start"], g["B"]["dir"]
    det = adx * -bdy - ady * -bdx
    a = ((bx - ax) * -bdy - (by - ay) * -bdx) / det
    b = (adx * (by - ay) - ady * (bx - ax)) / det
    g["A"]["s_c"], g["B"]["s_c"] = a, b
    return g


def sample_clip(rng, side, rot, kind):
    """One clip of `kind` (or None if the draw was rejected): tracks, label, facts for the worked answer."""
    g = geometry(side, rot)
    yielder = SIDES[side]["yields"]
    prio = "B" if yielder == "A" else "A"
    p = {n: {"v0": rng.uniform(4.5, 8.0), "s_init": -rng.uniform(-4.0, 10.0), "a_brake": rng.uniform(1.8, 3.5),
             "a_acc": rng.uniform(1.5, 3.0)} for n in ("A", "B")}
    cruise = {n: profile(p[n]["v0"], p[n]["s_init"], "cruise", 1, 1) for n in p}
    occ0 = {n: interval(cruise[n], g[n]["s_c"]) for n in p}
    if not all(occ0.values()):
        return None
    if kind == "clear":
        gap = max(occ0["A"][0] - occ0["B"][1], occ0["B"][0] - occ0["A"][1])
        if gap < 2.5:
            return None
        prof, modes = cruise, {"A": "cruise", "B": "cruise"}
    else:
        first, braker = (prio, yielder) if kind == "comp" else (yielder, prio)
        f0, b0 = occ0[first], occ0[braker]
        if not (b0[0] < f0[1] + 1.0 and b0[1] > f0[0] - 1.0):  # without braking they would have met
            return None
        mode = "stop" if rng.random() < (0.7 if kind == "comp" else 0.6) else "slow"
        v_min = 0.0 if mode == "stop" else rng.uniform(1.0, 2.5)
        release = f0[1] + rng.uniform(-0.8 if mode == "stop" else 0.0, 2.0)
        prof = {first: cruise[first],
                braker: profile(p[braker]["v0"], p[braker]["s_init"], mode, p[braker]["a_brake"], p[braker]["a_acc"],
                                v_min, release)}
        modes = {first: "cruise", braker: mode}
    occ = {n: interval(prof[n], g[n]["s_c"]) for n in p}
    if not all(occ.values()) or (occ["A"][0] <= occ["B"][1] and occ["B"][0] <= occ["A"][1]):
        return None  # never reaches the crossing point, or the two would overlap there
    tracks = {}
    for n in ("A", "B"):
        (x0, y0), (dx, dy) = g[n]["start"], g[n]["dir"]
        yaw = round(math.degrees(math.atan2(dy, dx))) % 360
        tracks[n] = {t: {"x": x0 + s * dx, "y": y0 + s * dy, "yaw": yaw, "v": v} for t, (s, v) in prof[n].items()}
    enter = {}
    for n, tr in tracks.items():
        inside = [t for t, st in tr.items() if abs(st["x"]) <= mpr.JUNCTION and abs(st["y"]) <= mpr.JUNCTION]
        if not inside:
            return None
        enter[n] = min(inside)
    if not 1.5 <= min(enter.values()) <= 8.0 or max(enter.values()) > 12.0:
        return None
    order = sorted(enter, key=enter.get)
    if kind != "clear" and order[0] != first:
        return None
    viol = kind == "viol"
    label = {"violation": viol, "violator": yielder if viol else None, "rule": "priority to the right" if viol else None}
    return {"tracks": tracks, "label": label, "kind": kind, "yielder": yielder, "priority": prio, "modes": modes,
            "enter": enter, "order": order, "params": p}


def worked_answer(c):
    """The training target: geometry, who went first and what the other car did, the verdict, the FINAL line."""
    y, pr = c["yielder"], c["priority"]
    first = c["order"][0]
    other = c["order"][1]
    st0 = {n: c["tracks"][n][0.0] for n in ("A", "B")}
    arm = {n: mpr.where(st0[n]).split(" arm")[0].replace("on the ", "") for n in st0}
    head = {n: mpr.COMPASS[st0[n]["yaw"]] for n in st0}
    s = (f"Car A comes from the {arm['A']} arm heading {head['A']}; car B comes from the {arm['B']} arm heading "
         f"{head['B']}. Car {pr} approaches from car {y}'s right, so car {y} must give way to car {pr}. ")
    t_first = round(c["enter"][first])
    did = {"stop": "slowed down and stopped at its stop line", "slow": "slowed down", "cruise": "kept its speed"}
    if c["kind"] == "comp":
        s += (f"Car {pr} entered the junction first (at about t = {t_first} s) while car {y} {did[c['modes'][y]]}, "
              f"so car {y} gave way.")
    elif c["kind"] == "viol":
        made = "stop at its stop line" if c["modes"][pr] == "stop" else "slow down"
        s += (f"Car {y} entered the junction first (at about t = {t_first} s) and made car {pr} {made}, so car {y} "
              "did not give way.")
    elif first == pr:
        s += (f"Car {pr} entered the junction first (at about t = {t_first} s) and car {y} came later, so nobody "
              "had to change speed.")
    else:
        s += (f"Car {y} entered the junction first (at about t = {t_first} s), but car {other} was still far away "
              "and did not have to slow down, so nobody was forced to give way.")
    lab = c["label"]
    final = {"violation": lab["violation"], "violator": lab["violator"], "rule": lab["rule"]}
    return s + "\nFINAL: " + json.dumps(final)


def write_clip(job):
    from render_variants import VARIANTS, render

    cid, c = job
    out = OUT / cid
    (out / "frames").mkdir(parents=True, exist_ok=True)
    hist = {n: {f"{t:.1f}": st for t, st in tr.items()} for n, tr in c["tracks"].items()}
    for t in FRAME_TIMES:
        render({n: hist[n][f"{t:.1f}"] for n in hist}, hist, t, out / "frames" / f"t{int(t):02d}.png",
               VARIANTS["base"], 448)
    (out / "transcript_v1.txt").write_text(mpr.transcript_v1(c["tracks"]), encoding="utf-8")
    meta = {"clip": cid, "rotation": c["rotation"], "side": c["side"], "kind": c["kind"], "label": c["label"],
            "colors": mpr.COLOR_NAMES, "yielder": c["yielder"], "modes": c["modes"], "enter": c["enter"],
            "params": c["params"], "target": worked_answer(c),
            "frames": [f"frames/t{int(t):02d}.png" for t in FRAME_TIMES],
            "keyframe_single": f"frames/t{int(KEYFRAME_SINGLE):02d}.png"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return cid


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=960)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out", type=Path, default=OUT.relative_to(ROOT))
    args = ap.parse_args()
    OUT = args.out if args.out.is_absolute() else ROOT / args.out
    rng = random.Random(args.seed)
    per = args.n // (len(ROTATIONS) * 2)
    kinds = ["clear"] * round(per * 0.1)
    kinds += ["comp", "viol"] * ((per - len(kinds)) // 2)
    kinds += ["comp"] * (per - len(kinds))
    jobs, tries = [], 0
    for rot in ROTATIONS:
        for side in ("right", "left"):
            for k, kind in enumerate(kinds):
                c = None
                while c is None:
                    tries += 1
                    c = sample_clip(rng, side, rot, kind)
                c.update(rotation=rot, side=side)
                jobs.append((f"r{rot:03d}_{side}_{k:03d}_{kind}", c))
    print(f"{len(jobs)} clips from {tries} draws", flush=True)
    with Pool(args.workers) as pool:  # forked workers inherit OUT
        for i, cid in enumerate(pool.imap_unordered(write_clip, jobs), 1):
            if i % 100 == 0:
                print(i, cid, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
