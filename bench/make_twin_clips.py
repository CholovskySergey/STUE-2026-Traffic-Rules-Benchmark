"""Held-out minimal pairs for the revision (2026-11-29): randomised two-car clips in twins, over generator seeds.

Each pair is one random draw of cruise speeds (4.5-8 m/s), start offsets, braking and pulling-away rates and the
release time (make_train_clips.sample_clip's ranges), rendered twice on the same paths:
  comp  the car without priority (the yielder) brakes, stops at its stop line and lets the other car cross first
  viol  the yielder keeps its speed and crosses first, so the car with priority has to stop at its stop line
so, as in the 16 benchmark clips, both twins hold the same two cars and one stop, and only who stops flips the
label. The braking car always stops (never just slows down), which keeps reason_probe.facts_text exact, and stands
at its stop line for at least 1 s, so that the 1 Hz frames show the stop. A pair is
redrawn unless both twins pass make_train_clips' checks (without braking the cars would meet at the crossing point;
with it they never overlap there; the first car enters the junction between 1.5 and 8 s, the second by 12 s; the
intended car enters first). Labels come from the simulation.

Per seed: 4 rotations x 2 sides (B on A's right or left) x --pairs pairs, so seeds are balanced over orientation and
side. Each clip folder holds what the benchmark clips hold for the conditions used here: meta.json, tracks.json (0.1 s,
"t.t" keys), transcript_v1.txt and frames/t00..t12.png (448 px, render_variants "base" = the benchmark drawing);
render_pole.py --scenes adds pole_<cam>/.

usage: python make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2 [--workers 32] [--out scenes/twins]
"""
import argparse
import json
import math
import random
from multiprocessing import Pool
from pathlib import Path

import make_priority_right as mpr
from make_priority_right import FRAME_TIMES, KEYFRAME_SINGLE, ROTATIONS, SIDES
from make_train_clips import geometry, interval, profile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "scenes" / "twins"


def build_twin(g, p, cruise, occ0, yielder, prio, kind, release_delta):
    first, braker = (prio, yielder) if kind == "comp" else (yielder, prio)
    f0, b0 = occ0[first], occ0[braker]
    if not (b0[0] < f0[1] + 1.0 and b0[1] > f0[0] - 1.0):  # without braking they would have met
        return None
    release = f0[1] + release_delta
    prof = {first: cruise[first],
            braker: profile(p[braker]["v0"], p[braker]["s_init"], "stop", p[braker]["a_brake"], p[braker]["a_acc"],
                            0.0, release)}
    occ = {n: interval(prof[n], g[n]["s_c"]) for n in p}
    if not all(occ.values()) or (occ["A"][0] <= occ["B"][1] and occ["B"][0] <= occ["A"][1]):
        return None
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
    if order[0] != first:
        return None
    stopped = [t for t, st in tracks[braker].items() if st["v"] < 0.1]
    if not stopped or max(stopped) - min(stopped) < 1.0:
        return None  # the braking car must stand at its stop line for at least 1 s, so the 1 Hz frames show the stop
    viol = kind == "viol"
    label = {"violation": viol, "violator": yielder if viol else None,
             "rule": "priority to the right" if viol else None}
    return {"tracks": tracks, "label": label, "twin": kind, "yielder": yielder, "priority": prio,
            "braker": braker, "enter": enter, "order": order}


def sample_pair(rng, side, rot):
    g = geometry(side, rot)
    yielder = SIDES[side]["yields"]
    prio = "B" if yielder == "A" else "A"
    p = {n: {"v0": rng.uniform(4.5, 8.0), "s_init": -rng.uniform(-4.0, 10.0), "a_brake": rng.uniform(1.8, 3.5),
             "a_acc": rng.uniform(1.5, 3.0)} for n in ("A", "B")}
    release_delta = rng.uniform(-0.8, 2.0)
    cruise = {n: profile(p[n]["v0"], p[n]["s_init"], "cruise", 1, 1) for n in p}
    occ0 = {n: interval(cruise[n], g[n]["s_c"]) for n in p}
    if not all(occ0.values()):
        return None
    twins = {k: build_twin(g, p, cruise, occ0, yielder, prio, k, release_delta) for k in ("viol", "comp")}
    if not all(twins.values()):
        return None
    for t in twins.values():
        t["params"] = p
        t["release_delta"] = release_delta
    return twins


def write_clip(job):
    from render_variants import VARIANTS, render

    cid, c, out_root = job
    out = out_root / cid
    (out / "frames").mkdir(parents=True, exist_ok=True)
    hist = {n: {f"{t:.1f}": st for t, st in tr.items()} for n, tr in c["tracks"].items()}
    for t in FRAME_TIMES:
        render({n: hist[n][f"{t:.1f}"] for n in hist}, hist, t, out / "frames" / f"t{int(t):02d}.png",
               VARIANTS["base"], 448)
    (out / "tracks.json").write_text(json.dumps(hist), encoding="utf-8")
    (out / "transcript_v1.txt").write_text(mpr.transcript_v1(c["tracks"]), encoding="utf-8")
    meta = {"clip": cid, "seed": c["seed"], "pair": c["pair"], "rotation": c["rotation"], "side": c["side"],
            "twin": c["twin"], "label": c["label"], "colors": mpr.COLOR_NAMES, "yielder": c["yielder"],
            "braker": c["braker"], "enter": c["enter"], "params": c["params"], "release_delta": c["release_delta"],
            "frames": [f"frames/t{int(t):02d}.png" for t in FRAME_TIMES],
            "keyframe_single": f"frames/t{int(KEYFRAME_SINGLE):02d}.png"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return cid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--pairs", type=int, default=2, help="pairs per rotation and side, per seed")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", type=Path, default=OUT.relative_to(ROOT))
    ap.add_argument("--no-render", action="store_true", help="only draw and report the pairs")
    args = ap.parse_args()
    out_root = args.out if args.out.is_absolute() else ROOT / args.out
    jobs, tries = [], 0
    for seed in args.seeds:
        rng = random.Random(1000 + seed)  # 1000+: disjoint from the LoRA sets (seeds 0 and 1 of make_train_clips)
        for rot in ROTATIONS:
            for side in ("right", "left"):
                for k in range(args.pairs):
                    twins = None
                    while twins is None:
                        tries += 1
                        twins = sample_pair(rng, side, rot)
                    pair = f"s{seed}_r{rot:03d}_{side}_p{k}"
                    for kind, c in twins.items():
                        c.update(seed=seed, pair=pair, rotation=rot, side=side)
                        jobs.append((f"{pair}_{kind}", c, out_root))
    print(f"{len(jobs)} clips ({len(jobs) // 2} pairs) from {tries} draws", flush=True)
    if args.no_render:
        for cid, c, _ in jobs[:4]:
            print(cid, c["label"], {n: round(t, 1) for n, t in c["enter"].items()}, "braker", c["braker"])
        return
    with Pool(args.workers) as pool:
        for i, cid in enumerate(pool.imap_unordered(write_clip, jobs), 1):
            if i % 40 == 0:
                print(i, cid, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
