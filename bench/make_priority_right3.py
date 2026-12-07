"""Three-car clips for priority to the right: the rule becomes a chain.

Car A comes from the south heading north, car B from the east heading west (on A's right), car C from the west
heading east (on A's left); all drive straight across. A must give way to B, C must give way to A, and B has nobody
on its right, so the order is B, then A, then C.
  comp    everyone keeps the rule: B drives through, A waits for B, C waits for A
  viol_A  A drives through before B, so B has to stop (violator A)
  viol_C  C drives through after B but before A, so A has to wait longer (violator C)
Every clip also exists rotated by 90, 180 and 270 degrees. The frames are drawn like render_variants.py (the
background rebuilt from the two-car clips, since the scenery file is on the laptop only): "frames" (448 px), "frames_896"
and variant "all" (zoom + arrow + trail); car C is green.

usage: python make_priority_right3.py        (writes scenes/priority_right3/<clip>/)
"""
import json
import math
from pathlib import Path

import make_priority_right as mpr
from make_priority_right import FRAME_TIMES, KEYFRAME_SINGLE, SIDES, rotate, speed_profile, where
from render_variants import VARIANTS, render

mpr.COLORS["C"] = "#2ca02c"  # render_variants reads this same dict
OUT = Path(__file__).resolve().parent / "scenes" / "priority_right3"
START = {"A": SIDES["right"]["A"], "B": SIDES["right"]["B"], "C": SIDES["left"]["B"]}
COLOR_NAMES = {"A": "red", "B": "blue", "C": "green"}
# when each car pulls away after stopping at its stop line (None: drives through without stopping)
GO = {"comp": {"B": None, "A": 6.0, "C": 9.0},
      "viol_A": {"A": None, "B": 6.0, "C": 6.5},
      "viol_C": {"B": None, "C": None, "A": 7.5}}
LABEL = {"comp": {"violation": False, "violator": None, "rule": None},
         "viol_A": {"violation": True, "violator": "A", "rule": "priority to the right (A must give way to B)"},
         "viol_C": {"violation": True, "violator": "C", "rule": "priority to the right (C must give way to A)"}}


def tracks_for(twin, rot):
    tracks = {}
    for name, go in GO[twin].items():
        (x0, y0), (dx, dy) = START[name]
        (x0, y0), (dx, dy) = rotate(x0, y0, rot), rotate(dx, dy, rot)
        yaw = round(math.degrees(math.atan2(dy, dx))) % 360
        tracks[name] = {t: {"x": x0 + s * dx, "y": y0 + s * dy, "yaw": yaw, "v": v} for t, (s, v) in speed_profile(go).items()}
    return dict(sorted(tracks.items()))


def transcript(tracks):
    lines = ["Tracked objects: car A (red), car B (blue) and car C (green), each 4.5 m long and 1.8 m wide. Position = "
             "car centre in metres (x points east, y points north); one line per second."]
    for t in FRAME_TIMES:
        parts = []
        for name, tr in tracks.items():
            st = tr[t]
            if not mpr.visible(st):
                parts.append(f"{name}: out of view")
                continue
            speed = "stopped" if st["v"] < 0.1 else f"{st['v']:.1f} m/s"
            parts.append(f"{name}: x={st['x']:.1f} y={st['y']:.1f}, heading {mpr.COMPASS[st['yaw']]}, {speed}, {where(st)}")
        lines.append(f"t={t:4.1f} s | " + " | ".join(parts))
    return "\n".join(lines)


def main():
    for rot in mpr.ROTATIONS:
        for twin in GO:
            clip = f"r{rot:03d}_3car_{twin}"
            out = OUT / clip
            tracks = tracks_for(twin, rot)
            hist = {n: {f"{t:.1f}": st for t, st in tr.items()} for n, tr in tracks.items()}
            for sub, spec, px in (("frames", VARIANTS["base"], 448), ("frames_896", VARIANTS["base"], 896),
                                  ("variants/all", VARIANTS["all"], 448)):
                (out / sub).mkdir(parents=True, exist_ok=True)
                for t in FRAME_TIMES:
                    render({n: hist[n][f"{t:.1f}"] for n in hist}, hist, t, out / sub / f"t{int(t):02d}.png", spec, px)
            (out / "transcript_v1.txt").write_text(transcript(tracks), encoding="utf-8")
            meta = {"rule": "priority to the right, three cars", "clip": clip, "rotation": rot, "twin": twin,
                    "label": LABEL[twin], "colors": COLOR_NAMES, "order_by_rule": ["B", "A", "C"],
                    "must_give_way": {"A": "B", "C": "A"},
                    "frames": [f"frames/t{int(t):02d}.png" for t in FRAME_TIMES],
                    "frames_896": [f"frames_896/t{int(t):02d}.png" for t in FRAME_TIMES],
                    "keyframe_single": f"frames/t{int(KEYFRAME_SINGLE):02d}.png"}
            (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            (out / "tracks.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
            print(clip, flush=True)


if __name__ == "__main__":
    main()
