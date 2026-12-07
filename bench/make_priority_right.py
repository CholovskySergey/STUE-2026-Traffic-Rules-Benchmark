"""Minimal-pair clips for ПДР 16.12 (priority to the right at an unregulated junction).

Car A comes from the south heading north. Car B comes from the east (side "right": B is on A's
right, so A must give way) or from the west (side "left": B is on A's left, so B must give way).
  viol: the car that must give way drives through; the other car has to stop at its stop line.
  comp: the car that must give way stops at its stop line, lets the other pass, then continues.
Every clip also exists rotated by 90, 180 and 270 degrees about the junction centre.
Geometry comes from tobm's X-crossing scenery; trajectories are scripted here.

usage: python make_priority_right.py         (re-creates all clips; run mark_frames.py afterwards)
       python make_priority_right.py --hr    (adds the frames at HR_PX to the existing clips, nothing else)
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

from scenery import load_scenery

ROOT = Path(__file__).resolve().parent
SCENERY = ROOT.parent / "tobm" / "data" / "x" / "1" / "x_s0_n1_scenery.owl"
OUT = ROOT / "scenes" / "priority_right"

DT_SIM = 0.01
T_END = 12.0
FRAME_TIMES = [float(t) for t in range(0, 13)]  # 1 Hz keyframes, 0..12 s
KEYFRAME_SINGLE = 3.0
CAR_LEN, CAR_WID = 4.5, 1.8
V_CRUISE, A_BRAKE, A_ACC = 6.0, 2.5, 2.0
STOP_S = 15.65  # arc position where the car's front reaches the stop line (14.1 m from centre)
VIEW = 30.0
IMG_PX = 448  # multiple of 28 (Qwen2.5-VL patch grid): 16 x 16 visual tokens per frame
HR_PX = 896  # the same drawing at twice the resolution (dpi doubled, so text and lines scale along)
JUNCTION = 10.0

COLORS = {"A": "#d62728", "B": "#1f77b4"}
MARK_COLOR = "#ffea00"  # bright yellow outline and tag on the car a per-car question is about
COLOR_NAMES = {"A": "red", "B": "blue"}
SIDES = {  # unrotated start point and direction of travel per car; "yields" = the car without priority
    "right": {"A": ((5.75, -32.0), (0.0, 1.0)), "B": ((32.0, 5.75), (-1.0, 0.0)), "yields": "A"},
    "left": {"A": ((5.75, -32.0), (0.0, 1.0)), "B": ((-32.0, -5.75), (1.0, 0.0)), "yields": "B"},
}
ROTATIONS = [0, 90, 180, 270]
TWINS = ["viol", "comp"]
COMPASS = {0: "east", 90: "north", 180: "west", 270: "south"}


def go_times(side, twin):
    """Car -> time it pulls away after stopping at its stop line (None = never stops)."""
    yielder = SIDES[side]["yields"]
    other = "B" if yielder == "A" else "A"
    return {yielder: None, other: 7.0} if twin == "viol" else {yielder: 5.5, other: None}


def label(side, twin):
    if twin == "comp":
        return {"violation": False, "violator": None, "rule": None}
    return {"violation": True, "violator": SIDES[side]["yields"], "rule": "16.12 priority to the right"}


def speed_profile(go_time):
    """Simulate arc position s(t) and speed v(t) for one car; returns samples every 0.1 s."""
    s, v, t, phase = 0.0, V_CRUISE, 0.0, "cruise"
    samples = {}
    step = round(0.1 / DT_SIM)
    for i in range(int(round(T_END / DT_SIM)) + 1):
        if i % step == 0:
            samples[round(t, 1)] = (s, v)
        if go_time is not None and phase == "cruise" and STOP_S - s <= v * v / (2 * A_BRAKE):
            phase = "brake"
        if phase == "brake":
            remaining = max(STOP_S - s, 1e-6)
            v = max(v - (v * v / (2 * remaining)) * DT_SIM, 0.0)
            if v < 0.05:
                v, phase = 0.0, "wait"
        elif phase == "wait" and t >= go_time:
            phase = "accelerate"
        elif phase == "accelerate":
            v = min(v + A_ACC * DT_SIM, V_CRUISE)
        s += v * DT_SIM
        t += DT_SIM
    return samples


def rotate(x, y, deg):
    c, s = round(math.cos(math.radians(deg))), round(math.sin(math.radians(deg)))
    return x * c - y * s, x * s + y * c


def tracks_for(side, twin, rot):
    tracks = {}
    for name, go in go_times(side, twin).items():
        (x0, y0), (dx, dy) = SIDES[side][name]
        (x0, y0), (dx, dy) = rotate(x0, y0, rot), rotate(dx, dy, rot)
        yaw = round(math.degrees(math.atan2(dy, dx))) % 360
        tracks[name] = {t: {"x": x0 + s * dx, "y": y0 + s * dy, "yaw": yaw, "v": v}
                        for t, (s, v) in speed_profile(go).items()}
    return dict(sorted(tracks.items()))


def visible(state):
    return abs(state["x"]) <= VIEW + CAR_LEN / 2 and abs(state["y"]) <= VIEW + CAR_LEN / 2


def car_polygon(state, length=CAR_LEN, width=CAR_WID, offset=0.0):
    yaw = math.radians(state["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for lx, ly in ((length / 2, width / 2), (-length / 2, width / 2), (-length / 2, -width / 2), (length / 2, -width / 2)):
        lx += offset
        pts.append((state["x"] + lx * c - ly * s, state["y"] + lx * s + ly * c))
    return pts


STYLE = {
    "Urban_Road": "#5b5b5b", "Crossing": "#5b5b5b", "Driveable_Lane": "#5b5b5b",
    "Divider_Lane": "#a9a9a9", "Walkway": "#d9d3c5", "Line_Marker": "#ffffff",
    "Wait_Line": "#ffffff", "Pedestrian_Ford": "#e6e6e6", "Vehicle_Traffic_Light": "#111111",
}
DRAW_ORDER = list(STYLE)


def render(scenery, states, t, path, highlight=None, px=IMG_PX):
    """Draw one BEV frame `px` pixels wide; `highlight` names a car to mark with a bright outline and tag
    (per-car questions)."""
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100 * px / IMG_PX, facecolor="#9cbf7a")
    ax = fig.add_axes([0, 0, 1, 1])
    for cls in DRAW_ORDER:
        for name, (c, geom) in scenery.items():
            if c != cls:
                continue
            for poly in getattr(geom, "geoms", [geom]):
                alpha = 0.55 if cls == "Pedestrian_Ford" else 1.0
                ax.add_patch(MplPolygon(list(poly.exterior.coords), closed=True, fc=STYLE[cls], ec="none", alpha=alpha))
    for name, state in states.items():
        if not visible(state):
            continue
        if name == highlight:
            ax.add_patch(MplPolygon(car_polygon(state, length=CAR_LEN + 2.4, width=CAR_WID + 2.4), closed=True,
                                    fc="none", ec=MARK_COLOR, lw=3, zorder=4))
            ax.text(state["x"], state["y"] + 4.5, name, fontsize=11, fontweight="bold", color="black", ha="center",
                    va="center", zorder=6, bbox=dict(fc=MARK_COLOR, ec="black", lw=0.8, boxstyle="round,pad=0.25"))
        ax.add_patch(MplPolygon(car_polygon(state), closed=True, fc=COLORS[name], ec="black", lw=0.8))
        ax.add_patch(MplPolygon(car_polygon(state, length=0.5, width=1.5, offset=1.75), closed=True, fc="#cfe8ff", ec="none"))
        yaw = math.radians(state["yaw"])
        ax.text(state["x"] - 0.4 * math.cos(yaw), state["y"] - 0.4 * math.sin(yaw), name, color="white",
                fontsize=10, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(-29, 28.5, f"t = {t:.1f} s", fontsize=10, va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.text(28.5, 28.5, "N↑", fontsize=10, ha="right", va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def transcript_v0(tracks):
    """The pilot's tracker format: raw yaw angles, no colours or map matching."""
    lines = ["Tracked objects (car, length 4.5 m, width 1.8 m). Position = centre in metres; "
             "yaw in degrees (0 = east, 90 = north, 180 = west, 270 = south); speed in m/s."]
    for t in FRAME_TIMES:
        parts = []
        for name, tr in tracks.items():
            st = tr[t]
            if visible(st):
                parts.append(f"{name}: x={st['x']:.1f} y={st['y']:.1f} yaw={st['yaw']:.0f} v={st['v']:.1f}")
            else:
                parts.append(f"{name}: not visible")
        lines.append(f"t={t:4.1f} s | " + " | ".join(parts))
    return "\n".join(lines)


def where(st):
    """Map-matched location: junction box or arm, and whether the car moves towards the centre."""
    x, y = st["x"], st["y"]
    if abs(x) <= JUNCTION and abs(y) <= JUNCTION:
        return "inside the junction"
    arm = ("north" if y > 0 else "south") if abs(y) > abs(x) else ("east" if x > 0 else "west")
    yaw = math.radians(st["yaw"])
    towards = math.cos(yaw) * -x + math.sin(yaw) * -y > 0
    return f"on the {arm} arm, {'approaching' if towards else 'leaving'} the junction"


def transcript_v1(tracks):
    """Tracker output with compass headings, colours and map matching (still no rule predicates)."""
    lines = ["Tracked objects: car A (red) and car B (blue), each 4.5 m long and 1.8 m wide. "
             "Position = car centre in metres (x points east, y points north); one line per second."]
    for t in FRAME_TIMES:
        parts = []
        for name, tr in tracks.items():
            st = tr[t]
            if not visible(st):
                parts.append(f"{name}: out of view")
                continue
            speed = "stopped" if st["v"] < 0.1 else f"{st['v']:.1f} m/s"
            parts.append(f"{name}: x={st['x']:.1f} y={st['y']:.1f}, heading {COMPASS[st['yaw']]}, {speed}, {where(st)}")
        lines.append(f"t={t:4.1f} s | " + " | ".join(parts))
    return "\n".join(lines)


def render_hr(scenery):
    """Add each clip's frames at HR_PX (frames_<HR_PX>/ and meta["frames_<HR_PX>"]), leaving the rest as it is."""
    sub = f"frames_{HR_PX}"
    for clip_dir in sorted(p for p in OUT.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        tracks = tracks_for(meta["side"], meta["twin"], meta["rotation"])
        (clip_dir / sub).mkdir(exist_ok=True)
        for t in FRAME_TIMES:
            render(scenery, {n: tracks[n][t] for n in tracks}, t, clip_dir / sub / f"t{int(t):02d}.png", px=HR_PX)
        meta[sub] = [f"{sub}/t{int(t):02d}.png" for t in FRAME_TIMES]
        (clip_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(clip_dir.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr", action="store_true", help=f"only add the {HR_PX} px frames to the existing clips")
    scenery = load_scenery(SCENERY)
    if ap.parse_args().hr:
        return render_hr(scenery)
    if OUT.exists():
        shutil.rmtree(OUT)
    for rot in ROTATIONS:
        for side in SIDES:
            for twin in TWINS:
                clip = f"r{rot:03d}_{side}_{twin}"
                out = OUT / clip
                (out / "frames").mkdir(parents=True)
                tracks = tracks_for(side, twin, rot)
                for t in FRAME_TIMES:
                    render(scenery, {n: tracks[n][t] for n in tracks}, t, out / "frames" / f"t{int(t):02d}.png")
                (out / "transcript_v0.txt").write_text(transcript_v0(tracks), encoding="utf-8")
                (out / "transcript_v1.txt").write_text(transcript_v1(tracks), encoding="utf-8")
                meta = {
                    "rule": "ПДР 16.12", "clip": clip, "rotation": rot, "side": side, "twin": twin,
                    "label": label(side, twin), "colors": COLOR_NAMES,
                    "frames": [f"frames/t{int(t):02d}.png" for t in FRAME_TIMES],
                    "keyframe_single": f"frames/t{int(KEYFRAME_SINGLE):02d}.png",
                }
                (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                full = {n: {f"{t:.1f}": st for t, st in tr.items()} for n, tr in tracks.items()}
                (out / "tracks.json").write_text(json.dumps(full, indent=1), encoding="utf-8")
                print(clip)


if __name__ == "__main__":
    main()
