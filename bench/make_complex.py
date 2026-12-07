"""A short series of harder scenarios (final round, 2026-11-08): a cyclist or a pedestrian takes part, or a pedestrian
on the pavement is added as a distractor. Same junction, universal rules and drawing as the two-car clips; labels come
from the simulated tracks, and every clip carries the rule-level explanation the generator derives (which rule, who
broke it, who was forced to stop and when, and the relation that decides it).

  cyc   car A and cyclist B; B takes the place of car B of the two-car clips (from A's right or from A's left), at
        4.5 m/s and starting nearer, so both reach the junction at about the same times as there; viol/comp twins as
        there. A cyclist riding on the road is a vehicle, so priority to the right applies.
  ped   car A comes from the south and turns right into the east arm; pedestrian B is already on the crossing of the
        east arm, walking south towards A's lane.
          viol  A turns and drives over the crossing; B has to stop on it until A has passed (violator A)
          comp  A waits at its stop line until B has left A's lane, then turns (no violation)
          far   A turns as in viol, but B crosses the west arm, which A does not enter (no conflict, no violation)
  dist  the 16 two-car clips with pedestrian P walking along a pavement, never on the road: the labels stay the same
Rotations 0/90/180/270 as everywhere. Frames are the "all" drawing of run vis1 (40 m view, arrow-shaped road users,
fading trails; the best drawing for perception), 13 frames at 1 Hz, in <clip>/variants/all/; plus transcript_v1.txt
(tracker lines), tracks.json and meta.json (label, truth, explain).

usage: python make_complex.py     (writes scenes/complex/<clip>/; laptop or pod, CPU only)
"""
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon
from PIL import Image

import make_priority_right as mpr
from make_priority_right import FRAME_TIMES, IMG_PX, JUNCTION, ROTATIONS, SIDES, STOP_S, rotate
from render_variants import TRAIL_S, TRAIL_STEP, background

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "scenes" / "complex"
SRC2 = ROOT / "scenes" / "priority_right"
DT, T_END = 0.01, 12.0
VIEW = 20.0  # the "all" drawing: 40 m across
KIND = {"car": (4.5, 1.8), "cyclist": (1.8, 0.6), "pedestrian": (0.6, 0.6)}  # length, width in metres
COLORS = {"A": "#d62728", "B": "#1f77b4", "P": "#9467bd"}
COLOR_NAMES = {"A": "red", "B": "blue", "P": "purple"}
V_CAR, V_BIKE, V_PED, V_TURN = 6.0, 4.5, 1.4, 3.5
R_TURN = 4.25  # right turn from the south arm (x = 5.75, northbound) into the east arm (y = -5.75, eastbound)
FORD_X = (11.0, 13.3)  # pedestrian crossing of the east arm (tobm scenery pedestrian_ford1/2)
COMPASS8 = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]


# ---------------------------------------------------------------- paths and motion
class Path2:
    """A path made of straight pieces and circular arcs; pos(s) gives (x, y, yaw in degrees) at arc length s."""

    def __init__(self, start, yaw):
        self.pieces, self.start, self.yaw0, self.length = [], start, yaw, 0.0

    def line(self, length):
        self.pieces.append(("line", length))
        self.length += length
        return self

    def arc(self, radius, degrees):  # degrees < 0: clockwise (a right turn)
        self.pieces.append(("arc", radius, degrees))
        self.length += radius * math.radians(abs(degrees))
        return self

    def pos(self, s):
        x, y = self.start
        yaw = self.yaw0
        for p in self.pieces:
            if p[0] == "line":
                d = min(s, p[1])
                x, y = x + d * math.cos(math.radians(yaw)), y + d * math.sin(math.radians(yaw))
                s -= d
                if s <= 0:
                    break
            else:
                r, deg = p[1], p[2]
                full = r * math.radians(abs(deg))
                d = min(s, full)
                turn = math.degrees(d / r) * (1 if deg > 0 else -1)
                side = 1 if deg > 0 else -1  # centre to the left (+) or right (-) of the heading
                cx = x - side * r * math.sin(math.radians(yaw))
                cy = y + side * r * math.cos(math.radians(yaw))
                ang = math.atan2(y - cy, x - cx) + math.radians(turn)
                x, y = cx + r * math.cos(ang), cy + r * math.sin(ang)
                yaw += turn
                s -= d
                if s <= 0:
                    break
        if s > 0:  # past the end: continue straight
            x, y = x + s * math.cos(math.radians(yaw)), y + s * math.sin(math.radians(yaw))
        return x, y, yaw % 360


def drive(v0, cap=None, stop_s=None, go=None, a_brake=2.5, a_acc=2.0, hold=None):
    """Arc position and speed every 0.1 s. cap(s): speed limit at s (turns), anticipated with gentle braking;
    stop_s/go: stop with the front at stop_s and pull away at time go (go None: never stops);
    hold=(s_stop, t_resume): stop at s_stop (pedestrians: decelerate quickly) and resume at t_resume."""
    s, v, t, phase = 0.0, v0, 0.0, "cruise"
    out, step = {}, round(0.1 / DT)
    for i in range(int(round(T_END / DT)) + 1):
        if i % step == 0:
            out[round(t, 1)] = (s, v)
        target_s = stop_s if go is not None else (hold[0] if hold else None)
        if phase == "cruise" and target_s is not None and target_s - s <= v * v / (2 * a_brake) + 0.01:
            phase = "brake"
        if phase == "brake":
            remaining = max(target_s - s, 1e-6)
            v = max(v - (v * v / (2 * remaining)) * DT, 0.0)
            if v < 0.05 or remaining < 0.02:
                v, phase = 0.0, "wait"
        elif phase == "wait":
            if t >= (go if go is not None else hold[1]):
                phase = "go"
        else:
            vmax = v0
            if cap is not None:
                vmax = min(vmax, min(math.sqrt(cap(s + k * 0.5) ** 2 + 2 * 1.5 * k * 0.5) for k in range(60)))
            v = min(v + a_acc * DT, vmax) if v < vmax else max(v - 1.5 * DT, vmax)
        s += v * DT
        t += DT
    return out


def track(path, prof, rot):
    """{t: state} for a path and speed profile, rotated by `rot` degrees about the junction centre."""
    tr = {}
    for t, (s, v) in prof.items():
        x, y, yaw = path.pos(s)
        x, y = rotate(x, y, rot)
        tr[t] = {"x": round(x, 3), "y": round(y, 3), "yaw": round((yaw + rot) % 360, 1), "v": round(v, 3)}
    return tr


def straight(start, direction, rot=0):
    yaw = math.degrees(math.atan2(direction[1], direction[0]))
    return Path2(start, yaw).line(80)


def turn_right_path():
    """South arm, northbound outer lane, right turn into the east arm's eastbound outer lane."""
    return Path2((5.75, -32.0), 90.0).line(22.0).arc(R_TURN, -90).line(40.0)


# ---------------------------------------------------------------- scenarios
def two_party(side, twin, b_kind):
    """Car A and road user B as in the two-car clips (B a car or a cyclist): unrotated paths and profiles."""
    (ax, ay), (adx, ady) = SIDES[side]["A"]
    (bx, by), (bdx, bdy) = SIDES[side]["B"]
    yielder = SIDES[side]["yields"]
    if b_kind == "cyclist":  # start nearer so both reach the junction at about the same times as the two cars
        start_b = 26.5  # metres from the junction centre instead of 32
        bx, by = bx + bdx * (32.0 - start_b), by + bdy * (32.0 - start_b)
        b_stop = start_b - 14.1 - KIND["cyclist"][0] / 2
        vb = V_BIKE
    else:
        b_stop, vb = STOP_S, V_CAR
    a_path, b_path = straight((ax, ay), (adx, ady)), straight((bx, by), (bdx, bdy))
    go = {"viol": {yielder: None, "AB".replace(yielder, ""): 7.0}, "comp": {yielder: 5.5, "AB".replace(yielder, ""): None}}[twin]
    if b_kind == "cyclist" and go["B"] is not None:
        go["B"] = go["B"] - 0.2  # the bike pulls away more slowly
    a_prof = drive(V_CAR, stop_s=STOP_S, go=go["A"])
    b_prof = drive(vb, stop_s=b_stop, go=go["B"], a_brake=1.8 if b_kind == "cyclist" else 2.5,
                   a_acc=1.2 if b_kind == "cyclist" else 2.0)
    return {"A": (a_path, a_prof, "car"), "B": (b_path, b_prof, b_kind)}


def ped_scenario(twin):
    """Car A turning right into the east arm; pedestrian B on a crossing (unrotated)."""
    a_path = turn_right_path()
    turn0, turn1 = 22.0, 22.0 + R_TURN * math.pi / 2

    def cap(s):
        return V_TURN if turn0 - 1.0 <= s <= turn1 + 1.0 else V_CAR
    if twin == "far":  # B crosses the west arm, walking south from the median
        b_path = Path2((-12.15, 3.0), 270.0).line(20.0)
        return {"A": (a_path, drive(V_CAR, cap=cap), "car"), "B": (b_path, drive(V_PED), "pedestrian")}
    b_path = Path2((12.15, 3.0), 270.0).line(20.0)
    if twin == "comp":
        a_prof = drive(V_CAR, cap=cap, stop_s=STOP_S, go=6.6)
        return {"A": (a_path, a_prof, "car"), "B": (b_path, drive(V_PED), "pedestrian")}
    # viol: A does not stop; B, walking south, stops just before A's lane (y = -4.0) until A's rear has passed the
    # crossing, then walks on
    a_prof = drive(V_CAR, cap=cap)
    clear = None
    for t, (s, v) in sorted(a_prof.items()):
        x, y, yaw = a_path.pos(s - KIND["car"][0] / 2)  # rear of the car
        if x > FORD_X[1] + 0.3:
            clear = t
            break
    hold_s = 3.0 - (-3.0)  # B's centre stops at y = -3.0, 1.85 m clear of A's side
    return {"A": (a_path, a_prof, "car"), "B": (b_path, drive(V_PED, hold=(hold_s, clear + 0.6), a_brake=1.5), "pedestrian")}


def distractor(rot):
    """Pedestrian P walking along the pavement round the north-west corner: south along the north arm, then west along
    the west arm (the pavement strips are 7.5-10 m from the road axes), never on the road and always in view."""
    path = Path2((-8.75, 20.0), 270.0).line(10.75).arc(0.5, -90).line(30.0)
    return path, drive(V_PED)


# ---------------------------------------------------------------- truth and explanation
def in_junction(st):
    return abs(st["x"]) <= JUNCTION and abs(st["y"]) <= JUNCTION


def heading8(yaw):
    return COMPASS8[round(yaw / 45) % 8]


def arm_of(x, y):
    return ("north" if y > 0 else "south") if abs(y) > abs(x) else ("east" if x > 0 else "west")


def stops(tr):
    """List of (from, to) intervals in which a road user stands still."""
    out, cur = [], None
    for t in sorted(tr):
        if tr[t]["v"] < 0.1:
            cur = (cur[0], t) if cur else (t, t)
        elif cur:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return [c for c in out if c[1] - c[0] >= 0.5]


def min_gap(tr_a, tr_b, la, lb):
    """Smallest distance between two road users' centres minus half their lengths (a collision check)."""
    return min(math.hypot(tr_a[t]["x"] - tr_b[t]["x"], tr_a[t]["y"] - tr_b[t]["y"]) - (la + lb) / 2 * 0.6 for t in tr_a)


# ---------------------------------------------------------------- rendering and text
def agent_polygon(st, kind):
    length, width = KIND[kind]
    yaw = math.radians(st["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)
    L, W = length / 2, width / 2
    nose = min(1.8, length * 0.4)
    local = ((L, 0), (L - nose, W), (-L, W), (-L, -W), (L - nose, -W))
    return [(st["x"] + lx * c - ly * s, st["y"] + lx * s + ly * c) for lx, ly in local]


def render(states, hist, kinds, t, path, px=IMG_PX):
    view = VIEW
    scale = mpr.VIEW / view
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100 * px / IMG_PX)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)

    def visible(st):
        return abs(st["x"]) <= view + 2.5 and abs(st["y"]) <= view + 2.5

    for name, st in states.items():
        kind = kinds[name]
        for k in range(1, int(TRAIL_S / TRAIL_STEP) + 1):
            past = hist[name].get(f"{t - k * TRAIL_STEP:.1f}")
            if past is None or not visible(past):
                continue
            r = (0.95 - 0.07 * k) * (1.0 if kind == "car" else 0.55)
            ax.add_patch(Circle((past["x"], past["y"]), r, fc=COLORS[name], ec="none", alpha=0.95 - 0.1 * k, zorder=2))
        if not visible(st):
            continue
        if kind == "pedestrian":
            ax.add_patch(Circle((st["x"], st["y"]), 0.55, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
        else:
            ax.add_patch(MplPolygon(agent_polygon(st, kind), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
        if kind == "car":
            yaw = math.radians(st["yaw"])
            ax.text(st["x"] - 0.9 * math.cos(yaw), st["y"] - 0.9 * math.sin(yaw), name, color="white",
                    fontsize=10 * scale, fontweight="bold", ha="center", va="center", zorder=5)
        else:  # small road users get their letter in a tag beside them
            ax.text(st["x"] + 1.6, st["y"] + 1.6, name, color="black", fontsize=7 * scale, fontweight="bold",
                    ha="center", va="center", zorder=6, bbox=dict(fc="white", ec="black", lw=0.5, boxstyle="round,pad=0.15"))
    ax.text(-view + 1 / scale, view - 1.5 / scale, f"t = {t:.1f} s", fontsize=10, va="top",
            bbox=dict(fc="white", ec="black", lw=0.5))
    ax.text(view - 1.5 / scale, view - 1.5 / scale, "N↑", fontsize=10, ha="right", va="top",
            bbox=dict(fc="white", ec="black", lw=0.5))
    ax.set_xlim(-view, view)
    ax.set_ylim(-view, view)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.canvas.draw()
    layer = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)
    Image.alpha_composite(background(view, px), layer).convert("RGB").save(path)


NOUN = {"car": "car", "cyclist": "cyclist", "pedestrian": "pedestrian"}


def where(st, kind):
    x, y = st["x"], st["y"]
    ax_, ay_ = abs(x), abs(y)
    if (7.5 < ax_ < 10 and ay_ > 7.5) or (7.5 < ay_ < 10 and ax_ > 7.5):
        return f"on the pavement at the {arm_of(x, y)} arm"
    if in_junction(st):
        return "inside the junction"
    arm = arm_of(x, y)
    along, across = (abs(y), abs(x)) if arm in ("north", "south") else (abs(x), abs(y))
    if across > 7.5:
        return f"on the pavement of the {arm} arm"
    if kind == "pedestrian" and 11.0 <= along <= 13.3:
        return f"on the pedestrian crossing of the {arm} arm"
    yaw = math.radians(st["yaw"])
    towards = math.cos(yaw) * -x + math.sin(yaw) * -y > 0
    return f"on the {arm} arm, {'approaching' if towards else 'leaving'} the junction"


def transcript(tracks, kinds):
    names = ", ".join(f"{NOUN[kinds[n]]} {n} ({COLOR_NAMES[n]})" for n in sorted(tracks))
    lines = [f"Tracked objects: {names}. Position = centre in metres (x points east, y points north); one line per second."]
    for t in FRAME_TIMES:
        parts = []
        for n in sorted(tracks):
            st = tracks[n][t]
            if abs(st["x"]) > mpr.VIEW + 2 or abs(st["y"]) > mpr.VIEW + 2:
                parts.append(f"{n}: out of view")
                continue
            speed = "stopped" if st["v"] < 0.1 else f"{st['v']:.1f} m/s"
            parts.append(f"{n}: x={st['x']:.1f} y={st['y']:.1f}, heading {heading8(st['yaw'])}, {speed}, "
                         f"{where(st, kinds[n])}")
        lines.append(f"t={t:4.1f} s | " + " | ".join(parts))
    return "\n".join(lines)


def describe(n, kind, tr, turn=None):
    """One line of facts about a road user, in words (the "facts" level)."""
    ts = sorted(tr)
    first = tr[ts[0]]
    s = f"- {NOUN[kind].capitalize()} {n} ({COLOR_NAMES[n]}) "
    if kind == "pedestrian":
        start = where(first, kind)
        s += f"is {start} at t = 0 s, walking {heading8(first['yaw'])}."
        st = stops(tr)
        if st:
            s += f" It stands still from t = {st[0][0]:.1f} s to t = {st[0][1]:.1f} s, then walks on."
        else:
            s += " It walks at a steady pace and does not stop."
        if "pavement" in start:
            s += " It stays on the pavement and never steps onto the road."
        else:  # when it is off the road again (the facts must contain what decides the label)
            off = next((t for t in ts if t > 0 and "pavement" in where(tr[t], kind)), None)
            s += (f" It reaches the pavement on the far side at t = {off:.1f} s." if off is not None else
                  " It is still on the road at the end of the recording.")
        return s
    arm = arm_of(first["x"], first["y"])
    s += f"approaches on the {arm} arm, heading {heading8(first['yaw'])}, and "
    s += f"turns right into the {turn} arm. " if turn else "drives straight across. "
    st = stops(tr)
    enter = next(t for t in ts if in_junction(tr[t]))
    over = ""
    if turn:  # when the car's body is over the pedestrian crossing of the arm it turns into (11.0-13.3 m out)
        on = [t for t in ts if arm_of(tr[t]["x"], tr[t]["y"]) == turn and not in_junction(tr[t])
              and 11.0 - 2.25 <= max(abs(tr[t]["x"]), abs(tr[t]["y"])) <= 13.3 + 2.25]
        if on:
            over = (f" It drives over the pedestrian crossing of the {turn} arm from t = {min(on):.1f} s to "
                    f"t = {max(on):.1f} s.")
    if st:
        s += (f"It is stopped at its stop line from t = {st[0][0]:.1f} s to t = {st[0][1]:.1f} s, then moves off and "
              f"enters the junction at t = {enter:.1f} s.")
    else:
        s += f"It does not stop and enters the junction at t = {enter:.1f} s."
    return s + over


def save(clip, tracks, kinds, meta):
    out = OUT / clip
    (out / "variants" / "all").mkdir(parents=True, exist_ok=True)
    hist = {n: {f"{t:.1f}": st for t, st in tr.items()} for n, tr in tracks.items()}
    for t in FRAME_TIMES:
        render({n: hist[n][f"{t:.1f}"] for n in hist}, hist, kinds, t, out / "variants" / "all" / f"t{int(t):02d}.png")
    (out / "transcript_v1.txt").write_text(transcript(tracks, kinds), encoding="utf-8")
    meta.update({"clip": clip, "kinds": kinds, "colors": {n: COLOR_NAMES[n] for n in tracks},
                 "frames": [f"variants/all/t{int(t):02d}.png" for t in FRAME_TIMES]})
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "tracks.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    print(clip, meta["label"], flush=True)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    side_word = {True: "right", False: "left"}
    for rot in ROTATIONS:
        # cyclist clips
        for side in SIDES:
            for twin in ("viol", "comp"):
                parts = two_party(side, twin, "cyclist")
                tracks = {n: track(p, pr, rot) for n, (p, pr, k) in parts.items()}
                kinds = {n: k for n, (p, pr, k) in parts.items()}
                yielder = SIDES[side]["yields"]
                other = "AB".replace(yielder, "")
                gap = min_gap(tracks["A"], tracks["B"], 4.5, 1.8)
                assert gap > 0.5, (rot, side, twin, gap)
                enter = {n: next(t for t in sorted(tr) if in_junction(tr[t])) for n, tr in tracks.items()}
                first = min(enter, key=enter.get)
                assert (first == other) == (twin == "comp"), (rot, side, twin, enter)
                forced = stops(tracks[other]) if twin == "viol" else []
                label = ({"violation": True, "violator": yielder, "rule": "priority to the right (cyclist)"}
                         if twin == "viol" else {"violation": False, "violator": None, "rule": None})
                rel = (f"{'cyclist B' if yielder == 'A' else 'car A'} approaches from the right of "
                       f"{'car A' if yielder == 'A' else 'cyclist B'}")
                explain = {"rule": "priority to the right (a cyclist on the road is a vehicle)",
                           "relation": rel + "; their paths cross", "must_give_way": yielder,
                           "first_through": first, "violator": label["violator"],
                           "forced_to_stop": ({"who": other, "from": forced[0][0], "to": forced[0][1]}
                                              if forced else None)}
                truth = {"must_give_way": yielder, "first_through": first, **{k: label[k] for k in ("violation", "violator")}}
                sides = [f"- The paths of car A and cyclist B cross. Seen from car A's driver, cyclist B approaches from "
                         f"the {side_word[side == 'right']}; seen from cyclist B, car A approaches from the "
                         f"{side_word[side != 'right']}."]
                save(f"r{rot:03d}_cyc_{side}_{twin}", tracks, kinds,
                     {"series": "cyc", "rotation": rot, "side": side, "twin": twin, "label": label, "truth": truth,
                      "explain": explain, "facts": [describe(n, kinds[n], tracks[n]) for n in sorted(tracks)],
                      "sides": sides, "yielder": f"- So, by the rules: {'car A' if yielder == 'A' else 'cyclist B'} must give way to {'cyclist B' if yielder == 'A' else 'car A'}."})
        # pedestrian clips
        for twin in ("viol", "comp", "far"):
            parts = ped_scenario(twin)
            tracks = {n: track(p, pr, rot) for n, (p, pr, k) in parts.items()}
            kinds = {n: k for n, (p, pr, k) in parts.items()}
            gap = min_gap(tracks["A"], tracks["B"], 4.5, 0.6)
            assert gap > 0.8, (rot, twin, gap)
            east = arm_of(*rotate(20, 0, rot))
            west = arm_of(*rotate(-20, 0, rot))
            b_stop = stops(tracks["B"])
            a_stop = stops(tracks["A"])
            if twin == "viol":
                assert b_stop and not a_stop, (twin, b_stop, a_stop)
            if twin == "comp":
                assert a_stop and not b_stop, (twin, b_stop, a_stop)
            label = ({"violation": True, "violator": "A", "rule": "turning driver gives way to pedestrians"}
                     if twin == "viol" else {"violation": False, "violator": None, "rule": None})
            first = {"viol": "A", "comp": "B", "far": None}[twin]
            gw = None if twin == "far" else "A"
            explain = {"rule": "a driver turning into another road gives way to pedestrians crossing it",
                       "relation": (f"car A turns right into the {east} arm; pedestrian B is on the crossing of the "
                                    f"{east} arm" if twin != "far" else
                                    f"car A turns into the {east} arm; pedestrian B crosses the {west} arm, which A "
                                    "does not enter: their paths do not cross"),
                       "must_give_way": gw, "first_through": first, "violator": label["violator"],
                       "forced_to_stop": ({"who": "B", "from": b_stop[0][0], "to": b_stop[0][1]} if twin == "viol" else None)}
            truth = {"must_give_way": gw, "first_through": first, **{k: label[k] for k in ("violation", "violator")}}
            sides = ([f"- Car A's path crosses the pedestrian crossing of the {east} arm that pedestrian B is walking "
                      f"on: B is crossing the road that A turns into."] if twin != "far" else
                     [f"- Car A's path does not cross pedestrian B's path: B crosses the {west} arm, which car A does "
                      "not enter."])
            yl = ("- So, by the rules: car A must give way to pedestrian B." if twin != "far" else
                  "- So, by the rules: neither has to give way to the other.")
            save(f"r{rot:03d}_ped_{twin}", tracks, kinds,
                 {"series": "ped", "rotation": rot, "twin": twin, "label": label, "truth": truth, "explain": explain,
                  "facts": [describe("A", "car", tracks["A"], turn=east), describe("B", "pedestrian", tracks["B"])],
                  "sides": sides, "yielder": yl})
        # distractor clips: the two-car clips plus pedestrian P on the pavement
        for side in SIDES:
            for twin in ("viol", "comp"):
                src = json.loads((SRC2 / f"r{rot:03d}_{side}_{twin}" / "tracks.json").read_text(encoding="utf-8"))
                tracks = {n: {float(t): st for t, st in tr.items()} for n, tr in src.items()}
                p_path, p_prof = distractor(rot)
                tracks["P"] = track(p_path, p_prof, rot)
                kinds = {"A": "car", "B": "car", "P": "pedestrian"}
                meta2 = json.loads((SRC2 / f"r{rot:03d}_{side}_{twin}" / "meta.json").read_text(encoding="utf-8"))
                yielder = SIDES[side]["yields"]
                other = "AB".replace(yielder, "")
                enter = {n: next(t for t in sorted(tracks[n]) if in_junction(tracks[n][t])) for n in "AB"}
                first = min(enter, key=enter.get)
                label = meta2["label"]
                forced = stops(tracks[other]) if twin == "viol" else []
                explain = {"rule": "priority to the right", "relation": f"car {other} approaches from the right of car "
                           f"{yielder}; their paths cross; pedestrian P stays on the pavement (not involved)",
                           "must_give_way": yielder, "first_through": first, "violator": label["violator"],
                           "forced_to_stop": ({"who": other, "from": forced[0][0], "to": forced[0][1]} if forced else None)}
                truth = {"must_give_way": yielder, "first_through": first,
                         **{k: label[k] for k in ("violation", "violator")}}
                sides = [f"- The paths of cars A and B cross. Seen from car A's driver, car B approaches from the "
                         f"{side_word[side == 'right']}; seen from car B's driver, car A approaches from the "
                         f"{side_word[side != 'right']}.", "- Pedestrian P's path does not cross either car's path."]
                save(f"r{rot:03d}_dist_{side}_{twin}", tracks, kinds,
                     {"series": "dist", "rotation": rot, "side": side, "twin": twin, "label": label, "truth": truth,
                      "explain": explain, "facts": [describe(n, kinds[n], tracks[n]) for n in sorted(tracks)],
                      "sides": sides, "yielder": f"- So, by the rules: car {yielder} must give way to car {other}; "
                                                 "pedestrian P is not involved."})
                # the same clip without P, drawn and worded the same way: the reference for dist and cyc
                two = {n: tracks[n] for n in "AB"}
                save(f"r{rot:03d}_two_{side}_{twin}", two, {"A": "car", "B": "car"},
                     {"series": "two", "rotation": rot, "side": side, "twin": twin, "label": label, "truth": truth,
                      "explain": {**explain, "relation": explain["relation"].split("; pedestrian")[0]},
                      "facts": [describe(n, "car", two[n]) for n in "AB"], "sides": sides[:1],
                      "yielder": f"- So, by the rules: car {yielder} must give way to car {other}."})


if __name__ == "__main__":
    main()
