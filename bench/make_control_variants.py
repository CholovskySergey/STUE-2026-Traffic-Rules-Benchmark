"""A complexity ladder of junction control on the two-car clips (zoomed 40 m view, cars as in render_variants "zoom"):
  none        no control: priority to the right (the clips as they are)
  stop        stop signs on the road of the car that has priority by the right-hand rule: that car must now give way,
              so the labels swap (the twin where it stopped and waited is compliant, the other a violation by it)
  lights      working traffic lights: the right-hand yielder's road red while the other car crosses, then green (the
              switch is timed per twin, so only the real offender ever crosses on red); labels as the clip's
  lights_off  the signal heads dark: priority to the right applies again; labels as the clip's
Frames: scenes/priority_right/<clip>/variants/ctl_<level>/tNN.png; truth: scenes/priority_right/control_truth.json.

usage: python make_control_variants.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle
from PIL import Image

from make_priority_right import COLORS, FRAME_TIMES, IMG_PX, OUT as SCENES, car_polygon
from render_variants import background

VIEW = 20.0  # the zoomed view: signs and lights legible at 448 px
LEVELS = ("stop", "lights", "lights_off")


def approaches(yaw_deg):
    """The two approaches of the road a car with heading yaw drives on: (travel direction, right normal) each."""
    d = np.array([math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))])
    return [(d, np.array([d[1], -d[0]])), (-d, np.array([-d[1], d[0]]))]


def draw(states, t, level, signs_road, lights_red_road, switch, path, px=IMG_PX):
    scale = 30.0 / VIEW
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100 * px / IMG_PX)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0)
    if level == "stop":
        for d, r in approaches(signs_road):  # a red octagon by the roadside before each stop line of that road
            c = -d * 15.8 + r * 9.2
            ang = np.radians(np.arange(8) * 45 + 22.5)
            ax.add_patch(MplPolygon(np.c_[c[0] + 1.35 * np.cos(ang), c[1] + 1.35 * np.sin(ang)], closed=True,
                                    fc="#c8102e", ec="white", lw=1.5, zorder=6))
            ax.text(c[0], c[1], "STOP", color="white", fontsize=4.2 * scale, fontweight="bold", ha="center",
                    va="center", zorder=7)
    if level in ("lights", "lights_off"):
        for road in (lights_red_road, (lights_red_road + 90) % 360):
            red = (road == lights_red_road) == (t < switch)  # the yielder's road is red until the switch
            for d, r in approaches(road):  # a signal head by the roadside at each stop line
                c = -d * 13.2 + r * 9.2
                ax.add_patch(Rectangle((c[0] - 0.75, c[1] - 1.9), 1.5, 3.8, fc="#1a1a1a", ec="black", zorder=6))
                for k, (colour, on) in enumerate((("#ff2a2a", red), ("#ffd21f", False), ("#2bd64a", not red))):
                    lit = level == "lights" and on
                    ax.add_patch(Circle((c[0], c[1] + 1.2 - 1.2 * k), 0.5, fc=colour if lit else "#444444",
                                        ec="none", zorder=7))
    for name, st in states.items():
        if abs(st["x"]) > VIEW + 2.25 or abs(st["y"]) > VIEW + 2.25:
            continue
        ax.add_patch(MplPolygon(car_polygon(st), closed=True, fc=COLORS[name], ec="black", lw=0.8, zorder=3))
        ax.add_patch(MplPolygon(car_polygon(st, length=0.5, width=1.5, offset=1.75), closed=True, fc="#cfe8ff",
                                ec="none", zorder=4))
        yaw = math.radians(st["yaw"])
        ax.text(st["x"] - 0.4 * math.cos(yaw), st["y"] - 0.4 * math.sin(yaw), name, color="white", fontsize=10 * scale,
                fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(-VIEW + 0.7, VIEW - 1.0, f"t = {t:.1f} s", fontsize=10, va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.text(VIEW - 1.0, VIEW - 1.0, "N↑", fontsize=10, ha="right", va="top", bbox=dict(fc="white", ec="black", lw=0.5))
    ax.set_xlim(-VIEW, VIEW)
    ax.set_ylim(-VIEW, VIEW)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.canvas.draw()
    layer = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)
    Image.alpha_composite(background(VIEW, px), layer).convert("RGB").save(path)


def main():
    truth = {}
    for clip in sorted(p for p in SCENES.iterdir() if p.is_dir()):
        meta = json.loads((clip / "meta.json").read_text(encoding="utf-8"))
        tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        yielder = "A" if meta["side"] == "right" else "B"
        priority = "B" if yielder == "A" else "A"
        viol = meta["twin"] == "viol"
        label = meta["label"]
        truth[clip.name] = {
            "none": {"control": "none", "must_give_way": yielder, **label},
            "stop": {"control": "stop signs", "must_give_way": priority, "violation": not viol,
                     "violator": None if viol else priority},
            "lights": {"control": "traffic lights", "must_give_way": yielder, **label},
            "lights_off": {"control": "traffic lights switched off", "must_give_way": yielder, **label}}
        yaw = {n: tracks[n]["0.0"]["yaw"] for n in tracks}
        switch = 8.0 if viol else 5.0  # comp: the yielder goes at 5.5 on green; viol: the priority car goes at 7 on green
        for level in LEVELS:
            out = clip / "variants" / f"ctl_{level}"
            out.mkdir(parents=True, exist_ok=True)
            for t in FRAME_TIMES:
                st = {n: tracks[n][f"{t:.1f}"] for n in tracks}
                draw(st, t, level, yaw[priority], yaw[yielder], switch, out / f"t{int(t):02d}.png")
        print(clip.name, flush=True)
    (SCENES / "control_truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
