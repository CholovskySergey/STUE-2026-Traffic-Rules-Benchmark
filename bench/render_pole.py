"""Pole-camera views of the clips: a fixed roadside camera on a mast at the junction, the viewpoint between the
bird's-eye frames (straight down from above) and the windscreen view (1.5 m up, looking along the road).

The camera is a pinhole looking at a target point on the ground (by default the junction centre). Every pixel
below the horizon is cast onto the ground and textured from the schematic top-down drawing (the same background as
the bird's-eye frames, beyond its 60 m square the edge is clamped so the arms run on); the cars are the 3D bodies of
render_ego.py (red A, blue B, glass cabin set back so the bonnet shows the heading, head- and taillights), drawn far
car first so the nearer one occludes. Each car carries its letter in a tag above it, and the time sits top left, as
in the bird's-eye frames; there is no compass. Cars are drawn while they are inside the bird's-eye frame (the same
`visible` rule), so both drawings show the same cars at the same times. Because the clips come in four rotations,
one fixed camera sees the cars approach from four different directions relative to itself.

Camera candidates (CAMERAS) are placeholders to choose from; the chosen height and position must be
justified in the paper. --check reports, per camera, how much of every clip's car positions are in the image and
how large a car appears.

usage: python render_pole.py --check
       python render_pole.py [--cams corner8 mast14 approach8] [--scenes scenes/priority_right] [--workers 8]
Images: <clip>/pole_<cam>/t00.png ... t12.png (896 x 504, 16:9; both sides multiples of 28 = 32 x 18 visual tokens).
"""
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import render_ego as ego
from make_priority_right import CAR_LEN, FRAME_TIMES, OUT as SCENES, visible

W, H = 896, 504
ego.W, ego.H = W, H  # render_ego's ground() and draw_car() read the image size from these module globals

CAMERAS = {
    # x, y, height in metres (junction centre at the origin, stop lines 14.1 m out); target on the ground; fov
    # (--check on the 16 clips, 2026-11-29: all three keep every car in view at every keyframe, each aimed short of
    # the centre so the horizon sits near the top; a pole at the kerb corner, 16 m from the centre, loses the near
    # arms: 85% of positions, no clip fully in view)
    "corner14": {"pos": (-28.0, -28.0, 14.0), "target": (-9.0, -9.0, 0.0), "hfov": 100.0,
                 "label": "corner mast, 14 m high, 40 m from the centre, diagonal view"},
    "corner10": {"pos": (-36.0, -36.0, 10.0), "target": (-4.0, -4.0, 0.0), "hfov": 78.0,  # 90 deg: cars 20% smaller
                 "label": "corner mast, 10 m high, 51 m from the centre, diagonal view"},
    "approach8": {"pos": (0.0, -42.0, 8.0), "target": (0.0, -14.0, 0.0), "hfov": 90.0,
                  "label": "over one approach, 8 m high, 42 m from the centre"},
    # approach8 was kept (2026-11-29), with other angles at the same 8 m height added. From 42 m back the
    # junction is always seen about 11 deg below horizontal, so tilt alone only moves it in the frame; a mast closer
    # in sees it more steeply but loses a car starting on the camera's own approach (--check: 97% / 92% in view)
    "a8_t10": {"pos": (0.0, -42.0, 8.0), "target": (0.0, 3.4, 0.0), "hfov": 90.0,
               "label": "approach8 tilted up: axis 10 deg below horizontal"},
    "a8_t22": {"pos": (0.0, -42.0, 8.0), "target": (0.0, -22.2, 0.0), "hfov": 90.0,
               "label": "approach8 tilted down: axis 22 deg below horizontal"},
    "a8_d32": {"pos": (0.0, -32.0, 8.0), "target": (0.0, -10.0, 0.0), "hfov": 100.0,
               "label": "mast 32 m from the centre: junction seen 14 deg below horizontal"},
    "a8_d25": {"pos": (0.0, -25.0, 8.0), "target": (0.0, -7.8, 0.0), "hfov": 110.0,
               "label": "mast 25 m from the centre: junction seen 18 deg below horizontal"},
    "a8_side": {"pos": (-14.0, -40.0, 8.0), "target": (0.0, -4.0, 0.0), "hfov": 90.0,
                "label": "roadside mast 14 m left of the road axis, looking diagonally (21 deg)"},
}


def approach_cam(h, back, tilt, hfov, label=None):
    """A camera over the axis of the south approach (x = 0), `back` metres from the junction centre and `h` metres
    up, looking north along the road with its axis `tilt` degrees below horizontal: the parametrisation of the tuner
    page (viewer/pole_tuner), which renders with the same projection."""
    return {"pos": (0.0, -float(back), float(h)), "tilt": float(tilt), "yaw": 90.0, "hfov": float(hfov),
            "label": label or f"approach camera, {h:g} m high, {back:g} m from the centre, tilt {tilt:g} deg, "
                              f"fov {hfov:g} deg"}


# The camera of the revision round, chosen on the tuner page (2026-11-29): traffic-light-pole height over the
# approach. Cars are out of view only while 20-32 m from the centre (approaching or leaving); every stop at a stop line
# (14.1 m) and every entry into the junction is in view (16 clips: 85.8% of positions, median car 68 px)
CAMERAS["pole6"] = approach_cam(6, 25, 32.5, 92, "traffic-light pole over one approach, 6 m high, 25 m from the centre, "
                                                 "tilt 32.5 deg, fov 92 deg")
# Elevation sweep (H6 in results/revision/hypotheses.md): over the approach, aimed at the junction centre from a fixed
# 40 m slant range, fov 90; only the angle below horizontal changes. Cars are out of view only >= 20 m from the centre.
for _el in (15, 30, 45, 60, 75):
    CAMERAS[f"el{_el}"] = approach_cam(round(40 * math.sin(math.radians(_el)), 2),
                                       round(40 * math.cos(math.radians(_el)), 2), _el, 90,
                                       f"elevation sweep: {_el} deg below horizontal to the junction centre, 40 m away")


def camera(cam):
    pos = np.array(cam["pos"], float)
    if "tilt" in cam:  # direction given as yaw (0 = east, 90 = north) and tilt below horizontal, in degrees
        yaw, tilt = math.radians(cam["yaw"]), math.radians(cam["tilt"])
        fwd = np.array([math.cos(tilt) * math.cos(yaw), math.cos(tilt) * math.sin(yaw), -math.sin(tilt)])
    else:
        fwd = np.array(cam["target"], float) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (W / 2) / math.tan(math.radians(cam["hfov"]) / 2)
    return pos, fwd, right, up, f


def project(p, pos, fwd, right, up, f):
    rel = np.asarray(p, float) - pos
    z = rel @ fwd
    return None if z < 0.5 else (W / 2 + f * (rel @ right) / z, H / 2 - f * (rel @ up) / z)


def fonts():
    from matplotlib import font_manager
    face = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    return ImageFont.truetype(face, 18), ImageFont.truetype(bold, 18)


FONTS = None


def render(tracks, t, cam_name, spec=None):
    """The pole-camera frame at time t: (image, {letter: box in the image}); `spec` overrides CAMERAS[cam_name]."""
    global FONTS
    FONTS = FONTS or fonts()
    cam = camera(spec or CAMERAS[cam_name])
    pos = cam[0]
    if "schematic" not in ego.TEXTURES:
        ego.TEXTURES["schematic"] = np.asarray(Image.open(ego.GROUNDS["schematic"]).convert("RGB")).astype(float)
    img = Image.fromarray(ego.ground(ego.TEXTURES["schematic"], *cam, haze_from=70.0, haze_over=250.0))
    states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
    shown = [n for n, st in states.items() if visible(st)]
    shown.sort(key=lambda n: -math.hypot(states[n]["x"] - pos[0], states[n]["y"] - pos[1]))  # far car first
    boxes = {}
    for n in shown:
        box = ego.draw_car(img, states[n], ego.COLOURS[n], *cam)
        if box and box[2] > 0 and box[0] < W and box[3] > 0 and box[1] < H:
            boxes[n] = box
    d = ImageDraw.Draw(img)
    face, bold = FONTS
    for n, b in boxes.items():  # letter tags above the cars
        x, y = (b[0] + b[2]) / 2, max(b[1] - 8, 24)
        tb = d.textbbox((x, y), n, font=bold, anchor="mb")
        d.rectangle((tb[0] - 5, tb[1] - 3, tb[2] + 5, tb[3] + 3), fill="white", outline="black")
        d.text((x, y), n, fill="black", font=bold, anchor="mb")
    tb = d.textbbox((10, 10), f"t = {t:.1f} s", font=face, anchor="lt")
    d.rectangle((tb[0] - 5, tb[1] - 4, tb[2] + 5, tb[3] + 4), fill="white", outline="black")
    d.text((10, 10), f"t = {t:.1f} s", fill="black", font=face, anchor="lt")
    return img, boxes


def clips(root):
    return sorted(p for p in Path(root).iterdir() if p.is_dir() and (p / "tracks.json").exists())


def check(root):
    """Per camera: share of the visible car positions (all clips, 0.1 s steps) whose centre is in the image, the
    share of clips in which both cars are in the image at every keyframe where the bird's-eye frame shows them, and
    the apparent car length in pixels (min / median / max)."""
    for name, spec in CAMERAS.items():
        cam = camera(spec)
        inside = total = 0
        full_clips = 0
        lengths = []
        for clip in clips(root):
            tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
            ok = True
            for n, tr in tracks.items():
                for key, st in tr.items():
                    if not visible(st):
                        continue
                    yaw = math.radians(st["yaw"])
                    c = project((st["x"], st["y"], 0.7), *cam)
                    front = project((st["x"] + CAR_LEN / 2 * math.cos(yaw), st["y"] + CAR_LEN / 2 * math.sin(yaw), 0.7), *cam)
                    back = project((st["x"] - CAR_LEN / 2 * math.cos(yaw), st["y"] - CAR_LEN / 2 * math.sin(yaw), 0.7), *cam)
                    total += 1
                    hit = c is not None and 0 <= c[0] < W and 0 <= c[1] < H
                    inside += hit
                    if float(key) in FRAME_TIMES and not hit:
                        ok = False
                    if hit and front and back:
                        lengths.append(math.hypot(front[0] - back[0], front[1] - back[1]))
            full_clips += ok
        n_clips = len(clips(root))
        lengths.sort()
        print(f"{name:10s} {spec['label']:48s} positions in view {100 * inside / max(total, 1):5.1f}%   "
              f"clips fully in view {full_clips}/{n_clips}   car length px "
              f"{lengths[0]:.0f} / {lengths[len(lengths) // 2]:.0f} / {lengths[-1]:.0f}")


def render_clip(job):
    clip, cam_name, spec = job  # the spec travels with the job: spawned workers only see the module's CAMERAS
    tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
    out = clip / f"pole_{cam_name}"
    out.mkdir(exist_ok=True)
    for t in FRAME_TIMES:
        img, _ = render(tracks, t, cam_name, spec)
        img.save(out / f"t{int(t):02d}.png")
    return clip.name, cam_name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=str(SCENES))
    ap.add_argument("--cams", nargs="+", default=list(CAMERAS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--approach", nargs=5, metavar=("NAME", "HEIGHT", "BACK", "TILT", "HFOV"),
                    help="add an approach camera from the tuner page's settings, e.g. --approach a8_tuned 8 42 16 90 "
                         "(then name it in --cams)")
    args = ap.parse_args()
    if args.approach:
        name, *vals = args.approach
        CAMERAS[name] = approach_cam(*map(float, vals))
    if args.check:
        if args.approach:  # check only the given camera
            for k in [k for k in CAMERAS if k != args.approach[0]]:
                del CAMERAS[k]
        check(args.scenes)
        return
    jobs = [(c, cam, CAMERAS[cam]) for c in clips(args.scenes) for cam in args.cams]
    with Pool(args.workers) as pool:
        for i, (clip, cam) in enumerate(pool.imap_unordered(render_clip, jobs), 1):
            print(f"{i}/{len(jobs)} {clip} {cam}", flush=True)


if __name__ == "__main__":
    main()
