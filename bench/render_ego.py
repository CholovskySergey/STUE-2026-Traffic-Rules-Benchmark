"""Windscreen views of the clips: what a front camera on one car sees, for driving models trained on dash-camera
images (AutoDrive-R2: nuScenes and Waymo front cameras).

A pinhole camera sits on the ego car's roof (1.5 m up, 1 m ahead of its centre), looking along its heading. Every
pixel below the horizon is cast onto the ground and textured from a top-down image of the junction: the schematic
background or the photo-real plate of gen_realistic.py (positions beyond the 60 m square are clamped to its edge, so
the road arms run on). The other car is drawn as a simple 3D body with a glass cabin, nearest faces last; the sky is
a gradient with haze towards the horizon. With --no-other the other car is left out (the control).

usage: python render_ego.py --ground plate [--fov 80] [--osd 1]      (the scored scenes, see scenes())
Images: scenes/priority_right/<clip>/ego/<ground>_<ego>_t<t>[_alone].png (1600 x 900, as nuScenes CAM_FRONT).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_priority_right import CAR_LEN, CAR_WID, OUT as SCENES, VIEW

ROOT = Path(__file__).resolve().parent
GROUNDS = {"schematic": SCENES.parent / "priority_right_bg_896.png",
           "plate": ROOT / "results" / "research" / "realistic" / "plate_Qwen-Image-2.1-Turbo_s0.png"}
COLOURS = {"A": (200, 32, 38), "B": (30, 95, 190)}
W, H = 1600, 900
CAM_HEIGHT, CAM_AHEAD = 1.5, 1.0


def camera(ego, fov):
    yaw = math.radians(ego["yaw"])
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    pos = np.array([ego["x"], ego["y"], CAM_HEIGHT]) + CAM_AHEAD * fwd
    f = (W / 2) / math.tan(math.radians(fov) / 2)
    return pos, fwd, right, up, f


def ground(tex, pos, fwd, right, up, f, haze_from=25.0, haze_over=120.0):
    """The ground and sky: a ray per pixel, hitting z = 0 below the horizon. Ground further than haze_from metres
    fades towards the horizon colour over haze_over metres (render_pole.py moves both out: its camera is high up)."""
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    rays = (fwd[None, None] + ((u - W / 2) / f)[..., None] * right[None, None]
            - ((v - H / 2) / f)[..., None] * up[None, None])
    hit = rays[..., 2] < -1e-4
    t = np.where(hit, -pos[2] / np.where(hit, rays[..., 2], -1), 0)
    gx, gy = pos[0] + t * rays[..., 0], pos[1] + t * rays[..., 1]
    dist = np.hypot(gx - pos[0], gy - pos[1])
    # texture coordinates in the top-down image (60 m square), clamped so the arms continue beyond it
    th, tw = tex.shape[:2]
    px = (np.clip(gx, -VIEW + 0.5, VIEW - 0.5) + VIEW) / (2 * VIEW) * tw - 0.5
    py = (VIEW - np.clip(gy, -VIEW + 0.5, VIEW - 0.5)) / (2 * VIEW) * th - 0.5
    x0, y0 = np.floor(px).astype(int).clip(0, tw - 2), np.floor(py).astype(int).clip(0, th - 2)
    ax, ay = (px - x0)[..., None], (py - y0)[..., None]
    col = (tex[y0, x0] * (1 - ax) * (1 - ay) + tex[y0, x0 + 1] * ax * (1 - ay)
           + tex[y0 + 1, x0] * (1 - ax) * ay + tex[y0 + 1, x0 + 1] * ax * ay)
    sky_low, sky_high = np.array([200, 214, 228.0]), np.array([110, 150, 205.0])
    k = np.clip((H / 2 - v) / (H / 2), 0, 1)[..., None]
    sky = sky_low * (1 - k) + sky_high * k
    haze = np.clip((dist - haze_from) / haze_over, 0, 0.75)[..., None]  # far ground fades into the horizon
    col = col * (1 - haze) + sky_low * haze
    return np.where(hit[..., None], col, sky).astype(np.uint8)


def car_faces(st):
    """Faces of a car: (corner points, colour) for a lower body and a cabin with glass sides."""
    yaw = math.radians(st["yaw"])
    c, s = math.cos(yaw), math.sin(yaw)

    def box(x0, x1, w, z0, z1):
        pts = {}
        for i, lx in enumerate((x0, x1)):
            for j, ly in enumerate((-w / 2, w / 2)):
                for k, z in enumerate((z0, z1)):
                    pts[i, j, k] = np.array([st["x"] + lx * c - ly * s, st["y"] + lx * s + ly * c, z])
        q = lambda *keys: [pts[k] for k in keys]
        return {"front": q((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)), "back": q((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),
                "left": q((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)), "right": q((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
                "top": q((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))}

    L, Wd = CAR_LEN / 2, CAR_WID
    return box(-L, L, Wd, 0.3, 0.95), box(-L + 0.6, L - 1.7, Wd - 0.2, 0.95, 1.45)  # cabin set back: bonnet in front


def draw_car(img, st, colour, pos, fwd, right, up, f):
    d = ImageDraw.Draw(img)
    body, cabin = car_faces(st)
    faces = []
    for part, shade in ((body, 1.0), (cabin, 1.0)):
        for name, pts in part.items():
            centre = np.mean(pts, axis=0)
            normal = np.cross(pts[1] - pts[0], pts[3] - pts[0])
            view = pos - centre
            # the corner lists give inward normals for back and left, outward for the others
            facing = np.dot(normal, view) * (-1 if name in ("back", "left") else 1)
            if facing <= 0.15 * np.linalg.norm(normal) * np.linalg.norm(view):
                continue  # facing away, or seen edge-on
            glass = part is cabin and name != "top"
            tone = {"top": 1.15, "front": 0.85, "back": 0.8, "left": 0.7, "right": 0.7}[name]
            rgb = (40, 55, 70) if glass else tuple(int(min(255, ch * tone)) for ch in colour)
            faces.append((np.linalg.norm(centre - pos), pts, rgb))
            if part is body and name in ("front", "back"):  # headlights or taillights: two lamps on the end face
                lamp = (250, 245, 210) if name == "front" else (150, 10, 10)
                for a0, a1 in ((0.08, 0.3), (0.7, 0.92)):
                    q = lambda u, w: pts[0] + u * (pts[1] - pts[0]) + w * (pts[3] - pts[0])
                    faces.append((np.linalg.norm(centre - pos) - 0.01,
                                  [q(a0, 0.45), q(a1, 0.45), q(a1, 0.8), q(a0, 0.8)], lamp))
    def project(p):
        rel = p - pos
        z = rel @ fwd
        return None if z < 0.5 else (W / 2 + f * (rel @ right) / z, H / 2 - f * (rel @ up) / z)

    yaw = math.radians(st["yaw"])
    side_y = lambda ly: np.array([st["x"] - ly * math.sin(yaw), st["y"] + ly * math.cos(yaw), 0.3])
    near = min((-CAR_WID / 2, CAR_WID / 2), key=lambda ly: np.linalg.norm(side_y(ly) - pos))
    for lx in (-CAR_LEN / 2 + 0.8, CAR_LEN / 2 - 0.8):  # wheels: dark discs on the side facing the camera
        for ly in (near,):
            centre = np.array([st["x"] + lx * math.cos(yaw) - ly * math.sin(yaw),
                               st["y"] + lx * math.sin(yaw) + ly * math.cos(yaw), 0.32])
            c, top = project(centre), project(centre + np.array([0, 0, 0.32]))
            if c and top:
                r = abs(c[1] - top[1])
                d.ellipse((c[0] - r, c[1] - r, c[0] + r, c[1] + r), fill=(25, 25, 25))
    box = None
    for _, pts, rgb in sorted(faces, key=lambda x: -x[0]):  # far faces first
        proj = [project(p) for p in pts]
        if all(proj):
            d.polygon(proj, fill=rgb, outline=(20, 20, 20))
            xs, ys = [q[0] for q in proj], [q[1] for q in proj]
            box = (min(xs + [box[0]]) if box else min(xs), min(ys + [box[1]]) if box else min(ys),
                   max(xs + [box[2]]) if box else max(xs), max(ys + [box[3]]) if box else max(ys))
    return box  # the car's extent in the image (None when it is behind the camera)


TEXTURES = {}


def render(tracks, ego, t, ground_name, fov=80.0, other_too=True):
    """(image, the other car's box in it or None, states) for one camera on car `ego` at time t."""
    states = {n: tr[f"{t:.1f}"] for n, tr in tracks.items()}
    pos, fwd, right, up, f = camera(states[ego], fov)
    if ground_name not in TEXTURES:
        TEXTURES[ground_name] = np.asarray(Image.open(GROUNDS[ground_name]).convert("RGB")).astype(float)
    img = Image.fromarray(ground(TEXTURES[ground_name], pos, fwd, right, up, f))
    box = None
    if other_too:
        other = "B" if ego == "A" else "A"
        box = draw_car(img, states[other], COLOURS[other], pos, fwd, right, up, f)
        if box and (box[2] < 0 or box[0] > W):
            box = None
    return img, box, states


def osd(img, t, speed, tags, scale=1.0):
    """Dash-camera overlay: the time (bottom left) and the ego car's speed (bottom right) in boxes, and a letter tag
    above each other car in view (`tags`: {letter: box}). `scale` 1 = 22 px text at 1600 px width."""
    from matplotlib import font_manager
    from PIL import ImageFont

    face = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans"))
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
    s = img.width / W * scale
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(face, max(6, round(22 * s)))
    for text, anchor, x in ((f"t = {t:.1f} s", "lb", 14 * s), (f"{speed * 3.6:.0f} km/h", "rb", img.width - 14 * s)):
        box = d.textbbox((x, img.height - 12 * s), text, font=font, anchor=anchor)
        d.rectangle((box[0] - 6 * s, box[1] - 4 * s, box[2] + 6 * s, box[3] + 4 * s), fill="white", outline="black")
        d.text((x, img.height - 12 * s), text, fill="black", font=font, anchor=anchor)
    tag_font = ImageFont.truetype(bold, max(6, round(20 * s)))
    for letter, b in tags.items():
        x, y = (b[0] + b[2]) / 2, b[1] - 16 * s
        tb = d.textbbox((x, y), letter, font=tag_font, anchor="mb")
        d.rectangle((tb[0] - 5 * s, tb[1] - 3 * s, tb[2] + 5 * s, tb[3] + 3 * s), fill="white", outline="black")
        d.text((x, y), letter, fill="black", font=tag_font, anchor="mb")
    return img


def scenes(wide=False):
    """The scored windscreen scenes: from the car that must give way in each violation clip (it drives on at a
    steady 6 m/s up to t = 2 s, so its status gives nothing away) at t = 1.0, 1.5 and 2.0 s, with the other car and
    alone (the control); and from the car with priority at t = 1.0 s, where the other car is outside the 80 degree
    view. wide (a 140 degree camera): the car with priority at all three times too, with and without the other car,
    which it now sees coming from the left. Yields (clip, ego, t, alone, must_yield)."""
    for clip in sorted(p for p in SCENES.iterdir() if p.is_dir() and p.name.endswith("_viol")):
        meta = json.loads((clip / "meta.json").read_text(encoding="utf-8"))
        yielder = "A" if meta["side"] == "right" else "B"  # B on A's right: A gives way
        priority = "B" if yielder == "A" else "A"
        for t in (1.0, 1.5, 2.0):
            for alone in (False, True):
                yield clip, yielder, t, alone, not alone
                if wide:
                    yield clip, priority, t, alone, False
        if not wide:
            yield clip, priority, 1.0, False, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ground", choices=list(GROUNDS), default="plate")
    ap.add_argument("--fov", type=float, default=80.0)
    ap.add_argument("--osd", type=float, default=1.0, help="overlay size (0: none)")
    ap.add_argument("--wide", action="store_true", help="the 140 degree scenes, saved as wide_<ground>_...")
    args = ap.parse_args()
    if args.wide:
        args.fov = 140.0
    for clip, ego, t, alone, must_yield in scenes(args.wide):
        tracks = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        img, box, states = render(tracks, ego, t, args.ground, args.fov, other_too=not alone)
        if args.osd:
            other = "B" if ego == "A" else "A"
            osd(img, t, states[ego]["v"], {other: box} if box else {}, args.osd)
        (clip / "ego").mkdir(exist_ok=True)
        img.save(clip / "ego" / f"{'wide_' if args.wide else ''}{args.ground}_{ego}_t{t:.1f}{'_alone' if alone else ''}.png")
    print("done")


if __name__ == "__main__":
    main()
