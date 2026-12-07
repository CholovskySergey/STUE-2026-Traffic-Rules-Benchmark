"""Review page data for the pole-camera views (render_pole.py): per clip one JPEG strip of the 13 bird's-eye frames
(448 px, the reference) and one per pole camera (frames scaled from 896 x 504 to 672 x 378), plus data.json with the
clips' labels and the camera specs. The page itself is viewer/pole_check/index.html.

usage: python export_pole_check.py [--scenes scenes/priority_right] [--cams corner14 corner10 approach8]
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from make_priority_right import FRAME_TIMES, OUT as SCENES, SIDES
from render_pole import CAMERAS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "viewer" / "pole_check"
POLE_PX = (672, 378)


def strip(paths, size, out, quality):
    frames = [Image.open(p).convert("RGB").resize(size, Image.LANCZOS) for p in paths]
    sheet = Image.new("RGB", (size[0] * len(frames), size[1]))
    for i, im in enumerate(frames):
        sheet.paste(im, (i * size[0], 0))
    sheet.save(out, quality=quality, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", default=str(SCENES))
    ap.add_argument("--cams", nargs="+", default=list(CAMERAS))
    args = ap.parse_args()
    (OUT / "strips").mkdir(parents=True, exist_ok=True)
    clips = []
    for clip in sorted(p for p in Path(args.scenes).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.loads((clip / "meta.json").read_text(encoding="utf-8"))
        names = [f"t{int(t):02d}.png" for t in FRAME_TIMES]
        strip([clip / "frames" / n for n in names], (448, 448), OUT / "strips" / f"{clip.name}__bev.jpg", 88)
        for cam in args.cams:
            strip([clip / f"pole_{cam}" / n for n in names], POLE_PX, OUT / "strips" / f"{clip.name}__{cam}.jpg", 85)
        yielder = SIDES[meta["side"]]["yields"]
        clips.append({"id": clip.name, "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"],
                      "yields": yielder, "violator": meta["label"]["violator"]})
        print(clip.name, flush=True)
    cams = [{"id": c, "label": CAMERAS[c]["label"], "pos": CAMERAS[c]["pos"], "target": CAMERAS[c]["target"],
             "hfov": CAMERAS[c]["hfov"]} for c in args.cams]
    (OUT / "data.json").write_text(json.dumps({"frames": len(FRAME_TIMES), "clips": clips, "cameras": cams},
                                              indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
