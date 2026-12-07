"""Data of the pole-camera tuner page (viewer/pole_tuner/index.html): the 16 clips' tracks at 0.1 s (x, y, yaw, v per
car), their labels, and the schematic ground texture the bird's-eye frames and render_pole.py use. The page renders
the approach camera with render_pole.py's projection, so a setting chosen there renders the same in Python with
  python render_pole.py --approach <name> <height> <back> <tilt> <hfov> --cams <name> [--scenes ...]

usage: python export_pole_tuner.py
"""
import json
import shutil
from pathlib import Path

from make_priority_right import FRAME_TIMES, OUT as SCENES, SIDES
import render_ego

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "viewer" / "pole_tuner"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(render_ego.GROUNDS["schematic"], OUT / "ground.png")
    clips, tracks = [], {}
    for clip in sorted(p for p in SCENES.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.loads((clip / "meta.json").read_text(encoding="utf-8"))
        tr = json.loads((clip / "tracks.json").read_text(encoding="utf-8"))
        clips.append({"id": clip.name, "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"],
                      "yields": SIDES[meta["side"]]["yields"]})
        tracks[clip.name] = {n: [[round(s["x"], 3), round(s["y"], 3), s["yaw"], round(s["v"], 3)]
                                 for _, s in sorted(h.items(), key=lambda kv: float(kv[0]))] for n, h in tr.items()}
    data = {"dt": 0.1, "frames": len(FRAME_TIMES), "clips": clips, "tracks": tracks}
    (OUT / "tracks.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(len(clips), "clips,", round((OUT / "tracks.json").stat().st_size / 1024), "KB")


if __name__ == "__main__":
    main()
