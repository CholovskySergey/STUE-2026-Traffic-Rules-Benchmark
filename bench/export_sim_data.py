"""Write figures/sim_data.js for figures/simulations.html: road geometry, 10 Hz tracks, labels and transcripts of
every priority_right clip, so the page can redraw the clips the way make_priority_right renders them.

usage: python export_sim_data.py
"""
import json

import make_priority_right as mp
from scenery import load_scenery

OUT = mp.ROOT / "figures" / "sim_data.js"


def main():
    scenery = load_scenery(mp.SCENERY)
    shapes = []
    for cls in mp.DRAW_ORDER:
        for _, (c, geom) in scenery.items():
            if c == cls:
                for poly in getattr(geom, "geoms", [geom]):
                    shapes.append([cls, [[round(x, 2), round(y, 2)] for x, y in poly.exterior.coords]])
    clips = {}
    for clip_dir in sorted(p for p in mp.OUT.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        tracks = mp.tracks_for(meta["side"], meta["twin"], meta["rotation"])
        transcript = (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8").splitlines()
        clips[meta["clip"]] = {
            "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"], "label": meta["label"],
            "yields": mp.SIDES[meta["side"]]["yields"], "go": mp.go_times(meta["side"], meta["twin"]),
            "yaw": {n: tr[0.0]["yaw"] for n, tr in tracks.items()},
            "tracks": {n: [[round(s["x"], 2), round(s["y"], 2), round(s["v"], 2)] for _, s in sorted(tr.items())]
                       for n, tr in tracks.items()},
            "transcript": transcript,
        }
    data = {
        "view": mp.VIEW, "dt": 0.1, "tEnd": mp.T_END, "keyframeSingle": mp.KEYFRAME_SINGLE,
        "car": {"len": mp.CAR_LEN, "wid": mp.CAR_WID}, "colors": mp.COLORS, "style": mp.STYLE,
        "shapes": shapes, "clips": clips,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.SIM = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(OUT, OUT.stat().st_size, "bytes,", len(clips), "clips")


if __name__ == "__main__":
    main()
