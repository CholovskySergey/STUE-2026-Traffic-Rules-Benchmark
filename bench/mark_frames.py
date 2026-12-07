"""Render per-car marked frames (bright yellow outline and tag on one car) into every clip of the scenario.

Writes frames_mark_<car>/ next to frames/ and adds "frames_mark" to each clip's meta.json; existing files are
not touched, so this can run while other queries read the clips.
"""
import json

from make_priority_right import FRAME_TIMES, OUT, SCENERY, render
from scenery import load_scenery


def main():
    scenery = load_scenery(SCENERY)
    for clip_dir in sorted(p for p in OUT.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        raw = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8"))
        tracks = {n: {float(t): st for t, st in tr.items()} for n, tr in raw.items()}
        meta["frames_mark"] = {}
        for car in tracks:
            out = clip_dir / f"frames_mark_{car}"
            out.mkdir(exist_ok=True)
            for t in FRAME_TIMES:
                render(scenery, {n: tracks[n][t] for n in tracks}, t, out / f"t{int(t):02d}.png", highlight=car)
            meta["frames_mark"][car] = [f"frames_mark_{car}/t{int(t):02d}.png" for t in FRAME_TIMES]
        (clip_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(clip_dir.name)


if __name__ == "__main__":
    main()
