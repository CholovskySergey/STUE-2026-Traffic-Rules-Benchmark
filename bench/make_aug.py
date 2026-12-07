"""Label-aware augmentations of the 16 two-car clips (final round, 2026-11-08). The generator knows how each transform
changes the ground truth, so the expected answer is recomputed rather than assumed unchanged:
  swap   the two cars' letters and colours exchanged (the car from the same arm is now B and blue): the drawing and
         the events are identical, the expected letters swap (who must give way, who went first, the violator).
         A model that reasons over the scene follows the swap; one that defaults to the first-named car does not.
Frames are drawn in the clips' own look (render_variants "base", 448 px) into scenes/aug_swap/<clip>/frames, with
transcript_v1.txt, tracks.json and meta.json (side flipped: the car seen on the right is now the other letter).
The other transforms of the final round need no new frames: the rule flip ("priority to the left") reuses the frames
with another rule text (final_tests.py), and the photo-real weather and locale variants come from photo_aug.py.

usage: python make_aug.py
"""
import json
import shutil
from pathlib import Path

import make_priority_right as mpr
from make_priority_right import FRAME_TIMES, KEYFRAME_SINGLE
from render_variants import VARIANTS, render

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "scenes" / "priority_right"
OUT = ROOT / "scenes" / "aug_swap"
SWAP = {"A": "B", "B": "A"}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for clip_dir in sorted(p for p in SRC.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        tracks = json.loads((clip_dir / "tracks.json").read_text(encoding="utf-8"))
        swapped = {SWAP[n]: tr for n, tr in tracks.items()}
        out = OUT / clip_dir.name
        (out / "frames").mkdir(parents=True)
        for t in FRAME_TIMES:
            render({n: swapped[n][f"{t:.1f}"] for n in sorted(swapped)}, swapped, t, out / "frames" / f"t{int(t):02d}.png",
                   VARIANTS["base"], 448)
        float_tracks = {n: {float(t): st for t, st in tr.items()} for n, tr in sorted(swapped.items())}
        (out / "transcript_v1.txt").write_text(mpr.transcript_v1(float_tracks), encoding="utf-8")
        (out / "tracks.json").write_text(json.dumps(dict(sorted(swapped.items())), indent=1), encoding="utf-8")
        lab = dict(meta["label"])
        if lab["violator"]:
            lab["violator"] = SWAP[lab["violator"]]
        meta.update({"clip": clip_dir.name, "side": "left" if meta["side"] == "right" else "right", "label": lab,
                     "augmentation": "swap letters and colours", "source": clip_dir.name,
                     "frames": [f"frames/t{int(t):02d}.png" for t in FRAME_TIMES],
                     "keyframe_single": f"frames/t{int(KEYFRAME_SINGLE):02d}.png"})
        meta.pop("frames_896", None)
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(clip_dir.name, lab, flush=True)


if __name__ == "__main__":
    main()
