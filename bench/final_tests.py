"""Tests of the final round (2026-11-08), built like reason_probe.py's: each job is (test, clip, level, truth, build),
build() returns (chat content, images); answers end in one JSON line and are scored per part (who must give way, who
went first, the verdict). Shared by vllm_run.py (vLLM) and usable from the transformers harness.

  aug   label-aware augmentations of the 16 two-car clips, all with the u2 rules and the 13 frames (no transcript, so
        only the picture changes) unless the level says "txt":
          orig_seq     the clips' own frames (reference)
          swap_seq     letters and colours swapped (make_aug.py): the expected letters swap
          flip_seq     the clips' own frames under a counterfactual rule, priority to the LEFT: the expected answers flip
          orig_txt     the transcript only (reference for swap_txt)
          swap_txt     the swapped clip's transcript only
          photo_<c>    photo-real frames (photo_aug.py: sunny, rain, fog, night, snow, eastern, suburb_us), label kept
  cx    the complex series (make_complex.py): cyclist (cyc), pedestrian (ped) and pavement distractor (dist) clips, at
        the best input settings found so far:
          all_transcript  13 frames of the "all" drawing (40 m, arrow shapes, trails) plus the tracker transcript
          facts           the events in words (oracle perception)
          sides           facts plus which paths cross and who approaches from whose right (oracle relations)
"""
import json
from pathlib import Path

from PIL import Image

from prompts import CONTEXT_U0, CONTEXT_U1, RULES_U2
from reason_probe import ASK, JSON2, QUESTION2, RULES_LEFT, clip_info, entered_groups, events, norm, score
from render_variants import hint

ROOT = Path(__file__).resolve().parent
S2 = ROOT / "scenes" / "priority_right"
SWAP = ROOT / "scenes" / "aug_swap"
CX = ROOT / "scenes" / "complex"
PHOTO = ("sunny", "rain", "fog", "night", "snow", "eastern", "suburb_us")
RULES_CX = (RULES_U2 + " Cyclists: a cyclist riding on the road is the driver of a vehicle, so the priority rules apply "
            "to cyclists as they do to cars. Pedestrians: a driver turning into another road must give way to "
            "pedestrians who are crossing that road.")
NOUN = {"car": "car", "cyclist": "cyclist", "pedestrian": "pedestrian"}
DRAWN = {"car": "an arrow-shaped {c} marker labelled '{n}'", "cyclist": "a small arrow-shaped {c} marker (a bicycle) "
         "with the tag '{n}' beside it", "pedestrian": "a small {c} dot (a person) with the tag '{n}' beside it"}


def frames_content(intro, frame_paths):
    content = [{"type": "text", "text": intro}]
    images = []
    for t, p in enumerate(frame_paths):
        content += [{"type": "text", "text": f"t = {t} s:"}, {"type": "image"}]
        images.append(Image.open(p).convert("RGB"))
    return content, images


def flip_truth(truth):
    left_yielder = "B" if truth["must_give_way"] == "A" else "A"
    viol = not truth["violation"]
    return {"must_give_way": left_yielder, "order": truth["order"], "violation": viol,
            "violator": left_yielder if viol else None}


def photo_context():
    out = CONTEXT_U1.replace("The light-blue stripe on each car is its windscreen, so it marks the front of the car.",
                             hint("real"))
    assert out != CONTEXT_U1
    return out


def aug_jobs(photo=PHOTO):
    jobs = []
    for clip_dir in sorted(p for p in S2.iterdir() if p.is_dir()):
        meta, ev, truth = clip_info(clip_dir)
        frames = [clip_dir / f for f in meta["frames"]]
        sw_dir = SWAP / clip_dir.name
        sw_meta, sw_ev, sw_truth = clip_info(sw_dir)
        sw_frames = [sw_dir / f for f in sw_meta["frames"]]
        intro = "13 bird's-eye-view frames in time order, one per second:\n"

        def seq(frames_, rules, context=CONTEXT_U1):
            def build():
                content, images = frames_content(context + "\n\n" + rules + "\n\n" + intro, frames_)
                content.append({"type": "text", "text": "\n" + QUESTION2 + ASK + JSON2})
                return content, images
            return build

        def txt(d):
            def build():
                body = "Object tracker output, one line per second:\n" + (d / "transcript_v1.txt").read_text(encoding="utf-8")
                return [{"type": "text", "text": CONTEXT_U0 + "\n\n" + RULES_U2 + "\n\n" + body + "\n\n" + QUESTION2 + ASK + JSON2}], []
            return build

        jobs.append(("aug", clip_dir.name, "orig_seq", truth, seq(frames, RULES_U2)))
        jobs.append(("aug", clip_dir.name, "swap_seq", sw_truth, seq(sw_frames, RULES_U2)))
        jobs.append(("aug", clip_dir.name, "flip_seq", flip_truth(truth), seq(frames, RULES_LEFT)))
        jobs.append(("aug", clip_dir.name, "orig_txt", truth, txt(clip_dir)))
        jobs.append(("aug", clip_dir.name, "swap_txt", sw_truth, txt(sw_dir)))
        for cond in photo:
            sub = clip_dir / "variants" / f"real_{cond}"
            if (sub / "t12.png").exists():
                jobs.append(("aug", clip_dir.name, f"photo_{cond}", truth,
                             seq([sub / f"t{t:02d}.png" for t in range(13)], RULES_U2, photo_context())))
    return jobs


# ---------------------------------------------------------------- complex series
JSONC = ('JSON: {"must_give_way": "A" or "B" or null, "first_through": "A" or "B" or null, "violation": true or false, '
         '"violator": %s}\nwhere must_give_way is the road user who must give way to the other (null if neither has '
         'to), and first_through the one who passed first through the place where their paths cross (null if their '
         'paths do not cross).')


def cx_names(meta):
    return ", ".join(f"{NOUN[k]} {n} ({meta['colors'][n]})" for n, k in sorted(meta["kinds"].items()))


def cx_context_text(meta):
    n = len(meta["kinds"])
    return CONTEXT_U0.replace("Two cars, labelled A and B, take part.",
                              f"{'Two' if n == 2 else 'Three'} road users take part: {cx_names(meta)}.")


def cx_context_images(meta):
    users = "; ".join(DRAWN[k].format(c=meta["colors"][n].upper(), n=n) + f" is {NOUN[k]} {n}"
                      for n, k in sorted(meta["kinds"].items()))
    out = CONTEXT_U1.replace("The view covers 60 m x 60 m", "The view covers 40 m x 40 m")
    out = out.replace("Two cars take part: car A is the RED car labelled 'A', car B is the BLUE car labelled 'B'. "
                      "The light-blue stripe on each car is its windscreen, so it marks the front of the car.",
                      f"Road users: {users}. The point of each arrow is the front. Fading dots behind each road user "
                      "mark where it was during the last 3 seconds, one dot per half second.")
    assert "Road users:" in out and "40 m x 40 m" in out
    return out


def cx_question(meta):
    names = cx_names(meta)
    violator = '"A" or "B" or "P" or null' if "P" in meta["kinds"] else '"A" or "B" or null'
    return f"Question: did any road user ({names}) break a traffic rule in this recording? " + ASK + JSONC % violator


def cx_score(p, truth):
    out = {"give_way_ok": norm(p.get("must_give_way")) == truth["must_give_way"]}
    if truth["first_through"] is not None:
        out["order_ok"] = norm(p.get("first_through")) == truth["first_through"]
    viol = p.get("violation")
    viol = viol if isinstance(viol, bool) else str(viol).lower() == "true"
    out["verdict_ok"] = viol == truth["violation"] and (not truth["violation"] or norm(p.get("violator")) == truth["violator"])
    return out


def cx_jobs(levels=("all_transcript", "facts", "sides")):
    jobs = []
    for clip_dir in sorted(p for p in CX.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        for level in levels:
            def build(clip_dir=clip_dir, meta=meta, level=level):
                q = cx_question(meta)
                if level == "all_transcript":
                    content, images = frames_content(cx_context_images(meta) + "\n\n" + RULES_CX + "\n\n"
                                                     + "13 bird's-eye-view frames in time order, one per second:\n",
                                                     [clip_dir / f for f in meta["frames"]])
                    content.append({"type": "text", "text": "\nObject tracker output, one line per second:\n"
                                    + (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8") + "\n\n" + q})
                    return content, images
                body = "Facts from the recording (exact):\n" + "\n".join(meta["facts"])
                if level == "sides":
                    body += "\n" + "\n".join(meta["sides"])
                return [{"type": "text", "text": cx_context_text(meta) + "\n\n" + RULES_CX + "\n\n" + body + "\n\n" + q}], []
            jobs.append(("cx", clip_dir.name, level, meta["truth"], build))
    return jobs


def score_any(test, p, truth):
    return cx_score(p, truth) if test == "cx" else score(p, truth)
