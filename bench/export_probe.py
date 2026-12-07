"""Build viewer/probe.json for the viewer's Perception tab: the perception probe rounds (their requests as each input
format and drawing variant sends them, each clip's ground truth, every model answer with its score, per-model
progress) and the small controlled tests of research_probe.py and gen_condition.py.

Called at the end of export_viewer.py, so the page refreshes with the rest of its data. It also writes one sprite
strip per clip and drawing variant (viewer/sprites/<clip>__v_<variant>.png) and copies example test images to
viewer/research/.
usage: python export_probe.py
"""
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from common import NO_VIDEO, conditions_for
from probe_score import score, truth
from probe_see import OUT as PROBE_OUT, PLAN, QUESTIONS, SCENES, build, condition_format, extra_video, frame_set, MAX_NEW, MAX_NEW_DEFAULT
from prompts import FORMATS, NATIVE
from render_variants import VARIANTS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "viewer"
RESEARCH = ROOT / "results" / "research"
# the probe rounds and their plans: models in run order, drawing variants, questions, variants with open questions
ROUNDS = {
    "see1": {"about": "What the models see in the original frames: open descriptions and structured answers, no rules.",
             "models": ["qwen25vl3b", "qwen3vl2b", "internvl3_2b", "gemma4_e4b", "qwen25vl7b", "qwen3vl8b", "internvl3_8b",
                        "ministral3_8b", "cosmosreason1_7b", "qwen3vl32b", "qwen25vl32b", "qwen36_27b"],
             "variants": ["orig"], "questions": list(QUESTIONS), "open_variants": ["orig"], "extra_video": False},
    "vis1": {"about": "The same structured questions on other drawings of the same clips (zoomed, arrow cars, motion "
                      "trails, all three, and the 896 px frames), with the video timing fixed, plus frames doubled for "
                      "Qwen2.5-VL video and 256 tokens per video frame for Gemma.",
             "models": ["internvl3_8b", "qwen25vl7b", "qwen3vl8b", "gemma4_e4b", "ministral3_8b", "cosmosreason1_7b", "qwen3vl32b"],
             "variants": ["orig", "orig896", "zoom", "arrow", "trail", "all", "photo", "photo2", "real", "rot45", "rot315"],
             "questions": ["json_frame", "json_seq", "open_frame"], "open_variants": ["orig", "all", "photo", "real", "rot45"],
             "extra_video": True, "files": ["vis1", "vis1p", "vis1p2", "vis1r", "vis1real"]},  # vis1p, vis1p2: photo (second pod)
}
VARIANT_NOTE = {"orig": "the original 448 px frames", "orig896": "the original frames at 896 px (4x the tokens)",
                "zoom": "40 m instead of 60 m view: cars 1.5x larger", "arrow": "cars drawn as arrows",
                "trail": "fading dots behind each car for its last 3 s", "all": "zoom + arrow + trail",
                "photo": "each original frame edited into an aerial photo by Qwen-Image-2.1-Turbo, labels kept; frames "
                         "with fewer than two whole cars got invented cars, so its sequence answers are not valid",
                "photo2": "photo, with every frame that failed the car check or shows fewer than two whole cars "
                          "edited again with an instruction naming exactly the cars in view (sequence questions only)",
                "real": "a photo-real empty junction (Qwen-Image-2.1) with top-down car photos pasted at each car's "
                        "exact position and heading; time, north and letter tags drawn on top",
                "rot45": "the scene turned 45° (north to the top left): only the compass rose tells where north is",
                "rot315": "the scene turned −45° (north to the top right): only the compass rose tells where north is"}


def template(question, condition, fmt, clip_dir, meta, variant):
    """The request as segments: {"text"}, {"image": frame index} or {"video": frames, "fps"}; the text is the same
    for every clip, only the frames differ."""
    kind = "bev_video" if condition.startswith("bev_video") else condition
    content, _, video = build(question, kind, clip_dir, meta, fmt, variant)
    n = len(meta["frames"])
    frames = [meta["frames"].index(meta["keyframe_single"])] if kind == "bev_single" else list(range(n))
    segments, i = [], 0
    for c in content:
        if c["type"] == "text":
            segments.append({"text": c["text"]})
        elif c["type"] == "image":
            segments.append({"image": frames[i]})
            i += 1
        else:
            segments.append({"video": n, "fps": FORMATS[fmt]["fps"], "tokens": FORMATS[fmt].get("video_tokens")})
    return segments


def status(tag, log_text):
    starts = re.findall(r"^== (\S+) ", log_text, re.M)
    if re.search(rf"^(done {re.escape(tag)} |== {re.escape(tag)}: nothing left)", log_text, re.M):
        return "done"
    if starts and starts[-1] == tag:
        return "running"
    return "queued"


def sprites(variants):
    """One strip of 13 frames per clip and drawn variant (the original frames have theirs already)."""
    (OUT / "sprites").mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in SCENES.iterdir() if p.is_dir()):
        for v in variants:
            path = OUT / "sprites" / f"{d.name}__v_{v}.png"
            src = d / "variants" / v
            if path.exists() or len(list(src.glob("t*.png"))) < 13:  # not made yet, or still being made
                continue
            ims = [Image.open(p).convert("RGB") for p in sorted(src.glob("t*.png"))]
            strip = Image.new("RGB", (ims[0].width * len(ims), ims[0].height))
            for i, im in enumerate(ims):
                strip.paste(im, (i * ims[0].width, 0))
            strip.save(path, optimize=True)


def research():
    """The small tests: rows per run and model, without the answers' images (the page shows a few examples)."""
    out = {"tests": [], "gen": [], "briefs": [{"name": f.stem, "text": f.read_text(encoding="utf-8")}
                                             for f in sorted(RESEARCH.glob("brief_*.md"), reverse=True)]}
    (OUT / "research").mkdir(parents=True, exist_ok=True)
    for f in sorted(RESEARCH.glob("r*__*.jsonl")):
        run, tag = f.stem.split("__")
        rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        examples = {}
        for r in rows:  # first image of each test and condition, copied for the page
            key = (r["test"], r["condition"])
            if key not in examples:
                src = RESEARCH / "images" / run / r["image"]
                dst = OUT / "research" / run / r["image"]
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, dst)
                examples[key] = f"research/{run}/{r['image']}"
        out["tests"].append({"run": run, "model": tag, "examples": {f"{t}|{c}": p for (t, c), p in examples.items()},
                             "rows": [{k: r.get(k) for k in ("test", "condition", "item", "question", "truth", "answer",
                                                             "ok", "said", "boxes", "image")} for r in rows]})
    # generated images: SD-Turbo / ControlNet (gen_condition.py) and Qwen-Image-2.1 (gen_qwen_image.py)
    for group, sub in (("Qwen-Image-2.1-Turbo edit", "qwen_image"), ("SD-Turbo img2img and SD 1.5 ControlNet", "gen")):
        path = RESEARCH / sub / "results.json"
        if not path.exists():
            continue
        for r in json.loads(path.read_text(encoding="utf-8")):
            sheet = f"{r['clip']}_t{int(r['t'])}_sheet.png"
            if (RESEARCH / sub / sheet).exists():
                (OUT / "research" / sub).mkdir(parents=True, exist_ok=True)
                shutil.copy(RESEARCH / sub / sheet, OUT / "research" / sub / sheet)
            out["gen"].append({**r, "group": group, "sheet": f"research/{sub}/{sheet}"})
    return out


def main():
    sample = SCENES / "r000_left_viol"
    meta = json.loads((sample / "meta.json").read_text(encoding="utf-8"))
    truths = {d.name: truth(d.name) for d in sorted(SCENES.iterdir()) if d.is_dir()}
    sprites([v for v in VARIANTS if v != "base"])
    requests, formats, answers, rounds = {}, {}, [], {}
    for run, plan in ROUNDS.items():
        models = []
        log_path = PROBE_OUT / f"{run}.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        for tag in plan["models"]:
            fmt = NATIVE.get(tag, "plain")
            extras = extra_video(tag, fmt) if plan["extra_video"] else []
            conds = {q: conditions_for(tag, PLAN[q] + (extras if q == "json_seq" else [])) for q in plan["questions"]}
            planned = 0
            for v in plan["variants"]:
                for q in plan["questions"]:
                    if q.startswith("open") and v not in plan["open_variants"]:
                        continue
                    planned += len(truths) * len(conds[q])
                    for c in conds[q]:
                        cfmt = condition_format(fmt, c)
                        formats[cfmt] = FORMATS[cfmt]
                        key = f"{q}|{c}|{cfmt}|{v}"
                        if key not in requests:
                            requests[key] = template(q, c, cfmt, sample, meta, v)
            latest = {}
            for path in (PROBE_OUT / f"{f}__{tag}.jsonl" for f in plan.get("files", [run])):
                if not path.exists():
                    continue
                for line in path.read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    latest[(r["clip"], r["question"], r["condition"], r.get("variant", "orig"))] = r  # a retry replaces its failure
            mine = 0
            for r in latest.values():
                checks = score(r, truths[r["clip"]]) if r["question"].startswith("json") and not r.get("error") else None
                mine += not r.get("error")
                answers.append({"run": run, "model": tag, "variant": r.get("variant", "orig"), "clip": r["clip"],
                                "question": r["question"], "condition": r["condition"], "format": r.get("format", fmt),
                                "answer": r["answer"], "parsed": r["parsed"], "checks": checks, "error": r.get("error"),
                                "out_tokens": r["output_tokens"], "seconds": r["seconds"], "finished": r["finished"]})
            models.append({"tag": tag, "format": fmt, "planned": planned, "answered": mine,
                           "status": status(tag, log_text), "no_video": NO_VIDEO.get(tag), "conditions": conds})
        rounds[run] = {"about": plan["about"], "variants": plan["variants"], "questions": plan["questions"],
                       "open_variants": plan["open_variants"], "models": models}
    format_info = {fmt: {"system": f["system"], "fps": f["fps"], "thinking": bool(f["template"].get("enable_thinking")),
                         "media_first": bool(f.get("media_first")), "video_tokens": f.get("video_tokens"),
                         "max_new_tokens": MAX_NEW.get(fmt.split("+")[0], MAX_NEW_DEFAULT)} for fmt, f in formats.items()}
    data = {"exported": datetime.now(timezone.utc).isoformat(timespec="seconds"), "questions": QUESTIONS,
            "rounds": rounds, "variant_note": VARIANT_NOTE, "formats": format_info, "requests": requests,
            "truth": truths, "answers": answers, "research": research()}
    (OUT / "probe.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return f"probe: {len(answers)} answers -> {OUT / 'probe.json'} ({(OUT / 'probe.json').stat().st_size / 1e6:.1f} MB)"


if __name__ == "__main__":
    print(main())
