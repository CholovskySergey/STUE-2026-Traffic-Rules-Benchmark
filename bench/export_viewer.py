"""Build the scenario viewer's data in viewer/: data.json (clips, every model answer, per-model round progress) and,
with --sprites, one sprite strip per clip and frame set (13 frames side by side), since the artifact holds at most
511 files and the clips have 624 frames.

Reads results/rounds.json, results/<scenario>__<run>__<tag>.jsonl and, for the RunPod round, results/pod_status.json
and results/<run>.log as written by sync_pod.py.
usage: python export_viewer.py [--sprites]
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from common import DEFERRED, MODELS, NO_VIDEO, conditions_for
from export_dashboard import said
from prompts import CAR_PROMPTS, NATIVE

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "viewer"
CONDITIONS = ["transcript", "bev_seq", "bev_seq_transcript", "bev_video",
              "bev_seq_896", "bev_seq_transcript_896", "bev_video_896"]
# the rounds running on the pod, with their full plan, so unanswered queries show as pending
LIVE = {
    "uni1": {"prompts": ["u0", "u2", "u7"], "conditions": CONDITIONS, "style": "plain",
             "models": [t for t in MODELS if t not in DEFERRED]},
    "nat1": {"prompts": ["u0", "u2", "u7"], "conditions": CONDITIONS, "style": "native",
             "models": [t for t in MODELS if t in NATIVE and t not in DEFERRED]},
}
MODEL_INFO = {  # display name, parameters (billions), what it is
    "qwen25vl7b": ("Qwen2.5-VL-7B", 8.3, "vanilla base"),
    "qwen25vl3b": ("Qwen2.5-VL-3B", 3.8, "small base"),
    "qwen3vl2b": ("Qwen3-VL-2B", 2.1, "small next-generation base"),
    "internvl3_8b": ("InternVL3-8B", 7.9, "InternViT vision encoder + Qwen2.5 language model"),
    "internvl3_2b": ("InternVL3-2B", 2.1, "small InternVL3"),
    "gemma4_e4b": ("Gemma-4-E4B", 8.0, "Google, small Gemma 4"),
    "ministral3_8b": ("Ministral-3-8B", 8.9, "Mistral, Pixtral vision encoder"),
    "cosmosreason1_7b": ("Cosmos-Reason1-7B", 8.3, "Qwen2.5-VL-7B tuned for physical-AI reasoning"),
    "autodrive_r2_7b": ("AutoDrive-R2-7B", 8.3, "Qwen2.5-VL-7B tuned on nuScenes and Waymo driving"),
    "qwen3vl8b": ("Qwen3-VL-8B", 8.8, "next-generation base"),
    "qwen25vl32b": ("Qwen2.5-VL-32B", 33.5, "large base, same family as the 7B"),
    "qwen3vl32b": ("Qwen3-VL-32B", 33.4, "large next-generation base"),
    "qwen36_27b": ("Qwen3.6-27B", 27.8, "newest mid-size, thinks before answering"),
}
TAG_OF = {model_id: tag for tag, model_id in MODELS.items()}


def make_sprites(clip_dir, meta):
    (OUT / "sprites").mkdir(parents=True, exist_ok=True)
    for name, frames in (("plain", meta["frames"]), ("A", meta["frames_mark"]["A"]), ("B", meta["frames_mark"]["B"])):
        images = [Image.open(clip_dir / rel).convert("RGB") for rel in frames]
        w, h = images[0].size
        strip = Image.new("RGB", (w * len(images), h))
        for i, im in enumerate(images):
            strip.paste(im, (i * w, 0))
        strip.save(OUT / "sprites" / f"{meta['clip']}__{name}.png", optimize=True)


def load_rows(run):
    """Latest row per query (a retry replaces its failure), for every model of the round."""
    latest = {}
    for path in sorted(RESULTS.glob(f"priority_right__{run}__*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                latest[(r["model"], r["prompt"], r["condition"], r["clip"], r.get("target"))] = r
    return list(latest.values())


def pod_model_status(run, tag, status, log_text, queue_log):
    names = {k: [n for n in v if f"__{run}__{tag}.json" in n] for k, v in status.get("queue", {}).items()}
    if names.get("waiting"):  # first: a model can have a finished request and a follow-up still waiting
        headers = re.findall(r"^== (\S+) ", log_text, re.M)
        running = headers and headers[-1] == tag and not log_text.rstrip().splitlines()[-1].startswith("done ")
        return "running" if running else "queued"
    if names.get("failed"):
        return "failed"
    if names.get("done"):
        return "done"
    if f"downloading {MODELS[tag]}" in queue_log:
        return "downloading"
    return "waiting"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sprites", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    clips = []
    for clip_dir in sorted(p for p in SCENES.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        if args.sprites:
            make_sprites(clip_dir, meta)
        clips.append({"clip": meta["clip"], "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"],
                      "split": "dev" if meta["rotation"] == 0 else "test", "label": meta["label"],
                      "colors": meta["colors"], "frames": len(meta["frames"]),
                      "keyframe": meta["frames"].index(meta["keyframe_single"]),
                      "transcript": (clip_dir / "transcript_v1.txt").read_text(encoding="utf-8")})

    rounds = json.loads((RESULTS / "rounds.json").read_text(encoding="utf-8"))
    status_path = RESULTS / "pod_status.json"
    pod_status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
    runs, answers, progress = [], [], []
    for rnd in rounds:
        rows = load_rows(rnd["round"])
        live = LIVE.get(rnd["round"])
        if not rows and not live:
            continue
        tags = sorted({TAG_OF.get(r["model"], r["model"]) for r in rows}, key=lambda t: list(MODELS).index(t))
        runs.append({"run": rnd["round"], "change": rnd["change"], "clips": rnd["clips"], "started": rnd["started"],
                     "quant": sorted({r["quant"] for r in rows}) or ["bf16"],
                     "models": live["models"] if live else tags,
                     "per_car": any(r.get("target") for r in rows),
                     "style": live["style"] if live else "plain", "live": bool(live),
                     # queries not answered yet show as pending cells
                     "plan": {"prompts": live["prompts"], "conditions": live["conditions"]} if live else None})
        for r in rows:
            answers.append({"run": rnd["round"], "model": TAG_OF.get(r["model"], r["model"]), "prompt": r["prompt"],
                            "target": r.get("target"), "condition": r["condition"], "clip": r["clip"],
                            "said": "error" if r.get("error") else said(r["parsed"]), "correct": bool(r["correct"]),
                            "error": r.get("error"), "parsed": r["parsed"], "answer": r["answer"],
                            "out_tokens": r["output_tokens"], "seconds": r["seconds"], "finished": r.get("finished")})

    queue_log_path = RESULTS / "pod_queue.log"
    queue_log = queue_log_path.read_text(encoding="utf-8", errors="replace") if queue_log_path.exists() else ""
    for run, plan in LIVE.items():
        log_path = RESULTS / f"{run}.log"
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        for tag in plan["models"]:
            planned = len(clips) * len(plan["prompts"]) * len(conditions_for(tag, plan["conditions"]))
            rows = [a for a in answers if a["run"] == run and a["model"] == tag]
            ok = [a for a in rows if not a["error"]]
            finished = sorted(a["finished"] for a in ok if a["finished"])
            progress.append({"run": run, "model": tag, "planned": planned, "answered": len(ok),
                             "errors": len(rows) - len(ok), "correct": sum(a["correct"] for a in ok),
                             "no_answer": sum(a["said"] == "no answer" for a in ok),
                             "seconds": round(sum(a["seconds"] for a in ok), 1),
                             "first": finished[0] if finished else None, "last": finished[-1] if finished else None,
                             "status": pod_model_status(run, tag, pod_status, log_text, queue_log)})

    data = {"exported": datetime.now(timezone.utc).isoformat(timespec="seconds"), "live_runs": list(LIVE),
            "native": NATIVE, "deferred": DEFERRED, "no_video": NO_VIDEO, "hf": MODELS,
            "reported": json.loads((ROOT / "reported.json").read_text(encoding="utf-8")),
            "pod": pod_status, "models": {t: dict(zip(("name", "params", "about"), v)) for t, v in MODEL_INFO.items()},
            "car_prompts": sorted(CAR_PROMPTS), "clips": clips, "runs": runs, "progress": progress, "answers": answers}
    (OUT / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(clips)} clips, {len(runs)} runs, {len(answers)} answers -> {OUT / 'data.json'} "
          f"({(OUT / 'data.json').stat().st_size / 1e6:.1f} MB)")
    try:  # the Perception tab's data; a failure there must not stop the main export
        import export_probe
        print(export_probe.main())
    except Exception as exc:  # noqa: BLE001
        print(f"probe export failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
