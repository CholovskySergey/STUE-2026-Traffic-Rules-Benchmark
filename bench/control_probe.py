"""The junction-control ladder (make_control_variants.py) on two models: 13 zoomed frames per clip and level, one
JSON answer: what controls the junction, who must give way, and whether (and by whom) the rule was broken.
Levels: none (variant zoom), stop, lights, lights_off (variants ctl_*). Scored against control_truth.json.

usage: python control_probe.py c1 --model qwen3vl8b       (results: results/research/<run>__<model>.jsonl)
"""
import argparse
import json
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "results" / "research"
SUB = {"none": "zoom", "stop": "ctl_stop", "lights": "ctl_lights", "lights_off": "ctl_lights_off"}
QUESTION = ("Look at what controls the junction (traffic signs or traffic lights, if there are any) and at what the cars "
            "do. Explain briefly, then end with exactly one line of the form\n"
            'JSON: {"control": "none" or "stop signs" or "traffic lights" or "traffic lights switched off", '
            '"must_give_way": "A" or "B", "violation": true or false, "violator": "A" or "B" or null}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    import run_vlm as rv
    from common import MODELS
    from prompts import FORMATS, NATIVE

    fmt = NATIVE.get(args.model, "plain")
    suffix = FORMATS[fmt].get("suffix")  # Cosmos-Reason2: its reasoning format after the question
    model, processor = rv.load(MODELS[args.model], "bf16")
    truth = json.loads((SCENES / "control_truth.json").read_text(encoding="utf-8"))
    out_path = OUT / f"{args.run}__{args.model}.jsonl"
    jobs = [(clip, level) for clip in sorted(truth) for level in SUB]
    with out_path.open("a", encoding="utf-8") as out:
        for i in range(0, len(jobs), 4):
            batch = jobs[i:i + 4]
            items = []
            for clip, level in batch:
                content = [{"type": "text", "text": "13 bird's-eye-view frames of a road junction, seen from straight "
                            "above, in time order, one per second; north is up. Each car's front is marked by a "
                            "light-blue stripe (its windscreen).\n"}]
                images = []
                for t in range(13):
                    content += [{"type": "text", "text": f"t = {t} s:"}, {"type": "image"}]
                    images.append(Image.open(SCENES / clip / "variants" / SUB[level] / f"t{t:02d}.png").convert("RGB"))
                content.append({"type": "text", "text": "\n" + QUESTION + ("\n" + suffix if suffix else "")})
                items.append((content, images, None))
            answers = rv.generate_batch(model, processor, items, 3072 if suffix else 1024, fmt, 448)
            for (clip, level), (ans, n_in, n_out, err) in zip(batch, answers):
                m = re.findall(r"\{[^{}]*\}", ans.split("</think>")[-1])
                try:
                    p = json.loads(m[-1]) if m else None
                except json.JSONDecodeError:
                    p = None
                tr = truth[clip][level]
                row = {"clip": clip, "level": level, "truth": tr, "parsed": p, "answer": ans, "error": err}
                if p:
                    row["control_ok"] = str(p.get("control", "")).lower() == tr["control"]
                    row["give_way_ok"] = p.get("must_give_way") == tr["must_give_way"]
                    row["verdict_ok"] = bool(p.get("violation")) == tr["violation"] and (
                        not tr["violation"] or p.get("violator") == tr["violator"])
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{clip:16s} {level:10s} " + (f"control {row['control_ok']} give_way {row['give_way_ok']} "
                      f"verdict {row['verdict_ok']}" if p else "NO JSON"), flush=True)
    print(f"done {args.model}", flush=True)


if __name__ == "__main__":
    main()
