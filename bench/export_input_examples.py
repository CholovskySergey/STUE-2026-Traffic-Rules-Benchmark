"""Write figures/input_data.js for figures/inputs.html: the exact chat input (prompts.build) of every priority_right
clip under the main prompt variants and every input condition, with the frames inlined as PNG data URIs and the
measured Qwen2.5-VL input token counts from results/.

usage: python export_input_examples.py
"""
import base64
import json
from pathlib import Path

import prompts
from common import CONDITIONS

ROOT = Path(__file__).resolve().parent
SCEN = ROOT / "scenes" / "priority_right"
OUT = ROOT / "figures" / "input_data.js"
PROMPT_SET = ["p0", "p2", "p7"]
SYSTEM = "You are a helpful assistant."  # run_vlm.SYSTEM (run_vlm imports torch, so it is not imported here)
QWEN = "Qwen/Qwen2.5-VL-7B-Instruct"


def kind(text):
    """Which part of the prompt a text piece is, for the labels on the page."""
    for prefix, name in [("You are checking", "Scene"), ("The data below", "Scene"), ("Rules that apply", "Rules"),
                         ("Telling right", "Right/left lookup"), ("The verdict", "Verdict rule"),
                         ("Given (oracle)", "Oracle"), ("No recording", "No data"),
                         ("Object tracker output", "Transcript"), ("Work through", "Steps"),
                         ("Question", "Question"), ("t = ", "Frame label")]:
        if text.startswith(prefix):
            return name
    if "bird's-eye-view frame" in text or "as a video" in text:
        return "Frames"
    return ""


def main():
    opened = []
    open_image = prompts.Image.open
    prompts.Image.open = lambda path, *a, **k: (opened.append(Path(path)), open_image(path, *a, **k))[1]
    tokens = {}
    for path in (ROOT / "results").glob("priority_right__*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["model"] == QWEN and not r.get("error") and r.get("input_tokens") and not r.get("target"):
                tokens[f"{r['clip']}|{r['prompt']}|{r['condition']}"] = r["input_tokens"]

    strings, index = [], {}

    def ref(s):
        if s not in index:
            index[s] = len(strings)
            strings.append(s)
        return index[s]

    clips = {}
    for clip_dir in sorted(p for p in SCEN.iterdir() if p.is_dir()):
        meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
        frame_ix = {(clip_dir / rel).resolve(): i for i, rel in enumerate(meta["frames"])}
        inputs = {}
        for prompt in PROMPT_SET:
            for cond in CONDITIONS:
                opened.clear()
                content, _, video = prompts.build(prompt, cond, clip_dir, meta)
                seq, queue = [], [frame_ix[p.resolve()] for p in opened]
                for item in content:
                    if item["type"] == "text":
                        seq.append(["text", ref(item["text"]), kind(item["text"])])
                    elif item["type"] == "image":
                        seq.append(["image", queue.pop(0)])
                    else:
                        seq.append(["video", [queue.pop(0) for _ in video]])
                inputs[f"{prompt}|{cond}"] = {"seq": seq, "tokens": tokens.get(f"{meta['clip']}|{prompt}|{cond}")}
        clips[meta["clip"]] = {
            "rotation": meta["rotation"], "side": meta["side"], "twin": meta["twin"], "label": meta["label"],
            "keyframe": meta["frames"].index(meta["keyframe_single"]),
            "frames": ["data:image/png;base64," + base64.b64encode((clip_dir / rel).read_bytes()).decode()
                       for rel in meta["frames"]],
            "inputs": inputs,
        }
    data = {"system": SYSTEM, "prompts": PROMPT_SET, "conditions": CONDITIONS, "strings": strings, "clips": clips}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("window.INPUTS = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                   encoding="utf-8")
    print(OUT, OUT.stat().st_size, "bytes,", len(clips), "clips,", len(strings), "distinct text pieces,",
          sum(v["tokens"] is not None for c in clips.values() for v in c["inputs"].values()), "token counts")


if __name__ == "__main__":
    main()
