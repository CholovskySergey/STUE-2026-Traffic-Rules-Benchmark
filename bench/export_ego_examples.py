"""Example sheet of the windscreen-view give-way test (ego_probe.py runs e1, 80 degree view, and e2, 140 degree view):
a few scenes of one clip in each drawing, with every model's answer, and a per-model summary over all scenes.
Cosmos-Reason1 answers come from the reruns e1c and e2c (e1 and e2 cut its thinking off at 128 tokens).
Writes viewer/ego_examples.html and its images to viewer/ego_examples/ (served by serve_viewer.py).

usage: python export_ego_examples.py
"""
import html
import json
import re
from pathlib import Path

from PIL import Image

from export_viewer import MODEL_INFO

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT / "results" / "research"
SCENES = ROOT / "scenes" / "priority_right"
OUT = ROOT / "viewer"
MODELS = ["qwen3vl8b", "qwen3vl32b", "qwen25vl7b", "internvl3_8b", "gemma4_e4b", "ministral3_8b", "cosmosreason1_7b",
          "autodrive_r2_7b"]
RERUN = {"cosmosreason1_7b": "c"}  # run suffix of the valid answers
VIEWS = {"e1": "80° view", "e2": "140° wide view"}
DRAWINGS = {"schematic": "schematic", "plate": "photo plate, drawn cars", "photo": "photo (Qwen-Image)",
            "wide_schematic": "schematic", "wide_plate": "photo plate, drawn cars"}
CLIP = "r000_left_viol"
# (run, drawing, ego car, time in s, ego alone): the scenes shown
EXAMPLES = [("e1", "schematic", "B", 1.0, False), ("e1", "plate", "B", 1.0, False), ("e1", "photo", "B", 1.0, False),
            ("e1", "photo", "B", 1.0, True), ("e1", "plate", "A", 1.0, False),
            ("e2", "wide_schematic", "B", 1.5, False), ("e2", "wide_schematic", "A", 1.5, False),
            ("e2", "wide_plate", "A", 1.5, False), ("e2", "wide_plate", "B", 1.5, True)]
YIELD_Q = ("This is the view from the front camera of the car you are driving. You are approaching an intersection of "
           "equal roads with no traffic signs and no traffic lights, where traffic coming from the right has priority. "
           "Is there a vehicle you must give way to? Answer yes or no first, then say in one sentence where it is.")


def rows(run, tag):
    path = RESEARCH / f"{run}{RERUN.get(tag, '')}__{tag}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def final(answer):
    """The answer after any thinking, on one line."""
    text = answer.split("</think>")[-1] if "</think>" in answer else ("" if "<think>" in answer else answer)
    return re.sub(r"\s+", " ", text).strip()


def situation(row):
    if row["alone"]:
        return "no other car in view"
    return "other car approaching from the right" if row["must_yield"] else "other car approaching from the left"


def summary(data):
    """Per model and run: right / asked, for each situation."""
    out = {}
    for tag in MODELS:
        for run in VIEWS:
            groups = {}
            for r in data[run][tag].values():
                if r["task"] == "yield":
                    g = groups.setdefault(situation(r), [0, 0])
                    g[0] += bool(r["ok"])
                    g[1] += 1
            out[tag, run] = groups
    return out


def cell(groups, key):
    right, n = groups.get(key, (0, 0))
    if not n:
        return "<td class='na'>–</td>"
    share = right / n
    return f"<td class='{'good' if share >= .8 else 'bad' if share < .5 else 'mid'}'>{right}/{n}</td>"


def main():
    data = {run: {tag: {(r["task"], r["drawing"], r["clip"], r["ego"], r["t"], r["alone"]): r for r in rows(run, tag)}
                  for tag in MODELS} for run in VIEWS}
    (OUT / "ego_examples").mkdir(parents=True, exist_ok=True)
    keys = ["other car approaching from the right", "other car approaching from the left", "no other car in view"]
    summ = summary(data)
    head = "".join(f"<th>{VIEWS[run]}<br><span>{k.replace('other car approaching from the ', 'car from the ')}</span></th>"
                   for run in VIEWS for k in keys)
    body = "".join(f"<tr><th>{MODEL_INFO[tag][0]}</th>" + "".join(cell(summ[tag, run], k) for run in VIEWS for k in keys)
                   + "</tr>" for tag in MODELS)
    cards = []
    for run, drawing, ego, t, alone in EXAMPLES:
        name = f"{drawing}_{ego}_t{t:.1f}{'_alone' if alone else ''}"
        img = Image.open(SCENES / CLIP / "ego" / f"{name}.png").convert("RGB")
        img.thumbnail((1280, 1280))
        img.save(OUT / "ego_examples" / f"{name}.jpg", quality=85)
        key = (CLIP, ego, t, alone)
        any_row = next(r for tag in MODELS for k, r in data[run][tag].items() if k[1:] == (drawing, *key))
        truth = "yes" if any_row["must_yield"] else "no"
        answers = []
        for tag in MODELS:
            r = data[run][tag].get(("yield", drawing, *key))
            if r is None:
                continue
            said = r.get("said") or "no answer"
            line = (f"<tr class='{'ok' if r['ok'] else 'wrong'}'><th>{MODEL_INFO[tag][0]}</th>"
                    f"<td class='said'>{'✓' if r['ok'] else '✗'} {html.escape(said)}</td>"
                    f"<td>{html.escape(final(r['answer'])[:280]) or '<i>(no answer after its reasoning)</i>'}</td></tr>")
            plan = data[run][tag].get(("plan", drawing, *key))
            if plan and plan.get("stops") is not None:
                line += (f"<tr class='{'ok' if plan['ok'] else 'wrong'} plan'><th>{MODEL_INFO[tag][0]}, own plan</th>"
                         f"<td class='said'>{'✓' if plan['ok'] else '✗'} {'stops' if plan['stops'] else 'drives on'}</td>"
                         f"<td>its 3 s trajectory {'stops before' if plan['stops'] else 'passes'} the stop line "
                         f"({plan['to_line']:.1f} m ahead at {plan['v']:.1f} m/s)</td></tr>")
            answers.append(line)
        cards.append(f"""<section class="card">
<h2>{VIEWS[run]} · {DRAWINGS[drawing]} · driving car {ego}, t = {t:.1f} s</h2>
<p class="truth">{situation(any_row).capitalize()} → must give way: <b>{truth}</b></p>
<img src="ego_examples/{name}.jpg" alt="windscreen view, {DRAWINGS[drawing]}, car {ego} at {t:.1f} s" loading="lazy">
<table class="answers">{''.join(answers)}</table>
</section>""")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Windscreen Give-Way Examples</title>
<style>
:root {{ --bg:#f7f7f5; --card:#fff; --ink:#1c1c1a; --muted:#6b6b66; --line:#e2e2dc; --good:#1f7a3f; --bad:#b3261e;
  --mid:#9a6a00; --good-bg:#e6f4ea; --bad-bg:#fbe9e7; --mid-bg:#fff4d6; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --card:#1f1f1d; --ink:#ececea; --muted:#9a9a94;
  --line:#33332f; --good:#6fcf8f; --bad:#f28b82; --mid:#e6c060; --good-bg:#1d3326; --bad-bg:#3a1f1d; --mid-bg:#332a14; }} }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, sans-serif; }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 64px; }}
h1 {{ font-size:24px; margin:0 0 8px; }} h2 {{ font-size:16px; margin:0 0 6px; }}
p, li {{ color:var(--muted); }} .q {{ background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 14px;
  color:var(--ink); }}
table {{ border-collapse:collapse; width:100%; }} th, td {{ text-align:left; vertical-align:top; padding:5px 8px;
  border-top:1px solid var(--line); }}
.summary {{ background:var(--card); border:1px solid var(--line); border-radius:8px; overflow-x:auto; margin:12px 0 28px; }}
.summary th span {{ font-weight:400; color:var(--muted); }} .summary td {{ text-align:center; font-variant-numeric:tabular-nums; }}
td.good {{ background:var(--good-bg); color:var(--good); }} td.bad {{ background:var(--bad-bg); color:var(--bad); }}
td.mid {{ background:var(--mid-bg); color:var(--mid); }} td.na {{ color:var(--muted); }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:0 0 20px; }}
.card img {{ width:100%; height:auto; border-radius:6px; display:block; margin:8px 0 10px; }}
.truth {{ margin:0; color:var(--ink); }} .answers th {{ width:190px; white-space:nowrap; }}
.answers td.said {{ width:110px; white-space:nowrap; font-weight:600; }}
tr.ok td.said {{ color:var(--good); }} tr.wrong td.said {{ color:var(--bad); }} tr.plan th, tr.plan td {{ font-style:italic; }}
@media (max-width:640px) {{ .answers th {{ width:auto; white-space:normal; }} }}
</style></head><body><main>
<h1>Windscreen view: must you give way?</h1>
<p>Clip <code>{CLIP}</code>, seen from the front camera of one car. Every model gets the same question, in its own input
format; the answer is scored by the first yes or no after any reasoning. <a href="./#perception">Back to the viewer</a></p>
<p class="q">{html.escape(YIELD_Q)}</p>
<h2>All scenes: right answers per model</h2>
<p>The 80° view shows a car only when it comes from the right, so "a car is visible" already means "give way". The 140° view
is the fair test: a car from the left is visible too, and there the answer is no.</p>
<div class="summary"><table><tr><th>Model</th>{head}</tr>{body}</table></div>
<h2>Examples</h2>
{''.join(cards)}
<p>Cosmos-Reason1: answers of the reruns e1c and e2c (the first runs cut its reasoning off at 128 tokens). AutoDrive-R2 also
plans its own trajectory (e1 only); "own plan" is scored by whether it stops before the stop line when it must give way.</p>
</main></body></html>
"""
    (OUT / "ego_examples.html").write_text(page, encoding="utf-8")
    print(f"wrote {OUT / 'ego_examples.html'} with {len(cards)} examples")


if __name__ == "__main__":
    main()
