"""Write the dashboard datasets (progress, accuracy, queries) as JSON files in dashboard/.

Rounds and what each one changes are listed in results/rounds.json, kept by hand:
[{"round": "dev1", "change": "...", "clips": "...", "planned": 128, "started": "2026-10-27T00:55"}, ...]
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = ROOT / "dashboard"
SCENARIO = "priority_right"


def said(p):
    if p is None:
        return "no answer"
    if "violated" in p:  # per-car question
        return "says it violated" if p["violated"] is True else "says it complied" if p["violated"] is False else "abstains"
    if not isinstance(p.get("violation"), bool):
        return "abstains"
    return f"blames {p.get('violator')}" if p["violation"] else "no violation"


def truth(label):
    return f"violation by {label['violator']}" if label["violation"] else "no violation"


def main():
    rounds = json.loads((RESULTS / "rounds.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    progress, queries = [], []
    acc = defaultdict(lambda: [0, 0])
    for order, rnd in enumerate(rounds):
        rows = [json.loads(line) for f in sorted(RESULTS.glob(f"{SCENARIO}__{rnd['round']}__*.jsonl"))
                for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        latest = {(r["model"], r["prompt"], r["condition"], r["clip"], r.get("target")): r
                  for r in rows}  # a retry replaces its failure
        rows = list(latest.values())
        log = RESULTS / f"{rnd['round']}.log"
        log_text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        status = rnd.get("status") or ("stopped at deadline" if "deadline reached" in log_text else
                                       "finished" if "\ndone " in log_text else "running" if log_text else "planned")
        progress.append({"round": rnd["round"], "order": order, "change": rnd["change"], "clips": rnd["clips"],
                         "planned": rnd["planned"], "done": len(rows), "status": status,
                         "started": rnd.get("started", "")})
        for i, r in enumerate(rows):
            model = r["model"].split("/")[-1]
            for cond in (r["condition"], "all"):
                key = (rnd["round"], model, r["prompt"], cond)
                acc[key][0] += r["correct"]
                acc[key][1] += 1
            car = r.get("target")
            truth_text = truth(r["label"]) if not car else (
                f"car {car} violated" if r["label"]["violation"] and r["label"]["violator"] == car else f"car {car} complied")
            queries.append({"id": f"{rnd['round']}/{model}/{r['prompt']}{car or ''}/{r['condition']}/{r['clip']}",
                            "round": rnd["round"], "model": model, "prompt": r["prompt"] + (f" (car {car})" if car else ""),
                            "condition": r["condition"], "clip": r["clip"], "truth": truth_text,
                            "said": said(r["parsed"]), "correct": bool(r["correct"]),
                            "seconds": r["seconds"], "output_tokens": r["output_tokens"],
                            "finished": r.get("finished", ""), "seq": len(queries)})
    accuracy = [{"round": k[0], "model": k[1], "prompt": k[2], "condition": k[3], "correct": c, "n": n,
                 "accuracy": round(c / n, 4)} for k, (c, n) in sorted(acc.items())]
    for name, data in (("progress", progress), ("accuracy", accuracy), ("queries", queries)):
        (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"{name}: {len(data)} rows")


if __name__ == "__main__":
    main()
