"""Queue one experiment round for one or more models and make sure serve.py is running to answer it.

usage: python run_round.py dev5 --prompts p2 --clips "r000_*" --models qwen25vl7b --deadline 2026-10-27T18:00
It waits until all its requests are done (so a background run reports completion), unless --no-wait.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from common import CONDITIONS, MODELS, pid_alive
from prompts import PROMPTS

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT / "queue"


def server_alive():
    pid_file = QUEUE / "server.pid"
    return pid_file.exists() and pid_alive(pid_file.read_text().strip())


def ensure_server():
    """Start serve.py detached, so it outlives this script and keeps the model loaded for the next round."""
    if server_alive():
        return
    until = (datetime.now() + timedelta(hours=12)).isoformat(timespec="minutes")
    log = (ROOT / "results" / "server.log").open("a", encoding="utf-8")
    detach = ({"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
              if sys.platform == "win32" else {"start_new_session": True})
    subprocess.Popen([sys.executable, "serve.py", "--until", until], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                     env=dict(os.environ, PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1"), **detach)
    for _ in range(30):  # give it a moment to write its pid file
        if server_alive():
            return
        time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--prompts", nargs="+", default=["p0"], choices=PROMPTS)
    ap.add_argument("--clips", nargs="+", default=["*"])
    ap.add_argument("--conditions", nargs="+", default=["transcript", "bev_seq", "bev_seq_transcript", "bev_video"],
                    choices=CONDITIONS)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--quant", choices=["bf16", "8bit", "4bit"], default="4bit")
    ap.add_argument("--scenario", default="priority_right")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16, help="upper limit; common.BATCH_CAPS lowers it per condition")
    ap.add_argument("--sdp", choices=["auto", "mem_efficient", "no_cudnn"], default="mem_efficient")
    ap.add_argument("--deadline", help="local ISO time after which no new batch of this round starts")
    ap.add_argument("--style", choices=["plain", "native"], default="plain",
                    help="native: each model gets its own input format from its model card (prompts.NATIVE)")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--only-wait", action="store_true",
                    help="queue nothing; keep the server running until the queue is empty (run name is ignored)")
    args = ap.parse_args()

    (QUEUE / "done").mkdir(parents=True, exist_ok=True)
    if args.only_wait:
        while list(QUEUE.glob("*.json")):
            ensure_server()
            time.sleep(10)
        print("queue empty", flush=True)
        return
    names = []
    for tag in args.models:
        name = f"{datetime.now():%Y%m%dT%H%M%S%f}__{args.run}__{tag}.json"
        request = {"run": args.run, "tag": tag, "quant": args.quant, "scenario": args.scenario,
                   "prompts": args.prompts, "clips": args.clips, "conditions": args.conditions,
                   "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size, "sdp": args.sdp,
                   "deadline": args.deadline, "style": args.style}
        (QUEUE / name).write_text(json.dumps(request, indent=1), encoding="utf-8")
        names.append(name)
    ensure_server()
    print(f"queued {len(names)} request(s) for round {args.run}; progress in results/{args.run}.log", flush=True)
    if args.no_wait:
        return
    while not all((QUEUE / "done" / n).exists() for n in names):
        if any((QUEUE / n).exists() for n in names):
            ensure_server()  # restart a server that stopped (idle timeout, crash) while requests are waiting
        time.sleep(10)
    print(f"round {args.run} done", flush=True)


if __name__ == "__main__":
    main()
