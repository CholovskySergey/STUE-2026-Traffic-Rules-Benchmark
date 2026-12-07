"""Keep one VLM loaded and work through round requests from queue/, so rounds need no reload and the PC stays
awake (display included, since Modern Standby starts when the display turns off) between them.

usage: python serve.py --until 2026-10-27T18:00    (run_round.py starts it when no server is running)
A request is queue/<time>__<run>__<tag>.json holding run_vlm's options; finished requests move to queue/done/.
The model is swapped only when a request needs a different one. Progress goes to results/<run>.log.
"""
import argparse
import ctypes
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from common import pid_alive

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT / "queue"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002


def now():
    return datetime.now().isoformat(timespec="seconds")


def keep_awake(on):
    """Windows only: hold off sleep and Modern Standby (display included); a Linux server does not sleep."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(
            ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0))


def other_server_alive():
    pid_file = QUEUE / "server.pid"
    if not pid_file.exists():
        return False
    pid = pid_file.read_text().strip()
    return pid != str(os.getpid()) and pid_alive(pid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", required=True, help="local ISO time after which the server stops")
    ap.add_argument("--idle-minutes", type=float, default=20, help="stop after this long with an empty queue")
    args = ap.parse_args()
    until = datetime.fromisoformat(args.until)
    (QUEUE / "done").mkdir(parents=True, exist_ok=True)
    # Claim the queue before the slow torch import, so a second start sees this server and leaves.
    if other_server_alive():
        print("another server is already running", flush=True)
        return
    (QUEUE / "server.pid").write_text(str(os.getpid()))
    import torch

    import run_vlm as rv

    rv.no_power_throttling()
    loaded, model, processor = None, None, None
    idle_since = time.time()
    try:
        while datetime.now() < until:
            keep_awake(True)
            requests = sorted(QUEUE.glob("*.json"))
            if not requests:
                if time.time() - idle_since > args.idle_minutes * 60:
                    break
                time.sleep(5)
                continue
            path = requests[0]
            req = json.loads(path.read_text(encoding="utf-8"))
            with (ROOT / "results" / f"{req['run']}.log").open("a", encoding="utf-8") as log:
                def say(line):
                    log.write(line + "\n")
                    log.flush()

                say(f"== {req['tag']} {now()}")
                if loaded != (req["tag"], req["quant"]):
                    model = processor = loaded = None
                    torch.cuda.empty_cache()
                    try:
                        model, processor = rv.load(rv.MODELS[req["tag"]], req["quant"])
                    except Exception as exc:  # a model that cannot load must not crash-loop the server
                        say(f"Error: loading {req['tag']} failed: {type(exc).__name__}: {exc}"[:400])
                        (QUEUE / "failed").mkdir(exist_ok=True)
                        path.rename(QUEUE / "failed" / path.name)
                        continue
                    loaded = (req["tag"], req["quant"])
                # mem_efficient: no math kernel (its L x L matrices run out of memory); generate_batch falls back
                # to it for single queries that no other kernel can run
                torch.backends.cuda.enable_math_sdp(req["sdp"] != "mem_efficient")
                # no_cudnn: cuDNN attention fails minutes into some Cosmos frame batches ("No valid execution plans")
                torch.backends.cuda.enable_cudnn_sdp(req["sdp"] != "no_cudnn")
                done = rv.read_done(rv.results_path(req["scenario"], req["run"], req["tag"]))
                batches = rv.plan_jobs(req["scenario"], req["clips"], req["prompts"],
                                       rv.conditions_for(req["tag"], req["conditions"]), done, req["batch_size"])
                deadline = min(until, datetime.fromisoformat(req["deadline"])) if req.get("deadline") else until
                try:
                    rv.run_jobs(model, processor, rv.MODELS[req["tag"]], req["quant"], req["scenario"], req["run"],
                                req["tag"], batches, req["max_new_tokens"], deadline, say, req.get("style", "plain"))
                except Exception as exc:  # keep serving the queue; the failed request stays visible in its log
                    say(f"Error: {type(exc).__name__}: {exc}")
                say(f"done {now()}")
            path.rename(QUEUE / "done" / path.name)
            idle_since = time.time()
    finally:
        keep_awake(False)
        (QUEUE / "server.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
