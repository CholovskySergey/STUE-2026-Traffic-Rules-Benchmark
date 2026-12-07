"""Copy a round's results from the RunPod pod and record the pod's state in results/pod_status.json for the viewer.

usage: python sync_pod.py [--run pod1]    on the laptop (ssh alias stue-pod; RUNPOD_API_KEY adds uptime and price)
       python sync_pod.py --local          on the pod itself (no copy; uses the pod's own RunPod key)
"""
import argparse
import io
import json
import os
import subprocess
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
POD_ID = "1isbp8wz5e9ikv"
RENTED_AT = "2026-10-29T19:47:16+00:00"  # billing starts when the pod is rented
REMOTE = "/workspace/stue/bench"


def run(cmd, local, binary=False):
    argv = ["bash", "-c", cmd] if local else ["ssh", "stue-pod", cmd]
    return subprocess.run(argv, capture_output=True, text=not binary, timeout=180).stdout


def api_key(local):
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    if local:  # RunPod gives each pod a key scoped to itself, visible in the container's start environment
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            if item.startswith(b"RUNPOD_API_KEY="):
                return item.split(b"=", 1)[1].decode()
    return None


def pod_info(key):
    if not key:
        return None
    query = ('query { pod(input: {podId: "%s"}) { desiredStatus costPerHr machine { gpuDisplayName } '
             'runtime { uptimeInSeconds } } }' % POD_ID)
    req = urllib.request.Request("https://api.runpod.io/graphql", data=json.dumps({"query": query}).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                                          "User-Agent": "stue-bench-sync"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)["data"]["pod"]
    except (OSError, KeyError, TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pod1")
    ap.add_argument("--local", action="store_true", help="running on the pod: read its state, copy nothing")
    args = ap.parse_args()
    if not args.local:
        files = f"$(ls priority_right__{args.run}__*.jsonl {args.run}.log pod_queue.log 2>/dev/null)"
        archive = run(f"cd {REMOTE}/results && tar -cf - {files}", False, binary=True)
        if archive:
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                tar.extractall(RESULTS, filter="data")
    state = run(f"cd {REMOTE}/queue; for d in . done failed; do echo \"$d: $(ls $d/*.json 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\\n' ' ')\"; done; "
                "echo \"gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits)\"",
                args.local)
    lines = dict(line.split(": ", 1) if ": " in line else (line.rstrip(":"), "") for line in state.splitlines())
    gpu = [x.strip() for x in lines.get("gpu", "").split(",")]
    status = {
        "synced": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rented_at": RENTED_AT,
        "pod": pod_info(api_key(args.local)),
        "queue": {k: lines.get(d, "").split() for k, d in (("waiting", "."), ("done", "done"), ("failed", "failed"))},
        "gpu": dict(zip(("util", "mem_used", "mem_total"), map(float, gpu))) if len(gpu) == 3 else None,
    }
    (RESULTS / "pod_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
