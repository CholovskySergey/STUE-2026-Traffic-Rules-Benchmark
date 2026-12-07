"""Create one RunPod pod with the settings of the revision round (2026-11-29), see PODS.md.

usage: RUNPOD_API_KEY=... python create_pod.py NAME GPU_TYPE_ID GPU_COUNT CONTAINER_DISK_GB [--ssh-pub PATH] [--dry-run]
  e.g. python create_pod.py stue-r1 "NVIDIA A100-SXM4-80GB" 1 300
       python create_pod.py stue-fmt "NVIDIA H100 80GB HBM3" 4 900
Tries Secure Cloud first, then Community Cloud, and writes NAME.json (pod id, price, machine). --dry-run prints the
request and checks the key with a read-only query, without creating anything. Rebuilt on 2026-12-07 from the script
that created the revision pods; that one kept the API key in a helper module, this one reads RUNPOD_API_KEY.
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2204"
DEPLOY = """mutation($i: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $i) {
  id costPerHr machine { gpuDisplayName location } } }"""


def gql(query, variables=None):
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(API, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "stue-create-pod/1.0",
        "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("gpu", help='RunPod gpuTypeId, e.g. "NVIDIA A100-SXM4-80GB" or "NVIDIA H100 80GB HBM3"')
    ap.add_argument("count", type=int)
    ap.add_argument("disk", type=int, help="container disk in GB (holds the Hugging Face cache)")
    ap.add_argument("--ssh-pub", type=Path, default=Path.home() / ".ssh" / "id_ed25519.pub")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pub = a.ssh_pub.read_text().strip() if a.ssh_pub.exists() else ""
    if not pub:
        print(f"warning: no SSH public key at {a.ssh_pub}; pass --ssh-pub, or ssh into the pod will fail")
    spec = {"gpuCount": a.count, "gpuTypeId": a.gpu, "name": a.name, "imageName": IMAGE,
            "containerDiskInGb": a.disk, "volumeInGb": 0, "minVcpuCount": 16, "minMemoryInGb": 64,
            "supportPublicIp": True, "ports": "22/tcp,8080/http", "env": [{"key": "PUBLIC_KEY", "value": pub}]}
    if a.dry_run:
        shown = dict(spec, env=[{"key": "PUBLIC_KEY", "value": "<%d chars>" % len(pub)}])
        print(json.dumps(shown, indent=1))
        me = (gql("query { myself { id } }").get("data") or {}).get("myself")
        print("key OK" if me else "key rejected")
        return
    for cloud in ("SECURE", "COMMUNITY"):
        r = gql(DEPLOY, {"i": dict(spec, cloudType=cloud)})
        pod = (r.get("data") or {}).get("podFindAndDeployOnDemand")
        print(cloud, "->", json.dumps(pod) if pod else json.dumps(r.get("errors"))[:400])
        if pod:
            Path(f"{a.name}.json").write_text(json.dumps(pod))
            break


if __name__ == "__main__":
    main()
