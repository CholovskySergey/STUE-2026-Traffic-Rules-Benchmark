"""Download the STUE-2026 data from Zenodo (doi:10.5281/zenodo.24948809) and unpack it into this repository.

Paths inside the zips are relative to the repository root (bench/results/..., bench/scenes/...), so they land where the
scripts read them. Each zip is checked against the record's SHA256SUMS.txt before unpacking, and every unpacked file
against the zip's MANIFEST.sha256.

usage: python bench/fetch_results.py              # group "stats": what the stats_*.py scripts read (~2.4 GB)
       python bench/fetch_results.py --list       # files of the record
       python bench/fetch_results.py stue_model_outputs stue_twins_tw1
       python bench/fetch_results.py --all
       python bench/fetch_results.py --from-dir DIR [...]   # zips already downloaded to DIR (with SHA256SUMS.txt)
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RECORD = "24948810"  # version 1.0 (doi:10.5281/zenodo.24948810), the files behind the paper
FILES = f"https://zenodo.org/records/{RECORD}/files/"
API = f"https://zenodo.org/api/records/{RECORD}"
HEADERS = {"User-Agent": "stue-fetch-results/1.0"}  # Zenodo refuses requests without a User-Agent
REPO = Path(__file__).resolve().parent.parent
GROUPS = {
    # model answers + stats outputs + pod logs; facts-ladder rows (results/research); clip folders (stats_old.py)
    "stats": ["stue_model_outputs", "stue_research_probes", "stue_scenes_benchmark"],
    "twins": ["stue_twins_tw1", "stue_twins_tw2"],
}


def fetch(name, dest=None):
    req = urllib.request.Request(FILES + name + "?download=1", headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            if dest is None:
                return r.read()
            tmp = dest.with_name(dest.name + ".part")
            with open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
    except urllib.error.HTTPError as e:
        sys.exit(f"{name}: HTTP {e.code} from Zenodo (is record {RECORD} published?)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_sums(text):
    return {name: digest for digest, name in (line.split(None, 1) for line in text.splitlines() if line.strip())}


def unpack(zpath, root):
    root = root.resolve()
    with zipfile.ZipFile(zpath) as z:
        want = parse_sums(z.read("MANIFEST.sha256").decode("utf-8"))
        bad = 0
        for info in z.infolist():
            if info.is_dir() or info.filename == "MANIFEST.sha256":
                continue
            target = (root / info.filename).resolve()
            if root not in target.parents:
                sys.exit(f"{zpath.name}: unsafe path {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if want.get(info.filename) != sha256(target):
                bad += 1
                print(f"  MANIFEST mismatch: {info.filename}")
    print(f"{zpath.name}: {len(want)} files unpacked into {root}" + (f", {bad} MISMATCHED" if bad else ", all match"))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="*", help="zip names without .zip, or a group: " + ", ".join(GROUPS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--from-dir", type=Path, help="use zips already in this folder instead of downloading")
    ap.add_argument("--root", type=Path, default=REPO, help="where to unpack (default: the repository root)")
    a = ap.parse_args()

    if a.list:
        req = urllib.request.Request(API, headers=HEADERS)
        rec = json.load(urllib.request.urlopen(req, timeout=60))
        for f in rec["files"]:
            print(f"{f['size'] / 2**20:9.1f} MiB  {f['key']}")
        return

    if a.from_dir:
        sums = parse_sums((a.from_dir / "SHA256SUMS.txt").read_text(encoding="utf-8"))
    else:
        sums = parse_sums(fetch("SHA256SUMS.txt").decode("utf-8"))
    zips = sorted(n[:-4] for n in sums if n.endswith(".zip"))
    # --all leaves out tobm_scenery_MIT: the tobm submodule holds the same file
    parts = ([z for z in zips if not z.startswith("tobm_")] if a.all
             else [p for x in (a.parts or ["stats"]) for p in GROUPS.get(x, [x])])
    unknown = [p for p in parts if p not in zips]
    if unknown:
        sys.exit(f"not in the record: {', '.join(unknown)}; available: {', '.join(zips)}")

    cache = a.from_dir or REPO / "bench" / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    bad = 0
    for p in parts:
        zpath = cache / f"{p}.zip"
        if not (zpath.exists() and sha256(zpath) == sums[zpath.name]):
            if a.from_dir:
                sys.exit(f"{zpath} missing or its sha256 does not match SHA256SUMS.txt")
            print(f"downloading {zpath.name} ...", flush=True)
            fetch(zpath.name, zpath)
            if sha256(zpath) != sums[zpath.name]:
                sys.exit(f"{zpath.name}: sha256 does not match SHA256SUMS.txt")
        bad += unpack(zpath, a.root)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
