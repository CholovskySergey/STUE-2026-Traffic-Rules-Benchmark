"""Serve the scenario viewer from the pod (RunPod exposes it as https://<pod id>-8080.proxy.runpod.net) and rebuild
its data.json from the local results every two minutes, so the page is live without republishing anything.
viewer/index.html is the artifact source, so it is sent wrapped in the document skeleton the artifact host adds.

usage: python serve_viewer.py [--host 0.0.0.0] [--port 8080] [--every 120]
       python serve_viewer.py --host 127.0.0.1 --every 0     (on the laptop, from the saved results)
"""
import argparse
import http.server
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIEWER = ROOT / "viewer"
SKELETON = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>
</head><body>
{page}
</body></html>
"""


def refresh(every):
    if not (VIEWER / "sprites").exists():
        subprocess.run([sys.executable, "export_viewer.py", "--sprites"], cwd=ROOT)
    while True:
        subprocess.run([sys.executable, "sync_pod.py", "--local"], cwd=ROOT, capture_output=True)
        out = subprocess.run([sys.executable, "export_viewer.py"], cwd=ROOT, capture_output=True, text=True)
        print(time.strftime("%H:%M:%S"), (out.stdout or out.stderr).strip()[-300:], flush=True)
        time.sleep(every)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(VIEWER), **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] not in ("/", "/index.html"):
            return super().do_GET()
        body = SKELETON.replace("{page}", (VIEWER / "index.html").read_text(encoding="utf-8")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # data.json changes every refresh
        super().end_headers()

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0", help="127.0.0.1: reachable from this machine only")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--every", type=float, default=120,
                    help="seconds between data refreshes; 0: serve data.json as saved (no pod to sync from)")
    args = ap.parse_args()
    if args.every > 0:
        threading.Thread(target=refresh, args=(args.every,), daemon=True).start()
    http.server.ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
