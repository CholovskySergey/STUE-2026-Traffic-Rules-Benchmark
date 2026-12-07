"""md5 of the twin clips' meta.json + tracks.json + transcript_v1.txt, concatenated as the pod scripts did
(cat scenes/twins/*/meta.json scenes/twins/*/tracks.json scenes/twins/*/transcript_v1.txt | md5sum, C-locale glob
order), with CRLF read as LF. usage: python twins_md5.py DIR [--fix]  (--fix rewrites CRLF files as LF)"""
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
clips = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.encode())
h, crlf = hashlib.md5(), 0
for name in ("meta.json", "tracks.json", "transcript_v1.txt"):
    for c in clips:
        f = c / name
        data = f.read_bytes()
        if b"\r\n" in data:
            crlf += 1
            data = data.replace(b"\r\n", b"\n")
            if "--fix" in sys.argv:
                f.write_bytes(data)
        h.update(data)
print(f"{root.name}: {len(clips)} clips, md5 {h.hexdigest()}, CRLF files {crlf}{' (fixed)' if '--fix' in sys.argv else ''}")
