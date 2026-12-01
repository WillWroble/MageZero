"""Uploads files under /workspace/runs to the files pod, for pods without the network volume:
python3 upload.py PATH... (files or directories). 64 MB chunks, each retried; $FILES_URL and $UPLOAD_TOKEN from the
environment. Files still being written are uploaded as they are; the last call after the run sends the final ones."""
import os
import subprocess
import sys
import time
from urllib.parse import quote

ROOT, CHUNK = os.environ.get("FILES_ROOT", "/workspace/runs"), 64 << 20  # root override for tests


def put(rel, query, data=b""):  # curl: urllib's uploads are reset by the proxy, curl's are not
    cmd = ["curl", "-sfS", "-m", "300", "-X", "PUT", "-H", f"Authorization: Bearer {os.environ['UPLOAD_TOKEN']}",
           "--data-binary", "@-", f"{os.environ['FILES_URL']}/{quote(rel)}?{query}"]
    for attempt in range(5):
        if subprocess.run(cmd, input=data).returncode == 0:
            return
        print(f"retry {rel} {query}", file=sys.stderr)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"upload failed: {rel}")


def upload(path):
    rel = os.path.relpath(path, ROOT)
    with open(path, "rb") as f:
        data = f.read(CHUNK)
        offset = 0
        while True:
            put(rel, f"offset={offset}", data)
            offset += len(data)
            data = f.read(CHUNK)
            if not data:
                break
    put(rel, f"size={offset}")


for p in sys.argv[1:]:
    files = [os.path.join(d, n) for d, _, names in os.walk(p) for n in names] if os.path.isdir(p) else [p]
    for f in files:
        upload(f)
