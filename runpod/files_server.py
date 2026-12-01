"""The files pod's server on port 8000: GET serves /workspace/runs (as http.server did); PUT stores an upload there,
for pods without the network volume (community cloud). PUT needs the token in $UPLOAD_TOKEN. A file goes up in
chunks (?offset=N, each under the proxy's request size limit) and is moved into place by ?size=N once complete."""
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = os.environ.get("FILES_ROOT", "/workspace/runs")  # override for tests
TOKEN = os.environ.get("UPLOAD_TOKEN")


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_PUT(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        path = os.path.realpath(os.path.join(ROOT, unquote(url.path).lstrip("/")))
        if not TOKEN or self.headers.get("Authorization") != f"Bearer {TOKEN}" or not path.startswith(ROOT + "/"):
            return self.send_error(403)
        part = path + ".part"
        if "size" in query:  # the last call: move the file into place if every byte arrived
            if not os.path.exists(part) or os.path.getsize(part) != int(query["size"][0]):
                return self.send_error(409, "size mismatch")
            os.replace(part, path)
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            offset = int(query.get("offset", ["0"])[0])
            data = self.rfile.read(int(self.headers["Content-Length"]))
            with open(part, "r+b" if offset else "wb") as f:  # offset 0 starts the file over
                f.seek(offset)
                f.write(data)
        self.send_response(204)
        self.end_headers()


ThreadingHTTPServer(("", 8000), partial(Handler, directory=ROOT)).serve_forever()
