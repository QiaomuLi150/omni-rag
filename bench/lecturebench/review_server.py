"""A tiny loopback-only file server for the video licence review: serves the review form, the stills and the three lecture videos (with HTTP Range, so the browser can seek), and
accepts the reviewer's ``reviews.json`` at ``POST /save``.

Safety: binds 127.0.0.1 only; serves a whitelist (``/_license_review/**`` and ``/<lecture>/lecture.mp4``), nothing else; ``/save`` writes only ``<root>/reviews.json`` after
``licensecheck.review_issues`` has accepted it (an existing file is moved aside, never overwritten); it never decides anything.  Open it from your own machine through a port forward
(VS Code forwards the port) at ``http://localhost:<port>/_license_review/review_form.html``.

    python -m bench.lecturebench.review_server --root data/lectures/ocw_6006_s2020 --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import licensecheck as lc  # noqa: E402

ALLOWED = re.compile(r"^/(_license_review/.*|[A-Za-z0-9_.\-]+/lecture\.mp4)$")


def make_handler(root: Path):
    root = Path(root).resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _file(self):
            path = unquote(urlparse(self.path).path)
            if not ALLOWED.match(path) or ".." in path:
                return None
            f = (root / path.lstrip("/")).resolve()
            return f if f.is_file() and str(f).startswith(str(root)) else None

        def do_GET(self):
            f = self._file()
            if f is None:
                return self._send(404, b"not found")
            size = f.stat().st_size
            ctype = mimetypes.guess_type(str(f))[0] or "application/octet-stream"
            rng = self.headers.get("Range")
            start, end, code = 0, size - 1, 200
            if rng and (m := re.match(r"bytes=(\d*)-(\d*)", rng)):
                a, b = m.groups()
                start = int(a) if a else max(0, size - int(b))
                end = min(int(b), size - 1) if a and b else size - 1
                code = 206
            length = end - start + 1
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(f, "rb") as h:
                h.seek(start)
                left = length
                try:
                    while left > 0:
                        chunk = h.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        do_HEAD = do_GET

        def do_POST(self):
            if urlparse(self.path).path != "/save":
                return self._send(404, b"not found")
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                data = json.loads(body)
            except ValueError:
                return self._send(400, b'{"error": "not JSON"}', "application/json")
            with tempfile.TemporaryDirectory() as tmp:
                probe = Path(tmp) / "reviews.json"
                probe.write_bytes(body)
                (Path(tmp) / "_license_review").mkdir()
                packet = root / "_license_review" / "packet.json"
                if packet.exists():
                    (Path(tmp) / "_license_review" / "packet.json").write_bytes(packet.read_bytes())
                issues = lc.review_issues(probe)
            bad = {k: v for k, v in issues.items() if v}
            if bad or not isinstance(data, list) or not data:
                return self._send(422, json.dumps({"error": "incomplete", "issues": bad}).encode(), "application/json")
            target = root / "reviews.json"
            if target.exists():
                target.rename(root / f"reviews.json.bak-{int(time.time())}")
            target.write_bytes(body)
            self._send(200, json.dumps({"saved": str(target), "assets": [r["asset_id"] for r in data]}).encode(), "application/json")

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(a.root))
    print(f"serving on http://localhost:{a.port}/_license_review/review_form.html (loopback only)", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
