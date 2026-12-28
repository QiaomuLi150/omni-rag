"""Index the sample handbook through the prototype API, so the demonstration page opens with a corpus to ask."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("SEARCH_API_BASE_URL", "http://127.0.0.1:8005").rstrip("/")
KEY = os.environ["MMR_PROTOTYPE_API_KEY"]
SAMPLE = Path(__file__).resolve().parent / "sample"


def _call(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"{API}{path}", data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json", "X-Prototype-API-Key": KEY})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def main() -> int:
    for _ in range(120):
        try:
            _call("/prototype/corpora")
            break
        except (urllib.error.URLError, ConnectionError, OSError):
            time.sleep(1)
    else:
        print("prototype API did not start", file=sys.stderr)
        return 1
    files = [{"filename": path.name, "content_base64": base64.b64encode(path.read_bytes()).decode("ascii")}
             for path in sorted(SAMPLE.glob("*.md"))]
    result = _call("/prototype/corpora", {"name": "demo_handbook", "kind": "text",
                                          "description": "Sample site handbook (stand-in models)", "files": files})
    print(f"indexed {result.get('documents')} sample documents as {result.get('scope')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
