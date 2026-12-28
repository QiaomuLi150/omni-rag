"""Check a running demonstration container: the page is up, one question is answered with a citation, one is declined.

    docker compose exec demo python deploy/standins/smoke_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

API = "http://127.0.0.1:8005"
KEY = os.environ["MMR_PROTOTYPE_API_KEY"]


def _call(path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Prototype-API-Key": KEY})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main() -> int:
    urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=10).read()
    scopes = [c["scope"] for c in _call("/prototype/corpora")["corpora"] if "demo_handbook" in c["scope"]]
    if not scopes:
        print("FAIL: the sample handbook was not indexed")
        return 1
    answered = _call("/v1/search", {"query": "Where are forklifts charged?", "corpus_scope": scopes[-1]})
    declined = _call("/v1/search", {"query": "What is the CEO's salary?", "corpus_scope": scopes[-1]})
    checks = {
        "answered with a citation": answered.get("outcome") == "ANSWERED_SUPPORTED" and bool(answered.get("citations"))
        and "bay 4" in answered.get("answer", ""),
        "declined without a citation": bool(declined.get("abstained")) and not declined.get("citations"),
    }
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
