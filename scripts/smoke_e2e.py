#!/usr/bin/env python3
"""End-to-end smoke of a running gateway (``api.main``).

    python scripts/smoke_e2e.py                                        # health only: no model request
    python scripts/smoke_e2e.py --corpus handbook --query "..."        # + retrieval: embedding and reranker
    python scripts/smoke_e2e.py --corpus handbook --query "..." --answer   # + one answer from a reader

It checks that the pieces are wired together and that the reply keeps its
contract.  It does not judge whether an answer is right.  An API key is read
from the variable named by ``--api-key-env`` (default SEARCH_API_KEY).
Exit status 0 when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

OUTCOME_CLASSES = {"ANSWERED", "INSUFFICIENT_EVIDENCE", "MODEL_ABSTAINED", "ANSWER_WITHHELD",
                   "DEPENDENCY_FAILURE", "REQUEST_FAILED"}


def call(url: str, key: Optional[str], body: Optional[Dict[str, Any]] = None, timeout: float = 90.0) -> Tuple[int, Dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    request = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            status, raw = reply.status, reply.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except OSError as exc:
        return 0, {"error": str(exc)}
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, {"error": raw[:200].decode("utf-8", "replace")}


def reply_checks(status: int, reply: Dict[str, Any], answered_required: bool) -> List[Tuple[str, bool]]:
    checks = [("HTTP 200", status == 200)]
    if status != 200:
        return checks
    kind = reply.get("outcome_class")
    checks += [
        ("outcome_class is a known value", kind in OUTCOME_CLASSES),
        ("no dependency failure", kind not in ("DEPENDENCY_FAILURE", "REQUEST_FAILED")),
        ("degraded agrees with degradations", bool(reply.get("degraded")) == bool(reply.get("degradations"))),
    ]
    if answered_required:
        checks += [("answered", kind == "ANSWERED"), ("has at least one citation", bool(reply.get("citations")))]
    return checks


def run(base: str, key: Optional[str], corpus: Optional[str], query: Optional[str], answer: bool) -> List[Tuple[str, bool, str]]:
    results: List[Tuple[str, bool, str]] = []
    status, body = call(f"{base}/health/live", key, timeout=10)
    results.append(("gateway is alive", status == 200, f"HTTP {status}"))
    if status != 200:
        return results
    status, body = call(f"{base}/health/ready", key, timeout=30)
    down = [name for name, dep in (body.get("dependencies") or {}).items() if not dep.get("ready")]
    results.append(("critical dependencies are ready", status == 200,
                    f"{body.get('status')}; not ready: {', '.join(down) or 'none'}"))
    if not corpus:
        return results
    request = {"query": query, "corpus_scope": corpus, "request_options": {"include_evidence": True}}
    status, body = call(f"{base}/v1/search", key, {**request, "retrieval_only": True})
    detail = f"HTTP {status} {body.get('outcome_class') or body.get('error')}"
    results += [(f"retrieval: {name}", ok, detail) for name, ok in reply_checks(status, body, False)]
    if status == 200:
        results.append(("retrieval: returns evidence", bool(body.get("evidence")), f"{len(body.get('evidence') or [])} item(s)"))
    if answer:
        status, body = call(f"{base}/v1/search", key, request)
        detail = f"HTTP {status} {body.get('outcome_class') or body.get('error')} {','.join(body.get('degradations') or [])}"
        results += [(f"answer: {name}", ok, detail) for name, ok in reply_checks(status, body, True)]
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key-env", default="SEARCH_API_KEY")
    ap.add_argument("--corpus")
    ap.add_argument("--query")
    ap.add_argument("--answer", action="store_true", help="also ask one question (uses the reader)")
    a = ap.parse_args()
    if bool(a.corpus) != bool(a.query):
        ap.error("--corpus and --query go together")
    if a.answer and not a.corpus:
        ap.error("--answer needs --corpus and --query")
    results = run(a.base_url.rstrip("/"), os.environ.get(a.api_key_env), a.corpus, a.query, a.answer)
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({detail})")
    failed = sum(not ok for _, ok, _ in results)
    print("RESULT", "PASS" if not failed else f"FAIL ({failed} check(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
