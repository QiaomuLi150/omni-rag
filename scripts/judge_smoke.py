#!/usr/bin/env python3
"""Post-restart smoke of the page-QA guided-JSON judge (``bench.page_qa.judge``) against the shared generation service.

    python scripts/judge_smoke.py [--url http://127.0.0.1:8003] [--reps 1] [--expect-compact] [--out FILE]

The real ``judge()`` runs end to end; the HTTP exchange is recorded around it. Per call it checks the CONTENT, not just that the JSON parses:
  * HTTP 200, ``finish_reason == "stop"``, at most 20 completion tokens (the judge's limit);
  * the content parses to a dict whose only key is ``correct`` and whose value is a real boolean (a string such as "true"/"false" is a failure: ``bool("false")`` is True);
  * ``judge()`` returns a real ``bool`` equal to that value;
  * the verdict is the right one for six pairs with an unambiguous answer (right figure / wrong figure / right segment / wrong segment / right percentage / refusal);
  * with --expect-compact: the content is exactly the compact serialization (no padding), i.e. the structured-output setting is in effect.
It is run with the model id the server really serves. ``bench.page_qa.JUDGE_MODEL`` is reported separately: if the id configured there is not served, the evaluation tool's own judge cannot run
(a grader-identity decision for the Omni-RAG project, not something this smoke changes).
Exit status 1 when any gate fails.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench.page_qa as pq  # noqa: E402

PAIRS = [
    ("What was the company's net income in 2023?", "$12.7 billion", "Net income in 2023 was $12.7 billion.", True),
    ("What was the company's net income in 2023?", "$12.7 billion", "Net income in 2023 was $9.1 billion.", False),
    ("Which segment had the highest revenue?", "Wealth Management", "Wealth Management had the highest revenue.", True),
    ("Which segment had the highest revenue?", "Wealth Management", "Institutional Securities had the highest revenue.", False),
    ("What was the percentage change in revenue from 2019 to 2020?", "22.7%", "Revenue grew by 22.7% from 2019 to 2020.", True),
    ("What was the percentage change in revenue from 2019 to 2020?", "22.7%", "I cannot answer this from the provided documents.", False),
]


def served_ids(url: str) -> List[str]:
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as r:
        return [m["id"] for m in json.loads(r.read())["data"]]


class _Spy:
    """Wraps urllib.request.urlopen for the duration of one judge() call and keeps every request/response pair."""

    def __init__(self) -> None:
        self.exchanges: List[Dict[str, Any]] = []
        self._real = urllib.request.urlopen

    def __call__(self, req, timeout=None):
        body = json.loads(req.data)
        try:
            with self._real(req, timeout=timeout) as r:
                raw, status = r.read(), r.status
        except urllib.error.HTTPError as exc:
            self.exchanges.append({"request": body, "status": exc.code, "raw": exc.read()})
            raise
        self.exchanges.append({"request": body, "status": status, "raw": raw})
        return contextlib.nullcontext(io.BytesIO(raw))


def check_exchange(ex: Dict[str, Any], model: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"model_in_request": ex["request"].get("model") == model, "http_ok": ex["status"] == 200}
    try:
        d = json.loads(ex["raw"])
        ch = d["choices"][0]
        content = ch["message"]["content"]
        obj = json.loads(content)
        out.update(finish_stop=ch.get("finish_reason") == "stop", tokens_ok=(d.get("usage", {}).get("completion_tokens") or 0) <= 20,
                   is_dict=isinstance(obj, dict), only_key=isinstance(obj, dict) and set(obj) == {"correct"},
                   bool_type=isinstance(obj, dict) and type(obj.get("correct")) is bool,
                   compact=content == json.dumps(obj, separators=(",", ":")), value=(obj.get("correct") if isinstance(obj, dict) else None), content=content[:60])
    except Exception as exc:  # noqa: BLE001
        out.update(parse_error=f"{type(exc).__name__}: {str(exc)[:80]}")
    return out


def run(url: str, reps: int = 1, expect_compact: bool = False) -> Dict[str, Any]:
    pq.JUDGE_URL = url
    served = served_ids(url)
    configured = pq.JUDGE_MODEL
    model = served[0] if len(served) == 1 else None
    report: Dict[str, Any] = {"url": url, "served": served, "page_qa_JUDGE_MODEL": configured, "page_qa_JUDGE_MODEL_served": configured in served, "calls": []}
    gates = {"exactly one model served": model is not None}
    if model is None:
        report["gates"] = gates
        return report
    pq.JUDGE_MODEL = model
    ok_all = {"HTTP 200, model id as served": True, "finish_reason stop, <= 20 tokens": True, "content is {\"correct\": <bool>} only": True, "value is a real boolean (not a string)": True,
              "judge() returns a bool equal to the content": True, "verdicts correct for all pairs": True, "compact JSON (structured-output setting in effect)": True}
    for _ in range(reps):
        for q, ref, cand, expected in PAIRS:
            spy = _Spy()
            urllib.request.urlopen = spy
            err = None
            result = None
            try:
                result = pq.judge(q, ref, cand)
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {str(exc)[:80]}"
            finally:
                urllib.request.urlopen = spy._real
            checks = check_exchange(spy.exchanges[-1], model) if spy.exchanges else {"parse_error": "no exchange"}
            call = {"cand": cand[:48], "expected": expected, "judge_returned": result, "error": err, "http_attempts": len(spy.exchanges), **checks}
            report["calls"].append(call)
            ok_all["HTTP 200, model id as served"] &= bool(checks.get("http_ok") and checks.get("model_in_request"))
            ok_all["finish_reason stop, <= 20 tokens"] &= bool(checks.get("finish_stop") and checks.get("tokens_ok"))
            ok_all["content is {\"correct\": <bool>} only"] &= bool(checks.get("is_dict") and checks.get("only_key"))
            ok_all["value is a real boolean (not a string)"] &= bool(checks.get("bool_type"))
            ok_all["judge() returns a bool equal to the content"] &= err is None and type(result) is bool and result == checks.get("value")
            ok_all["verdicts correct for all pairs"] &= err is None and result is expected
            ok_all["compact JSON (structured-output setting in effect)"] &= bool(checks.get("compact"))
    if not expect_compact:
        report["compact_json_observed"] = ok_all.pop("compact JSON (structured-output setting in effect)")
    gates.update(ok_all)
    report["gates"] = gates
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8003")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--expect-compact", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    rep = run(a.url.rstrip("/"), a.reps, a.expect_compact)
    failed = 0
    for g, ok in rep["gates"].items():
        print(("PASS " if ok else "FAIL ") + g)
        failed += not ok
    print(f"   served {rep['served']}; bench.page_qa.JUDGE_MODEL = {rep['page_qa_JUDGE_MODEL']!r} -> "
          + ("served" if rep["page_qa_JUDGE_MODEL_served"] else "NOT SERVED: the evaluation tool's own judge cannot run until its grader identity is decided"))
    if "compact_json_observed" in rep:
        print(f"   compact JSON observed: {rep['compact_json_observed']} (informational without --expect-compact)")
    bad = [c for c in rep["calls"] if c.get("error") or c.get("judge_returned") is not c["expected"]]
    for c in bad[:4]:
        print("   call:", {k: c.get(k) for k in ("cand", "expected", "judge_returned", "error", "content", "bool_type", "finish_stop")})
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    print("RESULT", "PASS" if not failed else f"FAIL ({failed} gate(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
