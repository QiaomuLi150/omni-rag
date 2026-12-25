"""The judge smoke must catch what 'valid JSON' alone would miss: a string instead of a bool, an extra key, padding, a wrong verdict, truncation, an unserved model id."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import judge_smoke  # noqa: E402

VERDICT = {"Net income in 2023 was $12.7 billion.": True, "Net income in 2023 was $9.1 billion.": False, "Wealth Management had the highest revenue.": True,
           "Institutional Securities had the highest revenue.": False, "Revenue grew by 22.7% from 2019 to 2020.": True, "I cannot answer this from the provided documents.": False}


def server(mode: str):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "Qwen/Qwen3.5-9B"}]}).encode())

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            cand = next((c for c in VERDICT if c in body["messages"][0]["content"]), "")
            value = VERDICT.get(cand, False)
            if mode == "wrong_verdict":
                value = not value
            content = {"compact": json.dumps({"correct": value}, separators=(",", ":")), "padded": json.dumps({"correct": value}), "string": '{"correct":"%s"}' % str(value).lower(),
                       "extra_key": json.dumps({"correct": value, "why": "x"}, separators=(",", ":")), "wrong_verdict": json.dumps({"correct": value}, separators=(",", ":")),
                       "truncated": '{"correct":' + " " * 40}[mode]
            if body["model"] != "Qwen/Qwen3.5-9B":
                self.send_response(404); self.end_headers(); self.wfile.write(b'{"error":"model does not exist"}'); return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "length" if mode == "truncated" else "stop"}],
                                         "usage": {"completion_tokens": 20 if mode == "truncated" else 6}}).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def gates(mode, expect_compact=False):
    srv, url = server(mode)
    try:
        rep = judge_smoke.run(url, 1, expect_compact)
    finally:
        srv.shutdown()
    return rep["gates"], rep


def test_a_compact_correct_judge_passes_every_gate():
    g, rep = gates("compact", expect_compact=True)
    assert all(g.values()), g
    assert rep["page_qa_JUDGE_MODEL_served"] is False      # bench.page_qa still names the retired Qwen3-VL id: reported, not hidden


def test_padding_fails_only_the_compact_gate_and_only_when_expected():
    g, rep = gates("padded", expect_compact=False)
    assert all(g.values()) and rep["compact_json_observed"] is False
    g, _ = gates("padded", expect_compact=True)
    assert not g["compact JSON (structured-output setting in effect)"] and sum(not v for v in g.values()) == 1


@pytest.mark.parametrize("mode,failed_gate", [
    ("string", "value is a real boolean (not a string)"),
    ("extra_key", "content is {\"correct\": <bool>} only"),
    ("wrong_verdict", "verdicts correct for all pairs"),
    ("truncated", "finish_reason stop, <= 20 tokens"),
])
def test_valid_json_is_not_enough(mode, failed_gate):
    g, _ = gates(mode)
    assert not g[failed_gate], g
