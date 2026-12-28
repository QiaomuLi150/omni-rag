"""The CPU demonstration's stand-in models answer only from delivered evidence."""

import importlib.util
import json
import urllib.request
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "deploy" / "standins" / "server.py"
_spec = importlib.util.spec_from_file_location("standin_server", _PATH)
standins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(standins)

PROMPT = (
    "<EVIDENCE>\ncitation_id: [E1]\ncontent:\nForklifts are charged in bay 4.\nThe first aid box is by the stairs.\n</EVIDENCE>\n"
    "<EVIDENCE>\ncitation_id: [E2]\ncontent:\nPump P-7 is serviced every 90 days by the site team.\n</EVIDENCE>\n"
    "User Question: {question}"
)


def test_quotes_the_best_matching_delivered_sentence_with_its_label():
    assert standins.answer(PROMPT.format(question="How often is pump P-7 serviced?")) == (
        "Pump P-7 is serviced every 90 days by the site team. [E2]"
    )


def test_declines_when_no_delivered_sentence_matches():
    assert standins.answer(PROMPT.format(question="Who won the 1998 World Cup?")) == standins.DECLINE


def test_declines_with_no_evidence():
    assert standins.answer("User Question: Where are forklifts charged?") == standins.DECLINE


def test_vectors_are_unit_length_and_model_sized():
    v = standins.vector(standins.words("pump service interval"))
    assert len(v) == standins.DIM == 2048
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9


def test_http_routes_answer_like_the_real_services():
    (server,) = standins.serve("127.0.0.1", [0])
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path, body):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(request, timeout=5).read())

    try:
        embedded = post("/v1/embeddings", {"model": "m", "input": ["pump", "forklift"]})
        assert [len(item["embedding"]) for item in embedded["data"]] == [2048, 2048]
        ranked = post("/v2/rerank", {"model": "m", "query": "pump service", "documents": ["pump service", "forklift"]})
        scores = [r["relevance_score"] for r in ranked["results"]]
        assert scores[0] > scores[1]
        chat = post("/v1/chat/completions", {"model": "m", "messages": [
            {"role": "user", "content": PROMPT.format(question="Where are forklifts charged?")}]})
        assert chat["choices"][0]["message"]["content"] == "Forklifts are charged in bay 4. [E1]"
    finally:
        server.shutdown()
