"""The M2 pilot harness: the caps, the Qdrant read-only rule, the audit, the preflight and the no-upstream rehearsal. Local fake upstreams only; no shared service is contacted."""

import json
import threading

import pytest
import requests

from bench import dev_bench as db
from bench import omni_pilot as pl
from bench.e2e_stubs import StubServer

pytestmark = pytest.mark.skipif(not (db.BENCH_DIR / "dev_cases.jsonl").is_file(), reason="DEV-UNIFIED-v2 not present")


def upstream(routes=None):
    seen = []

    def echo(body):
        seen.append(body)
        return 200, {"choices": [{"message": {"content": "ANSWER-TEXT"}}], "ok": True}

    r = routes or {("GET", "/health"): echo, ("POST", "/v1/chat/completions"): echo, ("POST", "/collections/c/points/search"): echo, ("GET", "/collections/c"): echo,
                   ("PUT", "/collections/c/points"): echo, ("POST", "/collections/c/points/delete"): echo, ("POST", "/collections/c/points/query"): echo}
    srv = StubServer(0, r).start()
    return srv, seen


def proxy(srv, cap, **kw):
    p = pl.PilotProxy("t", 0, ("127.0.0.1", srv.port), cap, **kw).start()
    return p, f"http://127.0.0.1:{p.port}"


def test_total_cap_counts_every_method_and_refuses_past_it_without_forwarding():
    srv, seen = upstream()
    p, url = proxy(srv, 3)
    try:
        codes = [requests.get(url + "/health").status_code, requests.post(url + "/v1/chat/completions", json={}).status_code, requests.get(url + "/health").status_code,
                 requests.post(url + "/v1/chat/completions", json={}).status_code, requests.get(url + "/health").status_code]
        assert codes == [200, 200, 200, 503, 503] and len(srv.requests) == 3 and p.breach.is_set() and p.refused == 2
    finally:
        p.stop(); srv.stop()


def test_the_cap_holds_under_concurrency():
    srv, seen = upstream()
    p, url = proxy(srv, 4)
    try:
        codes = []
        ts = [threading.Thread(target=lambda: codes.append(requests.post(url + "/v1/chat/completions", json={}).status_code)) for _ in range(16)]
        [t.start() for t in ts]; [t.join() for t in ts]
        assert codes.count(200) == 4 and codes.count(503) == 12 and len(srv.requests) == 4
    finally:
        p.stop(); srv.stop()


def test_a_read_only_proxy_forwards_reads_and_never_a_write():
    srv, seen = upstream()
    p, url = proxy(srv, 24, read_only=True)
    try:
        assert requests.get(url + "/collections/c").status_code == 200
        assert requests.post(url + "/collections/c/points/search", json={}).status_code == 200
        assert requests.post(url + "/collections/c/points/query", json={}).status_code == 200
        for resp in (requests.put(url + "/collections/c/points", json={}), requests.post(url + "/collections/c/points/delete", json={}), requests.delete(url + "/collections/c"),
                     requests.patch(url + "/collections/c", json={})):
            assert resp.status_code == 403
        paths = [(r["method"], r["path"]) for r in srv.requests]
        assert paths == [("GET", "/collections/c"), ("POST", "/collections/c/points/search"), ("POST", "/collections/c/points/query")], "only reads reached the service"
        assert p.write_refused == 4 and p.breach.is_set()
    finally:
        p.stop(); srv.stop()


def test_the_audit_records_what_reached_the_model_without_media_bytes():
    srv, seen = upstream()
    p, url = proxy(srv, 5, audit=True)
    body = {"model": "m", "max_tokens": 64, "messages": [{"role": "user", "content": [{"type": "text", "text": "What is on the page?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 5000}}]}]}
    try:
        requests.post(url + "/v1/chat/completions", json=body)
        a = p.audits[0]
        assert a["request"]["part_types"]["image_url"] == 1 and a["request"]["part_types"]["text"] == 1 and "What is on the page?" in a["request"]["prompt_text"]
        assert "AAAA" not in json.dumps(a), "media bytes are never stored"
        assert a["response_text"] == "ANSWER-TEXT" and a["status"] == 200 and a["request"]["max_tokens"] == 64
    finally:
        p.stop(); srv.stop()


def test_hard_caps_are_the_authorised_numbers_and_ports_are_clear_of_the_shared_services():
    assert pl.CAPS == {"embedding": 12, "reranker": 8, "qdrant": 24, "reasoner": 6, "minicpmo": 8}
    assert not (set(pl.PROXY_PORTS.values()) | {pl.APP_PORT}) & {8000, 8001, 8002, 8003, 8004, 6333, 6334}
    px = pl.make_proxies(live=False)
    assert px["qdrant"].read_only and px["reasoner"].audit and px["minicpmo"].audit and not px["embedding"].audit and all(p.upstream is None for p in px.values())
    live = pl.make_proxies(live=True)
    assert live["qdrant"].upstream == ("127.0.0.1", 6333) and live["minicpmo"].total_cap == 8


def test_preflight_validates_the_six_exact_cases_and_budget_fit():
    pre = pl.preflight_cases()
    assert pre["ok"], [c for c in pre["checks"] if not c["ok"]]
    assert [c["id"] for c in pre["cases"]] == list(pl.CASE_ORDER) and all(pre["planned_ceilings"][k] <= pl.CAPS[k] for k in pl.CAPS)
    assert [c["case_id"] for c in pre["cases"]][0] == "nfcorpus_PLAIN-2386"
    assert pre["media_roots"] and all("RAG_system" in r for r in pre["media_roots"])


def test_the_app_environment_is_closed_on_every_side(tmp_path):
    env = pl.app_env("secret-key", [tmp_path], tmp_path)
    assert env["MMR_OUTBOUND_ALLOW_PORTS"] == ",".join(str(p) for p in pl.PROXY_PORTS.values()) and env["CUDA_VISIBLE_DEVICES"] == "" and env["MMR_ASR_BACKEND"] == "minicpm"
    for k in ("EMBEDDING_SERVICE_URL", "RERANKER_SERVICE_URL", "GENERATION_SERVICE_URL", "MMR_MINICPMO_BASE_URL", "QDRANT_URL"):
        assert any(f":{p}" in env[k] for p in pl.PROXY_PORTS.values()) and not any(f":{p}" in env[k] for p in (8001, 8002, 8003, 8004, 6333))
    assert env["MMR_OMNI_REQUIRE_AUTH"] == "1" and env["MMR_API_KEYS"] == "secret-key" and env["MMR_LECTURE_ENABLED"] == "0" and env["HF_HUB_OFFLINE"] == "1"
    assert "secret-key" not in (tmp_path / "isolated.env").read_text()


def test_the_outbound_guard_refuses_every_real_service_port_under_the_pilot_environment(tmp_path):
    audit = pl.bypass_audit(pl.app_env("k", [tmp_path], tmp_path))
    assert audit["ok"], audit
    assert set(audit["real_ports_refused"].values()) == {"refused by guard"} and audit["allowed_ports"] == sorted(pl.PROXY_PORTS.values())


def test_rehearsal_runs_the_whole_harness_with_no_upstream(tmp_path):
    rc = pl.run(tmp_path, live=False, authorized_by="rehearsal")
    t = json.loads((tmp_path / "pilot_traces.json").read_text())
    assert rc == 0 and t["live"] is False and all(v == 0 for v in t["totals_used"].values()), "no upstream: nothing was forwarded or counted as used"
    assert [x["matrix_id"] for x in t["traces"]] == list(pl.CASE_ORDER) and all(s["matches_contract"] for s in t["stage0"])
    for x in t["traces"]:
        for field in ("case_id", "query", "attached", "route", "candidates", "selected_ids", "delivered_ids", "reader_calls", "answer_raw_model_output", "answer_returned", "citations", "scoring", "timings_ms", "service_calls", "gold"):
            assert field in x
    assert t["bypass_audit"]["ok"] and t["app_log_guard_refusals"] == 0
    s0 = json.loads((tmp_path / "stage0.json").read_text())
    assert all(v == 0 for v in s0["backend_calls_during_stage0"].values()), "Stage 0 makes no backend call"
    assert "isolated.env" in {p.name for p in tmp_path.iterdir()} and "secret" not in (tmp_path / "omni_app.log").read_text().lower()
