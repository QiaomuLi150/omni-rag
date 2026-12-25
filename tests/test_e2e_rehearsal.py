"""Phase 0 of the end-to-end validation: the REAL isolated gateway process (real HTTP parsing and routing, the real isolated lecture index, the real pipeline) behind the bounded proxies, against local FAKE
model servers.  No shared service and no GPU: the gateway may connect only to the proxy ports (outbound guard) and the proxies only to the fakes.  Opt-in (about 3 minutes):

    E2E_REHEARSAL=1 python -m pytest tests/test_e2e_rehearsal.py -q
"""

import json
import os
import threading
import time
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/lectures/ocw_6006_s2020"
pytestmark = [pytest.mark.skipif(os.environ.get("E2E_REHEARSAL") != "1", reason="opt-in: starts a gateway process and local fake servers (set E2E_REHEARSAL=1)"),
              pytest.mark.skipif(not (CORPUS / "_e2e_inputs/fixtures.json").exists(), reason="run bench.e2e_prepare_inputs first (local L15 corpus)")]

from bench import e2e_smoke as sm  # noqa: E402

PORT = int(os.environ.get("E2E_REHEARSAL_PORT", "9010"))              # three consecutive loopback ports; the host is shared, so a port may be taken by someone else


@pytest.fixture(scope="module")
def fakes():
    stubs, ports = sm.start_fakes()
    yield stubs, ports
    for s in stubs.values():
        s.stop()


def test_all_four_phases_run_clean_with_exact_call_counts(fakes, tmp_path):
    stubs, ports = fakes
    expected = {"A": (6, 6, 0), "B": (2, 3, 0), "C": (1, 1, 7), "D": (8, 10, 3)}          # observed, deterministic: :8001 / :8003 / :8004 POSTs
    for ph, (e, r, m) in expected.items():
        rep = sm.run_phase(ph, tmp_path, True, PORT, ports)
        sm.write_report(rep, tmp_path)
        assert rep["clean"], rep["stop_reasons"]
        att = {n: p["attempts"].get("POST", 0) for n, p in rep["proxies"].items()}
        assert (att["embedding"], att["reasoner"], att["minicpmo"]) == (e, r, m), (ph, att)
        assert att["reranker"] == 0 and rep["proxies"]["qdrant"]["forwarded"] == 0, "the reranker and the shared Qdrant are never contacted"
        assert all(p["refused_over_cap"] == 0 for p in rep["proxies"].values())
        by = {q["case"]: q for q in rep["requests"]}
        for c in ("T1", "T2", "T3", "T4"):
            if c in by:
                assert by[c]["outcome"] == "ANSWERED_CITED" and by[c]["citations"] and by[c]["exclusion_check"]["checked_items"] > 0 and by[c]["temp_files"]["removed"]
        for c in ("T5", "T6"):
            if c in by:
                assert by[c]["outcome"] == "ABSTAINED_NO_EVIDENCE"
    # phase B: the user image changed what was retrieved and reached the reader
    repB = json.loads((tmp_path / "E2E_B.json").read_text())
    i1 = {q["case"]: q for q in repB["requests"]}["I1"]
    assert i1["evidence"]["user_image"]["used_in_retrieval_vector"] and any(c["op"] == "embed_multimodal" for c in i1["calls"])
    assert any(f.endswith("001699698") for f in i1["evidence"]["frames_sent"]) or any("1598" in m or "1649" in m for m in i1["evidence"]["moments"])
    # phase C: native audio-video on the lecture, inside the approved windows and clear of the audience interval; attachments routed to MiniCPM-o
    repC = json.loads((tmp_path / "E2E_C.json").read_text())
    byc = {q["case"]: q for q in repC["requests"]}
    assert byc["M1"]["route"] == "MINICPM_AUDIO" and byc["M2"]["route"] == "MINICPM_AV"
    m3 = byc["M3"]
    assert m3["route"]["reader"] == "native_av" and m3["av"]["segments"]
    for a, b in m3["av"]["segments"]:
        assert (875 <= a and b <= 942) or (946 <= a and b <= 1000), "inside an approved window"
        assert not (a < 945.12 and b > 942.45), "clear of the protected audience interval"
    # phase D: faults and invalid inputs
    repD = json.loads((tmp_path / "E2E_D.json").read_text())
    byd = {q["case"]: q for q in repD["requests"]}
    assert byd["F1"]["http_status"] == 200 and byd["F1"]["fallbacks"] and any("native audio-video failed" in f for f in byd["F1"]["failures"]) and byd["F1"]["outcome"].startswith("ANSWERED")
    assert byd["F2"]["http_status"] == 503 and byd["F2"]["error_code"] == "DEPENDENCY_UNAVAILABLE" and byd["F2"]["details"]["failures"], "an unrecovered reader failure is a typed 503, not a 200"
    assert byd["M3"]["route"]["reader"] == "native_av" and byd["M3"]["outcome"] == "ANSWERED_CITED", "an injected fault elsewhere did not disturb the concurrent AV request"
    assert byd["X1"]["http_status"] == 422 and byd["X2"]["error_code"] == "UNSUPPORTED_MEDIA" and byd["X3"]["outcome"] == "FAILED" and byd["X3"]["http_status"] == 200
    assert all(byd[c]["outcome"] == "ANSWERED_CITED" for c in ("T1", "T2", "T4")) and byd["T5"]["outcome"] == "ABSTAINED_NO_EVIDENCE"
    assert repD["proxies"]["embedding"]["max_inflight"] >= 1 and repD["proxies"]["minicpmo"]["max_inflight"] in (1, 2)


def test_the_gateways_admission_bound_and_deadline_apply_to_the_lecture_route(fakes, tmp_path):
    stubs, ports = fakes
    caps = {"embedding": {"POST": 30}, "reasoner": {"POST": 30}, "minicpmo": {"POST": 10}}
    stack = sm.Stack("A", tmp_path, True, PORT + 1, extra_env={"MAX_ACTIVE_REQUESTS": "1", "MAX_QUEUED_REQUESTS": "1"}, upstream_ports=ports, caps=caps)
    stack.start()
    base = f"http://127.0.0.1:{PORT + 1}"
    try:
        slow = {"query": sm.Q["T1"] + " SLOWTEST"}                                                  # the fake reasoner takes 3 s
        out = []
        ts = [threading.Thread(target=lambda: out.append(requests.post(base + "/v1/lecture/ask", json=slow, timeout=60).status_code)) for _ in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert sorted(out) == [200, 200, 429], out                                                  # 1 active + 1 queued, the third refused
        t0 = time.time()
        r = requests.post(base + "/v1/lecture/ask", json=slow, headers={"X-Request-Timeout": "1"}, timeout=30)
        assert r.status_code == 504 and r.json()["error_code"] == "REQUEST_DEADLINE_EXCEEDED" and time.time() - t0 < 2.5
        r2 = requests.post(base + "/v1/lecture/ask", json={"query": sm.Q["T1"]}, timeout=30)          # the slot is still charged until the slow worker ends, then this one runs
        assert r2.status_code == 200 and r2.json()["outcome"] == "ANSWERED_CITED"
    finally:
        stack.stop()
    assert not any(p.breach.is_set() for p in stack.proxies.values())


def test_concurrent_lecture_audio_video_requests_over_http_are_isolated(fakes, tmp_path):
    stubs, ports = fakes
    caps = {"embedding": {"POST": 10}, "reasoner": {"POST": 10}, "minicpmo": {"POST": 10}}
    stack = sm.Stack("C", tmp_path, True, PORT + 2, extra_env={"MMR_LECTURE_TMP": str(tmp_path / "work")}, upstream_ports=ports, caps=caps)
    stack.start()
    base = f"http://127.0.0.1:{PORT + 2}"
    try:
        res = []
        ts = [threading.Thread(target=lambda: res.append(requests.post(base + "/v1/lecture/ask", json={"query": sm.Q["M3"]}, timeout=120).json())) for _ in range(3)]
        [t.start() for t in ts]
        seen = set()
        t0 = time.time()
        while any(t.is_alive() for t in ts) and time.time() - t0 < 120:
            seen |= {p.name for p in (tmp_path / "work").glob("lec_*")}
            time.sleep(0.05)
        [t.join() for t in ts]
        assert len(res) == 3 and all(r["outcome"] == "ANSWERED_CITED" and r["route"]["reader"] == "native_av" for r in res)
        assert len(seen) >= 2 and not list((tmp_path / "work").glob("lec_*")) and all(r["temp_files"]["removed"] for r in res)
        assert stack.proxies["minicpmo"].snapshot()["max_inflight"] >= 1 and stack.proxies["minicpmo"].attempts["POST"] == 3
    finally:
        stack.stop()
