"""M2-D harness: selection, eligibility, label coverage, planned use, canary gate, budget trim, diagnostics, and the no-upstream rehearsal. CPU only; no shared service is contacted."""

import json
from collections import Counter

import pytest

from bench import dev_bench as db
from research.experiments import omni_m2d as m2d
from bench import omni_smoke as sm

pytestmark = pytest.mark.skipif(not (db.BENCH_DIR / "dev_cases.jsonl").is_file(), reason="DEV-UNIFIED-v2 not present")


def test_caps_are_the_authorised_numbers_and_minicpmo_is_zero():
    assert m2d.CAPS_M2D == {"embedding": 24, "reranker": 36, "qdrant": 60, "reasoner": 16, "minicpmo": 0}
    assert sum(n for _, n in m2d.PLAN) == 12 and len(m2d.RUN_ORDER) == 12 and m2d.N_CANARIES == 2
    px = m2d.pl.make_proxies(live=True, caps=m2d.CAPS_M2D)
    assert px["minicpmo"].upstream is None and px["qdrant"].read_only and px["reasoner"].total_cap == 16


def test_preflight_passes_and_planned_use_fits_the_caps():
    pre = m2d.preflight()
    assert pre["ok"], [c for c in pre["checks"] if not c["ok"]]
    assert all(pre["ceiling_use"][k] <= m2d.CAPS_M2D[k] for k in m2d.CAPS_M2D) and pre["expected_use"]["reasoner"] == 12
    assert {ds: v["answer_labels"] for ds, v in pre["label_coverage"].items()} == {"FiQA": False, "SciFact": False, "NFCorpus": False, "ViDoRe": True}


def test_every_selected_case_is_dev_has_relevance_gold_and_a_request_with_no_evidence_or_label():
    reservation = json.loads((db.BENCH_DIR / "final_eval_reservation_manifest.json").read_text())
    for ds, cs in m2d.pools().items():
        assert len(cs) == dict(m2d.PLAN)[ds] + m2d.SPARES
        for c in cs:
            req = m2d.request_for(c)
            assert set(req) == {"query", "corpus_scope", "request_options"} and "retrieval_only" not in req and not sm.leak_check(c, req)["errors"]
            assert c["relevant_corpus_ids"] and c["case_id"] not in reservation.get("reserved_case_ids", []) and c["prior_exposure"]


def test_the_vidore_answer_labels_come_from_the_source_dataset_and_never_appear_in_a_request():
    for c in m2d.pools()["ViDoRe"]:
        ref = m2d.vidore_ref(c)
        assert ref["answer"] and ref["language"] == "english" and set(ref["query_types"]) & {"numerical", "boolean"}
        assert ref["answer"][:40] not in json.dumps(m2d.request_for(c))


def test_text_datasets_have_no_answer_check_and_the_blocker_is_stated():
    c = m2d.pools()["FiQA"][0]
    tr_ac = None
    from research.experiments.omni_m2d import build_trace

    class D(dict):
        pass
    delta = {k: {"calls": 0, "audit": [], "by_outcome": {}, "paths": []} for k in m2d.CAPS_M2D}
    tr = build_trace(1, c, {"n_gold": 1, "found": 1, "missing": []}, m2d.request_for(c), 502, {"error_code": "X"}, 5.0, delta, {})
    assert tr["answer_check"]["label_available"] is False and "none is created" in tr["answer_check"]["note"] and tr["diagnosis"]["first_problem"] == "runtime"


def test_vidore_checks_are_partial_deterministic_and_not_a_correctness_score():
    c = next(x for x in m2d.pools()["ViDoRe"] if "boolean" in m2d.vidore_ref(x)["query_types"]) if any("boolean" in m2d.vidore_ref(x)["query_types"] for x in m2d.pools()["ViDoRe"]) else m2d.pools()["ViDoRe"][0]
    ref = m2d.vidore_ref(c)
    out = m2d.vidore_answer_check(c, "Yes. " + ref["answer"] + " [vidore_1]")
    assert out["label_available"] and "semantic correctness is a separate reviewer assessment" in out["note"]
    if "reference_numbers_found" in out:
        assert out["reference_numbers_found"] == 1.0
    assert m2d.vidore_answer_check(c, "I do not know.")["reference_numbers_found"] == 0.0 if "reference_numbers_found" in out else True


def test_support_check_finds_numbers_and_terms_absent_from_the_delivered_evidence_only_lexically():
    ev = [{"candidate_id": "pg1", "text": "Net income was $12,682 million in 2024 and repurchases were $2.5 billion."}, {"candidate_id": "pg2", "text": "Unrelated page about weather."}]
    ans = "Net income was $12.682 billion [pg1]. Dividends were 4,000 million [pg1]. Repurchases reached $2.5 billion [pg2]."
    r = m2d.support_check(ans, ev, ["pg1", "pg2"])
    s0, s1, s2 = r["sentences"]
    assert s0["numbers_not_in_cited_evidence"] == ["12.682"], "a unit change is a paraphrase the lexical check cannot follow: reported, not judged"
    assert s1["numbers_not_in_any_delivered_evidence"] == ["4000"] and s2["numbers_not_in_cited_evidence"] == ["2.5"], "pg2 is cited but the number is in pg1"
    assert r["sentences_with_number_absent_from_all_delivered_evidence"] == 2 and "does NOT establish" in m2d.support_check.__doc__
    assert m2d.support_check(None, ev, None) == {"available": False}


def tr_ok(**kw):
    base = {"ok": True, "retrieval": {"performed": True}, "candidates": [{"candidate_id": "a"}], "selected_ids": ["a"], "delivered_ids": ["a"], "outcome_class": "answered", "answer_returned": "x [a]",
            "recorder": {"events": [], "unattributed_calls": 0, "upstream_errors": [], "ids_named_in_reader_inputs": ["a"]}}
    base.update(kw)
    return base


GOOD = {"embedding": 1, "reranker": 1, "qdrant": 3, "reasoner": 1, "minicpmo": 0}


def test_the_canary_gate_passes_a_complete_trace_and_names_each_critical_problem():
    assert m2d.canary_problems(tr_ok(), GOOD) == []
    assert m2d.canary_problems(tr_ok(retrieval={"performed": False}), GOOD) == ["no retrieval was observed"]
    assert "no reranker call was made" in m2d.canary_problems(tr_ok(), {**GOOD, "reranker": 0})
    assert "MiniCPM-o was contacted although its cap is 0" in m2d.canary_problems(tr_ok(), {**GOOD, "minicpmo": 1})
    assert "no evidence reported as delivered to the reader" in m2d.canary_problems(tr_ok(delivered_ids=[]), GOOD)
    assert "delivered ids are not a subset of the selected ids" in m2d.canary_problems(tr_ok(delivered_ids=["b"]), GOOD)
    assert "a delivered id is not named in the reader's prompt" in m2d.canary_problems(tr_ok(recorder={"events": [], "unattributed_calls": 0, "upstream_errors": [], "ids_named_in_reader_inputs": []}), GOOD)
    assert "a corpus media file was dropped outside the media roots" in m2d.canary_problems(tr_ok(recorder={"events": [{"kind": "media_dropped_outside_roots"}], "unattributed_calls": 0, "upstream_errors": [],
                                                                                                        "ids_named_in_reader_inputs": ["a"]}), GOOD)
    assert m2d.canary_problems({"ok": False, "http_status": 502, "error": {"error_code": "BACKEND_REPORTED_FAILURE"}}, GOOD)[0].startswith("request failed")
    abst = tr_ok(outcome_class="abstained", delivered_ids=[], answer_returned=None)
    assert m2d.canary_problems(abst, {**GOOD, "reasoner": 0}) == [], "a floor abstention is an outcome, not an infrastructure problem"


def test_budget_trim_keeps_only_requests_that_fit_the_remaining_caps_at_the_canaries_measured_use():
    per = {"text": {"embedding": 1, "reranker": 1, "qdrant": 3, "reasoner": 1, "minicpmo": 0}, "visual": {"embedding": 1, "reranker": 2, "qdrant": 3, "reasoner": 2, "minicpmo": 0}}
    left = {"embedding": 22, "reranker": 33, "qdrant": 50, "reasoner": 12, "minicpmo": 0}
    order = ["SciFact", "ViDoRe", "NFCorpus", "FiQA", "ViDoRe", "SciFact", "NFCorpus", "FiQA", "ViDoRe", "SciFact"]
    keep, proj = m2d.project_rest(left, per, order)
    assert keep == 9 and proj["reasoner"] == 12 and keep < len(order), "after 9 requests 12 Qwen calls are used; the 10th would need a 13th"
    keep_all, _ = m2d.project_rest({**left, "reasoner": 16}, per, order)
    assert keep_all == len(order)


def test_choose_replaces_a_case_missing_from_the_index_by_the_next_spare_and_documents_it():
    pool = m2d.pools()
    ids = {ds: {db.scored_identity(r, ds) for c in cs for r in c["relevant_corpus_ids"]} | ({f"vidore_{db.scored_identity(r, ds)}" for c in cs for r in c["relevant_corpus_ids"]} if ds == "ViDoRe" else set()) for ds, cs in pool.items()}
    first = pool["FiQA"][0]
    for r in first["relevant_corpus_ids"]:
        ids["FiQA"].discard(db.scored_identity(r, "FiQA"))
    order, excluded = m2d.choose(pool, {"datasets": {ds: {"_ids": v} for ds, v in ids.items()}})
    assert len(order) == 12 and first["case_id"] not in [c["case_id"] for c, _ in order] and excluded[0]["case_id"] == first["case_id"]
    assert Counter(c["dataset_name"] for c, _ in order) == Counter(dict(m2d.PLAN)) and [c["dataset_name"] for c, _ in order] == list(m2d.RUN_ORDER)


def test_rehearsal_with_no_upstream_stops_at_the_canary_gate_and_contacts_nothing(tmp_path):
    rc = m2d.run(tmp_path, live=False, authorized_by="rehearsal")
    t = json.loads((tmp_path / "m2d_traces.json").read_text())
    assert rc == 1 and all(v == 0 for v in t["totals_used"].values()) and len(t["traces"]) == 2, "two canaries, both failed, nothing else sent"
    assert t["notes"]["canary_gate"]["passed"] is False and "canary gate failed" in t["stop_reasons"][0]
    sel = json.loads((tmp_path / "selection.json").read_text())
    assert len(sel) == 12 and sel[0]["dataset"] != sel[1]["dataset"] and all(set(x["request"]) == {"query", "corpus_scope", "request_options"} for x in sel)
    for x in t["traces"]:
        assert x["diagnosis"]["first_problem"] == "runtime" and x["answer_check"]["label_available"] in (True, False)


def test_index_check_sends_read_only_scrolls_and_reads_item_ids_and_page_images(tmp_path):
    from bench.e2e_stubs import StubServer

    img = tmp_path / "pages" / "p1.png"
    img.parent.mkdir()
    img.write_bytes(b"x")
    seen = []

    def scroll(coll, payloads):
        def h(body):
            b = json.loads(body)
            seen.append((coll, b))
            return 200, {"result": {"points": [{"id": i, "payload": p} for i, p in enumerate(payloads)], "next_page_offset": None}}
        return h

    routes = {("POST", f"/collections/{m2d.COLLECTION['FiQA']}/points/scroll"): scroll("FiQA", [{"item_id": "82744"}]),
              ("POST", f"/collections/{m2d.COLLECTION['SciFact']}/points/scroll"): scroll("SciFact", []),
              ("POST", f"/collections/{m2d.COLLECTION['NFCorpus']}/points/scroll"): scroll("NFC", []),
              ("POST", f"/collections/{m2d.COLLECTION['ViDoRe']}/points/scroll"): scroll("ViDoRe", [{"item_id": "vidore_124", "image_path": str(img)}, {"item_id": "vidore_9", "image_path": str(tmp_path / "gone.png")}])}
    srv = StubServer(0, routes).start()
    try:
        chk = m2d.index_check(f"http://127.0.0.1:{srv.port}", m2d.pools())
    finally:
        srv.stop()
    assert chk["calls"] == 4 and all(r["method"] == "POST" and r["path"].endswith("/points/scroll") for r in srv.requests), "one read-only scroll per dataset"
    fiqa_body = next(b for c, b in seen if c == "FiQA")
    assert fiqa_body["with_vector"] is False and fiqa_body["with_payload"] == {"include": ["item_id"]} and "82744" in fiqa_body["filter"]["must"][0]["match"]["any"]
    vi = chk["datasets"]["ViDoRe"]
    assert vi["image_parent_dirs"] == [str(img.parent)] and len(vi["images_missing"]) == 1 and vi["complete_listing"] is True
    assert m2d.gold_in_index(m2d.pools()["FiQA"][0], chk["datasets"]["FiQA"]["_ids"])["found"] == 1
