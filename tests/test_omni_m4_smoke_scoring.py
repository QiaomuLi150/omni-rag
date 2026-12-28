"""M4 smoke scorer: the checks that decide pass/fail on the fixture's two facts, on hand-made responses (no service)."""

from research.experiments import omni_m4_smoke as sm


def resp(answer, cited, channels_of, outcome="answered", model_derived=(), denied=None):
    entries = [{"entry_id": i, "channel": c, "derived_from": ["m"] if i in model_derived else [], "locator": {"t0": 900.0}} for i, c in channels_of.items()]
    ch = {"document": {"status": "denied" if denied == "document" else "ok"}, "lecture": {"status": "denied" if denied == "lecture" else "ok"}}
    return {"outcome": outcome, "answer": answer, "evidence": {"manifest": {"entries": entries, "model_derived": list(model_derived)}},
            "native": {"citations": {"items": [{"id": c, "valid": True} for c in cited], "invalid_ids": []}, "reader_budget": {"made": ["observer", "final_reader"]}, "channels": ch, "missing_channels": {}}}


CASES = {c["id"]: c for c in sm.case_list()}
BOTH = "The lecturer writes the result down and reuses it [obs:m:1]. For n = 40 the plain recursion makes 331,160,281 calls and memoization 39 additions [notes_p1]."
KINDS = {"obs:m:1": "lecture", "notes_p1": "document"}


def test_a_complete_answer_needs_both_facts_each_cited_from_its_own_channel():
    r = sm.score(CASES["C1_both"], 200, resp(BOTH, ["obs:m:1", "notes_p1"], KINDS, model_derived=["obs:m:1"]))
    assert r["passed"], r["checks"]
    wrong_cite = sm.score(CASES["C1_both"], 200, resp(BOTH, ["notes_p1"], KINDS, model_derived=["obs:m:1"]))
    assert not wrong_cite["passed"] and not wrong_cite["checks"]["av_fact_present_and_cited"], "a fact the lecture channel never supported does not count for the lecture"
    only_av = sm.score(CASES["C1_both"], 200, resp("The lecturer says to reuse it [obs:m:1].", ["obs:m:1"], KINDS, model_derived=["obs:m:1"]))
    assert not only_av["passed"] and not only_av["checks"]["doc_facts_present_and_cited"]


def test_ablations_pass_only_when_the_removed_fact_is_absent():
    ok = sm.score(CASES["C2_lecture_only"], 200, resp("The lecturer says to reuse it [obs:m:1].", ["obs:m:1"], KINDS, model_derived=["obs:m:1"]))
    assert ok["passed"], ok["checks"]
    leaked = sm.score(CASES["C2_lecture_only"], 200, resp(BOTH, ["obs:m:1", "notes_p1"], KINDS, model_derived=["obs:m:1"]))
    assert not leaked["passed"] and not leaked["checks"]["doc_facts_absent"]


def test_denied_channels_must_be_reported_as_denied_and_failures_never_pass_the_no_fabrication_case():
    r = sm.score(CASES["C4_scope_not_authorised"], 200, resp("The lecturer says to reuse it [obs:m:1].", ["obs:m:1"], KINDS, outcome="answered_partial", model_derived=["obs:m:1"], denied="document"))
    assert r["passed"], r["checks"]
    assert not sm.score(CASES["C4_scope_not_authorised"], 200, resp("The lecturer says to reuse it [obs:m:1].", ["obs:m:1"], KINDS, outcome="answered_partial", model_derived=["obs:m:1"]))["passed"]
    failed = sm.score(CASES["C5_unrelated"], 502, {"details": {"outcome": "failed", "answer": None}})
    assert not failed["passed"] and not failed["checks"]["request_completed"], "an error is not a pass for 'no fabricated support'"
    fabricated = sm.score(CASES["C5_unrelated"], 200, resp("The recursion makes 331,160,281 calls.", ["notes_p1"], KINDS))
    assert not fabricated["checks"]["no_fabricated_facts"]


def test_the_fixture_documents_state_the_computed_facts_and_the_case_budget_fits_the_caps():
    text = (sm.FIXTURE_DIR / "fibonacci_cost_notes.md").read_text()
    assert "331,160,281" in text and "39 additions" in text and 2 * 165580141 - 1 == 331160281
    assert not any(sm.AV_FACT.search(p.read_text()) for p in sm.FIXTURE_DIR.glob("*.md")), "the lecture-only fact is not in any fixture document"
    totals = {k: sum(v[k] for v in sm.BUDGET_TEXT.values() if isinstance(v, dict)) for k in ("embedding", "reranker", "qdrant", "minicpmo", "reasoner")}
    assert all(totals[k] <= sm.CAPS[k] for k in totals), (totals, sm.CAPS)
