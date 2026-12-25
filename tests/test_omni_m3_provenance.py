"""M3 Part 3: evidence provenance in the experimental Omni response -- per-candidate delivery (text characters, native image, reasons), the reader's raw output, an opt-in normalised answer, citation support with its
uncertainty, and the opt-in evidence-delivery adapter. CPU only; the model is a stub behind a counting proxy."""

import dataclasses
import types

import pytest

from src.agent.schemas import SearchEvidence
from src.omni import evidence as ev
from src.omni import evidence_adapter as ad
from src.omni import recorder as rc
from src.omni import support as sp
from tests.test_omni_recorder import Stubs, png  # noqa: F401  (fixture helpers: real ModelGateway -> counting proxy -> stub upstream)


def page_text(figure_at: int, n: int = 6000, figure: str = " Citi has incurred approximately $73 million to date in charges. ") -> str:
    base = ("filler words about quarterly results and risk management " * 200)[:n]
    return base[:figure_at] + figure + base[figure_at + len(figure):]


def make_ev(cid, text, image=None):
    return SearchEvidence(evidence_id=cid, candidate_id=cid, source_id="doc", source_name="doc", modality="PDF_PAGE", text=text, page_number=1, image_path=image, citation_token=f"[{cid}]")


# ------------------------------------------------------------------------------------------------- the adapter
def test_query_window_picks_the_window_with_the_questions_words_not_the_first_characters():
    text = page_text(5422)
    win, start = ad.query_window(text, "What amount has Citigroup incurred in charges to date?", 2400)
    assert "$73 million" in win and start > 2400 and win.startswith("…[evidence_text_window]") and len(win) <= 2400, "the window marker is inside the budget"
    hw, hs = ad.query_window(text, "What amount has Citigroup incurred in charges to date?", 2400, head=600)
    assert hw.startswith(text[:100]) and "$73 million" in hw and len(hw) <= 2400 and ad.WINDOW_MARK in hw
    short, s0 = ad.query_window("small page", "anything", 2400)
    assert short == "small page" and s0 == 0
    assert ad.query_window(text, "no matching words zzz", 2400)[1] == 0, "ties go to the earliest window"


def test_adapt_windows_only_blocks_that_would_be_cut_and_keeps_the_inputs_untouched():
    evs = [make_ev("p1", page_text(5422), "/img/p1.jpg"), make_ev("p2", "short page", "/img/p2.jpg")] + [make_ev(f"q{i}", "short", None) for i in range(3)]          # five blocks: 12000 // 5 = 2400 characters each
    before = [dataclasses.replace(e) for e in evs]
    out, event = ad.adapt("amount incurred charges", types.SimpleNamespace(value="QWEN_IMAGE"), evs, [], {"window"}, False)
    assert "$73 million" in out[0].text and out[1].text == "short page" and evs == before, "the originals are not modified"
    assert [w["id"] for w in event["windowed"]] == ["p1"] and event["windowed"][0]["source_chars"] == 6000


def test_pass1_image_choice_applies_only_with_two_passes_and_changes_which_page_carries_the_image():
    evs = [make_ev("p1", "a", "/img/p1.jpg"), make_ev("p2", "b", "/img/p2.jpg")]
    passes = [{"output_order": [{"id": "p2", "score": 0.6}, {"id": "p1", "score": 0.5}]}, {"output_order": [{"id": "p1", "score": 0.7}, {"id": "p2", "score": 0.6}]}]
    route = types.SimpleNamespace(value="QWEN_IMAGE")
    out, event = ad.adapt("q", route, evs, passes, {"pass1_image"}, False)
    assert [e.image_path for e in out] == [None, "/img/p2.jpg"] and event["image"] == {"default_page": "p1", "chosen_page": "p2", "changed": True, "why": event["image"]["why"]}
    assert ad.adapt("q", route, evs, passes[:1], {"pass1_image"}, False) == (evs, None), "one pass: nothing to compare"
    assert ad.adapt("q", route, evs, passes, {"pass1_image"}, True) == (evs, None), "a user-attached image is never replaced"
    assert ad.adapt("q", types.SimpleNamespace(value="MINICPM_AUDIO"), evs, passes, {"window", "pass1_image"}, False) == (evs, None)


def test_the_wrapper_records_an_event_and_calls_the_original_with_adapted_evidence(monkeypatch):
    seen = {}

    class Ctl:
        def _generate_answer(self, query, route, evidence, deadline_sec, **kw):
            seen["texts"] = [e.text for e in evidence]
            return "ok", {}

    hub = rc.RecorderHub(None)
    c = Ctl()
    assert ad.install(c, hub, {"window"}) and not ad.install(c, hub, {"window"}), "installed once"
    rec = hub.begin("r")
    five = [make_ev("p1", page_text(5422))] + [make_ev(f"q{i}", "short") for i in range(4)]
    assert c._generate_answer("amount incurred charges", types.SimpleNamespace(value="QWEN_TEXT"), five, 10.0) == ("ok", {})
    s = hub.end(rec)
    assert "$73 million" in seen["texts"][0] and [e["kind"] for e in s["events"]] == ["evidence_adapter"]
    monkeypatch.delenv(ad.ENV, raising=False)
    assert ad.modes_from_env() == set()
    monkeypatch.setenv(ad.ENV, "window, pass1_image,bogus")
    assert ad.modes_from_env() == {"window", "pass1_image"}


# ------------------------------------------------------------------------------------------------- citation support
def test_citation_support_separates_a_figure_cut_before_the_reader_from_one_that_is_absent_and_never_claims_semantics():
    src = {"p1": "Citi has incurred approximately $73 million to date in charges.", "p2": "Unrelated page."}
    delivered = {"p1": "Citi has incurred approximately", "p2": "Unrelated page."}
    r = sp.citation_support("Citi spent $73 million [p1x]. Costs were 40 million [p2x].".replace("p1x", "pg1").replace("p2x", "pg2"), {"pg1": delivered["p1"], "pg2": delivered["p2"]}, {"pg1": src["p1"], "pg2": src["p2"]}, ["pg1", "pg2"], {"pg1": True, "pg2": True})
    by = {e["id"]: e for e in r["per_citation"]}
    assert by["pg1"]["status"] == "figure_only_in_clipped_source" and by["pg1"]["numbers_only_in_clipped_source"] == ["73"]
    assert by["pg2"]["status"] == "lexical_gap" and by["pg2"]["numbers_missing_from_delivered_text"] == ["40"]
    assert r["semantic_verification"] == "not_performed" and "does not establish" in r["uncertainty"] and r["overall_status"] == "lexical_flags"


def test_a_matching_figure_for_the_wrong_metric_passes_the_lexical_check_and_the_response_says_so():
    d = {"pg1": "Average loans Markets 122 119 115. The share rose 6% year over year."}
    r = sp.citation_support("Markets grew 6% in revenue [pg1].", d, d, ["pg1"], {"pg1": True})
    assert r["per_citation"][0]["status"] == "lexically_consistent" and r["overall_status"] == "structural_and_lexical_only" and r["semantic_verification"] == "not_performed"


def test_citation_support_flags_undelivered_and_uncited():
    r = sp.citation_support("A claim [pg9]. A second claim without a citation.", {}, {}, ["pg1"], {})
    assert r["per_citation"][0]["status"] == "cited_but_not_delivered" and r["uncited_sentences"] == ["A second claim without a citation."]
    assert sp.citation_support("", {}, {}, [], {})["overall_status"] == "no_answer"


# ------------------------------------------------------------------------------------------------- the response: delivery table, raw output, normalised answer
@pytest.fixture
def stubs(tmp_path):
    s = Stubs(tmp_path)
    yield s
    s.stop()


def blocks_prompt(items, per):
    parts = []
    for cid, text in items:
        t = text if len(text) <= per else text[:per].rstrip() + " …[evidence_text_truncated]"
        parts.append("\n".join(["<EVIDENCE>", f"citation_id: [{cid}]", f"candidate_id: {cid}", "document: d", "page: 1", "modality: PDF_PAGE", "", "content:", t, "</EVIDENCE>"]))
    return "User Question: q\n\nVerified Evidence Blocks:\n" + "\n\n".join(parts) + "\n\nAllowed citation tokens: x."


def native_for(items, answer, image_for=None):
    ev_list = [{"candidate_id": cid, "evidence_id": cid, "text": text, "modality": "PDF_PAGE", "image_path": f"/server/pages/{cid}.jpg", "citation_token": f"[{cid}]"} for cid, text in items]
    ledger = [{"candidate_id": cid, "reranker_rank": i + 1, "reranker_score": 0.9 - 0.1 * i, "rrf_rank": i + 1, "selected_for_context": True, "cited": True, "citation_valid": True} for i, (cid, _) in enumerate(items)]
    ledger.append({"candidate_id": "not_selected", "reranker_rank": len(items) + 1, "reranker_score": 0.1, "rrf_rank": 9, "selected_for_context": False})
    return {"outcome": "ANSWERED_SUPPORTED", "answer": answer, "evidence": ev_list, "citations": [{"candidate_id": items[0][0], "citation_valid": True}],
            "metrics": {"route_selected": "QWEN_IMAGE", "stage_ledger": ledger, "evidence_candidate_ids": [cid for cid, _ in items], "timings": {"retrieval_total_ms": 5.0}, "citation_verifier_status": "VERIFIED", "primary_failure_reason": "NONE"}}


def test_the_response_reports_how_each_candidate_reached_the_reader_and_the_raw_output(stubs, tmp_path):
    hub = rc.RecorderHub(None)
    hub.install(stubs.controller)
    items = [("pg1", page_text(5422)), ("pg2", "short page text")]
    img = png(tmp_path, "pg1.jpg")
    rec = hub.begin("r")
    stubs.gateway.generate(blocks_prompt(items, 2400), media=[str(img)], max_tokens=64)
    delivered, raw = rec.delivered_text(), rec.reader_raw()
    summary = hub.end(rec)
    native = native_for(items, "Citi spent $30 million [pg1].")
    u = ev.normalise_live_response(native, recorder=summary, recorder_enabled=True, delivered_text=delivered, reader_raw=raw, query="amount incurred", answer_task="document_qa")
    rows = {r["id"]: r for r in u.evidence["delivery"]["rows"]}
    assert rows["pg1"]["delivered_text"]["delivered_chars"] == 2400 and rows["pg1"]["delivered_text"]["source_chars"] == 6000 and rows["pg1"]["delivered_text"]["clipped"]
    assert rows["pg1"]["delivered_image"] is True and any("only one image" in x for x in rows["pg1"]["reasons"]) and any("cut to the first 2400 of 6000" in x for x in rows["pg1"]["reasons"])
    assert rows["pg2"]["delivered_text"]["clipped"] is False and rows["pg2"]["delivered_image"] is False and any("page image not sent" in x for x in rows["pg2"]["reasons"])
    assert rows["not_selected"]["delivered_text"] is None and "not selected" in rows["not_selected"]["reasons"][0]
    assert u.evidence["delivery"]["summary"]["text_clipped"] == ["pg1"] and u.evidence["delivery"]["summary"]["delivered_as_image"] == ["pg1"]
    assert u.reader_output["raw"] == "STUB ANSWER [e1]" and u.reader_output["post_processed"] == "Citi spent $30 million [pg1]." and u.reader_output["differs"] is True
    assert u.answer_normalized["task"] == "document_qa" and u.answer_normalized["text"] and u.answer == "Citi spent $30 million [pg1].", "the returned answer is not replaced"
    cs = u.evidence["citation_support"]
    assert cs["semantic_verification"] == "not_performed" and cs["per_citation"][0]["status"] in ("lexically_consistent", "lexical_gap", "figure_only_in_clipped_source")
    assert "STUB ANSWER" not in str(u.model_calls), "the raw output is a separate field; the recorder summary stays free of model text"


def test_without_the_recorder_nothing_about_delivery_is_invented():
    u = ev.normalise_live_response(native_for([("pg1", "x")], "A [pg1]."))
    assert "delivery" not in u.evidence and u.reader_output is None and u.answer_normalized == {"task": None, "note": "no answer_task given: no extraction is applied"}
