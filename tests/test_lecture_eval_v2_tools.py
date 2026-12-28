"""The prospective-validation tooling: the candidate set, review and freeze, the embed-only stage, saved vectors for a later reader stage, and the offline old-vs-new comparison."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from bench import embed_questions as eq
from research.experiments import l15_eval_ab_offline as ab
from research.experiments import lecture_eval_l15 as ev
from src.lectures import retriever as rt
from src.lectures.moments import AssembleConfig
from src.lectures.packer import PackConfig, pack
from src.lectures.visual_first import classify_query

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "bench/lecture_eval_l15_v2_candidate.json"


def test_the_candidate_set_is_not_frozen_discloses_its_author_and_is_independent_of_the_earlier_questions():
    d = ev.load_set(V2)
    qs = d["questions"]
    assert d["status"].startswith("CANDIDATE: NOT FROZEN") and "NOT blind and NOT independent" in d["author_disclosure"] and "Necessity of a modality is NOT established" in d["label_policy"]
    assert 11 <= len(qs) <= 13 and {q["category"] for q in qs} == {"unaligned_notes", "broad_notes_speech", "visual_evidence", "insufficient_evidence"}
    assert all(classify_query(q["question"]).route == "text_first" for q in qs)
    assert {q["control_subtype"] for q in qs if q["expected_abstain"]} == {"term_present_answer_absent", "absent_term_not_inferable"}
    v1 = ev.load_set()
    old = [tuple(s) for q in v1["questions"] for s in q["gold"]["speech_spans_s"]] + [(159, 538), (875, 1000), (2226, 2480), (942.95, 944.62)]
    for q in qs:
        for a, b in q["gold"]["speech_spans_s"]:
            assert not any(a < y and b > x for x, y in old), q["id"]
    assert not {q["question"] for q in qs} & {q["question"] for q in v1["questions"]}
    assert all(q["review_status"].startswith("CANDIDATE") and q["rubric_key_points"] for q in qs if not q["expected_abstain"])


L15 = ROOT / "data/lectures/ocw_6006_s2020"


@pytest.mark.skipif(not (L15 / "_demo_prep/frame_selection.json").exists(), reason="needs the L15 data")
def test_every_reference_frame_and_notes_section_of_the_candidate_set_exists():
    emb = set(json.loads((L15 / "_demo_prep/frame_selection.json").read_text())["frame_ids"])
    units = {json.loads(l)["item_id"] for l in (L15 / "_derived/ocw6006s20_l15/units.jsonl").read_text().splitlines() if l.strip()}
    for q in ev.load_set(V2)["questions"]:
        assert set(q["gold"]["board_frames_any_of"]) <= emb and set(q["gold"]["notes_sections_any_of"]) <= units, q["id"]


def test_a_set_is_frozen_only_by_a_complete_person_signed_review_of_exactly_that_file(tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(V2.read_text())
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    ids = [q["id"] for q in ev.load_set(f)["questions"]]
    rev = tmp_path / "review.json"

    def freeze(**kw):
        base = {"reviewer": "Pat Example", "date": "2026-10-31", "set_sha256": sha, "decisions": {i: "approve" for i in ids}}
        base.update(kw)
        rev.write_text(json.dumps(base))
        return ev.main(["freeze-set", "--report", str(f), "--set", str(rev), "--out", str(tmp_path / "FROZEN.json"), "--report-unused"]) if False else ev.freeze_set(f, rev, tmp_path / "FROZEN.json")

    assert freeze(reviewer="Claude assistant") == 2 and "not a person" in capsys.readouterr().err
    assert freeze(set_sha256="0" * 64) == 2 and "different version" in capsys.readouterr().err
    assert freeze(decisions={**{i: "approve" for i in ids}, ids[0]: "edit"}) == 2 and "not approved" in capsys.readouterr().err
    assert not (tmp_path / "FROZEN.json").exists()
    assert freeze() == 0 and json.loads((tmp_path / "FROZEN.json").read_text())["reviewer"] == "Pat Example" and not (f.stat().st_mode & 0o222), "the frozen file is read-only"
    assert "Decision: ______" in ev.review_sheet(ev.load_set(f)) and "NOT blind" in ev.review_sheet(ev.load_set(f))


class _Prov:
    def __init__(self):
        self.http, self.calls = {}, 0

    def embed_text(self, texts, instruction=None):
        self.calls += 1
        self.http["http://127.0.0.1:8001"] = self.http.get("http://127.0.0.1:8001", 0) + 1
        v = np.random.RandomState(self.calls).randn(2048)
        return type("E", (), {"vectors": [v.tolist()]})()


def test_the_embed_only_stage_needs_a_frozen_set_and_the_exact_authorized_count_and_sends_one_request_per_question(tmp_path, capsys):
    f = tmp_path / "set.json"
    f.write_text(V2.read_text())
    n = len(ev.load_set(f)["questions"])
    assert eq.main(["--set", str(f), "--out", str(tmp_path / "o"), "--authorized-by", "user", "--max-embed-requests", str(n)], provider=_Prov()) == 2 and "not frozen" in capsys.readouterr().err
    assert eq.main(["--set", str(f), "--out", str(tmp_path / "o"), "--allow-unfrozen", "--authorized-by", "user", "--max-embed-requests", str(n - 1)], provider=_Prov()) == 2
    assert eq.main(["--set", str(f), "--out", str(tmp_path / "o"), "--allow-unfrozen", "--max-embed-requests", str(n)], provider=_Prov()) == 2, "no authorizer"
    p = _Prov()
    assert eq.main(["--set", str(f), "--out", str(tmp_path / "o"), "--allow-unfrozen", "--authorized-by", "user", "--max-embed-requests", str(n)], provider=p) == 0
    z = np.load(tmp_path / "o/question_vectors.npz")
    assert p.calls == n and z["vectors"].shape == (n, 2048) and z["ids"].tolist()[0] == "p01"
    assert json.loads((tmp_path / "o/embed_questions_report.json").read_text())["integrity_ok"] is True


def test_the_embed_stage_cap_refuses_any_endpoint_but_8001_and_any_extra_request(monkeypatch):
    from bench import mit_demo as md
    from src.gateway.base import ModelUnavailableError
    from src.gateway.vllm_provider import VLLMProvider

    monkeypatch.setattr(VLLMProvider, "_post_with_retry", lambda self, url, payload, rid, timeout=None: "resp")
    p = md.CountedProvider({"http://127.0.0.1:8001": 1})
    assert p._post_with_retry("http://127.0.0.1:8001/v1/embeddings", {}, "r") == "resp"
    for url in ("http://127.0.0.1:8001/v1/embeddings", "http://127.0.0.1:8003/v1/chat/completions", "http://127.0.0.1:8004/v1/chat/completions"):
        with pytest.raises(ModelUnavailableError):
            p._post_with_retry(url, {}, "r")


def test_the_reader_stage_can_reuse_saved_vectors_with_zero_embedding_requests(tmp_path, capsys):
    from bench import mit_demo as md

    qf = tmp_path / "q.json"
    qf.write_text(json.dumps({"questions": [{"id": "a", "lecture": "L", "question": "what is a hash table"}]}))
    vf = tmp_path / "v.npz"
    np.savez(vf, ids=np.array(["a"]), vectors=np.ones((1, 2048), dtype=np.float32))
    assert md.main(["--questions", str(qf), "--out", str(tmp_path / "o"), "--query-vectors", str(vf), "--embed-calls", "1", "--qwen-calls", "1", "--authorized-by", "x"]) == 2
    assert "must be 0" in capsys.readouterr().err
    np.savez(vf, ids=np.array(["zzz"]), vectors=np.ones((1, 2048), dtype=np.float32))
    assert md.main(["--questions", str(qf), "--out", str(tmp_path / "o"), "--query-vectors", str(vf), "--embed-calls", "0", "--qwen-calls", "1", "--authorized-by", "x"]) == 2
    assert "missing" in capsys.readouterr().err


# --- the offline comparison -----------------------------------------------------------------------------------------------------------------------

def test_compare_classifies_improvements_and_regressions_per_metric_and_never_combines_them():
    base = {"ref_speech_coverage_in_input": 0.5, "ref_notes_selected": False, "ref_notes_in_model_input": False, "ref_frame_in_model_input": None, "standalone_notes_in_model_input": [], "text_tokens": 3000, "total_input_tokens": 3000,
            "provenance": {"timed_founded_only_by_notes": 2, "timed_founded_only_by_broad_notes": 2}}
    new = dict(base, ref_speech_coverage_in_input=0.2, ref_notes_selected=True, ref_notes_in_model_input=False, standalone_notes_in_model_input=["notes-p001"], text_tokens=3100, total_input_tokens=3100, provenance={"timed_founded_only_by_notes": 0, "timed_founded_only_by_broad_notes": 0})
    c = ab.compare(base, new)
    assert c["ref_speech_coverage_in_input"] == "regressed" and c["ref_notes_selected"] == "improved" and c["ref_notes_in_model_input"] == "same", "selected is not delivered"
    assert "ref_frame_in_model_input" not in c and c["standalone_notes_added"] == "+1" and c["timed_moments_founded_only_by_notes"] == "2 -> 0"


def test_measure_separates_selected_from_in_the_model_input_and_records_provenance_and_negative_control_standalone(tmp_path):
    from tests.test_lectures_evidence_selection import _index

    idx, qvec, notes = _index(tmp_path)
    try:
        r = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8)
        res = r.search("who coined quasarname", qvec, ab.Principal("p", frozenset({"course:c"})))
        q = {"gold": {"speech_spans_s": [], "board_frames_any_of": [], "notes_sections_any_of": [notes.item_id]}, "expected_abstain": False}
        packed = pack(res.assembly, PackConfig())
        m = ab.measure(q, res, packed)
        assert m["ref_notes_selected"] is True and m["ref_notes_in_model_input"] is True and m["standalone_notes"] == ["notes-p004s01"] and m["standalone_notes_in_model_input"] == ["notes-p004s01"]
        assert m["provenance"]["standalone_without_timestamps"] == 1 and m["provenance"]["standalone_with_section_and_page"] == 1 and m["citation_ids_resolvable"] is True
        tiny = pack(res.assembly, PackConfig(text_cap=5))
        dropped = ab.measure(q, res, tiny)
        assert dropped["ref_notes_selected"] is True and dropped["ref_notes_in_model_input"] is False, "a block the packer drops is selected but NOT delivered"
        ctrl = ab.measure(dict(q, expected_abstain=True), res, packed)
        assert ctrl["standalone_on_negative_control"] == ["notes-p004s01"], "irrelevant standalone notes on a negative control are listed"
    finally:
        idx.close()


@pytest.mark.skipif(not (L15 / "_eval_l15_v1/question_vectors.npz").exists(), reason="needs the saved L15 vectors")
def test_the_comparison_runs_both_arms_under_the_same_budgets_on_saved_vectors(tmp_path):
    assert ab.main(["--set", str(ROOT / "bench/lecture_eval_l15_v1.json"), "--vectors", str(L15 / "_eval_l15_v1/question_vectors.npz"), "--out", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "ab_report.json").read_text())
    assert set(rep["per_question"]["e06"]) >= {"old", "new", "new_cap3", "old_to_new"} and (tmp_path / "AB_REPORT.md").exists()
    s = rep["summary"]
    assert s["provenance_new"]["timed_founded_only_by_broad_notes_total"] == 0 and s["provenance_old"]["timed_founded_only_by_broad_notes_total"] > 0, "no moment rests only on a broad notes section any more (a narrow one may still found one)"
    assert s["provenance_new"]["standalone_all_without_timestamps"] is True
    assert set(s["delivered_budget_and_composition_per_arm"]) == {"old", "new", "new_cap3"} and "NOT equivalent to three temporal moments" in s["equivalence_caveat"]
    assert "Actual delivered budget" in (tmp_path / "AB_REPORT.md").read_text()
    assert all(s["provenance_new"]["all_citation_ids_resolvable"].values()) and s["packing"]["new"]["text_tokens_max"] <= PackConfig().text_cap


def test_the_revised_candidate_questions_state_the_requested_distinctions_and_the_design_is_described_honestly():
    d = ev.load_set(V2)
    q = {x["id"]: x for x in d["questions"]}
    assert len(d["questions"]) == 12 and "O(n + n^2/w)" in q["p05"]["reference_answer"] and any("O(n + n^2/w)" in k for k in q["p05"]["rubric_key_points"])
    assert "loose" in q["p06"]["reference_answer"] and "O(n^3)" in q["p06"]["reference_answer"] and "Theta(n log n)" in q["p06"]["reference_answer"] and any("distinguishes" in k and "Theta(n log n)" in k for k in q["p06"]["rubric_key_points"])
    r7 = q["p07"]["reference_answer"]
    assert "incoming-edge predecessors" in r7 and "outgoing edges" in r7 and "topological order" in r7 and "same shortest-path values" in r7 and "which edges" in q["p07"]["question"]
    assert "researcher-designed diagnostic validation" in d["design_description"] and "NOT a fully blind or independently sampled benchmark" in d["design_description"] and "checksum" in d["status"]
    sheet = ev.review_sheet(d, "abc123")
    assert "abc123" in sheet and "needs a new review" in sheet and "researcher-designed" in sheet


def test_the_comparison_reports_the_actual_delivered_budget_composition_and_the_equivalence_caveat(tmp_path):
    from tests.test_lectures_evidence_selection import _index

    idx, qvec, notes = _index(tmp_path)
    try:
        res = rt.MomentRetriever(idx, rt.REAL_OMNI, None, AssembleConfig(), floor=0.8).search("who coined quasarname", qvec, ab.Principal("p", frozenset({"course:c"})))
        q = {"gold": {"speech_spans_s": [], "board_frames_any_of": [], "notes_sections_any_of": [notes.item_id]}, "expected_abstain": False}
        m = ab.measure(q, res, pack(res.assembly, PackConfig()))
        c = m["composition_in_input"]
        assert m["total_input_tokens"] == m["text_tokens"] + m["image_tokens"] and c["standalone_blocks"] == 1 and c["notes_units"] >= 1 and set(c) == {"speech_units", "notes_units", "frames", "timed_blocks", "standalone_blocks", "speech_seconds"}
    finally:
        idx.close()
