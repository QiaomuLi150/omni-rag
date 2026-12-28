"""Deterministic single-generation parity checks for M15-I-M."""

from research.experiments.omni_m15_i_m import _baseline_and_candidate, _metrics


def _body(*, answer: str, citations: list[str], evidence: list[dict[str, str]]):
    return {
        "outcome": "ANSWERED_SUPPORTED",
        "abstained": False,
        "answer": answer,
        "citations": [{"candidate_id": value} for value in citations],
        "evidence": evidence,
        "telemetry": {
            "typed_contract": {"enabled": True, "status": "answered", "citations": citations},
            "reader_dispatches": [{"terminal_state": "COMPLETED"}],
            "answer_canonicalization": {},
        },
        "timings_ms": {"total_server_ms": 12.0},
    }


def test_offline_candidate_uses_the_same_cited_evidence_and_preserves_release_contract():
    case = {"case_id": "case-1", "query": "Which actress earned a debut award?", "gold_aliases": ["Kareena Kapoor Khan"]}
    body = _body(
        answer="Kareena Kapoor [d1]",
        citations=["d1"],
        evidence=[
            {"candidate_id": "d1", "text": "Kareena Kapoor, also credited by her married name Kareena Kapoor Khan, is an actress."},
            {"candidate_id": "d2", "text": "Kareena Kapur, also known as Kareena Kapur Khan, is another actress."},
        ],
    )
    result = _baseline_and_candidate(case, body, 12.0)
    assert result["candidate"]["changed"] is True
    assert result["candidate"]["hotpot_em"] is True
    assert result["baseline"]["status"] == result["candidate"]["status"] == "answered"
    assert result["baseline"]["citations"] == result["candidate"]["citations"] == ["d1"]
    assert result["invariants"]["reader_dispatch_count"] == 1
    assert result["invariants"]["production_canonicalization_metadata_absent"] is True


def test_unrelated_authorized_passage_cannot_change_offline_candidate():
    case = {"case_id": "case-2", "query": "Which actress earned a debut award?", "gold_aliases": ["Kareena Kapoor"]}
    body = _body(
        answer="Kareena Kapoor [d1]",
        citations=["d1"],
        evidence=[
            {"candidate_id": "d1", "text": "Kareena Kapoor is an actress."},
            {"candidate_id": "d2", "text": "Kareena Kapoor, also known as Kareena Kapur, is another source statement."},
        ],
    )
    result = _baseline_and_candidate(case, body, 12.0)
    assert result["candidate"]["changed"] is False
    assert result["candidate"]["answer_sha256"] == result["baseline"]["answer_sha256"]
    assert result["invariants"]["cited_evidence_blocks_used"] == 1


def test_metric_transitions_are_paired_without_new_generations():
    rows = [
        {
            "baseline": {"hotpot_em": False, "hotpot_f1": 0.5, "status": "answered", "released": True},
            "candidate": {"hotpot_em": True, "hotpot_f1": 1.0, "status": "answered", "released": True, "changed": True, "canonicalizer_cpu_ms": 1.0},
            "latency": {"gateway_elapsed_ms": 20.0},
            "invariants": {"citation_ids_preserved": True, "authorized_citation_ids": True},
        },
        {
            "baseline": {"hotpot_em": True, "hotpot_f1": 1.0, "status": "answered", "released": True},
            "candidate": {"hotpot_em": True, "hotpot_f1": 1.0, "status": "answered", "released": True, "changed": False, "canonicalizer_cpu_ms": 1.5},
            "latency": {"gateway_elapsed_ms": 30.0},
            "invariants": {"citation_ids_preserved": True, "authorized_citation_ids": True},
        },
    ]
    metrics = _metrics(rows)
    assert metrics["transitions"] == {"NON_EXACT_TO_EXACT": 1, "EXACT_TO_EXACT": 1}
    assert metrics["additional_model_generations"] == 0
    assert metrics["additional_provider_calls"] == 0
    assert metrics["citation_invariant_failures"] == 0
