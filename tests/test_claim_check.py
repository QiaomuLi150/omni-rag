"""Figures in an answer checked against the evidence it cites (shadow only)."""

from types import SimpleNamespace

import pytest

from src.gateway.claim_check import check_numbers, figures
from src.gateway.production_controller import ProductionMultimodalController
from tests.test_relevance_floor import _registry, _scope

PAGE = "Net revenues $ 81,139 $ 78,462 (in millions of dollars). CET1 ratio 15.7 %. Repurchases 18,841. Fees 15,220 17,801"


@pytest.mark.parametrize("answer", [
    "Citigroup net revenue was $81.1 billion in 2024 [vidore_10].",     # units and rounding
    "Die Erträge betrugen 81,1 Milliarden Dollar [vidore_10].",          # decimal comma
    "Rückkäufe von 18.841 Millionen Dollar.",                            # grouping dot
    "The CET1 ratio was 15.7% [vidore_3].",
    "Fees rose by $2,581 million, from $15,220 million to $17,801 million.",  # derived difference
    "Yes, more than 800 billion, namely 81.1 billion.",                  # a figure from the question
])
def test_figures_found_in_the_evidence_or_derived_from_it(answer):
    assert check_numbers(answer, [PAGE], question="Was it more than 800 billion?")["status"] == "SUPPORTED"


def test_a_figure_not_in_the_evidence_is_reported():
    result = check_numbers("The CET1 ratio was 12.3% [vidore_3].", [PAGE])
    assert result["status"] == "UNSUPPORTED_FIGURES" and result["unsupported"] == ["12.3"]


def test_a_server_computed_figure_is_supported():
    assert check_numbers("The change was 3.41%.", [PAGE], computed=[3.4129])["status"] == "SUPPORTED"


def test_years_counts_and_citation_ids_are_not_checked():
    assert figures("In 2024 three of 5 segments grew [vidore_1097].") == []
    assert check_numbers("In 2024 it grew [vidore_1097].", [PAGE])["status"] == "NO_FIGURES"


class _Gateway:
    def __init__(self, reply):
        self.reply = reply

    def embed_text(self, texts, instruction=None):
        return SimpleNamespace(vectors=[[0.1, 0.2]])

    def rerank(self, query, candidates, top_k=None, allow_fallback=True, timeout_sec=None):
        return SimpleNamespace(candidates=[SimpleNamespace(id=c["id"], score=0.9) for c in candidates], degraded=False)

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        return SimpleNamespace(text=self.reply, prompt_tokens=10, completion_tokens=5, finish_reason="stop")


def _ask(monkeypatch, reply, mode):
    monkeypatch.setenv("MMR_CLAIM_CHECK", mode)
    ctrl = ProductionMultimodalController(model_gateway=_Gateway(reply), minicpm_client=SimpleNamespace(base_url="x"))
    ctrl.corpus_registry = _registry(pages=_scope("visual_document_page"))
    ctrl._retrieve_document_candidates = lambda *a, **k: [{"id": "p1", "candidate_id": "p1", "modality": "TEXT", "content": PAGE, "score": 1.0}]
    return ctrl.execute(query="What were net revenues?", corpus_scope="pages")


def test_shadow_mode_reports_and_never_changes_the_answer(monkeypatch):
    resp = _ask(monkeypatch, "Net revenues were $99.9 billion [p1]", "shadow")
    assert resp.status.value == "ANSWERED" and resp.answer.startswith("Net revenues were $99.9 billion")
    assert resp.metrics["claim_check"]["status"] == "UNSUPPORTED_FIGURES"
    assert _ask(monkeypatch, "Net revenues were $81.1 billion [p1]", "shadow").metrics["claim_check"]["status"] == "SUPPORTED"


def test_off_by_default(monkeypatch):
    assert _ask(monkeypatch, "Net revenues were $99.9 billion [p1]", "off").metrics["claim_check"] is None
