"""Read a captured reader prompt, which names evidence E1, E2, …, by canonical ID again."""

from __future__ import annotations

from src.gateway.citation_handles import CitationHandles


def record_prompt_names(monkeypatch) -> list:
    """Keep the labels assigned for each request, newest last; labelling itself is unchanged."""
    made: list = []
    assign = CitationHandles.for_evidence

    def recorded(candidate_ids, shown_text):
        made.append(assign(candidate_ids, shown_text))
        return made[-1]

    monkeypatch.setattr(CitationHandles, "for_evidence", recorded)
    return made


def with_canonical_tokens(prompt: str, made: list) -> str:
    """The prompt with each bracketed label replaced by ``[ID]``, so that "was not offered" can be checked."""
    return made[-1].restore(prompt) if made and made[-1] else prompt
