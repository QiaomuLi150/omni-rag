"""Short citation labels for one reader prompt.

A canonical ID such as ``av:38edb128beef5727#speech00040944-00051136`` or
``table:0ca257d40c4254dc2011d7b1a0b47ee3`` has to be copied character for
character to be cited, and readers mistype such strings.  In the prompt each
delivered item is therefore named ``E1``, ``E2``, … in the order it is given,
and the labels in the reply are turned back into the canonical IDs before
anything else reads it.

Label ``En`` stands for the n-th delivered item, so the mapping can be rebuilt
from the request's evidence packing record.  Nothing is guessed: only a label
that was offered, written as a citation, is translated.  Everything else
reaches the citation check as the reader wrote it, and the check is unchanged.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

from src.gateway.citations import _GROUP_RE, _SPLIT_RE, _looks_like_id

# The first of these that neither the evidence nor the question already uses as
# a bracketed label, so that quoting a source cannot be read as citing.
_PREFIXES = ("E", "EV", "REF")


def restore_labels(reply: str, by_label: Mapping[str, str]) -> str:
    """The reply with each cited label replaced by its canonical ID.

    A bracket is touched only if it names an offered label.  It is then written
    one ID to a bracket, as the citation parser writes it; an identifier beside
    the label that was not offered is kept, so that the citation check still
    refuses the answer.
    """
    candidates = {label.lower(): candidate_id for label, candidate_id in by_label.items()}

    def replace(match: "re.Match[str]") -> str:
        tokens = [token for token in _SPLIT_RE.split(match.group(1).strip()) if token]
        if not any(token.lower() in candidates for token in tokens):
            return match.group(0)
        return " ".join(
            f"[{candidates.get(token.lower(), token)}]"
            for token in tokens
            if token.lower() in candidates or _looks_like_id(token)
        )

    return _GROUP_RE.sub(replace, reply or "")


class CitationHandles:
    """The one-to-one mapping between prompt labels and canonical candidate IDs."""

    def __init__(self, candidate_ids: Sequence[str], prefix: str) -> None:
        ordered = list(dict.fromkeys(str(candidate_id) for candidate_id in candidate_ids))
        self._label = {candidate_id: f"{prefix}{number}" for number, candidate_id in enumerate(ordered, 1)}

    @classmethod
    def for_evidence(cls, candidate_ids: Sequence[str], shown_text: Iterable[str]) -> Optional["CitationHandles"]:
        """Labels for these items, or None when every label form is already taken.

        ``shown_text`` is what the prompt quotes: the question, the evidence and
        its source names.  Without labels the prompt carries the canonical IDs.
        """
        texts = [str(text) for text in shown_text if text]
        for prefix in _PREFIXES:
            form = re.compile(rf"{prefix}\d+", re.IGNORECASE)
            if any(form.fullmatch(str(candidate_id)) for candidate_id in candidate_ids):
                continue
            if any(form.fullmatch(token)
                   for text in texts for group in _GROUP_RE.findall(text) for token in _SPLIT_RE.split(group.strip())):
                continue
            return cls(candidate_ids, prefix)
        return None

    @property
    def labels(self) -> List[str]:
        return list(self._label.values())

    @property
    def by_label(self) -> Dict[str, str]:
        return {label: candidate_id for candidate_id, label in self._label.items()}

    def label(self, candidate_id: str) -> str:
        """``E3`` for a delivered item; any other ID is returned as it is."""
        return self._label.get(str(candidate_id), str(candidate_id))

    def token(self, candidate_id: str) -> str:
        return f"[{self.label(candidate_id)}]"

    def restore(self, reply: str) -> str:
        return restore_labels(reply, self.by_label)


_DISPATCHING: ContextVar[Optional[CitationHandles]] = ContextVar("citation_labels_dispatching", default=None)


@contextmanager
def dispatching(handles: Optional[CitationHandles]) -> Iterator[None]:
    """Say which labels the prompt of the model call made inside this block uses.

    Anything that reads IDs back out of a prompt or a reply at the model
    boundary, such as the Omni request recorder, translates them with these.
    """
    token = _DISPATCHING.set(handles)
    try:
        yield
    finally:
        _DISPATCHING.reset(token)


def labels_in_use() -> Dict[str, str]:
    """Label to canonical ID for the model call in progress; empty when its prompt carries IDs."""
    handles = _DISPATCHING.get()
    return handles.by_label if handles is not None else {}
