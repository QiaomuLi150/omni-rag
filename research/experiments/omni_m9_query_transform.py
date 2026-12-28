"""PROTOTYPE, NOT ENABLED, NOT VALIDATED: a deterministic transformation of a QUESTION-form user query into a sound-description-form text for the CLAP text tower.

It exists for genuinely descriptive user needs ("what is that dripping noise?" -> "dripping noise"), not to recover the recording an AQA question was written about (an AQA question does not identify its recording).
It is not wired into any channel, has no configuration key, and has not been run against any sealed or exposed case as validation.  Evaluation is prepared in ``research/experiments/omni_m9_caption_retrieval.py`` (prototype
partition for development, sealed unseen partition for the one validation); until then it is a function with unit tests on synthetic strings.

Rules (all literal, no model): lowercase; drop a leading interrogative frame (what/which/how many/how often/where/when/who/why + auxiliary); drop 'sound(s) of' / 'noise of' scaffolding only when a noun follows; drop a trailing
question mark; collapse whitespace.  If nothing is left, the original text is returned unchanged.
"""

from __future__ import annotations

import re

FRAME = re.compile(r"^\s*(?:what|which|who|where|when|why|how\s+(?:many|much|often|long|loud)|how)\s+(?:(?:kind|type|sort)s?\s+of\s+)?(?:(?:is|are|was|were|does|do|did|can|could|would|will|should|has|have|had)\s+)?(?:(?:the|a|an|that|this|these|those)\s+)?", re.I)
DOING = re.compile(r"\s+(?:doing|happening|going\s+on|making)\s*$", re.I)
SCAFFOLD = re.compile(r"^(?:the\s+)?(?:sound|noise|sounds|noises)\s+of\s+(?=\w)", re.I)


def to_description(query: str) -> str:
    q = (query or "").strip().rstrip("?!. ").strip()
    if not q:
        return query
    out = FRAME.sub("", q, count=1)
    out = DOING.sub("", out)
    out = SCAFFOLD.sub("", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;")
    return out.lower() if out and out.lower() != q.lower() else (query or "")
