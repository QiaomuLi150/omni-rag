"""Prompts for the answer step.

Three kinds of request are answered differently:

``grounded``
    Evidence retrieved from a corpus.  The reasoner may only restate what the
    evidence blocks say and must say so when they do not answer the question.

``attachment``
    The only evidence is the image, recording or video the caller attached.
    The question is about that attachment, so the reasoner is asked it
    directly.  (Wrapping the attachment in an evidence block and telling the
    model to report "insufficient evidence" when unsure made the audio model
    decline about half of all questions about sounds, mostly the ones whose
    true answer is "no".)

``table``
    Text evidence with figures in it and a question that needs them: a table,
    a financial statement, a list of measurements.  The reasoner names the
    figures it needs, says whether the answer is stated or has to be
    calculated, and writes any arithmetic as ``<calc>…</calc>`` for
    :mod:`src.gateway.calculation` to compute.

Each prompt ends by asking for the citation token, which is what the citation
check reads afterwards.
"""

from __future__ import annotations

import re
from typing import Sequence

from src.gateway.prompt_boundary import NOTICE

GROUNDED = "grounded"
ATTACHMENT = "attachment"
VISUAL = "visual"
TABLE = "table"

# Longest reply each kind of prompt needs, in tokens.
MAX_TOKENS = {GROUNDED: 128, ATTACHMENT: 128, VISUAL: 128, TABLE: 256}

_GROUNDED_RULES = (
    "Use only the citation IDs supplied in the evidence blocks. Do not invent citation IDs. "
    "Every factual statement based on evidence must cite one or more supplied IDs in brackets. "
    "When an answer combines facts from multiple evidence blocks or modalities, cite every block that supplied a fact used in the answer. "
    "For a visual, audio, or video attachment combined with retrieved text, if the answer depends on both, cite both the attachment ID and the retrieved-text ID; citing only the final mapping or value source is incomplete. "
    "A citation identifies a source; it does not by itself prove that the source supports the claim. "
    "If the evidence is insufficient, say so and do not make an unsupported claim."
)

# Added for the vision reader, which answered from a table and left its label off or wrong.
IMAGE_LABEL_REMINDER = (
    "Before you finish: the sentence must end with at least one bracketed label from the list above, "
    "the one for the table, page or image that supports the answer."
)

_CONCISE_ANSWER_CONTRACT = (
    "Concise answer contract: return the shortest direct answer that resolves the user question. "
    "Combine all relevant evidence blocks before answering a multi-hop question, but do not narrate your reasoning, "
    "repeat the question, add unrelated explanation, or assert facts not supported by the evidence. "
    "If the evidence is insufficient, follow the existing insufficient-evidence behavior."
)

_CALC_RULES = (
    "A figure that has to be calculated (a sum, difference, ratio, average, percentage or percentage change) must never be worked out by you: "
    "write the calculation between <calc> and </calc> with numbers copied from the evidence, for example "
    "<calc>(120.5 - 98.2) / 98.2 * 100</calc>, and it is computed for you. "
    "Inside <calc> use digits and + - * / ( ) only (no words, units, currency signs or thousands separators); "
    "multiply by 100 when a percentage is asked for, and put the unit after </calc>. "
    "A figure that can be calculated from numbers in the evidence counts as supported by it; "
    "say the evidence is insufficient only when the numbers needed are not there."
)

_ATTACHMENT_WORDS = {
    # kind: (what the model is told to do, where the answer comes from)
    "image": ("Look at the image", "what the image shows"),
    "audio": ("Listen to the recording", "what you hear"),
    "video": ("Watch the video", "what the video shows"),
}


# A question that opens with an auxiliary verb expects "yes" or "no".
_YES_NO_QUESTION = re.compile(
    r"^\s*(?:is|are|was|were|am|do|does|did|can|could|has|have|had|will|would|should|shall|may|might|must)\b",
    re.IGNORECASE,
)


def _token_list(tokens: Sequence[str]) -> str:
    return ", ".join(tokens)


def grounded_prompt(question: str, evidence_text: str, tokens: Sequence[str], *, concise: bool = False) -> str:
    """Answer from retrieved evidence blocks only."""
    allowed = _token_list(tokens)
    contract = f"{_GROUNDED_RULES} {_CONCISE_ANSWER_CONTRACT}" if concise else _GROUNDED_RULES
    return (
        f"User Question: {question}\n\n"
        f"Verified Evidence Blocks:\n{NOTICE}\n{evidence_text}\n\n"
        f"{contract}\n\n"
        f"Allowed citation tokens: {allowed}. Output one short answer sentence. "
        "Your answer is invalid unless it ends with one or more exact tokens from this list, including their square brackets. "
        "Copy the full token exactly; do not omit it or write a bare source ID. "
        "Do not invent citation IDs."
    )


def table_prompt(question: str, evidence_text: str, tokens: Sequence[str], *, concise: bool = False) -> str:
    """Answer a question about figures: find them, then quote or calculate."""
    allowed = _token_list(tokens)
    contract = f"{_CONCISE_ANSWER_CONTRACT}\n" if concise else ""
    return (
        f"User Question: {question}\n\n"
        f"Verified Evidence Blocks:\n{NOTICE}\n{evidence_text}\n\n"
        "Answer the question using only the evidence blocks. "
        f"{_CALC_RULES}\n\n"
        f"{contract}"
        "Reply in exactly two lines, each beginning with its label:\n"
        "Working: the figures or sentence needed and where each is found (row and column, or sentence), then the word \"stated\" if the evidence "
        "gives the asked answer itself, or \"calculated\" if it has to be derived from those figures (a growth, change, share, average, total, "
        "difference or ratio usually has to be). At most 40 words. Do not calculate and do not cite here.\n"
        "Answer: one complete sentence that says what the answer refers to and ends with the answer and its unit (%, a currency, million and so on), "
        "followed by the citation token of the evidence it comes from. If calculated, the answer must be a <calc> "
        "expression; if stated, give it exactly as written in the evidence and use no <calc>.\n\n"
        f"Allowed citation tokens: {allowed}. Copy one exact token including its square brackets, such as [evidence_id]. "
        "A bare evidence ID without brackets is not a citation. Do not invent citation IDs."
    )


def attachment_prompt(question: str, kind: str, token: str) -> str:
    """Ask a question about the image, recording or video attached to the request.

    No refusal wording is offered.  Without it both reasoners already reply
    "the image does not contain information about …" when the attachment has
    no answer, and offering one made the audio model use it for sounds that
    are simply absent.
    """
    action, source = _ATTACHMENT_WORDS[kind]
    if kind == "image":
        rules = (
            f"Answer from {source}; when the answer is text or a figure in the image, give it exactly as written there. "
            "For a yes/no question begin with \"Yes\" or \"No\". "
        )
    elif _YES_NO_QUESTION.match(question or ""):
        sensed = "heard" if kind == "audio" else "seen"
        rules = (
            f"Answer from {source}. For a yes/no question begin with \"Yes\" or \"No\"; "
            f"if the thing asked about cannot be {sensed}, the answer is \"No\". "
        )
    else:
        # Given the yes/no wording, the audio model opens "what" and "how many"
        # answers with "Yes," as well, so open questions are asked without it.
        rules = f"Answer from {source}, giving your best judgment. "
    return (
        f"{action} and answer the question about it.\n\n"
        f"Question: {question}\n\n"
        f"{rules}Reply with one short sentence and end it with {token}."
    )


def visual_evidence_prompt(question: str, evidence_text: str, token: str) -> str:
    """Answer from one retrieved native image/page and explicitly cite it."""
    context = (evidence_text or "").strip()
    context_block = f"\n\nSource description (context only):\n{context}" if context else ""
    return (
        "Inspect the supplied native visual evidence and answer the question using what is visible.\n\n"
        f"Question: {question}"
        f"{context_block}\n\n"
        "Use the source description only as context; do not treat it as a substitute for checking the visual evidence. "
        "If the image/page does not support an answer, say that briefly. "
        f"Reply with one short sentence and end with this exact citation token: {token}"
    )


def typed_answer_citation_prompt(
    question: str,
    evidence_text: str,
    allowed_ids: Sequence[str],
    *,
    multi_hop_hint: bool = False,
) -> str:
    """Prompt for the opt-in typed answer/citation contract.

    ``multi_hop_hint`` is deliberately opt-in.  It changes only the reader
    instruction, not evidence selection, citation authorization, or the
    number of reader calls.
    """
    return _typed_answer_citation_prompt(
        question, evidence_text, allowed_ids, multi_hop_hint=multi_hop_hint
    )


def typed_answer_handle_prompt(
    question: str,
    evidence_text: str,
    allowed_handles: Sequence[str],
) -> str:
    """Build the M18-B handle variant of the existing typed answer contract.

    The JSON shape and answer instructions stay the same. Handles are
    request-local labels for dispatched evidence; they do not certify that a
    reference supports the answer.
    """
    allowed = ", ".join(str(value) for value in allowed_handles)
    return (
        f"User Question: {question}\n\n"
        f"Verified Evidence Blocks:\n{NOTICE}\n{evidence_text}\n\n"
        "Answer the question using only the evidence blocks. Return a JSON object with exactly these keys: "
        "answer, citations, and status. The answer value must contain only the shortest direct answer, "
        "without explanation or citation text. For status answered, citations must contain one or more "
        "evidence handles copied exactly from the handle shown on each evidence block used for the answer. "
        "For status insufficient_evidence, use an empty citations list and answer INSUFFICIENT_EVIDENCE. "
        "A handle identifies the evidence block and its dispatched source; it does not establish factual support. "
        f"Allowed evidence handles: {allowed}. Do not invent handles or include any other keys."
    )


_MULTI_HOP_REASONING_HINT = (
    "Multi-hop evidence hint (diagnostic opt-in): when the question requires "
    "facts from more than one evidence block, verify the intermediate entity "
    "or comparison relation across those blocks before answering. Keep the "
    "reasoning internal; return only the shortest answer supported by the "
    "supplied evidence and cite every block that supports it."
)


def _typed_answer_citation_prompt(
    question: str,
    evidence_text: str,
    allowed_ids: Sequence[str],
    *,
    multi_hop_hint: bool = False,
) -> str:
    """Build the typed contract prompt, with one optional reasoning hint."""
    allowed = ", ".join(str(value) for value in allowed_ids)
    hint = f"{_MULTI_HOP_REASONING_HINT}\n\n" if multi_hop_hint else ""
    return (
        f"User Question: {question}\n\n"
        f"Verified Evidence Blocks:\n{NOTICE}\n{evidence_text}\n\n"
        f"{hint}"
        "Answer the question using only the evidence blocks. Return a JSON object with exactly these keys: "
        "answer, citations, and status. The answer value must contain only the shortest direct answer, "
        "without explanation or citation text. For status answered, citations must contain one or more "
        "canonical evidence IDs copied exactly from the allowed list. For status insufficient_evidence, "
        "use an empty citations list and answer INSUFFICIENT_EVIDENCE. "
        f"Allowed canonical evidence IDs: {allowed}. Do not invent IDs or include any other keys."
    )


# The line labels, tolerating Markdown emphasis around them ("**Answer:** …").
_ANSWER_LINE = re.compile(r"(?im)^[\s>*_#-]*answer[\s*_]*[:：][\s*_]*")
_ANSWER_INLINE = re.compile(r"(?i)(?<=[.;!?)\]])\s+answer\s*[:：]\s*")
_WORKING_LINE = re.compile(r"(?i)^[\s>*_#-]*working[\s*_]*[:：]")


def final_answer(text: str, complete: bool = True) -> str:
    """The answer sentence of a two-line ``Working: … / Answer: …`` reply.

    The working line is the reasoner's scratch work and never leaves the
    server.  The reasoner does not always keep to the layout, so the answer is
    looked for in this order: after an ``Answer:`` label at the start of a
    line; after one in the middle of the working line; on the last line when
    the label was left out.  ``complete=False`` says the reply was cut off at
    the length limit; then only a labelled answer is trusted.  A reply with a
    working line and nothing else is no answer.
    """
    reply = (text or "").strip()
    parts = _ANSWER_LINE.split(reply)
    if len(parts) > 1:
        return parts[-1].strip()
    if not _WORKING_LINE.match(reply):
        return reply
    inline = _ANSWER_INLINE.split(reply)
    if len(inline) > 1:
        return inline[-1].strip()
    lines = [line.strip() for line in reply.splitlines() if line.strip()]
    if complete and len(lines) > 1:
        return lines[-1]
    return ""


# A question that asks for a number, as opposed to one that merely mentions
# growth or a total ("what drove the growth in …" asks for reasons).
_BEFORE_CITATION = re.compile(r"\s*[;,]\s*(?=\[[^\[\]]+\]\s*[.]?\s*$)")


def tidy_answer(text: str) -> str:
    """Drop a stray ";" or "," the reasoner leaves between the answer and its closing citation."""
    return _BEFORE_CITATION.sub(" ", (text or "").strip())


_QUANTITY_WORDS = (
    r"(?:total|sum|average|mean|median|difference|ratio|change|growth rate|rate|increase|decrease|decline|"
    r"percent(?:age)?|share|portion|proportion|fraction|margin|number|amount|value)"
)
_QUANTITY_QUESTION = re.compile(
    r"\bhow (?:much|many)\b"
    r"|\bwhat (?:is|was|were|are|would be|will be) the (?:[\w/()&'-]+ ){0,3}?" + _QUANTITY_WORDS + r"\b"
    r"|\bwhat (?:percent(?:age)?|portion|proportion|share|fraction)\b"
    r"|\bby (?:how much|what (?:percent(?:age)?|amount))\b"
    r"|\bpercent(?:age)? (?:change|increase|decrease|growth|decline|of)\b"
    r"|\b(?:calculate|compute)\b"
    r"|\bratio of\b|\baverage (?:of|for|between)\b|\bgrowth rate\b",
    re.IGNORECASE,
)
_HAS_FIGURES = re.compile(r"\d")


def asks_for_a_figure(question: str) -> bool:
    """True when the question is worded as a request for a quantity."""
    return bool(_QUANTITY_QUESTION.search(question or ""))


def has_figures(evidence_text: str) -> bool:
    return bool(_HAS_FIGURES.search(evidence_text or ""))
