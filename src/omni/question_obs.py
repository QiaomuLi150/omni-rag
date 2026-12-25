"""Question-aware audio observation (M9/M14-J): the SAME MiniCPM-o call as the descriptive observation, with the question in the instruction when it asks for a count, event decision, temporal relation, action, or sound identity.

Why: a descriptive pass ("describe what you hear") need not mention how often a sound occurs or what a source is doing, so the final reader gets an observation that cannot answer the question.
Why it is dangerous: a question names an event; a model that is told the question can report the event because the question says it, not because the sound has it.  The instruction therefore
  * asks for what is HEARD, first, without the question's event (an unconditioned description line),
  * allows only three outcomes for the asked event: counted / present but the number cannot be determined / not audible,
  * forbids inferring an event or a number from the wording of the question,
  * and every count the model reports is recorded as ``model_reported`` (never verified here).
The request type is decided by fixed patterns on the question text (no model).  ``descriptive`` mode (the original) is untouched and remains the default.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

CLASSIFIER_VERSION = "omni.audio_task_classifier/v2"
COUNT = re.compile(r"\bhow\s+(?:many|often)\b|\bnumber\s+of\s+(?:times|\w+)\b|\bhow\s+much\s+times\b|\bcount\b", re.I)
TEMPORAL = re.compile(r"\b(?:at|in)\s+the\s+(?:beginning|start|end|middle)\b|\b(?:before|after|then|next|later|earlier|eventually|first|last)\b|\bwhat\s+happens\s+(?:before|after)\b|\bin\s+what\s+order\b", re.I)
SOUND_IDENTIFICATION = re.compile(
    r"\bwhat\s+(?:kind|type)\s+of\s+(?:animal|sound|noise|instrument|tool|object|source)\b|"
    r"\bwhat\s+(?:instrument|tool|object|animal|sound|noise|source)\b|"
    r"\bwhat\s+(?:does|did)\s+it\s+sound\s+like\b|"
    r"\bwhat\s+(?:is|are|was|were)\s+being\s+[a-z]+\b|"
    r"\bwhat\s+is\s+(?:making|humming|dinging|crunching|flowing|falling|coming\s+from)\b",
    re.I,
)
ACTION = re.compile(r"\bwhat\s+(?:is|are|was|were|does|do|did)\b[^?]{0,60}\b(?:doing|do|did|happening|happen|happens)\b|\bwhat\s+(?:action|activity|happens|happened)\b|\bwhat\s+(?:is|are)\s+(?:happening|going\s+on)\b", re.I)
# A yes/no question is not automatically an action question.  It must contain
# an audible event cue; otherwise it remains general and receives the original
# descriptive prompt.
BINARY_EVENT = re.compile(
    r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have)\b[^?]{0,120}\b(?:talk|speak|say|sing|walk|run|drive|move|open|close|start|stop|"
    r"happen|occur|ring|knock|scrap|flush|play|bark|chirp|hum|whistle|clap|sound|noise|voice|talking|speaking|walking|running|driving|moving)\b",
    re.I,
)
MODES = ("descriptive", "question_aware")

NUMBER_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
COUNT_LINE = re.compile(r"\boccurs?\s+(?P<n>\d+|" + "|".join(NUMBER_WORDS) + r")\s+times?\b|\bheard\s+(?P<n2>\d+|" + "|".join(NUMBER_WORDS) + r")\s+times?\b|\b(?P<n3>\d+|" + "|".join(NUMBER_WORDS) + r")\s+times\b", re.I)
UNCERTAIN = re.compile(r"cannot\s+be\s+determined|can(?:no|')t\s+(?:be\s+)?(?:determine|count|tell)|unable\s+to\s+(?:count|determine)|not\s+(?:possible|able)\s+to\s+(?:count|determine)|number\s+of\s+times\s+is\s+unclear", re.I)
ABSENT = re.compile(r"not\s+audible|cannot\s+hear|can(?:no|')t\s+hear|(?:is|are)\s+not\s+(?:heard|present)|no\s+such\s+sound|does\s+not\s+(?:occur|appear)", re.I)


def task_type(question: str) -> str:
    """Return the M14-J deterministic task type from question wording.

    ``count`` and ``action`` remain stable public values.  The M14-J additions
    are ``binary_event``, ``temporal``, and ``sound_identification``.  A
    yes/no question without a recognizable audible event deliberately falls
    back to ``general``.
    """
    q = question or ""
    if COUNT.search(q):
        return "count"
    if SOUND_IDENTIFICATION.search(q):
        return "sound_identification"
    if ACTION.search(q):
        return "action"
    if TEMPORAL.search(q):
        return "temporal"
    if BINARY_EVENT.search(q):
        return "binary_event"
    return "general"


def request_type(question: str) -> str:
    """Historical M9 compatibility: ``count`` | ``action`` | ``general``.

    The sealed M9 partition uses this three-way value.  New question-aware
    routing calls :func:`task_type`, so extending M14-J does not rewrite the
    historical partition or change its selection strata.
    """
    rt = task_type(question)
    return rt if rt in ("count", "action") else "general"


_COMMON = ("Report only what you actually hear in the audio itself. Never take an event or a number from the wording of the question: if the sound is not in the audio, say so. "
           "Write at most {n} short lines, each starting with \"- Heard:\". Do not answer the question in a sentence of your own.")

PROMPT_COUNT = ("Listen to this audio excerpt for a reader who cannot listen to it. The reader will ask: \"{q}\". " + _COMMON + " Line 1: the distinct sounds you can identify, described without reference to the question. "
                "Then ONE line about the sound the question asks to count, exactly one of: \"- Heard: <sound> occurs N times\" (only if you can count the separate occurrences clearly); "
                "\"- Heard: <sound> is present but the number of times cannot be determined\"; \"- Heard: <sound> is not audible\". If you hear nothing at all write \"- Heard: nothing\".")
PROMPT_ACTION = ("Listen to this audio excerpt for a reader who cannot listen to it. The reader will ask: \"{q}\". " + _COMMON + " Line 1: the distinct sounds you can identify, described without reference to the question. "
                 "Then one or two lines saying what the source of the sound seems to be doing, only as far as the sound itself shows it (\"- Heard: ...\"); if the sound does not show it write \"- Heard: the action cannot be determined from the sound\". "
                 "If you hear nothing at all write \"- Heard: nothing\".")
PROMPT_BINARY = ("Listen to this audio excerpt for a reader who cannot listen to it. The reader will ask: \"{q}\". " + _COMMON + " Line 1: the distinct sounds you can identify, described without reference to the question. "
                 "Then exactly one explicit decision line in this form: \"- Heard: answer: yes\", \"- Heard: answer: no\", or \"- Heard: answer: uncertain\". Use uncertain when the asked event is not established by the audio; never infer it from the question.")
PROMPT_TEMPORAL = ("Listen to this audio excerpt for a reader who cannot listen to it. The reader will ask: \"{q}\". " + _COMMON + " Line 1: the distinct sounds you can identify, without reference to the question. "
                   "For a yes/no question, then exactly one explicit decision line in this form: \"- Heard: answer: yes\", \"- Heard: answer: no\", or \"- Heard: answer: uncertain\". For an order question, use \"- Heard: answer: <the observed before/after/then/first/last relation>\" or \"- Heard: answer: uncertain\". Report a temporal decision only when the audio itself supports it; never infer an order from the question.")
PROMPT_SOUND = ("Listen to this audio excerpt for a reader who cannot listen to it. The reader will ask: \"{q}\". " + _COMMON + " Line 1: the distinct sounds you can identify, without reference to the question. "
                "Then exactly one explicit decision line in this form: \"- Heard: answer: <the sound or source identity>\" or \"- Heard: answer: uncertain\". Name only what the audio supports; do not copy an object, animal, instrument, or tool from the question.")


def build_prompt(mode: str, question: str, n: int, descriptive: str) -> Dict[str, Any]:
    """The instruction for one call.  ``descriptive``: the original text (already formatted).  Returns {"prompt", "request_type", "prompt_mode"}."""
    if mode not in MODES:
        raise ValueError(f"observation_mode in {MODES}")
    rt = task_type(question) if mode == "question_aware" else "descriptive"
    if rt == "count":
        return {"prompt": PROMPT_COUNT.format(q=question.replace('"', "'").strip(), n=n), "request_type": rt, "prompt_mode": "count_audio"}
    if rt == "action":
        return {"prompt": PROMPT_ACTION.format(q=question.replace('"', "'").strip(), n=n), "request_type": rt, "prompt_mode": "action_audio"}
    if rt == "binary_event":
        return {"prompt": PROMPT_BINARY.format(q=question.replace('"', "'").strip(), n=n), "request_type": rt, "prompt_mode": "binary_audio"}
    if rt == "temporal":
        return {"prompt": PROMPT_TEMPORAL.format(q=question.replace('"', "'").strip(), n=n), "request_type": rt, "prompt_mode": "temporal_audio"}
    if rt == "sound_identification":
        return {"prompt": PROMPT_SOUND.format(q=question.replace('"', "'").strip(), n=n), "request_type": rt, "prompt_mode": "sound_audio"}
    return {"prompt": descriptive, "request_type": "descriptive" if mode == "descriptive" else "general", "prompt_mode": "describe_audio"}


def parse_result(raw: Optional[str], request_type_: str) -> Dict[str, Any]:
    """What the reply says about the asked event.  ``status``: counted | present_uncounted | not_audible | cannot_determine | descriptive_only | not_applicable.  A count is ``model_reported`` and unverified."""
    if request_type_ not in ("count", "action", "binary_event", "temporal", "sound_identification"):
        return {"request_type": request_type_, "status": "not_applicable", "count": None, "model_reported": False}
    lines = [ln for ln in (raw or "").splitlines() if re.search(r"heard:", ln, re.I)]
    body = " ".join(lines)
    if request_type_ == "count":
        for ln in lines:
            m = COUNT_LINE.search(ln)
            if m and not UNCERTAIN.search(ln):
                tok = (m.group("n") or m.group("n2") or m.group("n3")).lower()
                n = int(tok) if tok.isdigit() else NUMBER_WORDS[tok]
                return {"request_type": "count", "status": "counted", "count": n, "model_reported": True, "verified": False, "line": ln.strip()[:200]}
        if UNCERTAIN.search(body):
            return {"request_type": "count", "status": "present_uncounted", "count": None, "model_reported": True, "verified": False}
        if ABSENT.search(body):
            return {"request_type": "count", "status": "not_audible", "count": None, "model_reported": True, "verified": False}
        return {"request_type": "count", "status": "descriptive_only", "count": None, "model_reported": False, "note": "the reply gave no statement about the number of occurrences"}
    if re.search(r"action\s+cannot\s+be\s+determined|cannot\s+be\s+determined\s+from\s+the\s+sound", body, re.I):
        return {"request_type": "action", "status": "cannot_determine", "count": None, "model_reported": True, "verified": False}
    if request_type_ == "action":
        return {"request_type": "action", "status": "descriptive_only" if not lines else "reported", "count": None, "model_reported": bool(lines), "verified": False}

    # M14-J task branches require an explicit answer line.  A descriptive
    # line that happens to contain a gold-looking word is not an answer.
    explicit = []
    for line in lines:
        m = re.search(r"^\s*-\s*heard:\s*answer\s*:\s*(?P<value>.+?)\s*$", line, re.I)
        if m:
            explicit.append(m.group("value").strip())
    if not explicit:
        return {"request_type": request_type_, "status": "descriptive_only", "count": None, "model_reported": False, "verified": False}
    answer_text = explicit[-1]
    if re.search(r"\b(?:uncertain|cannot\s+be\s+determined|not\s+audible|cannot\s+hear)\b", answer_text, re.I):
        status, answer = "uncertain", None
    elif request_type_ == "binary_event":
        hits = re.findall(r"\b(yes|no)\b", answer_text, re.I)
        status, answer = (("reported", hits[0].lower()) if len(hits) == 1 else ("ambiguous", None))
    elif request_type_ == "temporal":
        binary = re.findall(r"\b(yes|no)\b", answer_text, re.I)
        relation = re.search(r"\b(?:before|after|then|first|last|earlier|later|eventually)\b", answer_text, re.I)
        if len(binary) == 1:
            status, answer = "reported", binary[0].lower()
        else:
            status, answer = (("reported", relation.group(0).lower()) if relation else ("descriptive_only", None))
    else:
        status, answer = "reported", answer_text[:200]
    return {"request_type": request_type_, "status": status, "answer": answer, "count": None, "model_reported": True, "verified": False}
