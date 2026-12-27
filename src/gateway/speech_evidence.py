"""Whether a question about spoken words has any speech to be answered from.

An audio model asked what was said in a clip with no speech in it can make the
words up.  That is observable: voice activity detection (on the CPU) finds no
speech.  When a question clearly asks for words, the recording is the only
evidence, and no speech is detected, the model is not asked.

This is a narrow check, not a guard against unsupported answers: a question
worded otherwise still reaches the model, and so does any question about a
recording with speech in it that does not hold the answer.  Questions about
sounds are never stopped.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Sequence

logger = logging.getLogger(__name__)

NO_SPEECH = "NO_SPEECH_DETECTED"
SPEECH = "SPEECH_DETECTED"
NOT_CHECKED = "NOT_CHECKED"

_RECORDING = r"(?:\w+ )?(?:recording|clip|audio|announcement|speaker|narrator|presenter|voice(?:mail)?|message)"

# A speech act the question asks the content of.  "What would you say this is?" asks for an opinion instead.
_SPOKEN = re.compile(
    r"\b(?:what|which|who|whom|when|where|why|how)\b[^?.]*"
    r"(?<!\byou )(?<!\bwe )(?<!\bi )(?<!\bbe )(?<!\bto )"
    r"\b(?:said|says|say|saying|announce[sd]?|announcing|mention(?:s|ed|ing)?|discuss(?:es|ed|ing)?|spoken|"
    r"dictated|recited|read (?:out|aloud)|called (?:out|over)|(?:talk|speak)(?:s|ing)? (?:about|of))\b"
    r"|\btranscri(?:be|pt)\b",
    re.IGNORECASE,
)
# A value that only words can carry, asked for as something the recording states.
_STATED_VALUE = re.compile(
    r"\b(?:what(?:'s| is| was| are| were)? (?:the )?(?:\w+ ){0,3}?"
    r"(?:time|date|day|password|passcode|code|price|cost|name|address|number)\b|how much\b)",
    re.IGNORECASE,
)
_ATTRIBUTED = re.compile(r"\baccording to (?:the |this )?" + _RECORDING + r"\b", re.IGNORECASE)
# "Is anyone speaking?" is answered by listening; "Can you tell me what was said?" is a request for the words.
_YES_NO = re.compile(r"^\s*(?:is|are|was|were|am|do|does|did|has|have|had|can|could|will|would|should|may|might)\b", re.IGNORECASE)
_REQUEST = re.compile(r"^\s*(?:can|could|will|would) you (?:please )?(?:tell|transcribe|repeat|quote|list|give)\b", re.IGNORECASE)


def asks_for_spoken_words(question: str) -> bool:
    """True only for a question that cannot be answered without hearing words."""
    text = " ".join(str(question or "").replace("\u2019", "'").split())
    if _YES_NO.match(text) and not _REQUEST.match(text):
        return False
    return bool(_SPOKEN.search(text) or (_ATTRIBUTED.search(text) and _STATED_VALUE.search(text)))


def speech_evidence(question: str, audio_path: str, evidence: Sequence[Any]) -> Dict[str, Any]:
    """What is known about speech for a question that needs it; empty for any other question.

    ``evidence`` is what the reader is about to be given.  Text among it (a
    transcript, or a passage from a document) can answer, so the recording is
    probed only when it stands alone.  A recording that cannot be probed is
    ``NOT_CHECKED`` and treated as before.
    """
    if not asks_for_spoken_words(question) or any(str(item.text or "").strip() for item in evidence):
        return {}
    try:
        from src.audio import probe_speech

        probe = probe_speech(audio_path)
        duration, speech = float(probe["duration"]), float(probe["speech_seconds"])
    except Exception as exc:
        logger.warning("Could not check the recording for speech: %s", exc)
        return {"status": NOT_CHECKED}
    return {
        "status": SPEECH if speech > 0 else NO_SPEECH,
        "duration_seconds": round(duration, 2),
        "speech_seconds": round(speech, 2),
    }
