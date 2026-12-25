"""Visual-first retrieval: a question that identifies a moment by what is SHOWN and asks for what was SAID (or written) is answered by finding the frames, resolving them to times, and
joining the synchronized speech and notes by time.

Why it is needed (measured on the real embeddings of the synthetic speech course): global frame embeddings do not represent which object an arrow points at (frames differing only by the
arrow have cosine 0.95 to 0.98 to each other; text-to-frame cosines are 0.0 to 0.1 and differ by less than 0.05 between frames), so transcript-first or embedding-first retrieval cannot place
"the moment the arrow pointed at the blue box".  The remedy is **targeted visual verification** with the multimodal reader the system already uses: the candidate frames (the embedding's top
frames plus an even sample over the lecture, so a weak embedding cannot hide the right one) are shown to the vision-language model in ONE request, labelled by number, with the visual
condition; the frames it confirms become the candidates of ``moments.assemble``, which attaches the speech and notes that overlap them in time.  Provenance is kept per unit
(``found_by``: ``visual_verify``).  Nothing in this module knows any question, answer, object or timestamp of any fixture.

``classify_query`` decides the route from the wording alone: a temporal clause ("while / when / as / during ...") that names something visual and no speech, with a main clause that asks
what was said, explained or written, is visual-first; everything else stays on the text-first path.  It is a heuristic and says so in its result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

VISUAL_WORDS = frozenset("""arrow arrows point points pointed pointing drawn draw draws diagram diagrams board picture pictures slide slides screen shown show shows showed displayed display appears
appeared highlighted circled underlined colour color box boxes circle square triangle line lines graph chart figure image frame video red green blue orange yellow purple black white writes wrote written
writing erased""".split())
SPEECH_ASK_RE = re.compile(r"\b(said|say|says|saying|explain\w*|mention\w*|told|tell|talk\w*|discuss\w*|announce\w*|describ\w*|narrat\w*|speaker\w*|lecturer\w*|voice)\b", re.I)
TEMPORAL_RE = re.compile(r"\b(while|when|as|during|at the moment|at the time|at the point)\b\s+(?P<clause>.+?)\s*[?.!]*\s*$", re.I)
CLAUSE_SPEECH_RE = re.compile(r"\b(said|say|says|saying|talk\w*|speak\w*|spoke|mention\w*|explain\w*|discuss\w*|speaker\w*|lecturer\w*|voice)\b", re.I)


@dataclass
class QueryPlan:
    route: str                      # "visual_first" | "text_first"
    visual_condition: Optional[str] = None
    reason: str = ""
    heuristic: bool = True


def classify_query(question: str) -> QueryPlan:
    """The route for a question, from its wording alone (a heuristic, reported as such)."""
    m = TEMPORAL_RE.search(question.strip())
    if not m:
        return QueryPlan("text_first", None, "no temporal clause that anchors the question")
    main, clause = question[:m.start()], m.group("clause")
    clause_words = set(re.findall(r"[a-z]+", clause.lower()))
    if CLAUSE_SPEECH_RE.search(clause):
        return QueryPlan("text_first", None, "the temporal clause names speech: the anchor is spoken")
    if not (clause_words & VISUAL_WORDS):
        return QueryPlan("text_first", None, "the temporal clause names nothing visual")
    if not SPEECH_ASK_RE.search(main):
        return QueryPlan("text_first", None, "the main clause does not ask for speech or text: the visual part is what is asked")
    return QueryPlan("visual_first", clause.strip(), "a visual anchor in the temporal clause and a request for what was said")


def frame_pool(index: Any, qvec: Optional[np.ndarray], principal: Any, lecture_ids: Optional[Sequence[str]] = None, k: int = 8) -> List[Any]:
    """Candidate frames: half from the embedding's ranking and half evenly spaced in time over the lecture (all of them if there are at most ``k``), de-duplicated, in time order.
    The even sample exists so that a weak embedding cannot hide the right frame; the verifier, not the embedding, decides."""
    frames = sorted((u for u in index.units.values() if u.kind.value == "keyframe" and principal.allows(u.acl_scope) and (not lecture_ids or u.lecture_id in lecture_ids)),
                    key=lambda u: (u.lecture_id, u.start_timestamp))
    if len(frames) <= k:
        return frames
    chosen: Dict[str, Any] = {}
    if qvec is not None:
        qn = np.asarray(qvec, dtype=np.float64) / np.linalg.norm(qvec)
        for u in sorted(frames, key=lambda u: -float(np.dot(qn, index.vec[u.item_id])))[: k // 2]:
            chosen[u.item_id] = u
    step = len(frames) / float(k - len(chosen))
    i = 0.0
    while len(chosen) < k and i < len(frames):
        chosen.setdefault(frames[int(i)].item_id, frames[int(i)])
        i += step
    return sorted(chosen.values(), key=lambda u: (u.lecture_id, u.start_timestamp))


class FrameVerifier:
    """``verify(frames, condition) -> indexes`` of the frames that satisfy ``condition``.  Real implementation: ``QwenFrameVerifier``."""

    def verify(self, frames: Sequence[Any], condition: str) -> List[int]:
        raise NotImplementedError


class QwenFrameVerifier(FrameVerifier):
    """The vision-language reader looks at the candidate frames in ONE request (images numbered in order) and names the numbers that show the condition."""

    def __init__(self, provider: Any, root: Path, max_tokens: int = 40):
        self.provider, self.root, self.max_tokens = provider, Path(root), max_tokens
        self.last_reply: Optional[str] = None

    def prompt(self, n: int, condition: str) -> str:
        return (f"You are given {n} numbered images from one video, in order (image 1 first). Which images show this: \"{condition}\"? "
                f"Reply with only the matching image numbers as a JSON list of integers between 1 and {n}, for example [2, 5], or [] if none matches. Do not explain.")

    def verify(self, frames: Sequence[Any], condition: str) -> List[int]:
        media = [str(self.root / u.image_path) if not Path(u.image_path).is_absolute() else u.image_path for u in frames]
        g = self.provider.generate(self.prompt(len(frames), condition), media=media, max_tokens=self.max_tokens)
        self.last_reply = g.text
        m = re.search(r"\[[^\]]*\]", g.text)
        nums = [int(x) for x in re.findall(r"\d+", m.group(0))] if m else []
        return sorted({n - 1 for n in nums if 1 <= n <= len(frames)})


class ReplayVerifier(FrameVerifier):
    """Replays recorded verifier decisions (condition -> 1-based frame numbers) so a later run can re-test the downstream steps without repeating the verification request."""

    def __init__(self, decisions: Dict[str, List[int]], replies: Optional[Dict[str, str]] = None):
        self.decisions, self.replies, self.last_reply = decisions, replies or {}, None

    def verify(self, frames: Sequence[Any], condition: str) -> List[int]:
        self.last_reply = self.replies.get(condition)
        return sorted({n - 1 for n in self.decisions.get(condition, []) if 1 <= n <= len(frames)})
