"""Which recording or video the MiniCPM reader is given, and what may then be cited.

That reader takes one audio or video file per request.  A piece of evidence
stays, and can be cited, only when its media is in what is sent, or it has text
of its own, which goes into the prompt.  Everything else is withheld with a
reason, recorded the way the Qwen routes record theirs
(:mod:`src.gateway.reader_delivery`).

The highest ranked recording or video decides which file is sent.  If that file
is gone, the next one is not put in its place.

Pure selection: no model is called and no file is read; files are only checked
for existence.  Paths are expected to have passed the media policy already.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.gateway.reader_delivery import ReaderDelivery
from src.prototype.av_transcripts import TRANSCRIPT_KIND

_MODALITIES = {"audio": {"AUDIO"}, "video": {"VIDEO", "VIDEO_SEGMENT", "AUDIO_VIDEO_SEGMENT"}}
_REFUSED_FILE = ("MEDIA_OUTSIDE_ALLOWED_ROOTS", "MEDIA_FILE_MISSING")


@dataclass
class NativeDelivery(ReaderDelivery):
    kind: Optional[str] = None   # "audio" or "video"; None when nothing but text is sent
    path: Optional[str] = None   # the file the reader is given, or that the excerpt is cut from
    excerpt: List[Any] = field(default_factory=list)  # evidence whose time spans are cut from ``path``


def _is(item: Any, kind: str) -> bool:
    return (str(item.modality or "").upper() in _MODALITIES[kind]
            or bool((item.metadata or {}).get(f"{kind}_path")))


def _existing(value: Optional[str]) -> Optional[str]:
    return str(value) if value and Path(str(value)).is_file() else None


def _file(item: Any, kind: str) -> Optional[str]:
    return _existing((item.metadata or {}).get(f"{kind}_path"))


def _same(left: Optional[str], right: Optional[str]) -> bool:
    return bool(left and right) and Path(left).resolve() == Path(right).resolve()


def _text(item: Any) -> str:
    return str(item.text or "").strip()


def _span(item: Any) -> Optional[Tuple[float, float]]:
    start, end = item.start_timestamp, item.end_timestamp
    if start is None or end is None or end <= start:
        return None
    return float(start), float(end)


def _merged(spans: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    merged: List[Tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1e-3:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _within_limits(items: Sequence[Any], max_intervals: int, max_total_s: float) -> List[Any]:
    """The highest ranked of ``items`` whose time spans fit one excerpt.

    Empty when the first of them has no time span: the whole file is then what
    was retrieved.  The first is always kept; a span too long for an excerpt is
    for the excerpt writer to refuse.
    """
    if not items or _span(items[0]) is None:
        return []
    chosen: List[Any] = []
    spans: List[Tuple[float, float]] = []
    for item in items:
        span = _span(item)
        if span is None:
            continue
        merged = _merged(spans + [span])
        if chosen and (len(merged) > max_intervals or sum(end - start for start, end in merged) > max_total_s + 1e-6):
            continue
        chosen.append(item)
        spans = merged
    return chosen


def _identity(item: Any) -> Dict[str, Any]:
    return {"candidate_id": str(item.candidate_id), "source_id": str(item.source_id or item.source_name or ""),
            "page": item.page_number}


def _missing_cause(item: Any, kind: str) -> str:
    state = ((item.metadata or {}).get("media_integrity") or {}).get(kind) or {}
    code = state.get("reason_code")
    return code if code in _REFUSED_FILE else "MEDIA_FILE_MISSING"


def _withheld_reason(item: Any, path: Optional[str], refused: bool) -> str:
    for kind in ("video", "audio"):
        if not _is(item, kind):
            continue
        own = _file(item, kind)
        if own is None:
            return _missing_cause(item, kind)
        if refused:
            return "TOP_MATCH_UNAVAILABLE"
        if _same(own, path):
            return "EXCERPT_LIMIT"
        return f"{kind.upper()}_NOT_SENT"
    return "IMAGE_NOT_SENT" if item.image_path else "NO_READABLE_CONTENT"


def _unsent(item: Any) -> List[Dict[str, Any]]:
    """Recording or video of an item that goes to the reader as text only."""
    rows = []
    for kind in ("audio", "video"):
        if _is(item, kind):
            cause = "ANOTHER_FILE_SENT" if _file(item, kind) else _missing_cause(item, kind)
            rows.append({**_identity(item), "reason": f"{kind.upper()}_NOT_SENT", "cause": cause})
    return rows


def is_transcript(item: Any) -> bool:
    """A recognised speech passage (an evidence item or a retrieval candidate)."""
    metadata = item.get("metadata") if isinstance(item, dict) else getattr(item, "metadata", None)
    return (metadata or {}).get("evidence_kind") == TRANSCRIPT_KIND


# The reranker answers "is this relevant?"; its score is the probability of yes.  Speech passages in saved live
# runs: unrelated sentences reached 0.26 and a word invented from a hum 0.36; answering sentences started at 0.45.
_RELEVANT = 0.4


def _field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def speech_relevance(item: Any) -> Optional[float]:
    """The reranker's score of a speech passage; None when it is not one or was not judged."""
    if not is_transcript(item):
        return None
    status = item.get("rerank_status") if isinstance(item, dict) else (item.metadata or {}).get("rerank_status")
    score = item.get("rerank_score") if isinstance(item, dict) else item.reranker_score
    return float(score) if score is not None and str(status or "").startswith("APPLIED") else None


def _recording(item: Any) -> str:
    """The file a candidate or evidence item comes from, whichever time span of it."""
    return str(_field(item, "candidate_id") or _field(item, "id") or "").split("#")[0].split("@")[0]


def _displace(head: List[Any], tail: List[Any], newcomer: Any) -> None:
    """Put ``newcomer`` (from ``tail``) in place of the lowest ranked sound or picture candidate of
    ``head``.  The first candidate keeps its place."""
    for index in range(len(head) - 1, 0, -1):
        if not is_transcript(head[index]):
            tail.remove(newcomer)
            tail.insert(0, head[index])
            head[index] = newcomer
            return


def arrange_pictured(candidates: Sequence[Any], limit: int) -> List[Any]:
    """Order the candidates of a text-and-image corpus so that a relevant image is not left out by passages.

    When no image is among the first ``limit`` and the reranker judged one relevant, the best such image takes the
    last of those places.  The first candidate keeps its place, and an image judged irrelevant, or not judged, is
    never moved up.
    """
    ordered = list(candidates)
    head, tail = ordered[:limit], ordered[limit:]

    def image(c: Any) -> bool:
        return str(c.get("modality") or "").upper() == "IMAGE"

    def judged(c: Any) -> float:
        applied = str(c.get("rerank_status") or "").startswith("APPLIED")
        return float(c.get("rerank_score") or 0.0) if applied else 0.0

    relevant = [c for c in tail if image(c) and judged(c) >= _RELEVANT]
    if len(head) < 2 or not relevant or any(image(c) for c in head):
        return ordered
    best = max(relevant, key=judged)
    tail = [c for c in tail if c is not best]
    return head[:-1] + [best] + [head[-1]] + tail


def candidate_milliseconds(candidate: Any) -> Optional[Tuple[float, float]]:
    """The time a retrieval candidate covers, or None when it does not say.

    Rows of the text searches carry ``start_ms``; rows of the sound search carry ``start_timestamp`` in seconds.
    """
    start, end = candidate.get("start_ms"), candidate.get("end_ms")
    if start is None or end is None:
        start, end = candidate.get("start_timestamp"), candidate.get("end_timestamp")
        if start is None or end is None:
            return None
        start, end = float(start) * 1000.0, float(end) * 1000.0
    return (float(start), float(end)) if end > start else None


def overlap_ms(window: Any, passage: Any) -> float:
    one, two = candidate_milliseconds(window), candidate_milliseconds(passage)
    return 0.0 if one is None or two is None else max(0.0, min(one[1], two[1]) - max(one[0], two[0]))


def _sound_window(candidate: Any, passage: Any) -> bool:
    """A sound segment of the file the passage was spoken in, whichever time span of it."""
    return (not is_transcript(candidate) and _recording(candidate) == _recording(passage)
            and str(_field(candidate, "modality") or "").upper() == "AUDIO")


def held_ms(candidates: Sequence[Any], passage: Any) -> float:
    """How much of the passage the fullest sound segment among the candidates holds."""
    return max((overlap_ms(c, passage) for c in candidates if _sound_window(c, passage)), default=0.0)


def passage_without_its_sound(candidates: Sequence[Any]) -> Optional[Any]:
    """The most relevant speech passage of a sound file, when no candidate segment holds all the time it was said.

    Sound segments are found by how they sound, which says little about the words in them, so the one a passage
    was spoken in is often not retrieved.  None when there is nothing to add.
    """
    relevant = [c for c in candidates if str(_field(c, "modality") or "").upper() == "AUDIO"
                and (speech_relevance(c) or 0.0) >= _RELEVANT]
    if not relevant:
        return None
    best = max(relevant, key=speech_relevance)
    times = candidate_milliseconds(best)
    if times is None or held_ms(candidates, best) >= times[1] - times[0]:
        return None
    return best


def arrange_spoken(candidates: Sequence[Any], limit: int, want: int = 2) -> List[Any]:
    """Order candidates so that speech passages take places by relevance, not by kind.

    A passage the reranker judged irrelevant goes behind every sound and picture
    candidate.  Up to ``want`` passages judged relevant are among the first
    ``limit``, and so is a sound window of the best one's recording, the one that
    holds most of its time where one holds any.  A passage that was not judged keeps the
    place the first stage gave it.
    """
    irrelevant = [c for c in candidates if (speech_relevance(c) is not None and speech_relevance(c) < _RELEVANT)]
    ordered = [c for c in candidates if not any(c is other for other in irrelevant)] + irrelevant
    head, tail = ordered[:limit], ordered[limit:]
    relevant = [c for c in ordered if (speech_relevance(c) or 0.0) >= _RELEVANT]
    missing = want - sum((speech_relevance(c) or 0.0) >= _RELEVANT for c in head)
    for passage in [c for c in tail if any(c is r for r in relevant)][:max(0, missing)]:
        _displace(head, tail, passage)
    if relevant:
        best = max(relevant, key=speech_relevance)
        holding = [c for c in ordered if _sound_window(c, best) and overlap_ms(c, best) > 0]
        if holding:
            fullest = max(holding, key=lambda c: overlap_ms(c, best))
            if not any(c is fullest for c in head):
                _displace(head, tail, fullest)
            if not any(c is fullest for c in head):
                # Only passages stand after the first place: the lowest one that it does not hold makes room.
                index = next((i for i in range(len(head) - 1, 0, -1) if head[i] is not best), None)
                if index is not None:
                    tail.remove(fullest)
                    tail.insert(0, head[index])
                    head[index] = fullest
        elif not any(_sound_window(c, best) for c in head):
            own = next((c for c in tail if _sound_window(c, best)), None)
            if own is not None:
                _displace(head, tail, own)
    return head + tail


def _asset_window(evidence: Sequence[Any], kind: str) -> Optional[Any]:
    """The retrieved item that names the file the most relevant speech passage was spoken in, if any.

    A picture or sound segment of that file which holds the passage's time comes
    first; of several sound segments, the one that holds most of it.  Without one, a video is named by the passage itself, so that the
    excerpt shows the time it was said; a sound file by any retrieved segment.
    """
    relevant = [item for item in evidence if (speech_relevance(item) or 0.0) >= _RELEVANT]
    if not relevant:
        return None
    best = max(relevant, key=speech_relevance)
    mine = [item for item in evidence if not is_transcript(item) and _is(item, kind)
            and _recording(item) == _recording(best) and _file(item, kind)]
    start, end = best.start_timestamp, best.end_timestamp
    if start is not None and end is not None:
        holding = [item for item in mine if _span(item) and _span(item)[0] < end and start < _span(item)[1]]
        if holding:
            if kind == "video":
                return holding[0]  # the excerpt is cut from all of them; the first ranked leads
            return max(holding, key=lambda item: min(_span(item)[1], end) - max(_span(item)[0], start))
    if kind == "video" and _file(best, kind):
        return best
    return mine[0] if mine else None


def as_delivered(delivery: NativeDelivery, intervals: Sequence[Sequence[float]], duration_s: float,
                 frame_counts: Sequence[int] = ()) -> Tuple[NativeDelivery, List[str], List[Any]]:
    """Cite a video by the time that was delivered, not by the segments that were retrieved.

    The reader sees frames of ``intervals`` and cannot be held to a narrower
    span inside them, so the retrieved segments are replaced by one item per
    delivered interval.  Speech passages keep their own identity and time.
    Returns the delivery, the replaced candidate IDs and the new items.
    """
    shown = [item for item in delivery.evidence
             if str(item.candidate_id) in set(delivery.media_ids) and not is_transcript(item)
             and _span(item) is not None and not (item.metadata or {}).get("attachment")]
    if not shown or not intervals:
        return delivery, [], []
    covered = sum(end - start for start, end in intervals)
    new: List[Any] = []
    for index, (start, end) in enumerate(intervals):
        inside = [item for item in shown if _span(item)[0] < end and start < _span(item)[1]]
        template = inside[0] if inside else shown[0]
        span = _span(template)
        metadata = {**(template.metadata or {}), "localization": "DELIVERED_INTERVAL",
                    "covers_whole_source": bool(duration_s > 0 and covered >= duration_s - 0.5),
                    "retrieved_segments": [str(item.candidate_id) for item in inside]}
        if index < len(frame_counts):
            metadata["frames_in_interval"] = int(frame_counts[index])
        if len(inside) == 1 and abs(span[0] - start) < 0.05 and abs(span[1] - end) < 0.05:
            new.append(replace(template, metadata=metadata))  # delivered exactly as retrieved
            continue
        stem = str(template.candidate_id).split("@")[0]
        identity = f"{stem}@{int(round(start * 1000)):08d}-{int(round(end * 1000)):08d}"
        metadata.update(start_timestamp=float(start), end_timestamp=float(end), citation_token=f"[{identity}]")
        new.append(replace(
            template, candidate_id=identity, evidence_id=identity, citation_token=f"[{identity}]",
            start_timestamp=float(start), end_timestamp=float(end), metadata=metadata,
            text="\n".join(dict.fromkeys(_text(item) for item in inside if _text(item)))))
    replaced = [str(item.candidate_id) for item in shown]
    evidence: List[Any] = []
    for item in delivery.evidence:
        if str(item.candidate_id) not in replaced:
            evidence.append(item)
        elif str(item.candidate_id) == replaced[0]:
            evidence.extend(new)
    result = NativeDelivery(
        evidence=evidence, media=delivery.media,
        media_ids=[i for i in delivery.media_ids if i not in replaced] + [item.candidate_id for item in new],
        withheld=list(delivery.withheld), partial=list(delivery.partial), kind=delivery.kind, path=delivery.path,
        excerpt=delivery.excerpt)
    return result, replaced, new


def plan_native_delivery(
    evidence: Sequence[Any],
    *,
    takes_video: bool,
    input_audio: Optional[str] = None,
    input_video: Optional[str] = None,
    attachments_are_evidence: bool = True,
    retrieved_audio_only: bool = False,
    excerpt_video: bool = True,
    max_intervals: int = 4,
    max_total_s: float = 60.0,
) -> NativeDelivery:
    """Choose the one file to send and the evidence that can be cited for it.

    ``takes_video``: the route can show video.  An attached recording or video
    is what the reader is asked about, so it is sent whole, unless
    ``retrieved_audio_only`` (the attachment is only the search query) or
    attachments do not count as evidence and something was retrieved.
    ``excerpt_video``: of a retrieved video, only the retrieved time spans are
    to be sent; the caller cuts them.
    """
    of = {kind: [item for item in evidence if _is(item, kind)] for kind in ("audio", "video")}
    attached = {"audio": _existing(input_audio), "video": _existing(input_video)}
    if retrieved_audio_only:
        attached = {"audio": None, "video": None}
    elif not attachments_are_evidence:
        attached = {kind: None if of[kind] else value for kind, value in attached.items()}

    if retrieved_audio_only:
        kind: Optional[str] = "audio"
    elif takes_video and (attached["video"] or of["video"]):
        kind = "video"
    elif attached["audio"] or of["audio"]:
        kind = "audio"
    else:
        kind = None

    path: Optional[str] = None
    covered: List[Any] = []
    excerpt: List[Any] = []
    refused = False
    if kind:
        top = of[kind][0] if of[kind] else None
        if attached[kind] is None:
            # A passage judged relevant names the file; its sound or picture goes with it.
            top = _asset_window(evidence, kind) or top
        path = attached[kind] or (_file(top, kind) if top is not None else None)
        if path is not None:
            covered = [item for item in of[kind] if _same(_file(item, kind), path)]
            if kind == "video" and excerpt_video and attached["video"] is None:
                # ``top`` leads, so that the limits cannot drop the time it stands for.
                excerpt = _within_limits(sorted(covered, key=lambda item: item is not top), max_intervals, max_total_s)
                covered = excerpt or covered
        else:
            # The answer has to come from the best match.  Its transcript can
            # still stand for it, except where the recording itself was asked for.
            refused = retrieved_audio_only or (top is not None and not _text(top))

    delivery = NativeDelivery(
        evidence=[], media=[path] if path else [], media_ids=[str(item.candidate_id) for item in covered],
        kind=kind if path else None, path=path, excerpt=excerpt,
    )
    sent = {id(item) for item in covered}
    for item in evidence:
        if id(item) in sent:
            delivery.evidence.append(item)
        elif _text(item) and not refused:
            delivery.evidence.append(item)
            delivery.partial.extend(_unsent(item))
        else:
            delivery.withheld.append({**_identity(item), "reason": _withheld_reason(item, path, refused)})
    return delivery


def without_excerpt(delivery: NativeDelivery, reason: str) -> NativeDelivery:
    """``delivery`` when its video excerpt could not be made: no video is sent at all."""
    lost = {id(item) for item in delivery.excerpt}
    result = NativeDelivery(evidence=[], media=[], media_ids=[], withheld=list(delivery.withheld),
                            partial=list(delivery.partial))
    for item in delivery.evidence:
        if id(item) not in lost:
            result.evidence.append(item)
        elif _text(item):
            result.evidence.append(item)
            result.partial.append({**_identity(item), "reason": "VIDEO_NOT_SENT", "cause": reason})
        else:
            result.withheld.append({**_identity(item), "reason": reason})
    return result


def without_unseen(delivery: NativeDelivery, frame_times: Sequence[float]) -> NativeDelivery:
    """``delivery`` once the excerpt's frames are known: a time span none of them falls in was not shown."""
    unseen = set()
    for item in delivery.excerpt:
        span = _span(item)
        if span is not None and not any(span[0] - 1e-3 <= t <= span[1] + 1e-3 for t in frame_times):
            unseen.add(id(item))
    if not unseen:
        return delivery
    gone = {str(item.candidate_id) for item in delivery.excerpt if id(item) in unseen}
    result = NativeDelivery(
        evidence=[], media=delivery.media, media_ids=[i for i in delivery.media_ids if i not in gone],
        withheld=list(delivery.withheld), partial=list(delivery.partial), kind=delivery.kind, path=delivery.path,
        excerpt=[item for item in delivery.excerpt if id(item) not in unseen],
    )
    for item in delivery.evidence:
        if id(item) not in unseen:
            result.evidence.append(item)
        elif _text(item):
            result.evidence.append(item)
            result.partial.append({**_identity(item), "reason": "VIDEO_NOT_SENT", "cause": "NO_FRAME_IN_INTERVAL"})
        else:
            result.withheld.append({**_identity(item), "reason": "NO_FRAME_IN_INTERVAL"})
    return result


def excerpt_note(file_name: str, intervals: Sequence[Sequence[float]], frame_counts: Sequence[int]) -> str:
    """What the reader is told about the excerpt it is shown: which times, and that gaps are gaps."""
    if len(intervals) == 1:
        start, end = intervals[0]
        return f"The excerpt shows source time {start:.1f}–{end:.1f} s of {file_name}."
    parts, first = [], 1
    for (start, end), count in zip(intervals, frame_counts):
        parts.append(f"frames {first}–{first + count - 1} show {start:.1f}–{end:.1f} s")
        first += count
    return (f"The excerpt joins {len(intervals)} separate parts of {file_name}: " + "; ".join(parts)
            + ". Time is skipped between the parts, so do not read them as one continuous event.")
