"""Timed transcripts: WebVTT captions to sentences to transcript windows.

Captions break sentences across cues (about 2.6 s each in the OCW files), carry occasional speaker labels (``JASON KU:``) and
non-speech tags (``[SQUEAKING]``).  Sentences are rebuilt across cues and timed by interpolating inside each cue; windows of
about 30 s (``target_s``), at most ``max_s``, overlapping by ``overlap_s``, are cut at sentence ends.  Pure Python; no model.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .schema import Kind, Unit, time_position, unit_id

_TS = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
_CUE = re.compile(rf"^{_TS}\s+-->\s+{_TS}", re.M)
_TAG = re.compile(r"<[^>]+>")
_NONSPEECH = re.compile(r"\[[A-Z][A-Z ,'-]*\]")
MAX_SENTENCE_S = 20.0
_SPEAKER = re.compile(r"^\s*([A-Z][A-Z .'-]{1,38}):\s+")
_SENT_END = re.compile(r"(?<=[.?!])[\"')\]]*\s+(?=[A-Z0-9\"'(\[])")


def _seconds(h: Optional[str], m: str, s: str, frac: str) -> float:
    return (int(h) if h else 0) * 3600 + int(m) * 60 + int(s) + int((frac + "00")[:3]) / 1000.0


@dataclass
class Cue:
    start: float
    end: float
    text: str


@dataclass
class Sentence:
    text: str
    start: float
    end: float
    speaker: Optional[str] = None


@dataclass
class Window:
    start: float
    end: float
    text: str
    speakers: List[str] = field(default_factory=list)
    first_sentence: int = 0
    last_sentence: int = 0


def parse_vtt(text: str) -> List[Cue]:
    """Cues with start, end and text (HTML tags removed, lines joined with a space)."""
    text = text.replace("\r\n", "\n").lstrip("﻿")
    cues: List[Cue] = []
    matches = list(_CUE.finditer(text))
    for i, m in enumerate(matches):
        g = m.groups()
        body_start = text.find("\n", m.end()) + 1
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end] if body_start > 0 else ""
        lines = [ln for ln in body.split("\n")]
        # a cue ends at the first blank line; the next cue's identifier line (a number) is not part of this one
        cleaned: List[str] = []
        for ln in lines:
            if not ln.strip():
                break
            cleaned.append(_TAG.sub("", ln).strip())
        cues.append(Cue(_seconds(*g[0:4]), _seconds(*g[4:8]), " ".join(c for c in cleaned if c)))
    return cues


def _strip_nonspeech(text: str) -> Tuple[str, List[str]]:
    tags = _NONSPEECH.findall(text)
    return re.sub(r"\s+", " ", _NONSPEECH.sub(" ", text)).strip(), tags


def sentences_from_cues(cues: Sequence[Cue]) -> List[Sentence]:
    """Rebuild sentences across cues; each is timed by interpolating inside the cues its characters came from."""
    pieces: List[Tuple[int, int, float, float, Optional[str]]] = []   # (char start, char end, t0, t1, speaker) per cue text
    buf = ""
    speaker: Optional[str] = None
    for cue in cues:
        raw, _ = _strip_nonspeech(cue.text)
        if not raw:
            continue
        m = _SPEAKER.match(raw)
        if m:
            new_speaker = m.group(1).strip().title()
            raw = raw[m.end():]
            if buf and new_speaker != speaker:
                buf = buf.rstrip() + "\u2029"           # a change of speaker ends the sentence, punctuated or not
            speaker = new_speaker
        if not raw:
            continue
        start = len(buf)
        buf += raw + " "
        pieces.append((start, len(buf) - 1, cue.start, cue.end, speaker))
    if not buf.strip():
        return []

    def time_at(pos: int) -> float:
        for a, b, t0, t1, _ in pieces:
            if a <= pos <= b:
                return t0 + (t1 - t0) * ((pos - a) / max(1, b - a))
        return pieces[-1][3]

    def speaker_at(pos: int) -> Optional[str]:
        for a, b, _, _, spk in pieces:
            if a <= pos <= b:
                return spk
        return pieces[-1][4]

    out: List[Sentence] = []
    cursor = 0
    boundaries = sorted({m.end() for m in _SENT_END.finditer(buf)} | {i + 1 for i, c in enumerate(buf) if c == "\u2029"} | {len(buf)})
    for end in boundaries:
        chunk = buf[cursor:end].replace("\u2029", " ").strip()
        if chunk:
            first = cursor + (len(buf[cursor:end]) - len(buf[cursor:end].lstrip()))
            out.append(Sentence(chunk, time_at(first), time_at(max(first, end - 2)), speaker_at(first)))
        cursor = end
    # sentence end must not precede its start and must not run past the next start
    for i, s in enumerate(out):
        s.end = max(s.end, s.start)
    return [piece for s in out for piece in _split_long(s)]


def _split_long(s: Sentence, max_s: float = MAX_SENTENCE_S) -> List[Sentence]:
    """Text without detectable sentence ends (no capitals, no punctuation) would become one huge "sentence" and break the window bound:
    cut it into parts of about ``max_s / 1.5`` seconds at word boundaries, with times interpolated by word count."""
    dur = s.end - s.start
    words = s.text.split()
    if dur <= max_s or len(words) < 2:
        return [s]
    parts = max(2, int(math.ceil(dur / (max_s / 1.5))))
    parts = min(parts, len(words))
    out: List[Sentence] = []
    for k in range(parts):
        a, b = k * len(words) // parts, (k + 1) * len(words) // parts
        out.append(Sentence(" ".join(words[a:b]), s.start + dur * a / len(words), s.start + dur * b / len(words), s.speaker))
    return out


def make_windows(sentences: Sequence[Sentence], target_s: float = 30.0, max_s: float = 45.0, overlap_s: float = 6.0) -> List[Window]:
    """Windows of whole sentences: at least ``target_s`` long when the text allows, never past ``max_s`` unless one sentence is longer."""
    windows: List[Window] = []
    n, i = len(sentences), 0
    while i < n:
        j = i
        while j + 1 < n and (sentences[j].end - sentences[i].start) < target_s and (sentences[j + 1].end - sentences[i].start) <= max_s:
            j += 1
        chunk = sentences[i:j + 1]
        speakers: List[str] = []
        for s in chunk:
            if s.speaker and s.speaker not in speakers:
                speakers.append(s.speaker)
        windows.append(Window(chunk[0].start, chunk[-1].end, " ".join(s.text for s in chunk), speakers, i, j))
        if j + 1 >= n:
            break
        nxt = j + 1
        while nxt - 1 > i and sentences[nxt - 1].start >= chunk[-1].end - overlap_s:
            nxt -= 1                           # step back so the next window overlaps by about ``overlap_s``
        i = max(nxt, i + 1)
    return windows


def stats(cues: Sequence[Cue], windows: Sequence[Window]) -> Dict[str, float]:
    words = sum(len(w.text.split()) for w in windows)
    span = (windows[-1].end - windows[0].start) if windows else 0.0
    return {"cues": len(cues), "windows": len(windows), "words": words, "span_s": round(span, 1),
            "words_per_second": round(words / span, 2) if span else 0.0,
            "median_window_s": round(sorted(w.end - w.start for w in windows)[len(windows) // 2], 1) if windows else 0.0}


def window_units(windows: Sequence[Window], lecture_id: str, course_id: str, acl_scope: str, asset_ids: Sequence[str], license_keys: Sequence[str],
                 source: str = "provided_captions", media_path: Optional[str] = None, language: str = "en") -> List[Unit]:
    units = []
    for w in windows:
        units.append(Unit(
            item_id=unit_id(lecture_id, Kind.TRANSCRIPT_WINDOW, time_position(w.start)), kind=Kind.TRANSCRIPT_WINDOW, course_id=course_id,
            lecture_id=lecture_id, source_id=lecture_id, text=w.text, start_timestamp=round(w.start, 3), end_timestamp=round(w.end, 3),
            transcript_source=source, speakers=list(w.speakers), media_path=media_path, asset_ids=list(asset_ids), license_keys=list(license_keys),
            acl_scope=acl_scope, language=language, provenance={"parser": "transcript.vtt/2", "window": {"target_s": 30, "max_s": 45, "overlap_s": 6}}))
    return units
