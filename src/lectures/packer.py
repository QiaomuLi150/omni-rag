"""Pack moments into the 8,192-token Qwen context (SDD 9.3): text first, then as many frames as fit, nothing dropped silently.

``available = context - answer - scaffold - safety``; the transcript/notes text may take at most ``text_cap`` of it, frames take the rest
(each ``round(w/32) * round(h/32)`` tokens plus a few special tokens: the measured Qwen3-VL rule).  A frame that does not fit at its
size is tried smaller before it is dropped.  Every cut is recorded in ``dropped`` / ``truncated`` with a reason, so the response can
say what the reader did not get.  Moments are packed in score order; their blocks keep time order and carry the citation token
``[lecture@t0-t1]`` the reader may emit and the verifier checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .moments import Assembly
from .schema import Kind, Unit

CHARS_PER_TOKEN = 2.8              # the conservative planning ratio of the existing packager
IMAGE_SPECIAL_TOKENS = 10


def text_tokens(text: str) -> int:
    return int(-(-len(text) // CHARS_PER_TOKEN))


def image_tokens(width: int, height: int) -> int:
    return round(width / 32) * round(height / 32) + IMAGE_SPECIAL_TOKENS


def fit_size(width: int, height: int, scale: float) -> Tuple[int, int]:
    """Size after scaling, snapped to multiples of 32 (what the processor does) and at least 32."""
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


@dataclass
class PackConfig:
    context: int = 8192
    answer: int = 640            # the reader's generation allowance (reader.READER_MAX_TOKENS): the prompt must leave room for a complete answer
    scaffold: int = 900
    safety: int = 250
    text_cap: int = 3200
    max_images: int = 8
    scales: Tuple[float, ...] = (1.0, 0.75, 0.5)
    max_side: int = 768

    @property
    def available(self) -> int:
        return self.context - self.answer - self.scaffold - self.safety


@dataclass
class PackedFrame:
    unit_id: str
    moment: str
    t: float
    path: str
    width: int
    height: int
    tokens: int
    caption: str


@dataclass
class Packed:
    blocks: List[Dict[str, Any]]
    frames: List[PackedFrame]
    text_tokens: int
    image_tokens: int
    dropped: List[Dict[str, Any]] = field(default_factory=list)
    truncated: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.text_tokens + self.image_tokens

    @property
    def degraded(self) -> bool:
        return bool(self.dropped or self.truncated)

    def to_dict(self) -> Dict[str, Any]:
        return {"text_tokens": self.text_tokens, "image_tokens": self.image_tokens, "frames": [f.__dict__ for f in self.frames], "dropped": self.dropped,
                "truncated": self.truncated, "degraded": self.degraded, "moments": [b["moment"] for b in self.blocks],
                "units_sent": [u for b in self.blocks for u in b["units"]]}


def _clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _unit_line(u: Unit, text: str) -> str:
    """One line of evidence, labelled with what it is: notes, or speech (the transcript of what the lecturer said, with its time).  Without the label a model asked what the speaker
    said does not recognise a bare timestamped sentence as speech (measured: Qwen abstained on exactly such questions)."""
    if u.kind == Kind.NOTES_SECTION:
        return f"Notes, {u.section_title}: {text}"
    who = f" of {', '.join(u.speakers)}" if u.speakers else ""
    return f"Speech{who} ({_clock(u.start_timestamp)}-{_clock(u.end_timestamp)}): {text}"


def _block_text(moment_id: str, title: str, units: Sequence[Unit], keep: Dict[str, str]) -> str:
    return "\n".join([f"[{moment_id}] {title}"] + [_unit_line(u, keep[u.item_id]) for u in units if u.item_id in keep])


def pack(assembly: Assembly, cfg: PackConfig = PackConfig(), image_size: Callable[[str], Tuple[int, int]] = lambda p: (640, 360),
         lecture_titles: Optional[Dict[str, str]] = None) -> Packed:
    dropped: List[Dict[str, Any]] = []
    truncated: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []
    used = 0
    # a standalone notes block is short and has no other chance of being read: it is budgeted FIRST, and placed after the timed moments in the prompt
    ordered = [m for m in assembly.moments if m.standalone] + [m for m in assembly.moments if not m.standalone]
    for mom in ordered:
        units = assembly.evidence[mom.moment_id]
        if mom.standalone:                                              # document evidence: a section and page, no video time
            n = units[0]
            title = f"{(lecture_titles or {}).get(mom.lecture_id, mom.lecture_id)}, lecture notes, section \"{n.section_title}\"" + (f", page {n.page_number}" if n.page_number else "") + " (no video timestamp)"
        else:
            title = f"{(lecture_titles or {}).get(mom.lecture_id, mom.lecture_id)}, {_clock(mom.t0)}-{_clock(mom.t1)}"
        texts = {u.item_id: (u.text or "").strip() for u in units if u.kind in (Kind.NOTES_SECTION, Kind.TRANSCRIPT_WINDOW) and (u.text or "").strip()}
        header = text_tokens(f"[{mom.moment_id}] {title}") + 1
        remaining = cfg.text_cap - used - header
        if remaining <= 0:
            dropped.append({"moment": mom.moment_id, "reason": "TEXT_BUDGET", "units": list(texts)})
            continue
        keep: Dict[str, str] = {}
        order = [u.item_id for u in units if u.item_id in texts]
        center = 0.0 if mom.standalone else (mom.t0 + mom.t1) / 2.0
        by_distance = sorted((u for u in units if u.item_id in texts),
                             key=lambda u: (u.kind != Kind.NOTES_SECTION, abs(((u.start_timestamp or center) + (u.end_timestamp or center)) / 2.0 - center)))
        for u in by_distance:                           # notes first, then the speech nearest the centre of the moment
            t = texts[u.item_id]
            prefix = len(_unit_line(u, ""))
            cost = text_tokens(_unit_line(u, t)) + 1    # +1: the newline
            if cost <= remaining:
                keep[u.item_id] = t
                remaining -= cost
            elif remaining > 60:
                cut = int((remaining - 2) * CHARS_PER_TOKEN) - prefix - 3
                keep[u.item_id] = t[:max(0, cut)].rsplit(" ", 1)[0] + " …"
                truncated.append({"moment": mom.moment_id, "unit": u.item_id, "kept_chars": len(keep[u.item_id]), "of": len(t)})
                remaining = 0
            else:
                dropped.append({"moment": mom.moment_id, "unit": u.item_id, "reason": "TEXT_BUDGET"})
        keep = {i: keep[i] for i in order if i in keep}
        text = _block_text(mom.moment_id, title, units, keep)
        used += text_tokens(text) + 1
        blocks.append({"moment": mom.moment_id, "text": text, "units": list(keep), "frames": [u.item_id for u in units if u.kind == Kind.KEYFRAME]})

    pos = {m.moment_id: i for i, m in enumerate(assembly.moments)}
    blocks.sort(key=lambda b: pos[b["moment"]])
    budget = cfg.available - used
    frames: List[PackedFrame] = []
    spent = 0
    # round-robin over the moments in score order: the best moment's first frame, the second moment's first frame, ...
    queues = [[u for u in assembly.evidence[b["moment"]] if u.kind == Kind.KEYFRAME and u.image_path] for b in blocks]
    turn = 0
    while any(queues) and len(frames) < cfg.max_images:
        q = queues[turn % len(queues)]
        turn += 1
        if not q:
            continue
        u = q.pop(0)
        if any(f.unit_id == u.item_id for f in frames):                 # one image per frame: a frame linked to two overlapping moments is sent once (with the first)
            dropped.append({"moment": blocks[(turn - 1) % len(blocks)]["moment"], "unit": u.item_id, "reason": "SAME_FRAME_ALREADY_SENT"})
            continue
        w0, h0 = image_size(u.image_path)
        base = min(1.0, cfg.max_side / float(max(w0, h0)))
        placed = False
        for s in cfg.scales:
            w, h = fit_size(w0, h0, base * s)
            cost = image_tokens(w, h)
            if spent + cost <= budget:
                mom_id = blocks[(turn - 1) % len(blocks)]["moment"]
                frames.append(PackedFrame(u.item_id, mom_id, u.start_timestamp, u.image_path, w, h, cost, f"[frame {_clock(u.start_timestamp)}]"))
                spent += cost
                placed = True
                break
        if not placed:
            dropped.append({"moment": blocks[(turn - 1) % len(blocks)]["moment"], "unit": u.item_id, "reason": "IMAGE_BUDGET"})
    for q in queues:
        for u in q:
            dropped.append({"unit": u.item_id, "reason": "MAX_IMAGES"})
    frames.sort(key=lambda f: (f.moment, f.t))
    return Packed(blocks, frames, used, spent, dropped, truncated)
