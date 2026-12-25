"""Canonical time-aware evidence unit for lecture corpora (payload ``schema_version`` 3), stable ids, moments and links.

Fields that already exist in today's payload (``item_id``, ``source_id``, ``parent_id``, ``modality``, ``start_timestamp``,
``end_timestamp``, ``text``, ``asr_transcript``, ``ocr_text``, ``image_path``, ``media_path``, ``frame_paths``, ``page_number``,
``acl_scope``, embedding versions) keep their names and meaning; times are seconds on the lecture clock.

Ids are **stable**: derived from the lecture and from content-independent coordinates (a time in milliseconds, a page and an
ordinal), never from a counter that depends on what else was ingested.  The same input gives the same ids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 3


class Kind(str, Enum):
    TRANSCRIPT_WINDOW = "transcript_window"
    KEYFRAME = "keyframe"
    NOTES_SECTION = "notes_section"
    SLIDE_PAGE = "slide_page"
    DOC_PAGE = "doc_page"
    DOC_PASSAGE = "doc_passage"
    IMAGE_ASSET = "image_asset"


KIND_CODE = {Kind.TRANSCRIPT_WINDOW: "tw", Kind.KEYFRAME: "kf", Kind.NOTES_SECTION: "ns", Kind.SLIDE_PAGE: "sl",
             Kind.DOC_PAGE: "dp", Kind.DOC_PASSAGE: "dq", Kind.IMAGE_ASSET: "im"}
CODE_KIND = {v: k for k, v in KIND_CODE.items()}
MODALITY = {Kind.TRANSCRIPT_WINDOW: "AUDIO_TRANSCRIPT", Kind.KEYFRAME: "VIDEO_FRAME", Kind.NOTES_SECTION: "TEXT", Kind.SLIDE_PAGE: "PDF_PAGE",
            Kind.DOC_PAGE: "PDF_PAGE", Kind.DOC_PASSAGE: "TEXT", Kind.IMAGE_ASSET: "IMAGE"}
TRANSCRIPT_SOURCES = ("provided_captions", "asr_minicpm", "asr_whisper")
TIMED = (Kind.TRANSCRIPT_WINDOW, Kind.KEYFRAME)
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+:(tw|kf|ns|sl|dp|dq|im):[0-9a-z_-]+$")
MOMENT_RE = re.compile(r"^(?P<lecture>[A-Za-z0-9_.-]+)@(?P<t0>\d+(?:\.\d+)?)-(?P<t1>\d+(?:\.\d+)?)$")


def ms(seconds: float) -> int:
    return int(round(float(seconds) * 1000))


def unit_id(lecture_id: str, kind: Kind, position: str) -> str:
    """``lecture:code:position``; position is a zero-padded millisecond time or ``p<page>s<ordinal>``."""
    return f"{lecture_id}:{KIND_CODE[kind]}:{position}"


def time_position(seconds: float) -> str:
    return f"{ms(seconds):09d}"


def notes_position(page: int, ordinal: int) -> str:
    return f"p{page:03d}s{ordinal:02d}"


def moment_id(lecture_id: str, t0: float, t1: float) -> str:
    """``lecture@t0-t1`` with times in whole seconds (rounded outward), the citation token the reader may emit."""
    a, b = int(t0), int(-(-t1 // 1))
    return f"{lecture_id}@{a}-{b}"


def parse_moment_id(token: str) -> Optional[Tuple[str, float, float]]:
    m = MOMENT_RE.match(token.strip("[] "))
    return (m.group("lecture"), float(m.group("t0")), float(m.group("t1"))) if m else None


class SchemaError(ValueError):
    pass


@dataclass
class Unit:
    item_id: str
    kind: Kind
    course_id: str
    lecture_id: str
    source_id: str
    text: str = ""
    start_timestamp: Optional[float] = None
    end_timestamp: Optional[float] = None
    covered_spans: List[Tuple[float, float]] = field(default_factory=list)
    parent_id: Optional[str] = None
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    image_path: Optional[str] = None
    media_path: Optional[str] = None
    frame_paths: List[str] = field(default_factory=list)
    asr_transcript: Optional[str] = None
    ocr_text: Optional[str] = None
    transcript_source: Optional[str] = None
    speakers: List[str] = field(default_factory=list)
    links: Dict[str, List[str]] = field(default_factory=dict)
    link_confidence: Dict[str, float] = field(default_factory=dict)
    asset_ids: List[str] = field(default_factory=list)
    license_keys: List[str] = field(default_factory=list)
    acl_scope: str = ""
    language: str = "en"
    provenance: Dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""
    index_version: str = "v0001"
    embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B"
    embedding_revision: str = "9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda"
    preprocessing_version: str = "p3_lecture_v1"

    @property
    def modality(self) -> str:
        return MODALITY[self.kind]

    @property
    def searchable_text(self) -> str:
        parts = [self.section_title or "", self.text or "", f"OCR: {self.ocr_text}" if self.ocr_text else ""]
        return "\n".join(p.strip() for p in parts if p and p.strip())

    def validate(self) -> List[str]:
        p: List[str] = []
        if not ID_RE.match(self.item_id):
            p.append(f"{self.item_id!r}: not a canonical id")
        else:
            lecture, code, _ = self.item_id.split(":")
            if CODE_KIND.get(code) != self.kind:
                p.append(f"{self.item_id}: id code {code!r} does not match kind {self.kind.value}")
            if self.kind in (*TIMED, Kind.NOTES_SECTION, Kind.SLIDE_PAGE) and lecture != self.lecture_id:
                p.append(f"{self.item_id}: id lecture {lecture!r} differs from lecture_id {self.lecture_id!r}")
        if not self.acl_scope:
            p.append(f"{self.item_id}: acl_scope is required")
        if not self.license_keys or not self.asset_ids:
            p.append(f"{self.item_id}: asset_ids and license_keys are required (provenance)")
        s, e = self.start_timestamp, self.end_timestamp
        if self.kind in TIMED:
            if s is None or e is None or s < 0 or e < s:
                p.append(f"{self.item_id}: a timed unit needs 0 <= start <= end")
        for a, b in self.covered_spans:
            if a < 0 or b < a:
                p.append(f"{self.item_id}: bad covered span ({a}, {b})")
        if self.kind == Kind.TRANSCRIPT_WINDOW:
            if not self.text.strip():
                p.append(f"{self.item_id}: a transcript window needs text")
            if self.transcript_source not in TRANSCRIPT_SOURCES:
                p.append(f"{self.item_id}: transcript_source must be one of {TRANSCRIPT_SOURCES}")
        if self.kind == Kind.KEYFRAME and not self.image_path:
            p.append(f"{self.item_id}: a keyframe needs an image_path")
        if self.kind == Kind.NOTES_SECTION:
            if not self.text.strip() or not self.section_title:
                p.append(f"{self.item_id}: a notes section needs a title and text")
            if self.page_number is None:
                p.append(f"{self.item_id}: a notes section needs a page_number")
        if self.kind == Kind.SLIDE_PAGE and (not self.image_path or self.page_number is None):
            p.append(f"{self.item_id}: a slide page needs an image and a page number")
        for key, ids in self.links.items():
            if key not in ("notes_section", "keyframes", "windows"):
                p.append(f"{self.item_id}: unknown link kind {key!r}")
            for other in ids:
                if not ID_RE.match(other):
                    p.append(f"{self.item_id}: link target {other!r} is not a canonical id")
        for target, c in self.link_confidence.items():
            if not 0.0 <= c <= 1.0:
                p.append(f"{self.item_id}: link confidence for {target} outside 0..1")
        return p

    def to_payload(self) -> Dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["modality"] = self.modality
        d["covered_spans"] = [list(x) for x in self.covered_spans]
        d["schema_version"] = SCHEMA_VERSION
        d["source_name"] = self.lecture_id
        d["start_timestamp"], d["end_timestamp"] = self.start_timestamp, self.end_timestamp
        return {k: v for k, v in d.items() if v not in (None, [], {}, "")}

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "Unit":
        d = dict(payload)
        for drop in ("modality", "schema_version", "source_name"):
            d.pop(drop, None)
        d["kind"] = Kind(d["kind"])
        d["covered_spans"] = [tuple(x) for x in d.get("covered_spans", [])]
        allowed = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in allowed})


@dataclass
class Moment:
    """Query-time grouping of units that describe one stretch of a lecture."""

    moment_id: str
    lecture_id: str
    t0: Optional[float]                # None for a standalone document moment (notes with no time span)
    t1: Optional[float]
    score: float = 0.0
    units: List[str] = field(default_factory=list)
    kinds: List[str] = field(default_factory=list)
    notes_section: Optional[str] = None
    links_used: List[Dict[str, Any]] = field(default_factory=list)
    completeness: Optional[float] = None
    seed_kinds: List[str] = field(default_factory=list)   # the kinds of candidate that founded the moment (transcript_window, keyframe, notes_section): what its score rests on
    standalone: bool = False           # document evidence (a notes section) delivered under its own section/page citation, with no video timestamp

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["t0"], d["t1"] = self.t0, self.t1
        return d


def json_schema() -> Dict[str, Any]:
    """A JSON Schema of the payload, for documentation and for validating stored files."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Lecture evidence unit", "type": "object",
        "required": ["item_id", "kind", "course_id", "lecture_id", "source_id", "acl_scope", "asset_ids", "license_keys", "schema_version"],
        "properties": {
            "item_id": {"type": "string", "pattern": ID_RE.pattern},
            "kind": {"enum": [k.value for k in Kind]},
            "modality": {"enum": sorted(set(MODALITY.values()))},
            "start_timestamp": {"type": "number", "minimum": 0}, "end_timestamp": {"type": "number", "minimum": 0},
            "covered_spans": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
            "transcript_source": {"enum": list(TRANSCRIPT_SOURCES)},
            "links": {"type": "object", "propertyNames": {"enum": ["notes_section", "keyframes", "windows"]}},
            "asset_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "license_keys": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "acl_scope": {"type": "string", "minLength": 1},
            "schema_version": {"const": SCHEMA_VERSION},
        },
    }
