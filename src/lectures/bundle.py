"""The lecture bundle: what a course contains and where each file came from.

A bundle names lectures (video or audio, captions, notes, slides, readings) by paths relative to the bundle folder and by the
ids of their provenance records.  It **does not load** if a file is missing or outside the allowed roots, an asset has no
provenance record, a record belongs to another lecture, or a licence does not permit the declared purpose.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .provenance import CorpusManifest

PRESENTATIONS = ("slides", "blackboard", "whiteboard", "screen", "talking_head", "mixed")
SCOPE_RE = re.compile(r"^course:[a-z0-9_.-]+$")
ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class BundleError(ValueError):
    def __init__(self, problems: List[str]):
        super().__init__("; ".join(problems[:8]) + (f" (+{len(problems) - 8} more)" if len(problems) > 8 else ""))
        self.problems = problems


@dataclass
class LectureEntry:
    lecture_id: str
    title: str
    video: Optional[str] = None
    audio: Optional[str] = None
    audio_offset_ms: int = 0
    captions: Optional[str] = None
    notes: List[str] = field(default_factory=list)
    slides: Optional[str] = None
    presentation: str = "mixed"
    assets: List[str] = field(default_factory=list)
    acl_scope: str = ""


@dataclass
class Bundle:
    schema: int
    course_id: str
    title: str
    language: str
    corpus_id: str
    purpose: str
    lectures: List[LectureEntry]
    documents: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def lecture(self, lecture_id: str) -> LectureEntry:
        for entry in self.lectures:
            if entry.lecture_id == lecture_id:
                return entry
        raise KeyError(lecture_id)


def _inside(path: Path, roots: Sequence[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved == r.resolve() or r.resolve() in resolved.parents for r in roots)


def validate(bundle: Bundle, manifest: CorpusManifest, root: Path, allowed_roots: Optional[Sequence[Path]] = None) -> List[str]:
    """Every reason the bundle cannot be used (empty = loadable)."""
    problems: List[str] = list(manifest.validate())
    allowed = list(allowed_roots) if allowed_roots else [root]
    if bundle.corpus_id != manifest.corpus_id:
        problems.append(f"bundle corpus_id {bundle.corpus_id!r} differs from the manifest's {manifest.corpus_id!r}")
    if bundle.purpose.strip().lower() != manifest.purpose.strip().lower():
        problems.append("bundle purpose differs from the manifest purpose")
    if not ID_RE.match(bundle.course_id):
        problems.append(f"bad course_id {bundle.course_id!r}")
    seen = set()
    by_id = {a.asset_id: a for a in manifest.assets}
    for entry in bundle.lectures:
        where = entry.lecture_id
        if not ID_RE.match(entry.lecture_id):
            problems.append(f"bad lecture_id {entry.lecture_id!r}")
        if entry.lecture_id in seen:
            problems.append(f"duplicate lecture_id {entry.lecture_id}")
        seen.add(entry.lecture_id)
        if entry.presentation not in PRESENTATIONS:
            problems.append(f"{where}: presentation {entry.presentation!r} not in {PRESENTATIONS}")
        if not SCOPE_RE.match(entry.acl_scope or ""):
            problems.append(f"{where}: acl_scope must look like 'course:<id>'")
        if not (entry.video or entry.audio):
            problems.append(f"{where}: needs a video or an audio file")
        if entry.audio and not isinstance(entry.audio_offset_ms, int):
            problems.append(f"{where}: audio_offset_ms must be an integer")
        for rel in [entry.video, entry.audio, entry.captions, entry.slides, *entry.notes]:
            if not rel:
                continue
            path = root / rel
            if not path.exists():
                problems.append(f"{where}: file missing: {rel}")
            elif not _inside(path, allowed):
                problems.append(f"{where}: file outside the allowed roots: {rel}")
        if not entry.assets:
            problems.append(f"{where}: no provenance records named")
        for aid in entry.assets:
            asset = by_id.get(aid)
            if asset is None:
                problems.append(f"{where}: asset {aid} has no provenance record")
            elif asset.lecture_id != entry.lecture_id:
                problems.append(f"{where}: asset {aid} belongs to lecture {asset.lecture_id}")
        used = {a for a in entry.assets if a in by_id}
        paths = {by_id[a].path for a in used}
        for rel in [entry.video, entry.audio, entry.captions, entry.slides, *entry.notes]:
            if rel and rel not in paths:
                problems.append(f"{where}: {rel} is not covered by a named provenance record")
    return problems


def load_bundle(path: Path, manifest: CorpusManifest, allowed_roots: Optional[Sequence[Path]] = None) -> Bundle:
    data = json.loads(path.read_text())
    bundle = Bundle(schema=data["schema"], course_id=data["course_id"], title=data["title"], language=data.get("language", "en"), corpus_id=data["corpus_id"],
                    purpose=data["purpose"], lectures=[LectureEntry(**x) for x in data["lectures"]], documents=data.get("documents", []))
    problems = validate(bundle, manifest, path.parent, allowed_roots)
    if problems:
        raise BundleError(problems)
    return bundle


def bundle_from_manifest(manifest: CorpusManifest, course_id: str, title: str, presentation: Dict[str, str], language: str = "en") -> Bundle:
    """Build the bundle of every lecture in a manifest (video, captions, notes), with ``presentation`` declared by the operator per lecture."""
    lectures: List[LectureEntry] = []
    for lecture_id in sorted({a.lecture_id for a in manifest.assets if a.lecture_id}):
        by_role: Dict[str, str] = {}
        ids: List[str] = []
        for a in manifest.by_lecture(lecture_id):
            by_role[a.role] = a.path
            if a.role in ("video", "audio", "transcript_vtt", "notes_pdf", "slides_pdf"):
                ids.append(a.asset_id)
        lectures.append(LectureEntry(
            lecture_id=lecture_id, title=_title(manifest, lecture_id), video=by_role.get("video"), audio=by_role.get("audio"),
            captions=by_role.get("transcript_vtt"), notes=[by_role["notes_pdf"]] if "notes_pdf" in by_role else [], slides=by_role.get("slides_pdf"),
            presentation=presentation.get(lecture_id, "mixed"), assets=sorted(ids), acl_scope=f"course:{course_id}"))
    return Bundle(schema=1, course_id=course_id, title=title, language=language, corpus_id=manifest.corpus_id, purpose=manifest.purpose, lectures=lectures)


def _title(manifest: CorpusManifest, lecture_id: str) -> str:
    for a in manifest.by_lecture(lecture_id):
        m = re.match(r'"(.*?)", ', a.attribution)
        if m:
            return m.group(1)
    return lecture_id
