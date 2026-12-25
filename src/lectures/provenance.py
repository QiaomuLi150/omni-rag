"""Source provenance and licence tracking for every asset a lecture unit is derived from.

A unit is searchable evidence only if the asset it came from has a recorded origin (where it was fetched, when, what
bytes), a licence that permits the use, and the attribution the licence requires.  Deletion and retention (see
``retention.py``) work from these records.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Licences the project knows how to handle.  ``noncommercial`` and ``share_alike`` are the conditions that matter for use:
# a noncommercial research corpus may hold NC material; derivatives (transcripts windows, frames, vectors) inherit SA.
LICENSES: Dict[str, Dict[str, Any]] = {
    "CC-BY-NC-SA-4.0": {
        "name": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
        "url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "attribution_required": True, "noncommercial": True, "share_alike": True,
    },
    "CC-BY-4.0": {
        "name": "Creative Commons Attribution 4.0 International",
        "url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution_required": True, "noncommercial": False, "share_alike": False,
    },
    "OWNED": {"name": "Owned by the operator", "url": "", "attribution_required": False, "noncommercial": False, "share_alike": False},
}

ROLES = ("video", "audio", "transcript_vtt", "transcript_pdf", "notes_pdf", "slides_pdf", "document", "image")


class ProvenanceError(ValueError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Asset:
    """One fetched file and where it came from."""

    asset_id: str
    lecture_id: Optional[str]
    role: str
    path: str                      # relative to the corpus folder
    source_url: str                # the file's own URL
    source_page: str               # the page that presented it (the citation target for a human)
    retrieved_utc: str
    bytes: int
    sha256: str
    license: str                   # key of LICENSES
    attribution: str
    http: Dict[str, Optional[str]] = field(default_factory=dict)   # etag, last-modified, content-type at fetch time
    notes: str = ""

    def validate(self) -> List[str]:
        problems = []
        if self.role not in ROLES:
            problems.append(f"{self.asset_id}: unknown role {self.role!r}")
        if self.license not in LICENSES:
            problems.append(f"{self.asset_id}: unknown licence {self.license!r}")
        elif LICENSES[self.license]["attribution_required"] and not self.attribution.strip():
            problems.append(f"{self.asset_id}: the licence requires an attribution")
        if len(self.sha256) != 64:
            problems.append(f"{self.asset_id}: sha256 missing")
        if not self.source_url.startswith(("http://", "https://", "file://")):
            problems.append(f"{self.asset_id}: no source url")
        if self.bytes <= 0:
            problems.append(f"{self.asset_id}: empty file")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorpusManifest:
    corpus_id: str
    title: str
    description: str
    purpose: str                   # e.g. "noncommercial research"
    assets: List[Asset]
    created_utc: str
    schema: int = 1

    def validate(self) -> List[str]:
        problems: List[str] = []
        seen = set()
        for asset in self.assets:
            if asset.asset_id in seen:
                problems.append(f"duplicate asset id {asset.asset_id}")
            seen.add(asset.asset_id)
            problems += asset.validate()
        for asset in self.assets:
            spec = LICENSES.get(asset.license)
            if spec and spec["noncommercial"] and "noncommercial" not in self.purpose.lower():
                problems.append(f"{asset.asset_id}: licence {asset.license} is noncommercial but the corpus purpose is {self.purpose!r}")
        return problems

    def verify_files(self, root: Path) -> List[str]:
        """Re-hash every file on disk against the manifest."""
        problems = []
        for asset in self.assets:
            path = root / asset.path
            if not path.exists():
                problems.append(f"{asset.asset_id}: file missing ({asset.path})")
            elif path.stat().st_size != asset.bytes or sha256_file(path) != asset.sha256:
                problems.append(f"{asset.asset_id}: file differs from the manifest")
        return problems

    def by_lecture(self, lecture_id: str) -> List[Asset]:
        return [a for a in self.assets if a.lecture_id == lecture_id]

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": self.schema, "corpus_id": self.corpus_id, "title": self.title, "description": self.description, "purpose": self.purpose,
                "created_utc": self.created_utc, "licenses": {k: LICENSES[k] for k in sorted({a.license for a in self.assets})},
                "assets": [a.to_dict() for a in self.assets]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CorpusManifest":
        return cls(corpus_id=data["corpus_id"], title=data["title"], description=data.get("description", ""), purpose=data["purpose"],
                   assets=[Asset(**a) for a in data["assets"]], created_utc=data["created_utc"], schema=data.get("schema", 1))

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=False) + "\n")

    @classmethod
    def read(cls, path: Path) -> "CorpusManifest":
        return cls.from_dict(json.loads(path.read_text()))


def attribution_text(license_key: str, title: str, holder: str, source_page: str, authors: str = "") -> str:
    """The credit line a CC licence asks for: title, credit (authors and holder), source link, licence name and link."""
    spec = LICENSES[license_key]
    credit = f"{authors}, {holder}" if authors else holder
    return f'"{title}", {credit}, {source_page}, licensed under {spec["name"]} ({spec["url"]})'
