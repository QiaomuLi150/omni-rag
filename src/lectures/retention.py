"""Retention and deletion of a lecture's data, file side (SDD 11.3).

Deletion is a **plan** then an **action**.  The plan lists, for one lecture: its collection points (through an injected callable, so the
Qdrant side is tested separately), the derivative files (frames, units, clips, caches), the source assets and the manifest entries.  The
action refuses to run while an ingestion job for that lecture is active, writes an *intent* record, removes in the order points ->
derivatives -> assets -> manifest entries, then writes the tombstone (who, when, sha256 of every removed file) to ``deletion_log.jsonl``.
Paths are checked to stay under the corpus root; a plan never reaches outside it.  A retention sweep only **reports** what is past its
``retain_days`` (or whose licence changed); nothing is deleted by it.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .provenance import CorpusManifest, sha256_file


class DeletionRefused(RuntimeError):
    pass


@dataclass
class RetentionPolicy:
    retain_days: int = 365
    delete_on_license_change: bool = True
    grace_days: int = 30

    @classmethod
    def read(cls, path: Path, corpus_id: str) -> "RetentionPolicy":
        data = json.loads(Path(path).read_text())
        entry = {**data.get("default", {}), **data.get("corpora", {}).get(corpus_id, {})}
        return cls(**{k: v for k, v in entry.items() if k in cls.__dataclass_fields__})


@dataclass
class DeletionPlan:
    lecture_id: str
    corpus_root: str
    points: List[str] = field(default_factory=list)
    derivative_files: List[str] = field(default_factory=list)
    derivative_dirs: List[str] = field(default_factory=list)
    asset_files: List[str] = field(default_factory=list)
    manifest_assets: List[str] = field(default_factory=list)
    remove_manifest: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _inside(root: Path, path: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def plan_deletion(root: Path, lecture_id: str, manifest: CorpusManifest, list_points: Optional[Callable[[str], Sequence[str]]] = None,
                  derived_dirname: str = "_derived", keep_sources: bool = False) -> DeletionPlan:
    root = Path(root)
    plan = DeletionPlan(lecture_id=lecture_id, corpus_root=str(root), remove_manifest=not keep_sources)
    plan.points = list(list_points(lecture_id)) if list_points else []
    derived = root / derived_dirname / lecture_id
    if derived.exists():
        plan.derivative_dirs.append(str(derived))
        plan.derivative_files.extend(str(p) for p in sorted(derived.rglob("*")) if p.is_file())
    assets = manifest.by_lecture(lecture_id)
    plan.manifest_assets = [a.asset_id for a in assets]
    if not keep_sources:
        for a in assets:
            p = root / a.path
            if p.exists():
                plan.asset_files.append(str(p))
    for p in plan.derivative_files + plan.asset_files + plan.derivative_dirs:
        if not _inside(root, Path(p)):
            raise DeletionRefused(f"{p} is outside the corpus root")
    return plan


def execute_deletion(plan: DeletionPlan, manifest: CorpusManifest, who: str, log_path: Path, is_active: Callable[[str], bool] = lambda lecture: False,
                     delete_points: Optional[Callable[[Sequence[str]], None]] = None, clock: Callable[[], float] = time.time) -> Dict[str, Any]:
    if is_active(plan.lecture_id):
        raise DeletionRefused(f"an ingestion job for {plan.lecture_id} is active")
    root = Path(plan.corpus_root)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = lambda: datetime.fromtimestamp(clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    hashes: Dict[str, str] = {}
    for p in plan.derivative_files + plan.asset_files:
        if Path(p).is_file():
            hashes[str(Path(p).relative_to(root))] = sha256_file(Path(p))
    with open(log_path, "a") as log:
        log.write(json.dumps({"event": "intent", "lecture_id": plan.lecture_id, "who": who, "when": stamp(), "plan": plan.to_dict()}, sort_keys=True) + "\n")
    if delete_points and plan.points:
        delete_points(plan.points)
    for p in plan.derivative_files:
        Path(p).unlink(missing_ok=True)
    for d in plan.derivative_dirs:
        shutil.rmtree(d, ignore_errors=True)
    for p in plan.asset_files:
        Path(p).unlink(missing_ok=True)
    removed_entries: List[str] = []
    if plan.remove_manifest:
        removed_entries = [a.asset_id for a in manifest.assets if a.asset_id in set(plan.manifest_assets)]
        manifest.assets = [a for a in manifest.assets if a.asset_id not in set(plan.manifest_assets)]
    tomb = {"event": "tombstone", "lecture_id": plan.lecture_id, "who": who, "when": stamp(), "points_removed": len(plan.points),
            "files_removed": len(hashes), "sha256": hashes, "manifest_entries_removed": removed_entries}
    with open(log_path, "a") as log:
        log.write(json.dumps(tomb, sort_keys=True) + "\n")
    return tomb


def retention_report(manifest: CorpusManifest, policy: RetentionPolicy, now: Optional[datetime] = None, license_changed: Sequence[str] = ()) -> Dict[str, Any]:
    """What is past retention (or whose licence changed).  Reports only; deleting is a separate, explicit plan."""
    now = now or datetime.now(timezone.utc)
    due, grace, changed = [], [], []
    for a in manifest.assets:
        retrieved = datetime.strptime(a.retrieved_utc, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        age = (now - retrieved).days
        if age > policy.retain_days + policy.grace_days:
            due.append({"asset_id": a.asset_id, "age_days": age})
        elif age > policy.retain_days:
            grace.append({"asset_id": a.asset_id, "age_days": age})
        if policy.delete_on_license_change and a.license in set(license_changed):
            changed.append({"asset_id": a.asset_id, "license": a.license})
    return {"policy": asdict(policy), "due_for_deletion": due, "in_grace": grace, "license_changed": changed, "assets": len(manifest.assets)}
