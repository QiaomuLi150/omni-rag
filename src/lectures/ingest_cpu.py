"""CPU-only ingestion of lecture bundles into canonical units (P0): no model, no GPU, no network, no vectors.

Per lecture, as one resumable job of the durable queue (``jobs.py``), in stages whose artifacts are written atomically before the stage is
recorded:

    transcript  provided captions -> sentences -> 30 s windows            windows.jsonl
    notes       typed notes PDF   -> sections                              notes.jsonl
    align       windows <-> notes sections (monotone-with-revisit DP)      windows_aligned.jsonl, notes_aligned.jsonl, alignment.json
    keyframes   stable / change frames, deduplicated, JPEG                 keyframes.jsonl, frames/
    link        window <-> frames, frame <-> window <-> notes section      units.jsonl
    write       validate every unit, hash, count the embedding workload    ingest_manifest.json

Everything lands in ``<root>/_derived/<lecture_id>/``.  The ingest manifest records the counts, hashes and configuration of the run and
the *embedding workload* the later (GPU) stage would need, so a request to the owner can quote exact numbers.  Embedding, ASR and the
index writer are later phases and are not started here.

    python -m src.lectures.ingest_cpu --root data/lectures/ocw_6006_s2020 [--lectures ocw6006s20_l01 ...] [--reuse-frames]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import align as al, keyframes as kf, licensecheck as lc, notes as nt, transcript as tr  # noqa: E402
from src.lectures.bundle import Bundle, LectureEntry, load_bundle  # noqa: E402
from src.lectures.jobs import Job, JobQueue, run_job  # noqa: E402
from src.lectures.moments import build_links  # noqa: E402
from src.lectures.provenance import CorpusManifest, sha256_file  # noqa: E402
from src.lectures.schema import Kind, Unit  # noqa: E402

PIPELINE_VERSION = "ingest_cpu/4"
STAGES = ["transcript", "notes", "align", "keyframes", "link", "write"]
EMBED_BATCH = 16


@dataclass
class IngestConfig:
    window_target_s: float = 30.0
    window_max_s: float = 45.0
    window_overlap_s: float = 6.0
    keyframes: bool = True
    keyframe_dedupe_bits: int = 4
    keyframe_max_per_minute: float = 10.0
    keyframe_interval_s: float = 10.0       # the interval frame of the sampler (a short synthetic course needs a shorter one)
    reuse_frames: bool = False             # use JPEGs already in frames/ (the keyframe list is still recomputed from the probes)

    def hash(self) -> str:
        body = json.dumps({"v": PIPELINE_VERSION, **asdict(self), "align": asdict(al.AlignConfig()), "kf": asdict(kf.KeyframeConfig(interval_s=self.keyframe_interval_s, dedupe_bits=self.keyframe_dedupe_bits, max_per_minute=self.keyframe_max_per_minute))}, sort_keys=True, default=list)
        return hashlib.sha256(body.encode()).hexdigest()[:16]


def _write_jsonl(path: Path, units: Sequence[Unit]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as handle:
        for u in units:
            handle.write(json.dumps(u.to_payload(), sort_keys=True) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def _read_jsonl(path: Path) -> List[Unit]:
    return [Unit.from_payload(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def derived_dir(root: Path, lecture_id: str) -> Path:
    return root / "_derived" / lecture_id


class LicenseBlocked(RuntimeError):
    pass


def load_audit(root: Path) -> Optional[Dict[str, Any]]:
    path = Path(root) / "license_audit.json"
    return json.loads(path.read_text()) if path.exists() else None


class LectureContext:
    def __init__(self, root: Path, bundle: Bundle, manifest: CorpusManifest, entry: LectureEntry, cfg: IngestConfig, audit: Optional[Dict[str, Any]] = None):
        self.root, self.bundle, self.manifest, self.entry, self.cfg, self.audit = root, bundle, manifest, entry, cfg, audit
        self.out = derived_dir(root, entry.lecture_id)
        self.by_role = {a.role: a for a in manifest.by_lecture(entry.lecture_id)}

    def provenance(self, role: str) -> Dict[str, List[str]]:
        a = self.by_role[role]
        return {"asset_ids": [a.asset_id], "license_keys": [a.license]}

    def rel(self, path: Path) -> str:
        return str(Path(path).resolve().relative_to(self.root.resolve()))


def stage_transcript(ctx: LectureContext) -> Dict[str, Any]:
    e = ctx.entry
    if not e.captions:
        raise RuntimeError(f"{e.lecture_id}: no captions (ASR is a later, GPU stage)")
    cues = tr.parse_vtt((ctx.root / e.captions).read_text(encoding="utf-8"))
    windows = tr.make_windows(tr.sentences_from_cues(cues), ctx.cfg.window_target_s, ctx.cfg.window_max_s, ctx.cfg.window_overlap_s)
    prov = ctx.provenance("transcript_vtt")
    units = tr.window_units(windows, e.lecture_id, ctx.bundle.course_id, e.acl_scope, prov["asset_ids"], prov["license_keys"], source="provided_captions",
                            media_path=e.video or e.audio, language=ctx.bundle.language)
    digest = _write_jsonl(ctx.out / "windows.jsonl", units)
    return {"count": len(units), "sha256": digest, "stats": tr.stats(cues, windows)}


def stage_notes(ctx: LectureContext) -> Dict[str, Any]:
    e = ctx.entry
    units: List[Unit] = []
    titles: List[Optional[str]] = []
    prov = ctx.provenance("notes_pdf")
    for rel in e.notes:
        title, sections = nt.parse_notes_pdf(ctx.root / rel)
        titles.append(title)
        units.extend(nt.section_units(sections, e.lecture_id, ctx.bundle.course_id, e.acl_scope, prov["asset_ids"], prov["license_keys"], ctx.bundle.language))
    digest = _write_jsonl(ctx.out / "notes.jsonl", units)
    return {"count": len(units), "sha256": digest, "document_titles": titles}


def stage_align(ctx: LectureContext) -> Dict[str, Any]:
    windows = _read_jsonl(ctx.out / "windows.jsonl")
    notes = _read_jsonl(ctx.out / "notes.jsonl")
    result = al.align([w.text for w in windows], [(w.start_timestamp, w.end_timestamp) for w in windows], [f"{n.section_title}\n{n.text}" for n in notes])
    al.apply_alignment(windows, notes, result)
    _write_jsonl(ctx.out / "windows_aligned.jsonl", windows)
    _write_jsonl(ctx.out / "notes_aligned.jsonl", notes)
    _write_json(ctx.out / "alignment.json", {"summary": result.summary, "labels": [None if l is None else notes[l].item_id for l in result.labels],
                                             "confidence": [round(c, 4) for c in result.confidence],
                                             "spans": {notes[i].item_id: [[round(a, 1), round(b, 1)] for a, b in sp] for i, sp in sorted(result.spans.items())}})
    return result.summary


def stage_keyframes(ctx: LectureContext) -> Dict[str, Any]:
    e = ctx.entry
    prov = ctx.provenance("video")
    if not ctx.cfg.keyframes or not e.video:
        _write_jsonl(ctx.out / "keyframes.jsonl", [])
        return {"count": 0, "skipped": True}
    cfg = kf.KeyframeConfig(interval_s=ctx.cfg.keyframe_interval_s, dedupe_bits=ctx.cfg.keyframe_dedupe_bits, max_per_minute=ctx.cfg.keyframe_max_per_minute)
    frames_dir = ctx.out / "frames"
    probes, duration, fps = kf.probe_video(ctx.root / e.video, cfg.probe_s)
    frames, bits = kf.select_budgeted(probes, duration, cfg)
    if ctx.cfg.reuse_frames and frames_dir.exists():
        for f in frames:
            target = frames_dir / f"kf_{int(round(f.t * 1000)):09d}.jpg"
            f.path = str(target) if target.exists() else None
        if any(f.path is None for f in frames):
            kf.write_frames(ctx.root / e.video, [f for f in frames if f.path is None], frames_dir, cfg)
    else:
        kf.write_frames(ctx.root / e.video, frames, frames_dir, cfg)
    frames = [f for f in frames if f.path]
    for f in frames:
        f.path = ctx.rel(Path(f.path))
    units = kf.keyframe_units(frames, e.lecture_id, ctx.bundle.course_id, e.acl_scope, prov["asset_ids"], prov["license_keys"], media_path=e.video, language=ctx.bundle.language)
    digest = _write_jsonl(ctx.out / "keyframes.jsonl", units)
    reasons: Dict[str, int] = {}
    for f in frames:
        reasons[f.reason] = reasons.get(f.reason, 0) + 1
    return {"count": len(units), "sha256": digest, "duration_s": round(duration, 1), "probes": len(probes), "change_bits_used": bits, "reasons": reasons,
            "unstable_kept": sum(not f.stable for f in frames)}


def stage_link(ctx: LectureContext) -> Dict[str, Any]:
    windows = _read_jsonl(ctx.out / "windows_aligned.jsonl")
    notes = _read_jsonl(ctx.out / "notes_aligned.jsonl")
    frames = _read_jsonl(ctx.out / "keyframes.jsonl")
    build_links(windows, frames, notes)
    units = sorted(windows + notes + frames, key=lambda u: (u.kind.value, u.item_id))
    digest = _write_jsonl(ctx.out / "units.jsonl", units)
    return {"count": len(units), "sha256": digest, "windows_with_frames": sum(1 for w in windows if w.links.get("keyframes")),
            "frames_with_notes": sum(1 for f in frames if f.links.get("notes_section")), "windows_with_notes": sum(1 for w in windows if w.links.get("notes_section"))}


def stage_write(ctx: LectureContext) -> Dict[str, Any]:
    units = _read_jsonl(ctx.out / "units.jsonl")
    problems = [p for u in units for p in u.validate()]
    ids = [u.item_id for u in units]
    if len(set(ids)) != len(ids):
        problems.append("duplicate item ids")
    known = set(ids)
    for u in units:
        for kind, targets in u.links.items():
            problems += [f"{u.item_id}: link to unknown unit {t}" for t in targets if t not in known]
    if problems:
        raise RuntimeError(f"{len(problems)} problems, first: {problems[:5]}")
    for u in units:
        h = hashlib.sha256()
        h.update(u.searchable_text.encode())
        if u.image_path:
            h.update(sha256_file(ctx.root / u.image_path).encode())
        u.content_hash = h.hexdigest()
    digest = _write_jsonl(ctx.out / "units.jsonl", units)
    by_kind: Dict[str, int] = {}
    for u in units:
        by_kind[u.kind.value] = by_kind.get(u.kind.value, 0) + 1
    # what the later embedding stage would send: text for windows and notes, one image (plus OCR text when it exists) per frame
    text_inputs = by_kind.get("transcript_window", 0) + by_kind.get("notes_section", 0)
    image_inputs = by_kind.get("keyframe", 0)
    workload = {"embedding_inputs": {"text": text_inputs, "image": image_inputs}, "batch_size": EMBED_BATCH,
                "embedding_requests": -(-text_inputs // EMBED_BATCH) + -(-image_inputs // EMBED_BATCH),
                "bm25_documents": by_kind.get("transcript_window", 0) + by_kind.get("notes_section", 0)}
    statuses = {a["asset_id"]: a["status"] for a in (ctx.audit or {}).get("assets", []) if a["asset_id"] in set(ctx.entry.assets)}
    used = {aid: statuses.get(aid, "not_audited") for aid in ctx.entry.assets}
    licence = {"audited": ctx.audit is not None, "asset_status": used, "audit_sha256": hashlib.sha256(json.dumps(ctx.audit, sort_keys=True).encode()).hexdigest()[:16] if ctx.audit else None,
               "internal_research_only": any(v != "cleared" for v in used.values()),
               "note": "units derived from an asset that is not cleared stay on this machine (no export or redistribution); see license_audit.json"}
    manifest = {"pipeline": PIPELINE_VERSION, "license": licence, "config_hash": ctx.cfg.hash(), "lecture_id": ctx.entry.lecture_id, "course_id": ctx.bundle.course_id, "presentation": ctx.entry.presentation,
                "units_by_kind": by_kind, "units": len(units), "units_sha256": digest, "source_assets": ctx.entry.assets, "embedding_workload": workload,
                "image_tokens_estimate_640x360": 220 + 10, "validated": True}
    _write_json(ctx.out / "ingest_manifest.json", manifest)
    return manifest


STAGE_FUNCS: Dict[str, Callable[[LectureContext], Dict[str, Any]]] = {
    "transcript": stage_transcript, "notes": stage_notes, "align": stage_align, "keyframes": stage_keyframes, "link": stage_link, "write": stage_write}


def ingest(root: Path, bundle_path: Optional[Path] = None, lectures: Optional[Sequence[str]] = None, cfg: Optional[IngestConfig] = None,
           queue_dir: Optional[Path] = None, worker: str = "cpu-ingest", require_license_audit: bool = False) -> Dict[str, Any]:
    root = Path(root)
    cfg = cfg or IngestConfig()
    manifest = CorpusManifest.read(root / "manifest.json")
    bundle = load_bundle(bundle_path or root / "bundle.json", manifest, [root])
    queue = JobQueue(queue_dir or root / "_jobs", lease_s=3600, max_attempts=2)
    wanted = [e for e in bundle.lectures if not lectures or e.lecture_id in set(lectures)]
    audit = load_audit(root)
    if audit is None and require_license_audit:
        raise LicenseBlocked("no license_audit.json: run bench.lecturebench.license_audit first")
    if audit is not None:
        reasons = lc.gate(audit, [aid for e in wanted for aid in e.assets])
        if reasons:
            raise LicenseBlocked("; ".join(reasons))
    jobs: Dict[str, Job] = {}
    for e in wanted:
        jobs[e.lecture_id] = queue.enqueue(str((bundle_path or root / "bundle.json").name), e.lecture_id, cfg.hash(), STAGES, priority="ingest_cpu")
    entries = {e.lecture_id: e for e in wanted}
    results: Dict[str, Any] = {}
    while True:
        job = queue.claim(worker, priorities=["ingest_cpu"])
        if job is None or job.lecture_id not in entries:
            if job is not None:
                queue.fail(job, "not requested in this run")
            break
        ctx = LectureContext(root, bundle, manifest, entries[job.lecture_id], cfg, audit)
        funcs = {s: (lambda j, outs, s=s: STAGE_FUNCS[s](ctx)) for s in STAGES}
        final = run_job(queue, job, funcs, worker)
        results[job.lecture_id] = {"state": final.state, "error": final.last_error}
    return {"lectures": results, "all_done": queue.all_done(j.job_id for j in jobs.values()), "config_hash": cfg.hash()}


def corpus_summary(root: Path) -> Dict[str, Any]:
    """Media-free summary of what was ingested (counts and hashes; no text), safe to commit."""
    rows, totals = {}, {"units": 0, "transcript_window": 0, "keyframe": 0, "notes_section": 0, "embedding_requests": 0}
    for d in sorted((root / "_derived").glob("*/ingest_manifest.json")):
        m = json.loads(d.read_text())
        align_summary = json.loads((d.parent / "alignment.json").read_text())["summary"]
        rows[m["lecture_id"]] = {"units_by_kind": m["units_by_kind"], "units_sha256": m["units_sha256"], "embedding_workload": m["embedding_workload"], "alignment": align_summary,
                                "license": m.get("license")}
        totals["units"] += m["units"]
        totals["embedding_requests"] += m["embedding_workload"]["embedding_requests"]
        for k in ("transcript_window", "keyframe", "notes_section"):
            totals[k] += m["units_by_kind"].get(k, 0)
    return {"pipeline": PIPELINE_VERSION, "lectures": rows, "totals": totals}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--lectures", nargs="*")
    ap.add_argument("--no-keyframes", action="store_true")
    ap.add_argument("--reuse-frames", action="store_true")
    ap.add_argument("--require-license-audit", action="store_true", help="refuse to ingest without a license_audit.json")
    ap.add_argument("--summary", type=Path, help="write the media-free summary here")
    a = ap.parse_args(argv)
    cfg = IngestConfig(keyframes=not a.no_keyframes, reuse_frames=a.reuse_frames)
    out = ingest(a.root, a.bundle, a.lectures, cfg, require_license_audit=a.require_license_audit)
    print(json.dumps(out, indent=1))
    if a.summary:
        a.summary.parent.mkdir(parents=True, exist_ok=True)
        a.summary.write_text(json.dumps(corpus_summary(a.root), indent=1, sort_keys=True))
    return 0 if out["all_done"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
