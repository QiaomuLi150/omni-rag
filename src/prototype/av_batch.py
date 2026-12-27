"""Build an audio or video corpus of benchmark size from the command line.

The indexing is the upload route's: the same windows, encoders, payloads,
transcription and registry entry.  The upload limits do not change.  What this
adds is what a long build needs:

- finite limits the operator sets, checked against an estimate before any model
  request and again against what is actually used;
- a state file written after every file, so that a stopped build continues where
  it was (``--resume``), and only with the same files, encoders and settings;
- a registry entry written only when every file is indexed and the point count
  matches, so an unfinished version can never be selected.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.omni.av_contract import asset_id_for, sha256_file
from src.omni.av_ingest import AVIngestor, AssetSpec, IngestRefusal, probe
from src.omni.av_store import AVCatalogue
from src.prototype import av_ingestion as upload
from src.prototype.av_transcripts import (
    DEFAULT_CALLS_PER_FILE, FAILED, PARTIAL, FileTranscript, overall_status, transcribe_file, transcript_rows,
)

SUFFIXES = {
    "audio": {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"},
    "video": {".mp4", ".mov", ".mkv", ".webm", ".avi"},
}
STATE = "batch_state.json"
EMBED_BATCH = 32
MiB, GiB = 1024 ** 2, 1024 ** 3
# What one window adds to the derived folder, for the estimate: 8 s of 16 kHz
# sound, or four keyframes.  The measured size is what the limit is enforced on.
DERIVED_PER_WINDOW = {"audio": 260 * 1024, "video": 400 * 1024}


@dataclass
class Limits:
    max_files: int = 2000
    # The gateway refuses to send a larger file to the reader, by kind.
    max_file_bytes: int = 0
    max_file_seconds: float = 2 * 3600.0
    max_total_seconds: float = 100 * 3600.0
    max_segments: int = 60_000
    max_transcription_calls: int = 30_000
    max_derived_bytes: int = 40 * GiB
    max_transcript_failures: int = 0

    def for_kind(self, kind: str) -> "Limits":
        if not self.max_file_bytes:
            self.max_file_bytes = (100 if kind == "audio" else 500) * MiB
        return self


def add_arguments(parser) -> None:
    g = parser.add_argument_group("audio and video (--kind audio|video)")
    g.add_argument("--licence-key", default="")
    g.add_argument("--rights-status", default="")
    g.add_argument("--rights-basis", default="")
    g.add_argument("--qdrant-url", default="", help="vector store to build in (default QDRANT_URL)")
    g.add_argument("--derived-dir", default="", help="where windows and keyframes are written")
    g.add_argument("--plan-only", action="store_true", help="print the estimate and stop; no model request")
    g.add_argument("--resume", action="store_true", help="continue the unfinished build of this name")
    g.add_argument("--discard", action="store_true", help="delete the unfinished build of this name")
    g.add_argument("--no-transcripts", action="store_true")
    default = Limits()
    for name in asdict(default):
        kind = float if name.endswith("seconds") else int
        g.add_argument("--" + name.replace("_", "-"), type=kind, default=getattr(default, name))


# -- planning ----------------------------------------------------------------------------------------
def _calls_cap(seconds: float) -> int:
    """Recognition requests one file may make: the upload route's cap, more for a longer file."""
    return max(DEFAULT_CALLS_PER_FILE, int(math.ceil(seconds / 8.0)))


def plan(folder: Path, kind: str, limits: Limits, transcripts: bool = True) -> Dict[str, Any]:
    """Read every file's header and hash, and check the limits.  No model is called."""
    found = sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith("."))
    paths = [p for p in found if p.suffix.lower() in SUFFIXES[kind]]
    if not paths:
        raise SystemExit(f"No {kind} files under {folder}")
    if len(paths) > limits.max_files:
        raise SystemExit(f"{len(paths)} files; the limit is {limits.max_files} (--max-files)")
    files: Dict[str, Dict[str, Any]] = {}
    seen: Dict[str, str] = {}
    problems: List[str] = []
    for path in paths:
        rel = path.relative_to(folder).as_posix()
        size = path.stat().st_size
        if size > limits.max_file_bytes:
            problems.append(f"{rel}: {size} bytes, over --max-file-bytes {limits.max_file_bytes}")
            continue
        try:
            info = probe(path)
        except IngestRefusal as exc:
            problems.append(f"{rel}: {exc.message}")
            continue
        seconds = float(info["duration_s"])
        if kind == "audio" and (info["has_video"] or not info["has_audio"]):
            problems.append(f"{rel}: not an audio-only file")
        elif kind == "video" and not info["has_video"]:
            problems.append(f"{rel}: no video stream")
        elif not 0 < seconds <= limits.max_file_seconds:
            problems.append(f"{rel}: {seconds:.0f} s, outside 0 to --max-file-seconds {limits.max_file_seconds:.0f}")
        digest = sha256_file(path)
        if digest in seen:
            problems.append(f"{rel}: the same bytes as {seen[digest]}")
        seen[digest] = rel
        files[rel] = {
            "sha256": digest, "bytes": size, "seconds": round(seconds, 3), "has_audio": bool(info["has_audio"]),
            "windows": upload._estimated_windows(kind, seconds),
            "calls_cap": _calls_cap(seconds) if transcripts and info["has_audio"] else 0,
        }
    if problems:
        raise SystemExit("Nothing was indexed:\n  " + "\n  ".join(problems[:20])
                         + (f"\n  and {len(problems) - 20} more" if len(problems) > 20 else ""))
    totals = {
        "files": len(files),
        "seconds": round(sum(f["seconds"] for f in files.values()), 1),
        "segments": sum(f["windows"] for f in files.values()),
        "transcription_calls_at_most": sum(f["calls_cap"] for f in files.values()),
        "derived_bytes": sum(f["windows"] for f in files.values()) * DERIVED_PER_WINDOW[kind],
        "skipped_other_files": len(found) - len(paths),
    }
    for key, limit, flag in (
        ("seconds", limits.max_total_seconds, "--max-total-seconds"),
        ("segments", limits.max_segments, "--max-segments"),
        ("derived_bytes", limits.max_derived_bytes, "--max-derived-bytes"),
    ):
        if totals[key] > limit:
            raise SystemExit(f"Nothing was indexed: about {totals[key]:.0f} {key.replace('_', ' ')}; "
                             f"the limit is {limit:.0f} ({flag})")
    return {"files": files, "totals": totals}


# -- encoder identity --------------------------------------------------------------------------------
def served_model(url: str) -> Dict[str, str]:
    """What the embedding service says it serves; empty when it does not say."""
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=15) as response:
            data = json.loads(response.read())["data"][0]
        return {"model": str(data.get("id", "")), "revision": str(data.get("root", "")).rstrip("/").rsplit("/", 1)[-1]}
    except (OSError, ValueError, KeyError, IndexError):
        return {}


def encoder_identity(embedders: Any, service: Dict[str, str], transcripts: bool) -> Dict[str, Any]:
    from scripts.ingest_corpus import DENSE_MODEL, DENSE_REVISION

    if service.get("model") and service["model"] != DENSE_MODEL:
        raise SystemExit(f"The embedding service serves {service['model']}, not {DENSE_MODEL}")
    revision = service.get("revision", "")
    if len(revision) == 40 and revision != DENSE_REVISION:
        raise SystemExit(f"The embedding service serves revision {revision}, not {DENSE_REVISION}")
    return {
        "models": dict(embedders.models), "dense_revision": DENSE_REVISION,
        "audio_revision": upload.CLAP_REVISION, "served": service,
        "windows": {"video": [upload.VIDEO_WINDOW_SECONDS, upload.VIDEO_OVERLAP_SECONDS],
                    "audio": [upload.AUDIO_WINDOW_SECONDS, upload.AUDIO_OVERLAP_SECONDS], "frames": 4},
        "transcripts": bool(transcripts),
        "asr_window_seconds": os.environ.get("MMR_ASR_WINDOW_SECONDS", "") if transcripts else "",
    }


# -- the build ---------------------------------------------------------------------------------------
def _save(path: Path, state: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def unfinished(index_root: Path) -> List[Path]:
    return sorted(p for p in index_root.glob(f"*/{STATE}") if not (p.parent / "manifest.json").exists())


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) if folder.is_dir() else 0


class _Batched:
    """A long recording has many passages: embed them a bounded number at a time."""

    def __init__(self, embedders: Any):
        self.inner = embedders

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def embed_documents(self, texts):
        texts = list(texts)
        return [v for start in range(0, len(texts), EMBED_BATCH)
                for v in self.inner.embed_documents(texts[start:start + EMBED_BATCH])]


def add_av(args, client: Any = None, embedders: Any = None, transcriber_factory: Optional[Callable[[int], Any]] = None,
           registry_path: Optional[Path] = None, root: Optional[Path] = None, progress=print,
           service: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    from scripts import ingest_corpus as tool

    root = Path(root) if root else tool.ROOT
    registry_path = Path(registry_path) if registry_path else tool.default_registry(root)
    name, kind = args.name, args.kind
    if not tool.NAME_RE.match(name):
        raise SystemExit("--name must be 2 to 48 characters: lower-case letters, digits and _ , starting with a letter")
    folder = Path(args.input).expanduser().resolve()
    if not folder.is_dir():
        raise SystemExit(f"--input {folder} is not a folder")
    limits = Limits(**{key: getattr(args, key) for key in asdict(Limits())}).for_kind(kind)
    existing = tool.load_registry(registry_path)["scopes"].get(name)
    if existing and existing.get("ingested_by") != tool.MARK:
        raise SystemExit(f"'{name}' is already a registered corpus not made by this tool; choose another name")
    transcripts = not args.no_transcripts
    if args.plan_only:
        planned = plan(folder, kind, limits, transcripts)
        progress(json.dumps({"plan": planned["totals"], "limits": asdict(limits)}, indent=1))
        return planned["totals"]
    index_root = root / "data" / "indices" / f"corpus_{name}"

    def connect() -> Any:
        if client is not None:
            return client
        from qdrant_client import QdrantClient

        return QdrantClient(url=args.qdrant_url or os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"), timeout=120)

    with tool._build_lock(root, name):
        pending = unfinished(index_root)
        if args.discard:
            if not pending:
                raise SystemExit(f"'{name}' has no unfinished build")
            store = connect()
            for state_path in pending:
                state = json.loads(state_path.read_text())
                if store.collection_exists(state["collection"]):
                    store.delete_collection(state["collection"])
                shutil.rmtree(state["derived_dir"], ignore_errors=True)
                shutil.rmtree(state_path.parent, ignore_errors=True)
                progress(f"Discarded the unfinished version {state['version']} of '{name}'")
            return {"discarded": len(pending)}
        if pending and not args.resume:
            raise SystemExit(f"'{name}' has an unfinished build; pass --resume to continue it or --discard to delete it")
        if args.resume and not pending:
            raise SystemExit(f"'{name}' has no unfinished build to resume")
        if existing and not (args.replace or args.resume):
            raise SystemExit(f"'{name}' exists; pass --replace to rebuild it")

        access = upload._rights_record(name, {"licence_key": args.licence_key, "rights_status": args.rights_status,
                                              "basis": args.rights_basis})
        planned = plan(folder, kind, limits, transcripts)
        progress(f"Plan: {json.dumps(planned['totals'])}")

        if embedders is None:
            from src.gateway.model_gateway import ModelGateway
            from src.omni.av_wiring import RealAVEmbedders
            from src.runtime_config import load_runtime_env

            load_runtime_env()
            url = os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001")
            embedders = RealAVEmbedders(ModelGateway(embedding_url=url))
            service = served_model(url) if service is None else service
        identity = encoder_identity(embedders, service or {}, transcripts)
        if transcripts and transcriber_factory is None:
            from src.omni.av_wiring import SrcAudioTranscriber

            transcriber_factory = lambda cap: SrcAudioTranscriber(max_model_calls=cap, tolerate_failures=True)

        store = connect()
        if args.resume:
            state_path = pending[-1]
            state = json.loads(state_path.read_text())
            if state["kind"] != kind or state["input"] != str(folder):
                raise SystemExit("--resume: the unfinished build has another kind or input folder")
            if state["encoders"] != identity:
                changed = sorted(k for k in identity if state["encoders"].get(k) != identity[k])
                raise SystemExit(f"--resume refused: {', '.join(changed)} differ from the unfinished build. "
                                 "Vectors of different encoders or settings cannot share an index; --discard and rebuild.")
            before = {rel: row["sha256"] for rel, row in state["files"].items()}
            now = {rel: row["sha256"] for rel, row in planned["files"].items()}
            if before != now:
                changed = sorted(set(before.items()) ^ set(now.items()))
                raise SystemExit(f"--resume refused: the input files changed ({sorted({r for r, _ in changed})[:5]})")
            if not store.collection_exists(state["collection"]):
                raise SystemExit("--resume refused: the unfinished collection is not in this vector store")
        else:
            version = tool._new_version(existing)
            derived = Path(args.derived_dir) if args.derived_dir else root / "data" / "corpora" / name / "av"
            state = {
                "scope": name, "kind": kind, "version": version, "input": str(folder),
                "collection": f"corpus_{name}{tool.VERSION_SEP}{version}", "derived_dir": str((derived / version).resolve()),
                "encoders": identity, "files": planned["files"], "transcription_calls": 0,
            }
            state_path = index_root / version / STATE
        index_dir = state_path.parent
        derived_dir = Path(state["derived_dir"])
        index_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        derived_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        collection = state["collection"]
        index = upload.PrototypeAVIndex(store, collection, name, derived_dir)
        if not args.resume:
            index.create()
        _save(state_path, state)

        catalogue = AVCatalogue(index_dir / "catalogue", name)
        batched = _Batched(embedders)
        ingestor = AVIngestor(
            catalogue, index, batched, derived_dir / "frames", approved_roots=[folder],
            video_window_s=upload.VIDEO_WINDOW_SECONDS, video_overlap_s=upload.VIDEO_OVERLAP_SECONDS,
            frames_per_window=4, audio_window_s=upload.AUDIO_WINDOW_SECONDS,
            audio_overlap_s=upload.AUDIO_OVERLAP_SECONDS, max_asset_s=limits.max_file_seconds,
        )
        todo = [rel for rel, row in state["files"].items() if not row.get("done")]
        done = len(state["files"]) - len(todo)
        for rel in todo:
            row = state["files"][rel]
            path = folder / rel
            if state["transcription_calls"] + row["calls_cap"] > limits.max_transcription_calls:
                raise SystemExit(f"Stopped before {rel}: it may take {row['calls_cap']} recognition requests and "
                                 f"{state['transcription_calls']} of {limits.max_transcription_calls} are used "
                                 "(--max-transcription-calls). Nothing is published; --resume with a higher limit.")
            if sha256_file(path) != row["sha256"]:
                raise SystemExit(f"Stopped: {rel} changed during the build. Nothing is published.")
            report = ingestor.ingest(AssetSpec(
                path=str(path), corpus=name, access=access, speech=False,
                source={"source_type": "batch_ingestion", "original_filename": rel, "sha256": row["sha256"]}))
            if report.status != "ingested":
                raise SystemExit(f"Stopped at {rel}: {(report.error or {}).get('message')}. Nothing is published.")
            transcript = FileTranscript("NOT_REQUESTED" if row["has_audio"] else "NO_AUDIO")
            if transcripts and row["has_audio"]:
                transcript = transcribe_file(path, transcriber_factory(row["calls_cap"]), has_audio=True)
                state["transcription_calls"] += transcript.requests
                if transcript.status in (FAILED, PARTIAL):
                    failures = 1 + sum(f.get("transcript") in (FAILED, PARTIAL) for f in state["files"].values())
                    if failures > limits.max_transcript_failures:
                        _save(state_path, state)
                        raise SystemExit(f"Stopped at {rel}: its speech was not fully transcribed "
                                         f"({transcript.status}). Nothing is published; --resume tries it again, or "
                                         "allow it with --max-transcript-failures.")
            seconds = row["seconds"]
            if kind == "video" and transcript.cues:
                seconds = upload.video_duration(path)
            passages = transcript_rows(
                transcript, asset_id=report.asset_id, source_path=path, scope=name, kind=kind, duration_s=seconds,
                asset_sha256=row["sha256"], access=access, embed_documents=batched.embed_documents)
            if passages:
                index.upsert(passages)
            row.update(done=True, asset_id=report.asset_id, segments=len(report.segments),
                       passages=len(passages), transcript=transcript.status)
            _save(state_path, state)
            done += 1
            progress(f"  {done}/{len(state['files'])} {rel}: {len(report.segments)} segments, {len(passages)} passages")
            segments = sum(f.get("segments", 0) + f.get("passages", 0) for f in state["files"].values())
            if segments > limits.max_segments:
                raise SystemExit(f"Stopped: {segments} items indexed, over --max-segments. Nothing is published.")
            # walking the folder costs more as it grows: after each early file, then every 25th
            if (done <= 25 or done % 25 == 0 or done == len(state["files"])) and _size(derived_dir) > limits.max_derived_bytes:
                raise SystemExit("Stopped: the derived files are over --max-derived-bytes. Nothing is published.")

        rows = state["files"].values()
        passages = sum(f["passages"] for f in rows)
        expected = sum(f["segments"] for f in rows) + passages
        stored = int(store.count(collection_name=collection, exact=True).count)
        if expected != stored or stored == 0:
            raise SystemExit(f"Stopped: expected {expected} points, found {stored}. Nothing is published.")
        statuses = [FileTranscript(f["transcript"]) for f in rows]
        speech = {
            "status": overall_status(statuses), "passages": passages,
            "recognition_requests": state["transcription_calls"],
            "files_not_fully_transcribed": [rel for rel, f in state["files"].items()
                                            if f["transcript"] in (FAILED, PARTIAL)],
        }
        version = state["version"]
        manifest = {
            "schema": "omni.batch_av_index/v1", "scope": name, "kind": kind, "version": version,
            "collection": collection, "input": str(folder), "encoders": identity, "limits": asdict(limits),
            "rights": {"licence_key": access.licence_key, "rights_status": access.rights_status, "basis": access.basis},
            "files": state["files"], "items": stored, "transcripts": speech,
            "derived_bytes": _size(derived_dir), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _save(index_dir / "manifest.json", manifest)
        registry = tool.load_registry(registry_path)  # re-read: it may have changed during a long build
        current = registry["scopes"].get(name)
        entry = upload.av_registry_entry(name, kind, collection, version,
                                         args.description or f"{kind} from {folder.name}", speech)
        if current and current.get("ingested_by") == tool.MARK:
            entry["previous"] = tool._without_previous(current)
        registry["scopes"][name] = entry
        tool.write_registry(registry, registry_path)
        previous = entry.get("previous") or {}
        tool._retire(store, name, {collection, previous.get("collection_name", "")}, root,
                     {version, str(previous.get("index_version") or "")}, progress)
    progress(f"Corpus '{name}' version {version}: {stored} items in {collection} "
             f"({passages} speech passages). Query it with \"corpus_scope\": \"{name}\".")
    outside = _outside_media_roots([folder / rel for rel in state["files"]] + [derived_dir / "audio_segments"])
    if outside:
        progress(f"  WARNING: {outside} is outside MMR_MEDIA_ROOTS; the gateway will not send it to the reader.")
    return manifest


def _outside_media_roots(paths: List[Path]) -> Optional[str]:
    from src.gateway.request_media import MediaSettings

    settings = MediaSettings.from_env()
    return next((str(p) for p in paths if p.exists() and not settings.allows(p.resolve())), None)
