"""Bounded corpus ingestion for the isolated Streamlit prototype.

All document parsing, chunking, embedding, and Qdrant writes are delegated to
the repository's existing ``scripts.ingest_corpus`` implementation. Prototype
corpora use a private registry and a reserved ``proto_`` namespace.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional


ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_ROOT = ROOT / "data" / "prototype"
UPLOAD_ROOT = PROTOTYPE_ROOT / "uploads"
REGISTRY_PATH = PROTOTYPE_ROOT / "corpus_registry.json"
PRODUCTION_REGISTRY_PATH = ROOT / "config" / "corpus_registry.json"

MAX_FILES = 50
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_BATCH_BYTES = 20 * 1024 * 1024
MAX_AV_FILES = 5
MAX_AV_FILE_BYTES = 35 * 1024 * 1024
MAX_AV_BATCH_BYTES = 70 * 1024 * 1024
MAX_STORED_UPLOAD_BYTES = 300 * 1024 * 1024
MAX_PDF_PAGES = 300
MAX_CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150
EMBED_BATCH_SIZE = 8

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".pdf", ".jsonl"}
PAGE_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
SCOPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,19}$")
INGEST_LOCK = threading.Lock()


class PrototypeIngestionError(ValueError):
    """A user-correctable prototype corpus ingestion error."""


def ensure_prototype_registry() -> Path:
    """Create a minimal prototype registry once, without overwriting user data."""
    PROTOTYPE_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    if REGISTRY_PATH.exists():
        return REGISTRY_PATH

    base = json.loads(PRODUCTION_REGISTRY_PATH.read_text(encoding="utf-8"))
    default = base.get("scopes", {}).get(base.get("default_scope", "default"))
    if not isinstance(default, dict):
        raise RuntimeError("The configured production registry has no valid default corpus")
    prototype = {
        "version": "streamlit-prototype-v1",
        "default_scope": "default",
        "scopes": {"default": default},
    }
    temp_path = PROTOTYPE_ROOT / f".corpus_registry.{os.getpid()}.tmp"
    temp_path.write_text(json.dumps(prototype, indent=2) + "\n", encoding="utf-8")
    try:
        # A hard link makes initialization atomic and never replaces an
        # existing prototype registry if two local processes start together.
        os.link(temp_path, REGISTRY_PATH)
    except FileExistsError:
        pass
    finally:
        temp_path.unlink(missing_ok=True)
    return REGISTRY_PATH


def list_prototype_corpora() -> list[dict[str, Any]]:
    registry_path = ensure_prototype_registry()
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    rows = []
    for scope, entry in registry.get("scopes", {}).items():
        if not scope.startswith("proto_"):
            continue
        rows.append({
            "scope": scope,
            "modality": entry.get("modality", "unknown"),
            "description": entry.get("description", ""),
            "collection": entry.get("collection_name", ""),
        })
    return sorted(rows, key=lambda row: row["scope"])


def _validate_name(value: Any) -> str:
    name = str(value or "").strip().lower()
    if not SCOPE_RE.fullmatch(name):
        raise PrototypeIngestionError(
            "Use a corpus label of 2–20 lowercase letters, digits, or underscores, starting with a letter."
        )
    # A fresh suffix prevents the corpus builder's version cleanup from
    # matching another checkout's same-named prototype collection in Qdrant.
    return f"proto_{name}_{secrets.token_hex(8)}"


def _decode_files(raw_files: Any, kind: str) -> list[tuple[str, bytes]]:
    if not isinstance(raw_files, list) or not raw_files:
        raise PrototypeIngestionError("Upload at least one supported document.")
    is_av = kind in {"audio", "video"}
    max_files = MAX_AV_FILES if is_av else MAX_FILES
    max_file_bytes = MAX_AV_FILE_BYTES if is_av else MAX_FILE_BYTES
    max_batch_bytes = MAX_AV_BATCH_BYTES if is_av else MAX_BATCH_BYTES
    if len(raw_files) > max_files:
        raise PrototypeIngestionError(f"Upload no more than {max_files} files at a time for this profile.")
    allowed = {
        "text": TEXT_SUFFIXES,
        "pages": PAGE_SUFFIXES,
        "images": IMAGE_SUFFIXES | {".txt"},
        "audio": AUDIO_SUFFIXES,
        "video": VIDEO_SUFFIXES,
    }[kind]
    decoded: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    total = 0
    for item in raw_files:
        if not isinstance(item, dict):
            raise PrototypeIngestionError("Each uploaded file must include a filename and base64 content.")
        filename = item.get("filename")
        encoded = item.get("content_base64")
        if not isinstance(filename, str) or not filename or len(filename) > 180:
            raise PrototypeIngestionError("An uploaded file has an invalid filename.")
        if filename in (".", "..") or "/" in filename or "\\" in filename or "\x00" in filename:
            raise PrototypeIngestionError("Folder paths are not accepted; upload files by their plain filename.")
        suffix = Path(filename).suffix.lower()
        if suffix not in allowed:
            choices = ", ".join(sorted(allowed))
            raise PrototypeIngestionError(f"{filename}: unsupported file type for {kind} ingestion. Supported: {choices}.")
        key = filename.casefold()
        if key in seen:
            raise PrototypeIngestionError(f"Duplicate filename: {filename}.")
        seen.add(key)
        if not isinstance(encoded, str):
            raise PrototypeIngestionError(f"{filename}: missing file content.")
        try:
            content = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise PrototypeIngestionError(f"{filename}: content was not valid base64.") from exc
        if not content:
            raise PrototypeIngestionError(f"{filename}: empty files are not indexed.")
        if len(content) > max_file_bytes:
            raise PrototypeIngestionError(f"{filename}: maximum file size is {max_file_bytes // (1024 * 1024)} MiB.")
        total += len(content)
        if total > max_batch_bytes:
            raise PrototypeIngestionError(f"The combined upload limit is {max_batch_bytes // (1024 * 1024)} MiB per build.")
        if suffix in {".txt", ".md", ".markdown", ".rst", ".html", ".htm"}:
            if not content.decode("utf-8", errors="replace").strip():
                raise PrototypeIngestionError(f"{filename}: no readable text was found.")
        if suffix == ".jsonl":
            _validate_jsonl(filename, content)
        decoded.append((filename, content))
    return decoded


def _validate_jsonl(filename: str, content: bytes) -> None:
    found_text = False
    for line_no, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PrototypeIngestionError(f"{filename}:{line_no}: invalid JSON Lines record.") from exc
        if not isinstance(row, dict):
            raise PrototypeIngestionError(f"{filename}:{line_no}: each JSON Lines record must be an object.")
        if any(str(row.get(field) or "").strip() for field in ("text", "title")):
            found_text = True
    if not found_text:
        raise PrototypeIngestionError(f"{filename}: JSON Lines records need a non-empty 'text' or 'title' field.")


def _validate_pdf_pages(folder: Path) -> int:
    pdfs = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".pdf")
    if not pdfs:
        raise PrototypeIngestionError("PDF page ingestion needs at least one PDF file.")
    try:
        import pymupdf

        pages = 0
        for path in pdfs:
            with pymupdf.open(str(path)) as document:
                pages += len(document)
                if pages > MAX_PDF_PAGES:
                    raise PrototypeIngestionError(f"A build is limited to {MAX_PDF_PAGES} PDF pages.")
        return pages
    except PrototypeIngestionError:
        raise
    except Exception as exc:
        raise PrototypeIngestionError("A PDF could not be opened. Check that it is a valid, unencrypted PDF.") from exc


def _stored_upload_bytes() -> int:
    if not UPLOAD_ROOT.exists():
        return 0
    total = 0
    for path in UPLOAD_ROOT.rglob("*"):
        if path.is_symlink():
            continue
        if path.is_file():
            total += path.stat().st_size
    return total


def _emit_ingestion_stage(observer, stage: str, status: str, **metrics: Any) -> None:
    """Send fixed, content-free stage telemetry to an optional local observer."""
    if observer is None:
        return
    row: dict[str, Any] = {"stage": stage, "status": status}
    for key, value in metrics.items():
        if isinstance(value, bool) or value is None:
            row[key] = value
        elif isinstance(value, int):
            row[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            row[key] = round(value, 3)
        elif key == "kind" and value in {"text", "pages", "images", "audio", "video"}:
            row[key] = value
        elif key == "item_kinds" and isinstance(value, dict):
            row[key] = {
                str(name): int(count)
                for name, count in list(value.items())[:16]
                if str(name).replace("_", "").isalnum() and isinstance(count, int) and count >= 0
            }
        elif key == "embedding_calls" and isinstance(value, dict):
            row[key] = {
                str(name): int(count)
                for name, count in list(value.items())[:8]
                if str(name).replace("_", "").isalnum() and isinstance(count, int) and count >= 0
            }
    try:
        observer(row)
    except Exception:
        # A trace callback may not fail or roll back an otherwise valid build.
        return


def build_prototype_corpus(
    payload: dict[str, Any],
    *,
    client: Any = None,
    gateway: Any = None,
    av_embedders: Any = None,
    trace_callback: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Validate and build one new, non-replaceable prototype corpus.

    The keyword-only dependencies are an in-process test seam. They are never
    read from the upload payload or HTTP request; normal API calls continue to
    construct the configured Qdrant and model clients inside the builders.
    """
    validation_started = time.perf_counter()
    _emit_ingestion_stage(trace_callback, "request_validation", "STARTED")
    scope = _validate_name(payload.get("name"))
    kind = str(payload.get("kind") or "text").strip().lower()
    if kind not in ("text", "pages", "images", "audio", "video"):
        raise PrototypeIngestionError("Choose text, visual PDF pages, images, audio, or video ingestion.")
    files = _decode_files(payload.get("files"), kind)
    elements = payload.get("elements", False)
    if not isinstance(elements, bool):
        raise PrototypeIngestionError("The elements option must be true or false.")
    if kind in {"audio", "video"} and elements:
        raise PrototypeIngestionError("Separate text elements apply only to text and PDF-page corpora.")
    description = payload.get("description", "")
    if not isinstance(description, str):
        raise PrototypeIngestionError("Description must be plain text.")
    if kind == "pages" and any(Path(name).suffix.lower() != ".pdf" for name, _ in files):
        raise PrototypeIngestionError("Visual PDF page ingestion currently accepts PDF files only.")
    if kind == "images":
        image_stems = {Path(name).stem.casefold() for name, _ in files if Path(name).suffix.lower() in IMAGE_SUFFIXES}
        if not image_stems:
            raise PrototypeIngestionError("Upload at least one image file.")
        orphan_captions = [
            name for name, _ in files
            if Path(name).suffix.lower() == ".txt" and Path(name).stem.casefold() not in image_stems
        ]
        if orphan_captions:
            raise PrototypeIngestionError(f"Caption file {orphan_captions[0]} has no image with the same filename stem.")
        if elements:
            raise PrototypeIngestionError("Separate text elements apply only to text or PDF-page corpora.")
    upload_bytes = sum(len(content) for _, content in files)
    _emit_ingestion_stage(
        trace_callback,
        "request_validation",
        "COMPLETED",
        elapsed_ms=(time.perf_counter() - validation_started) * 1000.0,
        kind=kind,
        files=len(files),
        upload_bytes=upload_bytes,
        elements=elements,
    )
    if not INGEST_LOCK.acquire(blocking=False):
        raise PrototypeIngestionError("Another prototype corpus is currently being indexed. Try again after it completes.")

    staging = UPLOAD_ROOT / scope
    derived_media = (
        PROTOTYPE_ROOT / "derived" / scope
        if kind in {"audio", "video"}
        else ROOT / "data" / "corpora" / scope
    )
    staging_created = False
    media_root_was_present = derived_media.exists()
    lock_handle = None
    try:
        staging_started = time.perf_counter()
        _emit_ingestion_stage(trace_callback, "source_staging", "STARTED", files=len(files), upload_bytes=upload_bytes)
        PROTOTYPE_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_handle = (PROTOTYPE_ROOT / "ingestion.lock").open("a", encoding="utf-8")
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise PrototypeIngestionError("Another prototype API process is indexing a corpus. Try again after it completes.") from exc

        registry_path = ensure_prototype_registry()
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if scope in registry.get("scopes", {}):
            raise PrototypeIngestionError(f"Corpus '{scope}' already exists. Choose a new name; prototype builds never replace corpora.")
        if derived_media.exists():
            raise PrototypeIngestionError(f"Prototype media for '{scope}' already exists. Choose a new corpus name or ask the operator to inspect the stale files.")
        if _stored_upload_bytes() + sum(len(content) for _, content in files) > MAX_STORED_UPLOAD_BYTES:
            raise PrototypeIngestionError("Prototype source storage is full (300 MiB limit). Remove old prototype data before adding more.")
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging.mkdir(mode=0o700, exist_ok=False)
        staging_created = True
        if kind == "pages":
            derived_media.mkdir(parents=True, mode=0o700, exist_ok=False)
        for filename, content in files:
            destination = staging / filename
            with destination.open("xb") as handle:
                handle.write(content)
        _emit_ingestion_stage(
            trace_callback,
            "source_staging",
            "COMPLETED",
            elapsed_ms=(time.perf_counter() - staging_started) * 1000.0,
            files=len(files),
            upload_bytes=upload_bytes,
        )
        if kind == "pages":
            pdf_started = time.perf_counter()
            _emit_ingestion_stage(trace_callback, "pdf_page_validation", "STARTED")
            page_count = _validate_pdf_pages(staging)
            _emit_ingestion_stage(
                trace_callback,
                "pdf_page_validation",
                "COMPLETED",
                elapsed_ms=(time.perf_counter() - pdf_started) * 1000.0,
                files=len(files),
                pages=page_count,
            )

        description = description.strip()[:160]
        if not description:
            description = f"Prototype corpus from {len(files)} uploaded file(s)"

        if kind in {"audio", "video"}:
            from src.prototype.av_ingestion import build_av_index

            started = time.perf_counter()
            try:
                result = build_av_index(
                    scope=scope,
                    kind=kind,
                    source_dir=staging,
                    derived_dir=derived_media,
                    index_root=ROOT / "data" / "indices" / f"corpus_{scope}",
                    registry_path=registry_path,
                    description=description,
                    rights=payload.get("media_rights") if isinstance(payload.get("media_rights"), dict) else {},
                    client=client,
                    embedders=av_embedders,
                    stage_observer=trace_callback,
                )
            except (ValueError, RuntimeError) as exc:
                raise PrototypeIngestionError(str(exc)) from exc
            result = {
                "scope": scope,
                "kind": kind,
                "collection": result["collection"],
                "version": result["version"],
                "documents": result["documents"],
                "items": result["items"],
                "item_kinds": result["item_kinds"],
                "transcripts": result.get("transcripts"),
                "elements": False,
                "manifest_sha256": result["manifest_sha256"],
                "embedding_calls": result["embedding_calls"],
                "elapsed_seconds": result.get("elapsed_seconds", round(time.perf_counter() - started, 2)),
            }
            _emit_ingestion_stage(
                trace_callback,
                "ingestion_complete",
                "COMPLETED",
                kind=kind,
                documents=result["documents"],
                items=result["items"],
            )
            return result

        # Import and call the repository's builder directly: it owns the
        # Qdrant collection lifecycle and deletes a failed new collection.
        from argparse import Namespace
        from scripts.ingest_corpus import add

        args = Namespace(
            name=scope,
            kind=kind,
            input=str(staging),
            description=description,
            elements=elements,
            describe_figures=False,
            acl_scope="",
            parser="pymupdf",
            ocr="auto",
            chunk_chars=MAX_CHUNK_CHARS,
            overlap=CHUNK_OVERLAP,
            zoom=2.0,
            batch=EMBED_BATCH_SIZE,
            replace=False,
        )
        started = time.perf_counter()
        try:
            manifest = add(
                args,
                client=client,
                gateway=gateway,
                registry_path=registry_path,
                root=ROOT,
                progress=lambda _message: None,
                stage_observer=trace_callback,
            )
        except SystemExit as exc:
            raise PrototypeIngestionError(str(exc) or "The corpus builder rejected the uploaded documents.") from exc
        manifest_path = ROOT / "data" / "indices" / f"corpus_{scope}" / str(manifest["version"]) / "manifest.json"
        manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest() if manifest_path.is_file() else None
        result = {
            "scope": scope,
            "kind": kind,
            "collection": manifest["collection"],
            "version": manifest["version"],
            "documents": manifest.get("documents", 0),
            "items": manifest.get("items", 0),
            "item_kinds": manifest.get("item_kinds", {}),
            "elements": bool(manifest.get("elements", False)),
            "manifest_sha256": manifest_digest,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        _emit_ingestion_stage(
            trace_callback,
            "ingestion_complete",
            "COMPLETED",
            kind=kind,
            documents=result["documents"],
            items=result["items"],
            elements=result["elements"],
        )
        return result
    except BaseException:
        # A failed build must not leave uploaded source files that cannot be
        # selected from the registry. The ingester handles its own index rollback.
        is_registered = False
        with contextlib.suppress(Exception):
            current = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            entry = current.get("scopes", {}).get(scope, {})
            is_registered = entry.get("ingested_by") == "core_system.ingest_corpus"
        if staging_created and not is_registered and staging.exists() and not staging.is_symlink():
            shutil.rmtree(staging, ignore_errors=True)
        if not media_root_was_present and not is_registered and derived_media.exists() and not derived_media.is_symlink():
            shutil.rmtree(derived_media, ignore_errors=True)
        raise
    finally:
        if lock_handle is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()
        INGEST_LOCK.release()
