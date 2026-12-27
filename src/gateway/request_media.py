"""Media attached to a search request.

A request may carry an image, an audio clip or a video, given either as an
upload (a ``data:`` URI or bare base64) or as a path on the server.  This
module turns each one into an :class:`Attachment` that the rest of the
pipeline can read as a local file, after checking that

* a server path lies inside a folder named by ``MMR_MEDIA_ROOTS``,
* the content is not larger than the configured limit, and
* the content is the declared kind of media: its first bytes name a known
  format of that kind, and it opens as one.

Remote URLs are rejected rather than silently ignored: fetching them from the
gateway would let a caller make the server issue arbitrary HTTP requests.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]

KINDS = ("image", "audio", "video")

# Failure codes carried by AttachmentError.
MEDIA_NOT_FOUND = "MEDIA_NOT_FOUND"
MEDIA_NOT_ALLOWED = "MEDIA_NOT_ALLOWED"
MEDIA_TOO_LARGE = "MEDIA_TOO_LARGE"
MEDIA_REMOTE_URL = "MEDIA_REMOTE_URL"
MEDIA_UNREADABLE = "MEDIA_UNREADABLE"
MEDIA_WRONG_TYPE = "MEDIA_WRONG_TYPE"
MEDIA_TOO_LONG = "MEDIA_TOO_LONG"

_DEFAULT_LIMIT_MB = {"image": 20, "audio": 100, "video": 500}
_DEFAULT_SUFFIX = {"image": ".png", "audio": ".wav", "video": ".mp4"}
_MIME_SUFFIX = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/webp": ".webp",
    "image/gif": ".gif", "image/bmp": ".bmp", "image/tiff": ".tif",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3", "audio/flac": ".flac", "audio/ogg": ".ogg", "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a", "audio/webm": ".webm", "audio/aac": ".aac",
    "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
    "video/x-matroska": ".mkv", "video/x-msvideo": ".avi",
}
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=\s]+$")


class AttachmentError(ValueError):
    """An attachment cannot be used; ``code`` says why."""

    def __init__(self, code: str, message: str, *, undecodable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.undecodable = undecodable  # the decoder refused the content, whatever the code says


def sniff_kind(head: bytes) -> Optional[str]:
    """Return the media kind suggested by a file's first bytes, if recognisable."""
    if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff") or head[:6] in (b"GIF87a", b"GIF89a"):
        return "image"
    if head.startswith(b"BM") or head[:4] in (b"II*\x00", b"MM\x00*"):
        return "image"
    if head[:4] == b"RIFF":
        tag = head[8:12]
        return {b"WEBP": "image", b"WAVE": "audio", b"AVI ": "video"}.get(tag)
    if head.startswith(b"fLaC") or head.startswith(b"ID3") or head[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xf1", b"\xff\xf9"):
        return "audio"
    if head.startswith(b"OggS"):
        return "audio"
    if head[4:8] == b"ftyp":
        return "audio" if head[8:12] in (b"M4A ", b"M4B ") else "video"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "audio"
    if head.startswith((b"caff", b"#!AMR")) or head[:2] in (b"\xff\xfa", b"\xff\xe3", b"\xff\xe2"):
        return "audio"
    # QuickTime without "ftyp", Flash video, Windows Media and MPEG program streams.
    if head[4:8] in (b"moov", b"mdat", b"wide", b"free") or head.startswith((b"FLV", b"\x30\x26\xb2\x75", b"\x00\x00\x01\xba")):
        return "video"
    return None


class MediaRootError(RuntimeError):
    """``MMR_MEDIA_ROOTS`` (or a related setting) would make the folder policy meaningless."""


# Directories that hold the system, or the files of many users.  Folders below
# them may be approved; these themselves may not.
_SHARED_DIRECTORIES = (
    "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64", "/mnt", "/proc",
    "/root", "/run", "/sbin", "/sys", "/tmp", "/usr", "/var",
)


def _too_broad(root: Path) -> Optional[str]:
    """Why ``root`` (already resolved) is too broad to approve, or None."""
    if root == Path(root.anchor):
        return "it is the filesystem root"
    if str(root) in _SHARED_DIRECTORIES:
        return "it is a system directory"
    try:
        home = Path.home().resolve()
    except (OSError, RuntimeError):
        return None
    if root == home or root in home.parents:
        return "it contains the service account's home directory"
    return None


def parse_media_roots(raw: Optional[str]) -> List[Path]:
    """The folders named by a ``MMR_MEDIA_ROOTS`` value.  Unset or empty names none.

    Entries must be absolute and must not be so broad that naming them is the
    same as allowing everything; otherwise ``MediaRootError`` is raised.
    """
    roots: List[Path] = []
    for item in (raw or "").split(os.pathsep):
        item = item.strip()
        if not item:
            continue
        path = Path(item).expanduser()
        if not path.is_absolute():
            raise MediaRootError(f"MMR_MEDIA_ROOTS entry {item!r} must be an absolute path")
        root = path.resolve()
        reason = _too_broad(root)
        if reason:
            raise MediaRootError(f"MMR_MEDIA_ROOTS entry {item!r} is refused: {reason}")
        roots.append(root)
    return roots


def check_media_policy() -> List[Path]:
    """Start-up check for a served gateway: the approved folders, or ``MediaRootError``."""
    if os.environ.get("MMR_CORPUS_MEDIA_CHECK", "1").strip().lower() in ("0", "false", "no"):
        raise MediaRootError(
            "MMR_CORPUS_MEDIA_CHECK=0 switches off the media folder check; a served gateway does not start with it"
        )
    return parse_media_roots(os.environ.get("MMR_MEDIA_ROOTS"))


@dataclass
class MediaSettings:
    """Where server-side media may be read from and how large it may be."""

    roots: List[Path] = field(default_factory=list)
    max_bytes: Dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "MediaSettings":
        # There is no default folder: unset or empty turns server-path media off.
        roots = parse_media_roots(os.environ.get("MMR_MEDIA_ROOTS"))
        limits = {
            kind: int(float(os.environ.get(f"MMR_MAX_{kind.upper()}_MB", _DEFAULT_LIMIT_MB[kind])) * 1024 * 1024)
            for kind in KINDS
        }
        return cls(roots=roots, max_bytes=limits)

    def allows(self, path: Path) -> bool:
        return any(path == root or root in path.parents for root in self.roots)


@dataclass
class Attachment:
    kind: str
    origin: str  # "path" for a server file, "upload" for request bytes
    name: str
    size: int
    sha256: str
    path: Optional[Path] = None
    data: Optional[bytes] = None
    mime_type: Optional[str] = None

    @property
    def candidate_id(self) -> str:
        """Identifier the answer model cites for this attachment."""
        return f"user_{self.kind}"

    def read_bytes(self) -> bytes:
        if self.data is None:
            self.data = Path(self.path).read_bytes()
        return self.data


class RequestMedia:
    """The attachments of one request, with temp files that are removed on close()."""

    def __init__(self, settings: Optional[MediaSettings] = None) -> None:
        self.settings = settings or MediaSettings.from_env()
        self.items: Dict[str, Attachment] = {}
        self.cache: Dict[str, object] = {}
        self._temp_dir: Optional[Path] = None

    def __enter__(self) -> "RequestMedia":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def close(self) -> None:
        if self._temp_dir is not None:
            shutil.rmtree(self._temp_dir, ignore_errors=True)
            self._temp_dir = None

    def get(self, kind: str) -> Optional[Attachment]:
        return self.items.get(kind)

    def local_path(self, kind: str) -> Optional[str]:
        """Path of the attachment as a local file, writing uploads to a temp file."""
        item = self.items.get(kind)
        if item is None:
            return None
        if item.path is None:
            if self._temp_dir is None:
                self._temp_dir = Path(tempfile.mkdtemp(prefix="mmr_request_"))
            suffix = _MIME_SUFFIX.get((item.mime_type or "").lower()) or Path(item.name).suffix or _DEFAULT_SUFFIX[kind]
            target = self._temp_dir / f"{kind}{suffix}"
            target.write_bytes(item.data or b"")
            item.path = target
        return str(item.path)

    def add(self, kind: str, value: Optional[str]) -> Optional[Attachment]:
        """Validate and register one attachment; ``None`` or blank means absent."""
        if kind not in KINDS:
            raise ValueError(f"unknown media kind: {kind}")
        if value is None or not str(value).strip():
            return None
        value = str(value).strip()
        limit = self.settings.max_bytes.get(kind, _DEFAULT_LIMIT_MB[kind] * 1024 * 1024)

        if value.lower().startswith(("http://", "https://")):
            raise AttachmentError(
                MEDIA_REMOTE_URL,
                f"Remote {kind} URLs are not fetched by the server; upload the {kind} as a data URI instead.",
            )
        if value.startswith("data:"):
            item = self._from_upload(kind, *_split_data_uri(kind, value), limit=limit)
        elif _looks_like_base64(value):
            item = self._from_upload(kind, None, value, limit=limit)
        else:
            item = self._from_path(kind, value, limit)
        self.items[kind] = item
        return item

    def _from_upload(self, kind: str, mime_type: Optional[str], encoded: str, limit: int) -> Attachment:
        # 4 base64 characters carry 3 bytes; refuse before decoding something huge.
        if len(encoded) * 3 // 4 > limit + 1024:
            raise AttachmentError(MEDIA_TOO_LARGE, f"Uploaded {kind} is larger than the {limit // (1024 * 1024)} MB limit.")
        try:
            data = base64.b64decode(re.sub(r"\s+", "", encoded), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise AttachmentError(MEDIA_UNREADABLE, f"Uploaded {kind} is not valid base64.") from exc
        if not data:
            raise AttachmentError(MEDIA_UNREADABLE, f"Uploaded {kind} is empty.")
        if len(data) > limit:
            raise AttachmentError(MEDIA_TOO_LARGE, f"Uploaded {kind} is larger than the {limit // (1024 * 1024)} MB limit.")
        _check_opens(kind, data, _check_kind(kind, data[:16]))
        suffix = _MIME_SUFFIX.get((mime_type or "").lower(), _DEFAULT_SUFFIX[kind])
        return Attachment(
            kind=kind, origin="upload", name=f"upload{suffix}", size=len(data),
            sha256=hashlib.sha256(data).hexdigest(), data=data, mime_type=mime_type,
        )

    def _from_path(self, kind: str, value: str, limit: int) -> Attachment:
        try:
            path = Path(value).expanduser().resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise AttachmentError(MEDIA_NOT_FOUND, f"Specified {kind} file not found: {value}") from exc
        # The folder is checked first, so that a caller cannot learn whether a
        # file outside the approved folders exists.
        if not self.settings.allows(path):
            raise AttachmentError(MEDIA_NOT_ALLOWED, f"Specified {kind} file is outside the folders this server may read.")
        if not path.is_file():
            raise AttachmentError(MEDIA_NOT_FOUND, f"Specified {kind} file not found: {value}")
        size = path.stat().st_size
        if size == 0:
            raise AttachmentError(MEDIA_UNREADABLE, f"Specified {kind} file is empty.")
        if size > limit:
            raise AttachmentError(MEDIA_TOO_LARGE, f"Specified {kind} file is larger than the {limit // (1024 * 1024)} MB limit.")
        with path.open("rb") as handle:
            head = handle.read(16)
        _check_opens(kind, path, _check_kind(kind, head))
        digest = hashlib.sha256(f"{path}|{size}|{path.stat().st_mtime_ns}".encode()).hexdigest()
        return Attachment(kind=kind, origin="path", name=path.name, size=size, sha256=digest, path=path)


def _split_data_uri(kind: str, value: str) -> Sequence[Optional[str]]:
    header, sep, payload = value.partition(",")
    if not sep or ";base64" not in header.lower():
        raise AttachmentError(MEDIA_UNREADABLE, f"Uploaded {kind} must be a base64 data URI.")
    mime_type = header[5:].split(";", 1)[0].strip().lower() or None
    return mime_type, payload


def _looks_like_base64(value: str) -> bool:
    # A base64 JPEG starts with "/9j/", which looks like an absolute path, so the
    # decision is made on length and alphabet rather than on the first character.
    return len(value) > 1024 and bool(_BASE64_RE.match(value[:4096])) and not os.path.exists(value[:4096])


# The demuxers an attachment may be read with.  Left to probe freely, FFmpeg renders a text file as video and
# follows the file names and addresses in a playlist.
_DEMUXERS = "wav,w64,aiff,au,caf,amr,flac,mp3,ogg,aac,mov,matroska,avi,flv,asf,mpeg,mpegts"
_IMAGE_FORMATS = ("PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP", "PPM", "TGA", "ICO", "JPEG2000")


def _check_kind(kind: str, head: bytes) -> bool:
    """Refuse content that begins like another kind of media; say whether its first bytes were recognised."""
    detected = sniff_kind(head)
    if detected is None:
        return False
    if detected != kind:
        # MP4-family containers hold audio or video; accept them for either.
        if {detected, kind} == {"audio", "video"} and head[4:8] == b"ftyp":
            return True
        raise AttachmentError(MEDIA_WRONG_TYPE, f"The {kind} attachment contains {detected} data.")
    return True


def _check_opens(kind: str, source: "bytes | Path", recognised: bool) -> None:
    """Refuse content the decoder cannot read: an image must decode, a recording or video must hold that stream.

    Without PyAV a recording or video is judged by its first bytes alone.
    """
    handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    unknown = AttachmentError(MEDIA_WRONG_TYPE, f"The {kind} attachment is not a recognised {kind} format.", undecodable=True)
    try:
        if kind == "image":
            from PIL import Image

            with Image.open(handle, formats=_IMAGE_FORMATS) as image:
                image.verify()
            return
        try:
            import av
        except ImportError:
            if not recognised:
                raise unknown
            return
        with av.open(handle, options={"format_whitelist": _DEMUXERS}) as container:
            present = {stream.type for stream in container.streams}
    except AttachmentError:
        raise
    except Exception as exc:  # the decoders raise their own error types on damaged input
        if not recognised:
            raise unknown from exc
        raise AttachmentError(MEDIA_UNREADABLE, f"The {kind} attachment cannot be decoded.", undecodable=True) from exc
    if kind not in present:
        raise AttachmentError(MEDIA_WRONG_TYPE, f"The {kind} attachment holds no {kind} stream.")


def media_duration_seconds(path: str) -> Optional[float]:
    """Length of a recording or video read from its header, or None if unknown.

    Nothing is decoded, so this is cheap enough to run before any other work
    is spent on a file that turns out to be hours long.
    """
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)
            lengths = [
                float(stream.duration * stream.time_base)
                for stream in container.streams
                if stream.duration is not None and stream.time_base is not None
            ]
            return max(lengths) if lengths else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Attachments as evidence
# ---------------------------------------------------------------------------

# A request to write down what is said, as opposed to a question about it.
_TRANSCRIBE_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:transcribe|transcription|speech[\s-]to[\s-]text|dictation)\b"
    r"|\b(?:transcribe|write\s+(?:out|down))\b.{0,40}\b(?:audio|recording|speech|clip|video|file|this|it|what)\b"
    r"|\b(?:give|provide|produce|generate|return|output|create|make)\b.{0,30}\b(?:transcript|transcription|subtitles|captions)\b",
    re.IGNORECASE,
)

_PLACEHOLDER = {
    "image": "(The image attached to this request. It is shown to you directly.)",
    "audio": "(The audio recording attached to this request.)",
    "video": "(The video attached to this request.)",
}


def wants_transcription(query: str) -> bool:
    """True when the query asks for the spoken words themselves."""
    return bool(_TRANSCRIBE_RE.search(query or ""))


def media_candidate(item: Attachment, local_path: str, rank: int, text: str = "") -> Dict[str, object]:
    """Evidence candidate for an attached image, audio clip or video."""
    modality = {"image": "IMAGE", "audio": "AUDIO", "video": "VIDEO"}[item.kind]
    candidate: Dict[str, object] = {
        "id": item.candidate_id,
        "candidate_id": item.candidate_id,
        "source_id": "request_attachment",
        "content": text or "",
        "modality": modality,
        "score": 1.0,
        "first_stage_rank": rank,
        "first_stage_ranks": {"attachment": rank},
        "first_stage_scores": {"attachment": 1.0},
        "retrieval_tracks": ["attachment"],
        "channel": "attachment",
        "metadata": {
            "attachment": True,
            "attachment_kind": item.kind,
            "attachment_name": item.name,
            "attachment_origin": item.origin,
            "attachment_placeholder": _PLACEHOLDER[item.kind],
        },
    }
    candidate[{"image": "image_path", "audio": "audio_path", "video": "video_path"}[item.kind]] = local_path
    return candidate


def transcript_candidates(chunks: Sequence[object], kind: str, source_name: str, window_chars: int = 900) -> List[Dict[str, object]]:
    """Evidence candidates for the transcript of an attached recording.

    Recognised segments are short, so consecutive ones are joined into
    passages of about ``window_chars`` characters; each keeps the time span it
    covers.  Passages stay in recording order.
    """
    windows: List[Dict[str, object]] = []
    current: Optional[Dict[str, object]] = None
    for chunk in chunks:
        text = str(getattr(chunk, "text", "") or "").strip()
        if not text:
            continue
        meta = dict(getattr(chunk, "metadata", {}) or {})
        start, end = meta.get("start_seconds"), meta.get("end_seconds")
        if current is not None and len(str(current["text"])) + 1 + len(text) > window_chars:
            windows.append(current)
            current = None
        if current is None:
            current = {"text": text, "start": start, "end": end}
        else:
            current["text"] = f"{current['text']} {text}"
            current["end"] = end if end is not None else current["end"]
    if current is not None:
        windows.append(current)

    candidates: List[Dict[str, object]] = []
    for index, window in enumerate(windows, start=1):
        cid = f"user_{kind}_t{index}"
        score = 1.0 / index
        candidates.append({
            "id": cid,
            "candidate_id": cid,
            "source_id": "request_attachment",
            "content": window["text"],
            "modality": "AUDIO_TRANSCRIPT",
            "start_timestamp": window["start"],
            "end_timestamp": window["end"],
            "score": score,
            "first_stage_rank": index,
            "first_stage_ranks": {"asr": index},
            "first_stage_scores": {"asr": score},
            "retrieval_tracks": ["asr"],
            "channel": "asr",
            "metadata": {
                "attachment_transcript": True,
                "attachment_kind": kind,
                "attachment_name": source_name,
                "transcript_text": window["text"],
            },
        })
    return candidates


# Share of a recording that must be detected speech for it to count as spoken.
# On the project's development clips, spoken recordings have a median share of
# 0.80 (148 of 150 are at or above 0.30) while 128 of 150 sound recordings
# have no detected speech at all.
SPEECH_FRACTION_THRESHOLD = 0.30


def speech_dominates(duration_seconds: Optional[float], speech_seconds: Optional[float]) -> bool:
    """True when a recording is mostly speech rather than other sound."""
    if not duration_seconds or duration_seconds <= 0 or not speech_seconds:
        return False
    return speech_seconds >= 1.0 and speech_seconds / duration_seconds >= SPEECH_FRACTION_THRESHOLD
