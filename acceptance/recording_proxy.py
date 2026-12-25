"""Loopback recording proxy that fences provider dispatch during live acceptance.

Every model or database call of the isolated gateway goes through one listener
per provider.  A call is forwarded, byte for byte, only if its operation is
listed and every ceiling still has room.  Before transport an *intent* is made
durable; afterwards exactly one *outcome* is written for it.  Nothing is ever
retried or resent here, and the first failure or refusal halts all further
model dispatch.

The journal holds no prompt, media, header, credential or file path: only
sizes, counts, fingerprints, model and request identifiers, usage and timing.
A case may name synthetic marker strings to watch for; the journal then records
which of them a model request body contained, by name and never by text.

What this cannot show: whether the provider executed a request once, or whether
a model used what it received.  After a lost response the outcome is recorded
as unknown and still counts against the ceilings.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import http.client
import json
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
        "transfer-encoding", "upgrade", "host", "content-length"}
_LOOPBACK = ("127.0.0.1", "::1", "localhost")
_MAX_BODY = 64 * 1024 * 1024

OK = "RESPONSE_OK"
HTTP_ERROR = "RESPONSE_HTTP_ERROR"
MALFORMED = "RESPONSE_MALFORMED"
NOT_SENT = "TRANSPORT_NOT_SENT"
UNKNOWN = "OUTCOME_UNKNOWN"


class Refused(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Operation:
    method: str
    path: str                      # regular expression, matched against the whole path
    kind: str = "model"            # "model": fenced and journalled with a manifest; "read": probe or query
    ceiling: int = 0
    models: Tuple[str, ...] = ()   # if set, the request's "model" field must be one of these
    allow_duplicate: bool = False

    @property
    def name(self) -> str:
        return f"{self.method} {self.path}"


@dataclass
class Listener:
    name: str
    upstream: Tuple[str, int]
    operations: Sequence[Operation]
    listen_port: int = 0
    timeout: float = 180.0


def _media_from_b64(kind: str, text: str) -> Dict[str, Any]:
    mime = ""
    if text.startswith("data:"):
        head, _, text = text.partition(",")
        mime = head[5:].split(";")[0]
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Refused("MEDIA_NOT_DECODABLE") from exc
    return {"kind": kind or mime.split("/")[0] or "unknown", "mime": mime, "origin": "inline",
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _media_from_path(kind: str, text: str, roots: Sequence[Path]) -> Dict[str, Any]:
    """A path the provider will open itself.  Only files under an approved root may be named."""
    path = Path(text[7:] if text.startswith("file://") else text)
    try:
        real = path.resolve(strict=True)
    except OSError as exc:
        raise Refused("MEDIA_PATH_UNREADABLE") from exc
    if not any(real == root or root in real.parents for root in roots):
        raise Refused("MEDIA_PATH_OUTSIDE_APPROVED_ROOTS")
    digest, size = hashlib.sha256(), 0
    with real.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
            size += len(block)
    return {"kind": kind, "mime": "", "origin": "path", "bytes": size, "sha256": digest.hexdigest()}


def media_manifest(body: Any, roots: Sequence[Path]) -> List[Dict[str, Any]]:
    """Every media part of a request body, in order of appearance."""
    parts: List[Dict[str, Any]] = []

    def reference(kind: str, value: str) -> None:
        if value.startswith("data:"):
            parts.append(_media_from_b64(kind, value))
        elif value.startswith(("http://", "https://")):
            raise Refused("REMOTE_MEDIA_URL")
        else:
            parts.append(_media_from_path(kind, value, roots))

    def walk(node: Any, key: str = "") -> None:
        if isinstance(node, dict):
            for name, value in node.items():
                walk(value, name)
        elif isinstance(node, list):
            for value in node:
                walk(value, key)
        elif isinstance(node, str) and node:
            kind = key.split("_")[0]
            if key in ("image_base64", "audio_base64", "video_base64"):
                parts.append(_media_from_b64(kind, node))
            elif key in ("image_path", "audio_path", "video_path"):
                reference(kind, node)
            elif key == "url" or node.startswith("data:"):
                reference("", node)

    walk(body)
    return parts


@dataclass
class _Case:
    case_id: str
    ceilings: Dict[str, int]
    used: Dict[str, int] = field(default_factory=dict)
    watch: Dict[str, bytes] = field(default_factory=dict)


class RecordingProxy:
    def __init__(self, listeners: Sequence[Listener], journal: os.PathLike, *, key: bytes,
                 total_model_ceiling: int, media_roots: Sequence[os.PathLike] = ()):
        for listener in listeners:
            if listener.upstream[0] not in _LOOPBACK:
                raise ValueError("upstreams must be loopback services")
        if len(key) < 16:
            raise ValueError("the fingerprint key needs at least 16 bytes")
        self.listeners = {listener.name: listener for listener in listeners}
        self.key = key
        self.total_model_ceiling = int(total_model_ceiling)
        self.roots = [Path(root).resolve() for root in media_roots]
        self.lock = threading.Lock()
        self.records: List[Dict[str, Any]] = []
        self.halt_reason: Optional[str] = None
        self.ports: Dict[str, int] = {}
        self._case: Optional[_Case] = None
        self._used: Dict[str, int] = {}          # "listener operation" -> attempts
        self._model_total = 0
        self._seen: set = set()
        self._seq = 0
        self._servers: List[ThreadingHTTPServer] = []
        self._journal_path = Path(journal)
        self._restore()
        fd = os.open(self._journal_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        self._journal = os.fdopen(fd, "a", encoding="utf-8")

    # -- journal -------------------------------------------------------------------------------
    def _restore(self) -> None:
        """Ceilings survive a restart: earlier intents stay spent, and an unfinished one halts."""
        if not self._journal_path.exists():
            return
        open_intents = set()
        for line in self._journal_path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)          # a damaged journal must stop the run, not be skipped
            self._seq = max(self._seq, entry.get("seq", 0))
            if entry["event"] == "intent":
                open_intents.add(entry["seq"])
                self._count(entry["slot"], entry["kind"])
                if entry["kind"] == "model":
                    self._seen.add((entry["slot"], entry["body_hmac"]))
            elif entry["event"] == "outcome":
                open_intents.discard(entry["seq"])
                if entry["kind"] == "model" and entry["outcome"] != OK:
                    self.halt_reason = f"PRIOR_{entry['outcome']}"
            elif entry["event"] == "refused":
                self.halt_reason = f"PRIOR_REFUSAL_{entry['reason']}"
        if open_intents:
            self.halt_reason = "PRIOR_INTENT_WITHOUT_OUTCOME"

    def _write(self, entry: Dict[str, Any]) -> None:
        self._journal.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")
        self._journal.flush()
        os.fsync(self._journal.fileno())
        self.records.append(entry)

    def _count(self, slot: str, kind: str) -> None:
        self._used[slot] = self._used.get(slot, 0) + 1
        if kind == "model":
            self._model_total += 1

    def fingerprint(self, data: bytes) -> str:
        return hmac.new(self.key, data, hashlib.sha256).hexdigest()

    # -- control -------------------------------------------------------------------------------
    def begin_case(self, case_id: str, ceilings: Dict[str, int], watch: Optional[Dict[str, str]] = None) -> None:
        """``watch`` maps a name to a plain ASCII marker, which JSON carries unescaped."""
        markers = {name: text.encode("ascii") for name, text in (watch or {}).items()}
        if any(not text or any(c in text for c in b'"\\/') or any(c < 32 for c in text) for text in markers.values()):
            raise ValueError("a marker must be non-empty printable ASCII without quotes or slashes")
        with self.lock:
            self._case = _Case(case_id, dict(ceilings), watch=markers)

    def end_case(self) -> Dict[str, int]:
        with self.lock:
            used, self._case = (dict(self._case.used) if self._case else {}), None
            return used

    @property
    def model_attempts(self) -> int:
        return self._model_total

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.ports[name]}"

    def start(self) -> "RecordingProxy":
        for listener in self.listeners.values():
            proxy, current = self, listener

            class Handler(BaseHTTPRequestHandler):
                protocol_version = "HTTP/1.1"

                def log_message(self, *args):
                    return

                def _any(self, _proxy=proxy, _listener=current):
                    _proxy._serve(_listener, self)

                do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _any

            server = ThreadingHTTPServer(("127.0.0.1", listener.listen_port), Handler)
            server.daemon_threads = True
            self.ports[listener.name] = server.server_address[1]
            self._servers.append(server)
            threading.Thread(target=server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        self._journal.close()

    # -- dispatch ------------------------------------------------------------------------------
    def _serve(self, listener: Listener, handler: BaseHTTPRequestHandler) -> None:
        method = handler.command.upper()
        path = handler.path.split("?")[0]
        length = handler.headers.get("Content-Length")
        operation = next((op for op in listener.operations
                          if op.method == method and re.fullmatch(op.path, path)), None)
        base = {"listener": listener.name, "method": method,
                "request_id": (handler.headers.get("X-Request-ID") or "")[:64] or None}
        try:
            if handler.headers.get("Transfer-Encoding"):
                raise Refused("CHUNKED_REQUEST")
            size = int(length or 0)
            if not 0 <= size <= _MAX_BODY:
                raise Refused("REQUEST_TOO_LARGE")
            body = handler.rfile.read(size) if size else b""
            entry = self._reserve(listener, operation, base, body)
        except Exception as exc:
            reason = exc.reason if isinstance(exc, Refused) else f"SERIALIZATION_FAILED_{type(exc).__name__}"
            with self.lock:
                self.halt_reason = self.halt_reason or reason
                self._seq += 1
                self._write({"event": "refused", "seq": self._seq, "reason": reason, "time": time.time(),
                             "case": self._case.case_id if self._case else None, **base})
            self._reply(handler, 403, json.dumps({"error": "proxy_refused", "reason": reason}).encode(), {})
            return
        self._dispatch(listener, handler, body, entry)

    def _reserve(self, listener: Listener, operation: Optional[Operation], base: Dict[str, Any],
                 body: bytes) -> Dict[str, Any]:
        if operation is None:
            raise Refused("OPERATION_NOT_AUTHORIZED")
        slot = f"{listener.name} {operation.name}"
        model = operation.kind == "model"
        manifest: Dict[str, Any] = {}
        if model:
            parsed = json.loads(body)
            if not isinstance(parsed, dict):
                raise Refused("BODY_NOT_AN_OBJECT")
            named = parsed.get("model")
            if operation.models and named not in operation.models:
                raise Refused("MODEL_NOT_AUTHORIZED")
            inputs = parsed.get("input", parsed.get("documents"))
            manifest = {"model": named, "media": media_manifest(parsed, self.roots),
                        "inputs": len(inputs) if isinstance(inputs, list) else None,
                        "max_tokens": parsed.get("max_tokens", parsed.get("max_new_tokens"))}
        fingerprint = self.fingerprint(body)
        with self.lock:
            case = self._case
            if model:
                if self.halt_reason:
                    raise Refused("HALTED")
                if case is None:
                    raise Refused("NO_ACTIVE_CASE")
                if (slot, fingerprint) in self._seen and not operation.allow_duplicate:
                    raise Refused("RESEND_OF_IDENTICAL_REQUEST")
                if case.used.get(listener.name, 0) >= case.ceilings.get(listener.name, 0):
                    raise Refused("CASE_CEILING")
                if self._model_total >= self.total_model_ceiling:
                    raise Refused("TOTAL_CEILING")
            if self._used.get(slot, 0) >= operation.ceiling:
                raise Refused("OPERATION_CEILING")
            self._seq += 1
            entry = {"event": "intent", "seq": self._seq, "time": time.time(), "slot": slot,
                     "kind": operation.kind, "case": case.case_id if case else None,
                     "body_bytes": len(body), "body_hmac": fingerprint, **base, **manifest}
            if model and case.watch:
                entry["markers"] = sorted(name for name, text in case.watch.items() if text in body)
            self._write(entry)           # durable before any byte leaves; a failure here refuses
            self._count(slot, operation.kind)
            if model:
                self._seen.add((slot, fingerprint))
                case.used[listener.name] = case.used.get(listener.name, 0) + 1
        return entry

    def _dispatch(self, listener: Listener, handler: BaseHTTPRequestHandler, body: bytes,
                  intent: Dict[str, Any]) -> None:
        started = time.perf_counter()
        status, data, headers, outcome, detail = 502, b"", {}, NOT_SENT, None
        connection = http.client.HTTPConnection(*listener.upstream, timeout=listener.timeout)
        try:
            connection.connect()
            outcome = UNKNOWN            # from here on, bytes may have reached the provider
            forwarded = {k: v for k, v in handler.headers.items() if k.lower() not in _HOP}
            connection.request(handler.command, handler.path, body=body or None, headers=forwarded)
            response = connection.getresponse()
            data = response.read()
            status = response.status
            headers = {k: v for k, v in response.getheaders() if k.lower() not in _HOP}
            outcome = OK if status < 400 else HTTP_ERROR
        except (OSError, socket.timeout, http.client.HTTPException) as exc:
            detail = type(exc).__name__
        finally:
            connection.close()
        record = {"event": "outcome", "seq": intent["seq"], "kind": intent["kind"], "case": intent["case"],
                  "listener": listener.name, "status": status if data or outcome == OK else None,
                  "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                  "response_bytes": len(data), "error": detail}
        if intent["kind"] == "model" and outcome == OK:
            try:
                reply = json.loads(data)
                usage = reply.get("usage") or {}
                record["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                         "prompt_tokens_details") if k in usage}
                record.update({k: reply[k] for k in ("frames_sampled", "video_seconds") if k in reply})
                record["response_model"] = reply.get("model")
            except (ValueError, AttributeError):
                outcome = MALFORMED
        record["outcome"] = outcome
        with self.lock:
            if intent["kind"] == "model" and outcome != OK:
                self.halt_reason = self.halt_reason or outcome
            self._write(record)
        if outcome in (NOT_SENT, UNKNOWN):
            status, data, headers = 502, json.dumps({"error": "proxy_upstream", "outcome": outcome}).encode(), {}
        self._reply(handler, status, data, headers)

    @staticmethod
    def _reply(handler: BaseHTTPRequestHandler, status: int, data: bytes, headers: Dict[str, str]) -> None:
        try:
            handler.send_response(status)
            for name, value in (headers or {"Content-Type": "application/json"}).items():
                if name.lower() not in ("server", "date"):
                    handler.send_header(name, value)
            handler.send_header("Content-Length", str(len(data)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            if handler.command != "HEAD":
                handler.wfile.write(data)
        except OSError:
            pass          # the caller gave up; the outcome is already recorded
        handler.close_connection = True


QDRANT_READS = (
    Operation("GET", r"/|/healthz|/aliases|/collections(/[^/]+(/exists|/aliases)?)?", "read", 400),
    Operation("POST", r"/collections/[^/]+/points(/query(/batch|/groups)?|/search(/batch|/groups)?|/scroll|/count)?",
              "read", 200),
)
