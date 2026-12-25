"""Opt-in, private receipts for gateway provider attempts.

The journal records durable pre-dispatch intent and a separate terminal
observation. It never stores prompts, media bytes, model answers, or exception
messages. A started intent with no terminal receipt is ambiguous and must not
be replayed automatically: remote execution cannot be inferred from a local
process crash.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple


class ReceiptError(RuntimeError):
    """The opt-in receipt journal could not safely record an attempt."""


class DuplicateProviderAttempt(ReceiptError):
    """A request/stage identity already has a durable pre-dispatch receipt."""


@dataclass(frozen=True)
class ProviderAttemptHandle:
    attempt_id: str
    intent_path: Path
    request_id: str
    stage_id: str
    started_monotonic: float


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


class ProviderAttemptReceiptHook:
    """Append-only local receipt store, enabled only when explicitly configured."""

    SCHEMA = "omni.provider_attempt_receipt/v1"

    def __init__(self, root: Path | str, hmac_key: str | bytes):
        key = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        if len(key) < 16:
            raise ValueError("provider receipt HMAC key must contain at least 16 bytes")
        self.key = key
        self.root = Path(root).expanduser().absolute()
        if self.root.exists() and self.root.is_symlink():
            raise ReceiptError("provider receipt directory must not be a symlink")
        self.attempt_dir = self.root / "attempts"
        self.application_dir = self.root / "application"
        self._private_dir(self.root)
        self._private_dir(self.attempt_dir)
        self._private_dir(self.application_dir)

    @classmethod
    def from_environment(cls) -> Optional["ProviderAttemptReceiptHook"]:
        directory = os.environ.get("MMR_PROVIDER_ATTEMPT_RECEIPT_DIR", "").strip()
        key = os.environ.get("MMR_PROVIDER_ATTEMPT_RECEIPT_KEY", "")
        if not directory and not key:
            return None
        if not directory or not key:
            raise ReceiptError(
                "provider receipts require both MMR_PROVIDER_ATTEMPT_RECEIPT_DIR "
                "and MMR_PROVIDER_ATTEMPT_RECEIPT_KEY"
            )
        return cls(directory, key)

    @staticmethod
    def _private_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            path.chmod(0o700)
        except OSError as exc:
            raise ReceiptError("could not set private provider receipt directory mode") from exc
        if not path.is_dir() or path.is_symlink():
            raise ReceiptError("provider receipt path must be a real directory")

    def _hmac(self, value: bytes) -> str:
        return hmac.new(self.key, value, hashlib.sha256).hexdigest()

    def _atomic_create(self, target: Path, record: Mapping[str, Any]) -> None:
        payload = (json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        temp_path: Optional[Path] = None
        try:
            fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
            temp_path = Path(name)
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp_path, target)
            except FileExistsError as exc:
                raise DuplicateProviderAttempt("receipt already exists; refusing dispatch or overwrite") from exc
            directory_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except DuplicateProviderAttempt:
            raise
        except Exception as exc:
            raise ReceiptError("could not durably persist provider receipt") from exc
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _media_identity(self, item: Any, ordinal: int) -> Dict[str, Any]:
        if isinstance(item, (bytes, bytearray, memoryview)):
            raw = bytes(item)
            return {
                "ordinal": ordinal,
                "kind": "bytes",
                "length": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        try:
            path = Path(str(item)).expanduser()
            if path.is_file():
                digest, size = _sha256_file(path)
                return {"ordinal": ordinal, "kind": "file", "length": size, "sha256": digest}
        except (OSError, ValueError, TypeError):
            pass
        raw_name = str(item).encode("utf-8", errors="replace")
        return {
            "ordinal": ordinal,
            "kind": type(item).__name__,
            "length": len(raw_name),
            "identity_hmac_sha256": self._hmac(raw_name),
            "content_hash_status": "UNAVAILABLE",
        }

    def _source_identity(self, source: Mapping[str, Any], ordinal: int) -> Dict[str, Any]:
        identity = str(source.get("source_id") or source.get("candidate_id") or "")
        supplied_hash = source.get("source_sha256")
        return {
            "ordinal": ordinal,
            "source_id_hmac_sha256": self._hmac(identity.encode("utf-8")) if identity else None,
            "source_sha256": str(supplied_hash) if supplied_hash else None,
        }

    def _attempt_identity(self, request_id: str, stage_id: str) -> str:
        identity = f"{request_id}\0{stage_id}".encode("utf-8")
        return self._hmac(identity)[:40]

    def reserve(
        self,
        *,
        request_id: str,
        route: str,
        stage_id: str,
        step_id: str,
        reason: str,
        provider_profile: str,
        model_id: str,
        prompt: str,
        media: Sequence[Any] = (),
        sources: Iterable[Mapping[str, Any]] = (),
        generation: Optional[Mapping[str, Any]] = None,
    ) -> ProviderAttemptHandle:
        """Persist intent before the provider function can run."""
        attempt_id = self._attempt_identity(str(request_id), str(stage_id))
        intent_path = self.attempt_dir / f"{attempt_id}.intent.json"
        prompt_hmac = self._hmac(str(prompt).encode("utf-8"))
        media_rows = [self._media_identity(item, index) for index, item in enumerate(media)]
        source_rows = [self._source_identity(item, index) for index, item in enumerate(sources)]
        generation_value = dict(generation or {})
        canonical = json.dumps(
            {
                "prompt_hmac_sha256": prompt_hmac,
                "media": media_rows,
                "sources": source_rows,
                "generation": generation_value,
                "route": str(route),
                "provider_profile": str(provider_profile),
                "model_id": str(model_id),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        record = {
            "schema": self.SCHEMA,
            "event": "provider_dispatch_intent",
            "attempt_id": attempt_id,
            "request_id": str(request_id),
            "route": str(route),
            "stage_id": str(stage_id),
            "step_id": str(step_id),
            "reason": str(reason),
            "provider_profile": str(provider_profile),
            "model_id": str(model_id),
            "created_at": _utc_now(),
            "state": "DISPATCH_INTENT_DURABLE",
            "remote_execution": "UNOBSERVABLE_UNTIL_PROVIDER_RESPONSE",
            "payload_fingerprint_hmac_sha256": self._hmac(canonical),
            "prompt_fingerprint_hmac_sha256": prompt_hmac,
            "media": media_rows,
            "sources": source_rows,
            "generation": generation_value,
            "raw_prompt_retained": False,
            "raw_media_retained": False,
        }
        self._atomic_create(intent_path, record)
        return ProviderAttemptHandle(
            attempt_id=attempt_id,
            intent_path=intent_path,
            request_id=str(request_id),
            stage_id=str(stage_id),
            started_monotonic=time.monotonic(),
        )

    @staticmethod
    def _value(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            if name in value:
                return value[name]
            return getattr(value, name, default)
        return getattr(value, name, default)

    def terminal(
        self,
        handle: ProviderAttemptHandle,
        *,
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> Dict[str, Any]:
        """Persist a provider terminal observation without retaining raw output."""
        if (result is None) == (error is None):
            raise ValueError("provide exactly one of result or error")
        terminal_path = self.attempt_dir / f"{handle.attempt_id}.terminal.json"
        if error is not None:
            count = getattr(error, "provider_call_count", None)
            count_exact = getattr(error, "provider_call_count_exact", False)
            provider_status = getattr(error, "provider_status", None)
            response_sha = getattr(error, "provider_response_sha256", None)
            classification = getattr(error, "provider_response_classification", None)
            if count == 0:
                state = "NOT_DISPATCHED"
            elif classification:
                state = str(classification)
            elif isinstance(error, (TimeoutError, ConnectionError)) or "timeout" in type(error).__name__.lower():
                state = "PROVIDER_INTERRUPTED"
            elif "json" in type(error).__name__.lower() or "malformed" in type(error).__name__.lower():
                state = "MALFORMED_PROVIDER_RESPONSE"
            else:
                state = "PROVIDER_ERROR"
            record = {
                "schema": self.SCHEMA,
                "event": "provider_attempt_terminal",
                "attempt_id": handle.attempt_id,
                "request_id": handle.request_id,
                "stage_id": handle.stage_id,
                "created_at": _utc_now(),
                "state": state,
                "error_type": type(error).__name__,
                "provider_status": provider_status,
                "provider_response_sha256": response_sha,
                "physical_http_attempts": count,
                "physical_http_attempts_exact": bool(count_exact),
                "usage_available": False,
                "usage": None,
                "latency_ms_observed": round((time.monotonic() - handle.started_monotonic) * 1000, 3),
                "remote_execution": "UNOBSERVABLE",
                "raw_error_message_retained": False,
            }
        else:
            text = self._value(result, "text")
            finish_reason = self._value(result, "finish_reason")
            status_code = self._value(result, "provider_status")
            count = self._value(result, "provider_call_count")
            count_exact = self._value(result, "provider_call_count_exact", False)
            response_sha = self._value(result, "provider_response_sha256")
            usage_available = self._value(result, "usage_available")
            prompt_tokens = self._value(result, "prompt_tokens")
            completion_tokens = self._value(result, "completion_tokens")
            usage = self._value(result, "usage")
            if isinstance(usage, Mapping):
                prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                completion_tokens = usage.get("completion_tokens", completion_tokens)
            if usage_available is None:
                usage_available = isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            if finish_reason in {"length", "max_tokens"}:
                state = "TRUNCATED_PROVIDER_OUTPUT"
            elif not isinstance(text, str) or not text.strip():
                state = "EMPTY_PROVIDER_CONTENT"
            else:
                state = "COMPLETED"
            output_fingerprint = self._hmac(text.encode("utf-8")) if isinstance(text, str) else None
            record = {
                "schema": self.SCHEMA,
                "event": "provider_attempt_terminal",
                "attempt_id": handle.attempt_id,
                "request_id": handle.request_id,
                "stage_id": handle.stage_id,
                "created_at": _utc_now(),
                "state": state,
                "provider_status": status_code,
                "provider_model": self._value(result, "model"),
                "provider_request_id": self._value(result, "request_id"),
                "finish_reason": finish_reason,
                "provider_response_sha256": response_sha,
                "output_fingerprint_hmac_sha256": output_fingerprint,
                "physical_http_attempts": count,
                "physical_http_attempts_exact": bool(count_exact),
                "usage_available": bool(usage_available),
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                } if usage_available else None,
                "latency_ms_provider": self._value(result, "latency_ms"),
                "latency_ms_observed": round((time.monotonic() - handle.started_monotonic) * 1000, 3),
                "remote_execution": "UNOBSERVABLE",
                "raw_output_retained": False,
            }
        self._atomic_create(terminal_path, record)
        return record

    def dispatch_once(self, context: Mapping[str, Any], call: Callable[[], Any]) -> Tuple[Any, ProviderAttemptHandle]:
        """Durably reserve, invoke once, and persist success or failure."""
        handle = self.reserve(**dict(context))
        try:
            result = call()
        except BaseException as exc:
            self.terminal(handle, error=exc)
            raise
        self.terminal(handle, result=result)
        return result, handle

    def application_outcome(
        self,
        handle: ProviderAttemptHandle,
        *,
        status: str,
        raw_answer: Optional[str] = None,
        public_answer: Optional[str] = None,
        answer_status: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> Dict[str, Any]:
        terminal_path = self.attempt_dir / f"{handle.attempt_id}.terminal.json"
        if not terminal_path.is_file():
            raise ReceiptError("application outcome requires a durable provider terminal receipt")
        record = {
            "schema": self.SCHEMA,
            "event": "application_release_outcome",
            "attempt_id": handle.attempt_id,
            "request_id": handle.request_id,
            "stage_id": handle.stage_id,
            "created_at": _utc_now(),
            "status": str(status),
            "answer_status": str(answer_status) if answer_status is not None else None,
            "raw_answer_fingerprint_hmac_sha256": self._hmac(raw_answer.encode("utf-8")) if raw_answer is not None else None,
            "public_answer_fingerprint_hmac_sha256": self._hmac(public_answer.encode("utf-8")) if public_answer is not None else None,
            "error_type": type(error).__name__ if error is not None else None,
            "raw_error_message_retained": False,
        }
        target = self.application_dir / f"{handle.attempt_id}.json"
        self._atomic_create(target, record)
        return record

    def unresolved_attempts(self) -> list[Dict[str, str]]:
        """List started attempts without terminal receipts; never replay them."""
        rows = []
        for intent in sorted(self.attempt_dir.glob("*.intent.json")):
            attempt_id = intent.name.removesuffix(".intent.json")
            terminal = self.attempt_dir / f"{attempt_id}.terminal.json"
            if terminal.exists():
                continue
            try:
                raw = json.loads(intent.read_text(encoding="utf-8"))
                rows.append({
                    "attempt_id": attempt_id,
                    "request_id": str(raw.get("request_id", "")),
                    "stage_id": str(raw.get("stage_id", "")),
                    "state": "UNRESOLVED_NO_REPLAY",
                })
            except Exception:
                rows.append({"attempt_id": attempt_id, "request_id": "", "stage_id": "", "state": "INTENT_UNREADABLE_NO_REPLAY"})
        return rows
