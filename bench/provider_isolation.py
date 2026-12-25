"""Fail-closed provider injection and receipt checks for evaluation code.

This module is evaluation infrastructure. It does not change production
provider construction or request behavior.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import threading
import time
import uuid
from typing import Any, Callable, Iterator


class ProviderIsolationError(RuntimeError):
    """A fake evaluation route could reach an unintended provider or network."""


class ProviderReceiptError(ProviderIsolationError):
    """A dispatch is missing a unique, durable provider receipt."""


class ProviderNetworkBlocked(ProviderIsolationError):
    """A network connection was attempted inside a fake-provider boundary."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


@contextmanager
def block_network_connections() -> Iterator[list[str]]:
    """Block every outbound socket connect while fake providers are active.

    TestClient's in-process ASGI transport and embedded local Qdrant do not
    need sockets. Denying all connects ensures an alternate endpoint, ASR
    client, or provider object cannot escape the fake-provider boundary.
    The yielded list records attempted destinations without sending packets.
    """
    original_socket = socket.socket
    original_create_connection = socket.create_connection
    attempts: list[str] = []

    class DeniedSocket(original_socket):
        def connect(self, address: Any) -> None:
            attempts.append(repr(address))
            raise ProviderNetworkBlocked(f"network connection blocked in fake-provider mode: {address!r}")

        def connect_ex(self, address: Any) -> int:
            attempts.append(repr(address))
            raise ProviderNetworkBlocked(f"network connection blocked in fake-provider mode: {address!r}")

    def denied_create_connection(address: Any, *args: Any, **kwargs: Any):
        attempts.append(repr(address))
        raise ProviderNetworkBlocked(f"network connection blocked in fake-provider mode: {address!r}")

    socket.socket = DeniedSocket  # type: ignore[assignment,misc]
    socket.create_connection = denied_create_connection  # type: ignore[assignment]
    try:
        yield attempts
    finally:
        socket.socket = original_socket  # type: ignore[assignment]
        socket.create_connection = original_create_connection  # type: ignore[assignment]


class ProviderReceiptJournal:
    """Append-only dispatch intents and receipts, fsynced before returning."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()

    def _events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ProviderReceiptError(f"provider receipt journal is unreadable: {self.path}") from exc

    def _append(self, event: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path.parent.chmod(0o700)
        raw = _canonical(event) + b"\n"
        fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            view = memoryview(raw)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    raise ProviderReceiptError("could not durably append the provider dispatch record")
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        self.path.chmod(0o600)
        directory_fd = os.open(self.path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def begin(self, provider: str, method: str, request_sha256: str) -> str:
        if len(request_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in request_sha256.lower()):
            raise ProviderReceiptError("dispatch intent requires a SHA-256 request fingerprint")
        call_id = uuid.uuid4().hex
        with self._lock:
            self._append({
                "event": "DISPATCH_INTENT", "call_id": call_id,
                "provider": provider, "method": method,
                "request_sha256": request_sha256.lower(), "created_ns": time.time_ns(),
            })
        return call_id

    def receipt(self, call_id: str, response_sha256: str) -> None:
        if len(response_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in response_sha256.lower()):
            raise ProviderReceiptError("provider receipt requires a SHA-256 response fingerprint")
        with self._lock:
            events = self._events()
            intents = [e for e in events if e.get("event") == "DISPATCH_INTENT" and e.get("call_id") == call_id]
            receipts = [e for e in events if e.get("event") == "PROVIDER_RECEIPT" and e.get("call_id") == call_id]
            if len(intents) != 1 or receipts:
                raise ProviderReceiptError("cannot attach a receipt to a missing, duplicate, or already completed intent")
            self._append({
                "event": "PROVIDER_RECEIPT", "call_id": call_id,
                "response_sha256": response_sha256.lower(), "created_ns": time.time_ns(),
            })

    def require_receipt(self, call_id: str, *, public_response: Any = None) -> dict[str, Any]:
        # public_response is intentionally ignored: a route answer or HTTP 200
        # is not evidence that a provider dispatch was journaled.
        del public_response
        events = self._events()
        intents = [e for e in events if e.get("event") == "DISPATCH_INTENT" and e.get("call_id") == call_id]
        receipts = [e for e in events if e.get("event") == "PROVIDER_RECEIPT" and e.get("call_id") == call_id]
        if len(intents) != 1 or len(receipts) != 1:
            raise ProviderReceiptError(
                f"provider call {call_id!r} requires exactly one durable intent and one receipt; "
                f"found {len(intents)} intent(s), {len(receipts)} receipt(s)"
            )
        if events.index(intents[0]) >= events.index(receipts[0]):
            raise ProviderReceiptError("provider receipt precedes its dispatch intent")
        return receipts[0]

    def assert_complete(self) -> None:
        events = self._events()
        intents = [e for e in events if e.get("event") == "DISPATCH_INTENT"]
        receipts = [e for e in events if e.get("event") == "PROVIDER_RECEIPT"]
        intent_ids = [str(e.get("call_id") or "") for e in intents]
        receipt_ids = [str(e.get("call_id") or "") for e in receipts]
        if not intents and not receipts:
            return
        if len(set(intent_ids)) != len(intent_ids) or len(set(receipt_ids)) != len(receipt_ids):
            raise ProviderReceiptError("provider journal has duplicate call identities")
        if set(intent_ids) != set(receipt_ids) or len(intents) != len(receipts):
            raise ProviderReceiptError("provider journal has missing or orphan receipts")
        for call_id in intent_ids:
            self.require_receipt(call_id)

    def invoke(self, provider: str, method: str, request_sha256: str, dispatch: Callable[[], Any]) -> tuple[Any, str, str]:
        """Persist intent before invoking; persist and validate receipt after."""
        call_id = self.begin(provider, method, request_sha256)
        result = dispatch()
        response_digest = _sha(_canonical(result))
        self.receipt(call_id, response_digest)
        receipt = self.require_receipt(call_id)
        return result, call_id, str(receipt["response_sha256"])


class StrictFakeProvider:
    """Proxy an explicitly marked fake and receipt every provider method."""

    __omni_fake_provider__ = True

    def __init__(self, delegate: Any, journal: ProviderReceiptJournal, provider_name: str = "fake.minicpm"):
        if not bool(getattr(delegate, "__omni_fake_provider__", False)):
            raise ProviderIsolationError("fake mode refuses an unmarked or real provider object")
        self._delegate = delegate
        self._journal = journal
        self._provider_name = provider_name
        self.dispatch_receipts: list[dict[str, str]] = []

    @property
    def calls(self) -> list[dict[str, Any]]:
        return getattr(self._delegate, "calls", [])

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._delegate, name)
        if not name.startswith("generate_") or not callable(target):
            return target

        def guarded(*args: Any, **kwargs: Any) -> Any:
            prompt = args[0] if args else kwargs.get("prompt", "")
            media_fields = {}
            for key in ("audio_path", "video_path", "image_path"):
                media = kwargs.get(key)
                if media:
                    path = Path(str(media))
                    media_fields[key] = _sha(path.read_bytes()) if path.is_file() else _sha(str(media).encode())
            for key in ("audio_base64", "video_base64", "image_base64"):
                if kwargs.get(key):
                    media_fields[key] = _sha(str(kwargs[key]).encode())
            request_summary = {
                "method": name,
                "prompt_sha256": _sha(str(prompt).encode()),
                "media_sha256": media_fields,
                "max_new_tokens": kwargs.get("max_new_tokens"),
                "temperature": kwargs.get("temperature"),
            }
            request_sha256 = _sha(_canonical(request_summary))
            result, call_id, response_sha256 = self._journal.invoke(
                self._provider_name, name, request_sha256,
                lambda: target(*args, **kwargs),
            )
            if self.calls:
                self.calls[-1]["provider_call_id"] = call_id
                self.calls[-1]["provider_receipt_sha256"] = response_sha256
            self.dispatch_receipts.append({"call_id": call_id, "response_sha256": response_sha256})
            return result

        return guarded


def assert_fake_provider_attached(controller: Any, expected_fake: Any, *, active_attribute: str = "minicpm") -> None:
    if active_attribute != "minicpm":
        raise ProviderIsolationError(f"unsupported fake-provider attribute {active_attribute!r}; active MiniCPM dependency is 'minicpm'")
    if not bool(getattr(expected_fake, "__omni_fake_provider__", False)):
        raise ProviderIsolationError("fake mode refuses an unmarked or real provider object")
    if getattr(controller, "minicpm", None) is not expected_fake:
        raise ProviderIsolationError("the fake is not attached to the active controller.minicpm dispatch object")
    if not isinstance(expected_fake, StrictFakeProvider):
        raise ProviderIsolationError("fake mode requires a StrictFakeProvider with durable pre-dispatch intent and receipt journaling")
    for name in ("minicpm_client", "asr_client"):
        secondary = getattr(controller, name, None)
        if secondary is not None and secondary is not expected_fake:
            raise ProviderIsolationError(f"a secondary provider remains reachable through controller.{name}")
