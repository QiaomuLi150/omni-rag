"""Access control and request limits for the gateway.

API keys
    Set ``MMR_API_KEYS`` (comma-separated) or ``MMR_API_KEYS_FILE`` (one key
    per line) to require a key on ``/v1/*`` and ``/metrics``.  Clients send it
    as ``Authorization: Bearer <key>`` or ``X-API-Key: <key>``.  If keys are
    configured but none can be loaded (for example an unreadable file), every
    request is refused.

No key configured
    The gateway then serves this machine only: the caller's address must be a
    loopback address, the ``Host`` header must name the loopback interface and
    a browser ``Origin``, if sent, must be loopback or listed in
    ``MMR_CORS_ORIGINS``.  Liveness (``/health``) is always answered.  Set
    ``MMR_ALLOW_UNAUTHENTICATED_NETWORK=1`` only where something else, such as
    an authenticating proxy, controls who can reach the port.

Request size
    ``MMR_MAX_REQUEST_MB`` (default 64) bounds the request body.  Uploads are
    sent as base64 inside the JSON body, so this is also the practical limit
    for an uploaded image or audio clip; large media should be given as a
    server path instead.

Cross-origin access
    ``MMR_CORS_ORIGINS`` lists the browser origins that may call the API.  By
    default none may; ``*`` allows any origin but then never with credentials.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional
from urllib.parse import urlsplit

from fastapi import Request

from api.errors import UnauthorizedError
from src.security import corpus_access
from src.security.principals import AuthError


@lru_cache(maxsize=16)
def _parse_keys(raw: str, file_path: str, file_mtime: int) -> FrozenSet[str]:
    keys = {item.strip() for item in raw.split(",") if item.strip()}
    if file_path:
        try:
            for line in Path(file_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    keys.add(line)
        except OSError:
            pass
    return frozenset(keys)


def configured_api_keys() -> FrozenSet[str]:
    file_path = os.environ.get("MMR_API_KEYS_FILE", "").strip()
    mtime = 0
    if file_path:
        try:
            mtime = Path(file_path).stat().st_mtime_ns
        except OSError:
            mtime = -1
    return _parse_keys(os.environ.get("MMR_API_KEYS", ""), file_path, mtime)


def auth_configured() -> bool:
    """True when the operator asked for API keys, whether or not any could be loaded."""
    return bool(os.environ.get("MMR_API_KEYS", "").strip() or os.environ.get("MMR_API_KEYS_FILE", "").strip()
                or corpus_access.enabled())


def auth_enabled() -> bool:
    return bool(configured_api_keys())


def _presented_key(request: Request) -> Optional[str]:
    authorization = request.headers.get("Authorization", "")
    if authorization[:7].lower() == "bearer ":
        return authorization[7:].strip() or None
    key = request.headers.get("X-API-Key", "").strip()
    return key or None


async def require_api_key(request: Request) -> None:
    """FastAPI dependency: reject the request unless it carries a configured key."""
    if corpus_access.enabled():
        _authenticate_principal(request)
        return
    keys = configured_api_keys()
    if not keys:
        if auth_configured():
            raise UnauthorizedError("API keys are configured but none could be loaded")
        return
    presented = _presented_key(request)
    if presented is None:
        raise UnauthorizedError("An API key is required")
    candidate = presented.encode("utf-8")
    # Compare against every key so the time taken does not reveal which one matched.
    matched = False
    for key in keys:
        matched = hmac.compare_digest(candidate, key.encode("utf-8")) or matched
    if not matched:
        raise UnauthorizedError("The API key is not valid")


def _authenticate_principal(request: Request) -> None:
    """With a principals file, its keys are the only ones: each names what the caller may read."""
    try:
        principals = corpus_access.registry()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise UnauthorizedError("Corpus permissions are configured but could not be loaded") from exc
    try:
        request.state.principal = principals.authenticate(_presented_key(request))
    except AuthError as exc:
        raise UnauthorizedError("An API key is required" if _presented_key(request) is None
                                else "The API key is not valid") from exc
    corpus_access.install_read_guard()


def max_request_bytes() -> int:
    return int(float(os.environ.get("MMR_MAX_REQUEST_MB", "64")) * 1024 * 1024)


def _cors_origins() -> List[str]:
    return [item.strip() for item in os.environ.get("MMR_CORS_ORIGINS", "").split(",") if item.strip()]


def cors_settings() -> Dict[str, Any]:
    origins = _cors_origins()
    wildcard = origins == ["*"]
    return {
        "allow_origins": origins,
        # Browsers refuse credentialed requests to a wildcard origin; only a
        # named origin may send credentials.
        "allow_credentials": bool(origins) and not wildcard,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }


_ALWAYS_REACHABLE = ("/health", "/health/live")


def _is_loopback_name(host: Optional[str]) -> bool:
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _hostname(netloc: str) -> Optional[str]:
    try:
        return urlsplit(netloc).hostname
    except ValueError:
        return None


class LocalOnlyWithoutKeysMiddleware:
    """With no API key configured, answer only callers on this machine."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not self._refused(scope):
            await self.app(scope, receive, send)
            return
        await BodySizeLimitMiddleware._reject(
            send, 403, "LOCAL_ACCESS_ONLY",
            "No API key is configured, so this server answers requests from its own machine only",
        )

    @staticmethod
    def _refused(scope: Dict[str, Any]) -> bool:
        if auth_configured() or os.environ.get("MMR_ALLOW_UNAUTHENTICATED_NETWORK", "0").strip() == "1":
            return False
        if scope.get("path") in _ALWAYS_REACHABLE:
            return False
        headers = {name.lower(): value.decode("latin-1") for name, value in scope.get("headers") or []}
        client = scope.get("client")
        try:
            peer = ipaddress.ip_address(client[0]) if client else None
        except ValueError:
            peer = None  # not a network address (in-process test client)
        if peer is not None:
            if not (getattr(peer, "ipv4_mapped", None) or peer).is_loopback:
                return True
            # A web page can make a browser on this machine resolve its own
            # name to 127.0.0.1; the Host header still carries that name.
            if not _is_loopback_name(_hostname("//" + headers.get(b"host", ""))):
                return True
        origin = headers.get(b"origin")
        if origin is None or origin in _cors_origins() or _cors_origins() == ["*"]:
            return False
        return not _is_loopback_name(_hostname(origin))


class BodySizeLimitMiddleware:
    """Refuse request bodies larger than the configured limit before reading them."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or scope.get("method") not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return
        headers = {name.lower(): value for name, value in scope.get("headers") or []}
        declared = headers.get(b"content-length")
        if declared is None or not declared.isdigit():
            await self._reject(send, 411, "LENGTH_REQUIRED", "A Content-Length header is required")
            return
        limit = max_request_bytes()
        if int(declared) > limit:
            await self._reject(
                send, 413, "REQUEST_TOO_LARGE",
                f"The request body exceeds the {limit // (1024 * 1024)} MB limit",
            )
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send: Any, status_code: int, error_code: str, message: str) -> None:
        body = json.dumps({"error_code": error_code, "message": message}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})
