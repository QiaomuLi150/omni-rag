"""Which corpora an authenticated caller of the gateway may read.

Set ``MMR_PRINCIPALS_FILE`` to a ``principals.json`` (see ``principals.py``; mode 600) whose scopes read
``corpus:<scope_id>``.  Without it the gateway behaves as before: any accepted caller reads every selectable
corpus.  With it:

* the key decides the caller; a request names its corpus and may only name one the key holds;
* permissions, server file paths and evidence supplied in the request are refused;
* every read of the vector store is checked against the collections of the caller's corpora, and denied when no
  caller is known (fail closed), so a route or a retrieval step that was not checked earlier still cannot read.

This is access control for a trusted multi-user pilot, not tenant isolation: the process, the model services,
the logs and the operator's files are shared.
"""

from __future__ import annotations

import functools
import os
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, FrozenSet, Iterator, Mapping, Optional

from src.security.principals import AuthError, CALLER_SCOPE_FIELDS, FORBIDDEN_SCOPE, Principal, PrincipalRegistry

ENV = "MMR_PRINCIPALS_FILE"
_READS = ("query_points", "query_batch_points", "query_points_groups", "search", "search_batch", "scroll",
          "retrieve", "count", "facet", "recommend", "discover")
_collections: ContextVar[Optional[FrozenSet[str]]] = ContextVar("mmr_allowed_collections", default=None)
_loaded: tuple = (None, None)


def enabled() -> bool:
    return bool(os.environ.get(ENV, "").strip())


def registry() -> PrincipalRegistry:
    """The principals in force.  Raises when the file cannot be used, so that the caller refuses."""
    global _loaded
    path = Path(os.environ[ENV].strip())
    stamp = (str(path), path.stat().st_mtime_ns, path.stat().st_mode)
    if _loaded[0] != stamp:
        _loaded = (stamp, PrincipalRegistry.from_file(path))
    return _loaded[1]


def corpus_scope_name(scope_id: str) -> str:
    return f"corpus:{scope_id}"


def check_request(principal: Principal, request: Any) -> list[str]:
    """The corpora this request names, after refusing what the caller may not ask for."""
    plan = request.request_options.multi_modal_plan
    for filters in (request.filters, plan.source_filters if plan else None):
        _refuse_caller_scopes(filters)
    if request.source_context:
        raise _forbidden("evidence supplied in the request is not accepted when corpus permissions are on")
    for value in (request.image, request.audio, request.video):
        if value and str(value).strip() and not _is_upload(str(value).strip()):
            raise _forbidden("attach media by upload; server file paths are not accepted when corpus permissions are on")
    named = [request.corpus_scope] if request.corpus_scope else []
    if plan:
        channels = list(plan.retrieval_channels) or list(plan.requested_modalities)
        if any(not plan.scopes.get(channel) for channel in channels):
            raise _forbidden("every channel of a multi-corpus request must name its corpus")
        named += list(plan.scopes.values())
    if not named:
        raise _forbidden("name the corpus to search (corpus_scope)")
    for scope_id in named:
        if not principal.allows(corpus_scope_name(str(scope_id).strip())):
            raise _forbidden("no access to the requested corpus")
    return [str(scope_id).strip() for scope_id in named]


@contextmanager
def reading(collections: Any) -> Iterator[None]:
    """Allow the current thread of work to read exactly these collections."""
    token = _collections.set(frozenset(collections))
    try:
        yield
    finally:
        _collections.reset(token)


def install_read_guard() -> None:
    """Check every ``QdrantClient`` read while permissions are on.  Safe to call more than once."""
    from qdrant_client import QdrantClient

    for name in _READS:
        method = getattr(QdrantClient, name, None)
        if method is None or getattr(method, "_mmr_guarded", False):
            continue

        @functools.wraps(method)
        def guarded(self: Any, *args: Any, _method: Any = method, **kwargs: Any) -> Any:
            if enabled():
                collection = kwargs.get("collection_name", args[0] if args else None)
                allowed = _collections.get()
                if allowed is None or collection not in allowed:
                    raise _forbidden("this request may not read that collection")
            return _method(self, *args, **kwargs)

        guarded._mmr_guarded = True
        setattr(QdrantClient, name, guarded)


def _forbidden(message: str) -> AuthError:
    return AuthError(FORBIDDEN_SCOPE, message, 403)


def _is_upload(value: str) -> bool:
    from src.gateway.request_media import _looks_like_base64

    return value.startswith("data:") or _looks_like_base64(value)


def _refuse_caller_scopes(value: Any) -> None:
    if isinstance(value, Mapping):
        for key, inner in value.items():
            # ``{"key": "acl_scope", ...}`` is how a filter clause names a field.
            if str(key) in CALLER_SCOPE_FIELDS or (key == "key" and str(inner) in CALLER_SCOPE_FIELDS):
                raise _forbidden("permissions come from the API key and cannot be supplied in the request")
            _refuse_caller_scopes(inner)
    elif isinstance(value, (list, tuple)):
        for inner in value:
            _refuse_caller_scopes(inner)
