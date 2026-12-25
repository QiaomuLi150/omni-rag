"""Authenticated principals and server-enforced course permissions (SDD 11.1, decision D5).

``config/principals.json`` (untracked, mode 600) maps **hashed** API keys to principals::

    {"principals": [{"principal": "alice", "key_sha256": "<hex>", "scopes": ["course:ocw6006s20"], "roles": ["reader"]}]}

The gateway authenticates the key and applies the principal's scopes **itself** as a mandatory payload filter on every retrieval, scroll,
media fetch and cache lookup.  A caller-supplied ``acl_scope`` (or ``scopes``) is **rejected**, never merged; the caller's own filters can
only narrow, and asking for a course the principal does not hold is a 403 ``FORBIDDEN_SCOPE`` rather than an empty answer that would hide the
refusal.  Cache keys include the principal's scope set so nothing crosses principals.  With no principal a lecture corpus is refused unless
the operator opted into development mode (``MMR_OMNI_OPEN=1``).  Keys are compared in constant time and never logged.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence

ALL_SCOPES = "*"                      # development mode only (MMR_OMNI_OPEN=1)
FORBIDDEN_SCOPE = "FORBIDDEN_SCOPE"
UNAUTHENTICATED = "UNAUTHENTICATED"
FORBIDDEN_ROLE = "FORBIDDEN_ROLE"
CALLER_SCOPE_FIELDS = ("acl_scope", "acl_scopes", "scope", "scopes", "principal", "roles")


class AuthError(PermissionError):
    def __init__(self, code: str, message: str, status: int):
        super().__init__(message)
        self.code, self.status = code, status


@dataclass(frozen=True)
class Principal:
    name: str
    scopes: FrozenSet[str]
    roles: FrozenSet[str] = frozenset({"reader"})

    def allows(self, scope: str) -> bool:
        return ALL_SCOPES in self.scopes or scope in self.scopes

    @property
    def scope_digest(self) -> str:
        return hashlib.sha256("\n".join(sorted(self.scopes)).encode()).hexdigest()[:16]


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


class PrincipalRegistry:
    def __init__(self, entries: Sequence[Mapping[str, Any]]):
        self._by_hash: Dict[str, Principal] = {}
        for e in entries:
            digest = str(e["key_sha256"]).lower()
            if len(digest) != 64:
                raise ValueError(f"principal {e.get('principal')!r}: key_sha256 must be a 64-character hex digest (never store the key itself)")
            self._by_hash[digest] = Principal(e["principal"], frozenset(e.get("scopes", [])), frozenset(e.get("roles", ["reader"])))

    @classmethod
    def from_file(cls, path: Path, require_private: bool = True) -> "PrincipalRegistry":
        path = Path(path)
        if require_private and os.name == "posix" and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise PermissionError(f"{path} must not be readable by group or others (chmod 600)")
        return cls(json.loads(path.read_text())["principals"])

    def authenticate(self, api_key: Optional[str]) -> Principal:
        if not api_key:
            raise AuthError(UNAUTHENTICATED, "an API key is required", 401)
        candidate = hash_key(api_key)
        found: Optional[Principal] = None
        for digest, principal in self._by_hash.items():       # compare against every entry: time does not depend on which key matched
            if hmac.compare_digest(digest, candidate):
                found = principal
        if found is None:
            raise AuthError(UNAUTHENTICATED, "unknown API key", 401)
        return found


def resolve_principal(registry: Optional[PrincipalRegistry], api_key: Optional[str], env: Mapping[str, str] = os.environ) -> Principal:
    if api_key and registry is not None:
        return registry.authenticate(api_key)
    if env.get("MMR_OMNI_OPEN") == "1":
        return Principal("anonymous-dev", frozenset({ALL_SCOPES}), frozenset({"reader"}))
    raise AuthError(UNAUTHENTICATED, "a lecture corpus requires an authenticated principal", 401)


def require_role(principal: Principal, role: str) -> None:
    if role not in principal.roles:
        raise AuthError(FORBIDDEN_ROLE, f"role {role!r} required", 403)


def effective_scopes(principal: Principal, filters: Optional[Mapping[str, Any]] = None) -> List[str]:
    """The scopes a request may read: the principal's own, narrowed (never widened) by ``filters['course_id']`` / ``['course_ids']``."""
    filters = dict(filters or {})
    for bad in CALLER_SCOPE_FIELDS:
        if bad in filters:
            raise AuthError(FORBIDDEN_SCOPE, f"{bad!r} cannot be supplied by the caller; permissions come from the API key", 403)
    asked = filters.get("course_ids") or ([filters["course_id"]] if filters.get("course_id") else [])
    if not asked:
        return sorted(principal.scopes)
    wanted = [f"course:{c}" for c in asked]
    denied = [w for w in wanted if not principal.allows(w)]
    if denied:
        raise AuthError(FORBIDDEN_SCOPE, f"no access to {', '.join(denied)}", 403)
    return sorted(set(wanted))


def payload_filter(scopes: Sequence[str]) -> Dict[str, Any]:
    """The mandatory Qdrant-style filter; ``ALL_SCOPES`` (development) means no restriction."""
    if ALL_SCOPES in scopes:
        return {}
    return {"must": [{"key": "acl_scope", "match": {"any": list(scopes)}}]}


def authorize_units(principal: Principal, units: Iterable[Any]) -> List[Any]:
    """Defence in depth after retrieval: drop anything whose ``acl_scope`` the principal does not hold."""
    return [u for u in units if principal.allows(getattr(u, "acl_scope", None) or (u.get("acl_scope") if isinstance(u, dict) else ""))]


def cache_key(principal: Principal, *parts: Any) -> str:
    """A cache key that cannot be shared across principals with different scope sets."""
    body = json.dumps([principal.scope_digest, *parts], sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()
