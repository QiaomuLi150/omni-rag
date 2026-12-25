"""Optional outbound connection guard for an experimental gateway process.

When ``MMR_OUTBOUND_ALLOW_PORTS`` is set (comma-separated ports), this process may open TCP connections only to loopback on those ports: a connection to any other port or host (the shared Qdrant,
:8000-:8004, the internet) raises ``PermissionError`` before a packet is sent.  It exists so that an isolated test gateway cannot reach a service it was not budgeted for even if some code path
ignores the URL settings.  Not set (the default, and the live gateway): nothing is patched.
"""

from __future__ import annotations

import os
import socket
from typing import Iterable, Optional, Set

_installed: Optional[Set[int]] = None
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _check(address, allowed: Set[int]) -> None:
    if isinstance(address, tuple) and len(address) >= 2:
        host, port = str(address[0]), int(address[1])
        if host in _LOOPBACK and port in allowed:
            return
        raise PermissionError(f"outbound connection to {host}:{port} refused by MMR_OUTBOUND_ALLOW_PORTS (allowed loopback ports: {sorted(allowed)})")
    # AF_UNIX and other address families are not used by this gateway; refuse them too
    raise PermissionError(f"outbound connection to {address!r} refused by MMR_OUTBOUND_ALLOW_PORTS")


def install(ports: Iterable[int]) -> Set[int]:
    global _installed
    allowed = {int(p) for p in ports}
    if _installed is not None:
        _installed |= allowed
        return _installed
    _installed = allowed
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def connect(self, address):
        _check(address, _installed)
        return real_connect(self, address)

    def connect_ex(self, address):
        _check(address, _installed)
        return real_connect_ex(self, address)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex
    return _installed


def install_from_env() -> Optional[Set[int]]:
    raw = os.environ.get("MMR_OUTBOUND_ALLOW_PORTS", "").strip()
    if not raw:
        return None
    return install(int(x) for x in raw.split(",") if x.strip())
