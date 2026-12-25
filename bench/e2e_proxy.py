"""A bounded forwarding proxy for one service, for the end-to-end validation: loopback only, an exact cap on the requests that may pass, a log of every one, and fault injection.

The isolated gateway is pointed at ``127.0.0.1:<proxy port>`` instead of the shared service.  Every request the gateway makes arrives here first:

* it is counted (per HTTP method) BEFORE it is forwarded, so a call that fails, times out or is cut still used its slot, and the library's own retries or resends are counted like any other request;
* past the cap it is refused with HTTP 503 and never forwarded (``breach`` is set and the driver stops the run); a service that is not budgeted at all is a proxy with caps of 0 (or no upstream);
* ``inject(n, status)`` answers the next ``n`` matching requests with ``status`` WITHOUT forwarding them (a fault the shared service never sees); they count against the cap;
* the log has time, method, path, status, milliseconds, byte counts, a SHA-256 of the request body (never the body), and how many requests were in flight at that moment, and the largest number in flight.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


class Proxy:
    def __init__(self, name: str, listen_port: int, upstream: Optional[Tuple[str, int]], caps: Dict[str, int], timeout: float = 120.0, host: str = "127.0.0.1",
                 local: Optional[Dict[Tuple[str, str], Tuple[int, Any]]] = None):
        """``local``: requests answered by the proxy itself, never forwarded (for example the Qdrant client's constructor-time ``GET /`` version probe, answered with a fixed document so that the shared
        Qdrant is not contacted); they count against ``caps`` like any request, and anything else to a service with no upstream is refused."""
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("the proxy binds to loopback only")
        if upstream is not None and upstream[0] not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("the upstream must be a loopback service")
        self.name, self.upstream, self.timeout, self.host, self.port = name, upstream, timeout, host, listen_port
        self.caps = {k.upper(): int(v) for k, v in caps.items()}
        self.local = dict(local or {})
        self.lock = threading.Lock()
        self.attempts: Dict[str, int] = {}          # requests received and passed on (forwarded or answered with an injected fault), per method
        self.refused = 0
        self.breach = threading.Event()
        self.log: List[Dict[str, Any]] = []
        self.inflight = 0
        self.max_inflight = 0
        self._faults: List[Dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    # ---------------------------------------------------------------------------------------- control
    def inject(self, n: int, status: int = 503, method: Optional[str] = None, path_contains: Optional[str] = None, body_contains: Optional[bytes] = None) -> None:
        """Answer the next ``n`` requests that match (method, path substring, a byte string in the body) with ``status`` instead of forwarding them."""
        with self.lock:
            self._faults.append({"left": int(n), "status": int(status), "method": method.upper() if method else None, "path": path_contains, "body": body_contains})

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {"service": self.name, "listen": f"{self.host}:{self.port}", "upstream": None if self.upstream is None else f"{self.upstream[0]}:{self.upstream[1]}", "caps": dict(self.caps),
                    "attempts": dict(self.attempts), "refused_over_cap": self.refused, "forwarded": sum(1 for r in self.log if r["outcome"] == "forwarded"),
                    "injected_faults": sum(1 for r in self.log if r["outcome"] == "injected"), "answered_locally": sum(1 for r in self.log if r["outcome"] == "local"), "max_inflight": self.max_inflight, "log": list(self.log)}

    def start(self) -> "Proxy":
        proxy = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a, **k):         # quiet
                return

            def _handle(self):
                proxy._serve(self)

            do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_HEAD = do_OPTIONS = _handle

        self._server = ThreadingHTTPServer((self.host, self.port), H)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    # ---------------------------------------------------------------------------------------- request handling
    def _serve(self, h: BaseHTTPRequestHandler) -> None:
        t0 = time.perf_counter()
        method = h.command.upper()
        n = int(h.headers.get("Content-Length") or 0)
        body = h.rfile.read(n) if n else b""
        rec: Dict[str, Any] = {"t": time.time(), "method": method, "path": h.path.split("?")[0], "req_bytes": len(body), "req_sha256": hashlib.sha256(body).hexdigest()[:16]}
        fault = None
        with self.lock:
            cap = self.caps.get(method, 0)
            used = self.attempts.get(method, 0)
            is_local = self.upstream is None and (method, rec["path"]) in self.local and used < cap
            if (self.upstream is None and not is_local) or used >= cap:
                self.refused += 1
                rec.update(outcome="refused", status=503, note=("no upstream (service not budgeted)" if self.upstream is None else f"{method} cap {cap} reached"))
                self.breach.set()
                self.log.append({**rec, "ms": 0.0, "inflight": self.inflight})
                refuse = True
            else:
                refuse = False
                self.attempts[method] = used + 1
                self.inflight += 1
                self.max_inflight = max(self.max_inflight, self.inflight)
                rec["inflight"] = self.inflight
                for f in self._faults:
                    if f["left"] > 0 and (f["method"] in (None, method)) and (f["path"] is None or f["path"] in rec["path"]) and (f["body"] is None or f["body"] in body):
                        f["left"] -= 1
                        fault = f
                        break
        if refuse:
            self._reply(h, 503, {"error": "proxy_cap", "service": self.name}, b"")
            return
        try:
            if is_local:
                status, obj = self.local[(method, rec["path"])]
                payload, headers = json.dumps(obj).encode(), {"Content-Type": "application/json"}
                rec.update(outcome="local", status=status, resp_bytes=len(payload))
            elif fault is not None:
                status, payload, headers = fault["status"], json.dumps({"error": "injected_fault", "service": self.name}).encode(), {"Content-Type": "application/json"}
                rec.update(outcome="injected", status=status, resp_bytes=len(payload))
            else:
                status, payload, headers = self._forward(method, h, body)
                rec.update(outcome="forwarded", status=status, resp_bytes=len(payload))
        except Exception as exc:
            status, payload, headers = 502, json.dumps({"error": "upstream_failed", "detail": f"{type(exc).__name__}: {exc}"[:200]}).encode(), {"Content-Type": "application/json"}
            rec.update(outcome="forwarded", status=502, resp_bytes=len(payload), note=f"{type(exc).__name__}: {exc}"[:200])
        finally:
            with self.lock:
                self.inflight -= 1
        rec["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        with self.lock:
            self.log.append(rec)
        self._reply(h, status, None, payload, headers)

    def _forward(self, method: str, h: BaseHTTPRequestHandler, body: bytes):
        conn = http.client.HTTPConnection(self.upstream[0], self.upstream[1], timeout=self.timeout)
        try:
            headers = {k: v for k, v in h.headers.items() if k.lower() not in HOP_BY_HOP}
            conn.request(method, h.path, body=body or None, headers=headers)
            r = conn.getresponse()
            data = r.read()
            return r.status, data, {k: v for k, v in r.getheaders() if k.lower() not in HOP_BY_HOP}
        finally:
            conn.close()

    @staticmethod
    def _reply(h: BaseHTTPRequestHandler, status: int, obj: Optional[Dict[str, Any]], payload: bytes, headers: Optional[Dict[str, str]] = None) -> None:
        data = json.dumps(obj).encode() if obj is not None else payload
        h.send_response(status)
        for k, v in (headers or {"Content-Type": "application/json"}).items():
            h.send_header(k, v)
        h.send_header("Content-Length", str(len(data)))
        h.send_header("Connection", "close")
        h.end_headers()
        if h.command != "HEAD":
            h.wfile.write(data)
