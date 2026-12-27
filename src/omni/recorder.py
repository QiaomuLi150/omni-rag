"""Request-scoped recording of the model calls the live controller makes (experimental omni executor only).

``RecorderHub.install`` wraps, on the controller's own client OBJECTS (instance attributes; no class, no frozen file is edited), the gateway methods ``embed_text`` / ``embed_multimodal`` / ``rerank`` /
``generate``, the MiniCPM-o client methods ``generate_text`` / ``generate_image`` / ``generate_audio`` / ``generate_video``, and the ASR client factory of ``src.audio`` (a separate client the controller
does not own).  Each wrapper calls the original and returns or raises exactly what it did; the recorder only looks.

What is recorded per call: the client and method, its role (embed / rerank / reader / minicpm_text / asr), the endpoint the client is configured with, argument SUMMARIES (counts, sizes, media kinds, sha256 prefixes
of media bytes, never the bytes), the prompt text, the evidence ids named in the prompt or passed to the reranker, the raw output text, model name, finish reason, token counts and wall time.  Each rerank call is
one separate PASS with its input candidates (id, whether an image was sent, text length) and its output order and scores; scores are never merged across passes.

Access: the record file is written under ``MMR_OMNI_RECORD_DIR`` (directory mode 0700, file mode 0600); with the variable unset nothing is written and the envelope says the recorder is off.  Raw model output
stays in that file; the response carries only a compact summary (lengths and hashes, not text).

What it can and cannot see: calls made through the wrapped client objects.  Calls through any other client, and the HTTP-level retries or endpoint fallbacks inside a provider (one logical ``rerank`` may make
two HTTP requests), are NOT visible here; the counting proxy sees those, and ``coverage`` says which clients were wrapped.  A call made on a thread that carries no request context is attributed to the only
active request, or else counted in ``unattributed``.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.gateway.citation_handles import labels_in_use, restore_labels

RAW_TEXT_LIMIT = 6000
SCORE_SEMANTICS = ("relevance score from the Qwen3-VL-Reranker (POST /v2/rerank), one value per document within THIS call; no claim of comparability with scores from another call "
                   "(different pass, different document form) is made or tested")
EVIDENCE_ID_RE = re.compile(r"(?:citation_id|candidate_id):\s*\[?([^\]\s]+)\]?")
_current: "contextvars.ContextVar[Optional[RequestRecorder]]" = contextvars.ContextVar("omni_request_recorder", default=None)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def media_kind(item: Any) -> Dict[str, Any]:
    """What a media argument is, without keeping it: kind (image/audio/video/unknown), how it was given, its size and, for bytes, a hash prefix."""
    if isinstance(item, (bytes, bytearray)):
        b = bytes(item)
        kind = "image" if b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n" or b[:4] in (b"RIFF", b"GIF8") and b[8:12] == b"WEBP" else "unknown"
        return {"kind": kind, "given_as": "bytes", "bytes": len(b), "sha256_16": _sha(b)}
    s = str(item)
    if s.startswith("data:"):
        mime = s[5:s.find(";")] if ";" in s else s[5:s.find(",")]
        return {"kind": mime.split("/")[0] if "/" in mime else "unknown", "mime": mime, "given_as": "data_uri", "chars": len(s), "sha256_16": _sha(s.encode())}
    ext = Path(s).suffix.lower()
    kind = ("image" if ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif") else "audio" if ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a") else "video" if ext in (".mp4", ".mov", ".avi", ".mkv", ".webm") else "unknown")
    return {"kind": kind, "given_as": "path", "name": Path(s).name}


def _b64(kind: str, value: Optional[str]) -> Optional[Dict[str, Any]]:
    return {"kind": kind, "given_as": "base64", "chars": len(value), "sha256_16": _sha(value.encode())} if value else None


def _norm(v: Any) -> Optional[float]:
    try:
        return round(math.sqrt(sum(float(x) * float(x) for x in v)), 6)
    except Exception:
        return None


def prompt_evidence_ids(prompt: str) -> List[str]:
    out: List[str] = []
    for m in EVIDENCE_ID_RE.finditer(prompt or ""):
        if m.group(1) not in out:
            out.append(m.group(1))
    return out


_BLOCK = re.compile(r"<EVIDENCE>\n(?P<head>.*?)\ncontent:\n(?P<body>.*?)\n</EVIDENCE>", re.S)
_MARKERS = ("…[evidence_text_truncated]", "…[evidence_truncated_by_context_budget]", "…[evidence_text_window]")


def prompt_blocks(prompt: str) -> List[Dict[str, Any]]:
    """The evidence blocks of a grounded prompt as the READER received them: candidate id, delivered content length, and which truncation / window marker the packer left (the text is kept apart, in the local record only)."""
    out = []
    for m in _BLOCK.finditer(prompt or ""):
        cid = re.search(r"candidate_id:\s*(\S+)", m.group("head"))
        body = m.group("body")
        marker = next((k for k in _MARKERS if k in body), None)
        clean = body.replace(" " + marker, "").replace(marker + " ", "").replace(marker, "") if marker else body        # the packer's own marker is not page text
        out.append({"id": cid.group(1) if cid else None, "content_chars": len(clean), "marker": marker, "text": body})
    return out


def _text(res: Any) -> str:
    return str(res.get("text", "") if isinstance(res, dict) else getattr(res, "text", ""))


class RequestRecorder:
    def __init__(self, request_id: str, hub: "RecorderHub"):
        self.request_id, self.hub = request_id, hub
        self.started = time.time()
        self.calls: List[Dict[str, Any]] = []
        self.events: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def note_event(self, kind: str, detail: Optional[Dict[str, Any]] = None) -> None:
        """Something that happened to the request that is not a wrapped model call (a media file dropped by the gateway, an ASR fallback blocked)."""
        with self.lock:
            self.events.append({"kind": kind, "t_offset_ms": round((time.time() - self.started) * 1000.0, 1), **(detail or {})})

    def add(self, call: Dict[str, Any]) -> None:
        with self.lock:
            call["seq"] = len(self.calls) + 1
            call["t_offset_ms"] = round((call.pop("_t_start") - self.started) * 1000.0, 1)
            if call["role"] == "rerank":
                call["pass_index"] = 1 + sum(1 for c in self.calls if c["role"] == "rerank")
            self.calls.append(call)

    # ---------------------------------------------------------------------------------------- views
    def rerank_passes(self) -> List[Dict[str, Any]]:
        out = []
        for c in self.calls:
            if c["role"] != "rerank":
                continue
            out.append({"pass": c["pass_index"], "seq": c["seq"], "endpoint": c["endpoint"], "model": (c.get("result") or {}).get("model"), "degraded": (c.get("result") or {}).get("degraded"),
                        "degradation_reason": (c.get("result") or {}).get("degradation_reason"), "error": c.get("error"), "wall_ms": c["wall_ms"], "n_input": len(c["args"]["candidates"]),
                        "input_candidates": c["args"]["candidates"], "output_order": (c.get("result") or {}).get("output"), "top_k": c["args"].get("top_k"), "score_semantics": SCORE_SEMANTICS,
                        "scores_comparable_to_other_passes": "unknown (not tested)"})
        return out

    def modalities(self) -> Dict[str, Any]:
        """Observed delivery, by purpose.  ``observed`` False means nothing was seen (unavailable), not that nothing was delivered."""
        def blank() -> Dict[str, Any]:
            return {"calls": 0, "text": 0, "image": 0, "audio": 0, "video": 0, "unknown_media": 0}

        groups = {"reader": blank(), "asr": blank(), "minicpm_text": blank(), "rerank": blank(), "embed": blank()}
        for c in self.calls:
            g = groups.get(c["role"])
            if g is None or c.get("error") and not c.get("sent"):
                continue
            g["calls"] += 1
            m = c.get("delivered") or {}
            g["text"] += int(bool(m.get("text")))
            for k in ("image", "audio", "video"):
                g[k] += int(m.get(k, 0))
            g["unknown_media"] += int(m.get("unknown", 0))
        return {"observed": True, "groups": groups, "reader_called": groups["reader"]["calls"] > 0 or groups["asr"]["calls"] > 0 or groups["minicpm_text"]["calls"] > 0,
                "note": "a count of 0 with calls > 0 is an OBSERVED absence; with calls = 0 the model was not called at all"}

    def upstream_errors(self) -> List[Dict[str, Any]]:
        """Calls that raised, per role, with whether a LATER call of the same role and endpoint succeeded (``recovered``).  An unrecovered embedding error must never be read as an empty retrieval."""
        out = []
        for i, c in enumerate(self.calls):
            if not c.get("error"):
                continue
            later_ok = any(not d.get("error") and d["role"] == c["role"] and d["endpoint"] == c["endpoint"] for d in self.calls[i + 1:])
            out.append({"seq": c["seq"], "role": c["role"], "call": f"{c['client']}.{c['method']}", "endpoint": c["endpoint"], "error": c["error"], "recovered": later_ok})
        return out

    def upstream_anomalies(self) -> List[Dict[str, Any]]:
        """Calls that returned normally but with an unusable result: an embedding with a zero/NaN vector or a vector count different from the input."""
        out = []
        for c in self.calls:
            r = c.get("result") or {}
            if c["role"] == "embed" and not c.get("error"):
                n_in = (c.get("args") or {}).get("n_texts", len((c.get("args") or {}).get("items") or []))
                if r.get("any_zero_or_nan") or (n_in and r.get("n_vectors") != n_in):
                    out.append({"seq": c["seq"], "role": "embed", "n_in": n_in, "n_vectors": r.get("n_vectors"), "any_zero_or_nan": r.get("any_zero_or_nan")})
        return out

    def reader_calls(self) -> List[Dict[str, Any]]:
        return [c for c in self.calls if c["role"] in ("reader", "minicpm_text")]

    def delivered_text(self) -> Dict[str, str]:
        """id -> the content the reader actually received for that evidence item (last reader call).  Kept out of the response; used for the lexical citation check."""
        calls = [c for c in self.reader_calls() if c.get("_block_text")]
        return dict(calls[-1]["_block_text"]) if calls else {}

    def reader_raw(self) -> Optional[str]:
        """The last reader reply, with any prompt labels it cites read back as the IDs they stand for."""
        calls = self.reader_calls()
        if not calls:
            return None
        text = (calls[-1].get("result") or {}).get("text")
        labels = calls[-1].get("citation_labels")
        return restore_labels(text, labels) if text and labels else text

    def reader_endpoints(self) -> List[Dict[str, Any]]:
        seen: Dict[str, Dict[str, Any]] = {}
        for c in self.calls:
            if c["role"] in ("reader", "asr", "minicpm_text"):
                key = f"{c['role']}|{c['client']}.{c['method']}|{c['endpoint']}"
                e = seen.setdefault(key, {"role": c["role"], "client": c["client"], "method": c["method"], "endpoint": c["endpoint"], "model": None, "calls": 0})
                e["calls"] += 1
                e["model"] = (c.get("result") or {}).get("model") or e["model"]
        return list(seen.values())

    def summary(self) -> Dict[str, Any]:
        """Compact form for the response: no prompt text and no raw output, only lengths and hashes."""
        compact = []
        for c in self.calls:
            r = c.get("result") or {}
            compact.append({"seq": c["seq"], "role": c["role"], "call": f"{c['client']}.{c['method']}", "endpoint": c["endpoint"], "wall_ms": c["wall_ms"], "error": c.get("error"),
                            "delivered": c.get("delivered"), "evidence_ids_in_input": c.get("evidence_ids"), "evidence_blocks": c.get("evidence_blocks"), "prompt_chars": (c.get("args") or {}).get("prompt_chars"),
                            "media": [{k: v for k, v in m.items() if k in ("kind", "name", "given_as")} for m in (c.get("args") or {}).get("media", []) if m], "output_chars": r.get("text_chars"), "output_sha256_16": r.get("text_sha256_16"),
                            "model": r.get("model"), "pass": c.get("pass_index")})
        return {"enabled": True, "request_id": self.request_id, "n_calls": len(self.calls), "calls": compact, "modalities": self.modalities(), "reader_endpoints": self.reader_endpoints(),
                "rerank_passes": self.rerank_passes(), "events": list(self.events), "upstream_errors": self.upstream_errors(), "upstream_anomalies": self.upstream_anomalies(),
                "coverage": self.hub.coverage(), "unattributed_calls": self.hub.unattributed, "record_file": None}

    def full(self) -> Dict[str, Any]:
        return {"request_id": self.request_id, "started": self.started, "calls": self.calls, "events": list(self.events), "rerank_passes": self.rerank_passes(), "modalities": self.modalities(),
                "upstream_errors": self.upstream_errors(), "coverage": self.hub.coverage(),
                "unattributed_calls": self.hub.unattributed, "note": "contains prompts and raw model output; access-restricted (0600); media bytes are never stored"}


class RecorderHub:
    def __init__(self, directory: Optional[str] = None):
        self.dir = Path(directory) if directory else None
        self.active: Dict[str, RequestRecorder] = {}
        self.lock = threading.Lock()
        self.unattributed = 0
        self.wrapped: List[str] = []
        self._log_handler: Optional[logging.Handler] = None

    @classmethod
    def from_env(cls) -> "RecorderHub":
        return cls(os.environ.get("MMR_OMNI_RECORD_DIR") or None)

    def coverage(self) -> Dict[str, Any]:
        return {"wrapped": list(self.wrapped), "not_visible": ["HTTP-level retries and endpoint fallbacks inside a provider (see the counting proxy)", "any client other than those wrapped"]}

    # ---------------------------------------------------------------------------------------- request scope
    def begin(self, request_id: str) -> RequestRecorder:
        rec = RequestRecorder(request_id, self)
        with self.lock:
            self.active[request_id] = rec
        rec._token = _current.set(rec)                     # type: ignore[attr-defined]
        return rec

    def end(self, rec: RequestRecorder) -> Dict[str, Any]:
        _current.reset(rec._token)                          # type: ignore[attr-defined]
        with self.lock:
            self.active.pop(rec.request_id, None)
        summary = rec.summary()
        if self.dir is not None:
            self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(self.dir, 0o700)
            path = self.dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", rec.request_id)[:80] + ".json")
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(rec.full(), f, indent=1, default=str)
            summary["record_file"] = path.name
        return summary

    def current(self) -> Optional[RequestRecorder]:
        rec = _current.get()
        if rec is not None:
            return rec
        with self.lock:
            if len(self.active) == 1:
                return next(iter(self.active.values()))
            self.unattributed += 1
        return None

    # ---------------------------------------------------------------------------------------- wrapping
    def _wrap(self, obj: Any, method: str, client: str, role: str, endpoint: Callable[[], Any], summarize_in: Callable[..., Dict[str, Any]], summarize_out: Callable[[Any], Dict[str, Any]]) -> None:
        orig = getattr(obj, method)
        if getattr(orig, "_omni_wrapped", False):
            return
        sig = inspect.signature(orig)
        hub = self

        @functools.wraps(orig)
        def wrapper(*a: Any, **kw: Any) -> Any:
            rec = hub.current()
            if rec is None:
                return orig(*a, **kw)
            t_start, t0 = time.time(), time.perf_counter()
            try:
                bound = dict(sig.bind_partial(*a, **kw).arguments)
            except TypeError:
                bound = dict(kw)
            call: Dict[str, Any] = {"_t_start": t_start, "client": client, "method": method, "role": role, "endpoint": str(endpoint())}
            try:
                call.update(summarize_in(bound))
            except Exception as exc:                        # a summary problem must never change the call
                call["summary_error"] = f"{type(exc).__name__}: {exc}"[:200]
            try:
                res = orig(*a, **kw)
            except BaseException as exc:
                call.update(wall_ms=round((time.perf_counter() - t0) * 1000.0, 2), error=f"{type(exc).__name__}: {exc}"[:300], sent=True)
                rec.add(call)
                raise
            call["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            try:
                call["result"] = summarize_out(res)
            except Exception as exc:
                call["summary_error"] = f"{type(exc).__name__}: {exc}"[:200]
            rec.add(call)
            return res

        wrapper._omni_wrapped = True                        # type: ignore[attr-defined]
        setattr(obj, method, wrapper)

    def install(self, controller: Any) -> "RecorderHub":
        gw = controller.gateway
        prov = getattr(gw, "provider", None)
        ep = lambda attr: (lambda: getattr(prov, attr, "unknown"))
        self._wrap(gw, "embed_text", "gateway", "embed", ep("embedding_url"), _in_embed_text, _out_embed)
        self._wrap(gw, "embed_multimodal", "gateway", "embed", ep("embedding_url"), _in_embed_mm, _out_embed)
        self._wrap(gw, "rerank", "gateway", "rerank", ep("reranker_url"), _in_rerank, _out_rerank)
        self._wrap(gw, "generate", "gateway", "reader", ep("generation_url"), _in_generate, _out_generate)
        self._wrap_minicpm(controller.minicpm, "minicpm", {"generate_text": "minicpm_text", "generate_image": "reader", "generate_audio": "reader", "generate_video": "reader"})
        self.wrapped = ["gateway.embed_text", "gateway.embed_multimodal", "gateway.rerank", "gateway.generate", "minicpm.generate_text/image/audio/video"]
        self._patch_audio()
        self._watch_media_drops()
        return self

    def _watch_media_drops(self) -> None:
        """The gateway drops a corpus item's media file that lies outside MMR_MEDIA_ROOTS and only logs a warning; capture that warning on the active request (file NAME only) so the drop is visible."""
        if self._log_handler is not None:
            return
        hub = self

        class _Drop(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = record.getMessage()
                if "outside MMR_MEDIA_ROOTS" not in msg:
                    return
                rec = _current.get()
                if rec is not None and rec.hub is not hub:
                    return                                       # another hub's request (several hubs can exist in one process, e.g. tests): that hub's own handler records it
                if rec is None:
                    with hub.lock:
                        if len(hub.active) == 1:
                            rec = next(iter(hub.active.values()))
                if rec is not None:
                    m = re.search(r"Media file (\S+) of a corpus item", msg)
                    rec.note_event("media_dropped_outside_roots", {"name": Path(m.group(1)).name if m else None})
                else:
                    with hub.lock:
                        hub.unattributed += 1

        self._log_handler = _Drop(level=logging.WARNING)
        logging.getLogger("production_controller").addHandler(self._log_handler)
        self.wrapped.append("log watch: 'outside MMR_MEDIA_ROOTS' warnings of the production_controller logger")

    def _wrap_minicpm(self, client_obj: Any, name: str, roles: Dict[str, str]) -> None:
        for method, role in roles.items():
            self._wrap(client_obj, method, name, role, lambda c=client_obj: ",".join(getattr(c, "base_urls", None) or [getattr(c, "base_url", "unknown")]), _in_minicpm(method), _out_minicpm)

    def _patch_audio(self) -> None:
        import src.audio as audio

        if getattr(audio._minicpm_client, "_omni_wrapped", False):
            return
        orig_factory, hub = audio._minicpm_client, self

        def factory(timeout: float) -> Any:
            c = orig_factory(timeout)
            hub._wrap_minicpm(c, "asr_client", {"generate_audio": "asr"})
            return c

        factory._omni_wrapped = True                        # type: ignore[attr-defined]
        audio._minicpm_client = factory
        self.wrapped.append("src.audio ASR client factory (generate_audio)")


# ------------------------------------------------------------------------------------------------- summarizers (no media bytes)
def _in_embed_text(b: Dict[str, Any]) -> Dict[str, Any]:
    t = list(b.get("texts") or [])
    return {"args": {"n_texts": len(t), "text_chars": [len(x) for x in t], "instruction_chars": len(b.get("instruction") or "")}, "delivered": {"text": bool(t)}}


def _in_embed_mm(b: Dict[str, Any]) -> Dict[str, Any]:
    items = list(b.get("items") or [])
    out, n_img, n_txt = [], 0, 0
    for it in items:
        img = None
        if getattr(it, "image_bytes", None):
            img = media_kind(it.image_bytes)
        elif getattr(it, "image_base64", None):
            img = _b64("image", it.image_base64)
        elif getattr(it, "image_path", None):
            img = media_kind(str(it.image_path))
        txt = len(getattr(it, "text", None) or "")
        n_img += int(img is not None)
        n_txt += int(txt > 0)
        out.append({"text_chars": txt, "image": img})
    return {"args": {"items": out}, "delivered": {"text": n_txt > 0, "image": n_img}}


def _out_embed(res: Any) -> Dict[str, Any]:
    v = list(getattr(res, "vectors", []) or [])
    norms = [_norm(x) for x in v]
    return {"n_vectors": len(v), "dimension": getattr(res, "dimension", None), "norms": norms, "any_zero_or_nan": any(n is None or n == 0 or n != n for n in norms), "model": getattr(res, "model", None),
            "backend": getattr(res, "backend", None), "provider_latency_ms": round(float(getattr(res, "latency_ms", 0.0)), 2), "provider_request_id": getattr(res, "request_id", None)}


def _in_rerank(b: Dict[str, Any]) -> Dict[str, Any]:
    cands = []
    n_img = 0
    for i, c in enumerate(b.get("candidates") or [], 1):
        cid = str(c.get("id") or c.get("candidate_id") or i)
        has_img = bool(c.get("media_path") or c.get("image_path") or c.get("frame_paths"))
        n_img += int(has_img)
        cands.append({"position": i, "id": cid, "image_sent": has_img, "modality_declared": c.get("modality"), "text_chars": len(str(c.get("text") or c.get("content") or c.get("ocr_text") or c.get("asr_transcript") or ""))})
    return {"args": {"query": b.get("query"), "candidates": cands, "top_k": b.get("top_k"), "allow_fallback": b.get("allow_fallback"), "timeout_sec": b.get("timeout_sec")},
            "delivered": {"text": any(c["text_chars"] for c in cands), "image": n_img}, "evidence_ids": [c["id"] for c in cands]}


def _out_rerank(res: Any) -> Dict[str, Any]:
    return {"model": getattr(res, "model", None), "backend": getattr(res, "backend", None), "degraded": bool(getattr(res, "degraded", False)), "degradation_reason": getattr(res, "degradation_reason", None),
            "provider_latency_ms": round(float(getattr(res, "latency_ms", 0.0)), 2), "provider_request_id": getattr(res, "request_id", None),
            "output": [{"rank": c.rank, "id": c.id, "score": round(float(c.score), 6)} for c in getattr(res, "candidates", [])]}


def _in_generate(b: Dict[str, Any]) -> Dict[str, Any]:
    media = [media_kind(m) for m in (b.get("media") or [])]
    prompt = str(b.get("prompt") or "")
    d: Dict[str, Any] = {"text": bool(prompt), "image": 0, "audio": 0, "video": 0, "unknown": 0}
    for m in media:
        d[m["kind"] if m["kind"] in ("image", "audio", "video") else "unknown"] += 1
    labels = labels_in_use()  # the prompt may name evidence E1, E2, …; the record names it by ID
    blocks = prompt_blocks(prompt)
    for bl in blocks:
        bl["id"] = labels.get(bl["id"], bl["id"])
    return {"args": {"prompt": prompt[:RAW_TEXT_LIMIT], "prompt_chars": len(prompt), "media": media, "max_tokens": b.get("max_tokens"), "temperature": b.get("temperature")}, "delivered": d,
            "evidence_ids": [labels.get(i, i) for i in prompt_evidence_ids(prompt)], **({"citation_labels": labels} if labels else {}),
            "evidence_blocks": [{k: v for k, v in bl.items() if k != "text"} for bl in blocks], "_block_text": {bl["id"]: bl["text"] for bl in blocks}}


def _out_generate(res: Any) -> Dict[str, Any]:
    t = _text(res)
    return {"text": t[:RAW_TEXT_LIMIT], "text_chars": len(t), "text_sha256_16": _sha(t.encode()), "model": getattr(res, "model", None), "finish_reason": getattr(res, "finish_reason", None),
            "prompt_tokens": getattr(res, "prompt_tokens", None), "completion_tokens": getattr(res, "completion_tokens", None), "provider_latency_ms": round(float(getattr(res, "latency_ms", 0.0)), 2)}


def _in_minicpm(method: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def f(b: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(b.get("prompt") or "")
        media: List[Dict[str, Any]] = []
        d: Dict[str, Any] = {"text": bool(prompt), "image": 0, "audio": 0, "video": 0, "unknown": 0}
        for key, kind in (("image_path", "image"), ("audio_path", "audio"), ("video_path", "video")):
            if b.get(key):
                m = media_kind(str(b[key]))
                m["kind"] = kind
                media.append(m)
                d[kind] += 1
        for key, kind in (("image_base64", "image"), ("audio_base64", "audio")):
            if b.get(key):
                media.append(_b64(kind, b[key]))  # type: ignore[arg-type]
                d[kind] += 1
        labels = labels_in_use()
        return {"args": {"prompt": prompt[:RAW_TEXT_LIMIT], "prompt_chars": len(prompt), "media": media, "max_new_tokens": b.get("max_new_tokens"), "max_frames": b.get("max_frames"), "method": method},
                "delivered": d, "evidence_ids": [labels.get(i, i) for i in prompt_evidence_ids(prompt)], **({"citation_labels": labels} if labels else {})}
    return f


def _out_minicpm(res: Any) -> Dict[str, Any]:
    t = _text(res)
    return {"text": t[:RAW_TEXT_LIMIT], "text_chars": len(t), "text_sha256_16": _sha(t.encode()), "model": (res or {}).get("model") if isinstance(res, dict) else None}
