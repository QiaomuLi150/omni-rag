"""Fake model servers for the phase-0 rehearsal of the end-to-end validation: loopback only, no model, no GPU.

They speak the wire protocols the gateway uses (embedding ``/v1/embeddings``, reasoner ``/v1/chat/completions``, MiniCPM-o ``/health``, ``/generate_audio|video|text`` and the audio-video
``/v1/chat/completions``) so the REAL gateway, the REAL isolated lecture index and the REAL pipeline run end to end against them.  The fake embedder returns a vector taken from the STORED vectors
of the real index: a text query gets the (weighted) vectors of the lecture text units that share the most words with it, and a query with an image gets the stored vector of the lecture frame that
looks most like the image, so retrieval really runs on the real index and a user image really decides what is retrieved.  Answers are templated (they quote the first delivered block and cite its tag);
nothing here says anything about model quality.

Special words in a question: ``quicksort`` / ``Floyd`` -> the reader abstains; ``SLOWTEST`` -> the reasoner takes 3 s (deadline tests).
"""

from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

STOP = set("the a an of in on to and or is are was were what which who how why does do did for with this that these those it its as at by from be been about lecture according say says said when where".split())


def words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


class StubServer:
    def __init__(self, port: int, routes: Dict[Tuple[str, str], Callable[[bytes], Tuple[int, Any]]], delay_s: float = 0.0, serial: bool = False):
        self.routes, self.delay_s, self.serial = routes, delay_s, serial
        self.requests: List[Dict[str, Any]] = []
        self.lock, self.run_lock = threading.Lock(), threading.Lock()
        self.inflight = self.max_inflight = 0
        srv = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a, **k):
                return

            def _go(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                with srv.lock:
                    srv.inflight += 1
                    srv.max_inflight = max(srv.max_inflight, srv.inflight)
                    srv.requests.append({"method": self.command, "path": self.path.split("?")[0], "t": time.time()})
                try:
                    fn = srv.routes.get((self.command, self.path.split("?")[0]))
                    if fn is None:
                        status, obj = 404, {"error": "not found"}
                    else:
                        if srv.serial:
                            with srv.run_lock:
                                time.sleep(srv.delay_s)
                                status, obj = fn(body)
                        else:
                            time.sleep(srv.delay_s)
                            status, obj = fn(body)
                finally:
                    with srv.lock:
                        srv.inflight -= 1
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _go

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "StubServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class LectureVectors:
    """Stored vectors, unit texts and frame thumbnails of the real lecture index (read from the corpus folder)."""

    def __init__(self, root: Path, e1_out: Path):
        import cv2

        from src.lectures.schema import Unit

        self.cv2 = cv2
        units = [Unit.from_payload(json.loads(l)) for f in sorted((Path(root) / "_derived").glob("*/units.jsonl")) for l in f.read_text().splitlines() if l.strip()]
        self.units = {u.item_id: u for u in units}
        self.root = Path(root)
        self.vec: Dict[str, np.ndarray] = {}
        for g in ("text", "image"):
            z = np.load(Path(e1_out) / f"vectors_{g}.npz", allow_pickle=False)
            for i, v in zip(z["ids"].tolist(), z["vectors"]):
                self.vec[i] = np.asarray(v, dtype=np.float64) / np.linalg.norm(v)
        self.text_ids = [i for i in self.vec if self.units.get(i) is not None and self.units[i].kind.value in ("transcript_window", "notes_section")]
        self.text_words = {i: words(self.units[i].text or "") for i in self.text_ids}
        self.frames: Dict[str, np.ndarray] = {}
        for i in self.vec:
            u = self.units.get(i)
            if u is not None and u.kind.value == "keyframe" and u.image_path:
                im = cv2.imread(str(self.root / u.image_path), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    self.frames[i] = self.thumb(im)

    def thumb(self, gray: np.ndarray) -> np.ndarray:
        t = self.cv2.resize(gray, (32, 18), interpolation=self.cv2.INTER_AREA).astype(np.float64)
        return (t - t.mean()) / (t.std() + 1e-6)

    def nearest_frame(self, image_bytes: bytes) -> Optional[str]:
        im = self.cv2.imdecode(np.frombuffer(image_bytes, np.uint8), self.cv2.IMREAD_GRAYSCALE)
        if im is None or not self.frames:
            return None
        t = self.thumb(im)
        return min(self.frames, key=lambda k: float(np.mean((self.frames[k] - t) ** 2)))

    def text_vector(self, text: str, k: int = 3) -> Optional[np.ndarray]:
        q = words(text)
        scored = sorted(((len(q & w), i) for i, w in self.text_words.items()), reverse=True)[:k]
        scored = [(s, i) for s, i in scored if s > 0]
        if not scored:
            return None
        v = sum(s * self.vec[i] for s, i in scored)
        return v / np.linalg.norm(v)


def _data_uri_bytes(uri: str) -> bytes:
    import base64

    return base64.b64decode(uri.split(",", 1)[1])


def embedding_stub(lv: LectureVectors, port: int = 0, delay_s: float = 0.0) -> StubServer:
    def handle(body: bytes):
        req = json.loads(body)
        out = []
        for i, item in enumerate(req["input"]):
            text, image = "", None
            if isinstance(item, str):
                m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", item, re.S)
                text = m.group(1) if m else item
            else:
                for msg in item:
                    if msg.get("role") != "user":
                        continue
                    for part in msg["content"]:
                        if part.get("type") == "text":
                            text += part["text"]
                        elif part.get("type") == "image_url":
                            image = _data_uri_bytes(part["image_url"]["url"])
            tv = lv.text_vector(text)
            if image is not None:
                fid = lv.nearest_frame(image)
                v = lv.vec[fid] if fid else (tv if tv is not None else np.ones(2048) / np.sqrt(2048))
                if fid and tv is not None:
                    v = 0.85 * v + 0.15 * tv
            else:
                v = tv if tv is not None else np.random.RandomState(abs(hash(text)) % (2 ** 31)).randn(2048)
            v = v / np.linalg.norm(v)
            out.append({"index": i, "embedding": v.astype(np.float32).tolist()})
        return 200, {"data": out, "model": "stub-embedding"}

    return StubServer(port, {("POST", "/v1/embeddings"): handle}, delay_s)


def reasoner_stub(lv: Optional[LectureVectors], port: int = 0, delay_s: float = 0.0) -> StubServer:
    def handle(body: bytes):
        req = json.loads(body)
        parts = req["messages"][-1]["content"]
        prompt = "".join(p["text"] for p in parts if p.get("type") == "text") if isinstance(parts, list) else str(parts)
        images = [p for p in parts if isinstance(parts, list) and p.get("type") == "image_url"]
        ptok = len(prompt) // 4 + 230 * len(images)
        if "SLOWTEST" in prompt:
            time.sleep(3.0)
        m = re.match(r"You are given (\d+) numbered images", prompt)
        if m:                                                           # the frame verifier: choose the frame that looks most like the board at 16:29 if present, else the last one
            n = int(m.group(1))
            pick = n
            if lv is not None:
                target = lv.frames.get("ocw6006s20_l15:kf:000989989")
                if target is not None:
                    d = []
                    for p in images:
                        im = lv.cv2.imdecode(np.frombuffer(_data_uri_bytes(p["image_url"]["url"]), np.uint8), lv.cv2.IMREAD_GRAYSCALE)
                        d.append(float(np.mean((lv.thumb(im) - target) ** 2)) if im is not None else 9e9)
                    pick = int(np.argmin(d)) + 1
            return 200, _chat(f"[{pick}]", ptok, 4)
        q = re.search(r"Question: (.*)\nAnswer:", prompt, re.S)
        question = q.group(1) if q else prompt[-200:]
        if re.search(r"quicksort|floyd", question, re.I):
            return 200, _chat("The retrieved lecture material does not contain the answer.", ptok, 12)
        tag = re.search(r"like \[([^\]]+)\]", prompt) or re.search(r"\[(user_image)\]", prompt)
        block = re.search(r"\n\[[^\]]+\] [^\n]*\n(.*?)(?:\n\n|\n\[frame|\nQuestion:)", prompt, re.S)
        quote = " ".join((block.group(1) if block else "").replace("\n", " ").split()[:14])
        extra = " (the user's picture was received)" if "user's own picture" in prompt else ""
        text = f"(stub reader) The evidence says: {quote} ... [{tag.group(1) if tag else 'none'}]{extra}"
        return 200, _chat(text, ptok, len(text.split()))

    return StubServer(port, {("POST", "/v1/chat/completions"): handle}, delay_s)


def _chat(text: str, ptok: int, ctok: int) -> Dict[str, Any]:
    return {"id": "stub", "model": "stub-reasoner", "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": ptok, "completion_tokens": ctok}}


def minicpmo_stub(port: int = 0, delay_s: float = 0.2) -> StubServer:
    """Serial (one request at a time), like the real server."""
    def health(_):
        return 200, {"status": "healthy", "model": "stub-minicpmo"}

    def av(body: bytes):
        req = json.loads(body)
        text, n_img, n_aud = "", 0, 0
        for msg in req["messages"]:
            c = msg["content"]
            for p in (c if isinstance(c, list) else [{"type": "text", "text": c}]):
                t = p.get("type")
                if t in ("text", "input_text"):
                    text += p.get("text", "")
                elif t == "image_url":
                    n_img += 1
                elif t in ("input_audio", "audio_url", "audio"):
                    n_aud += 1
        tag = re.findall(r"[A-Za-z0-9_]+@\d+-\d+", text)
        return 200, _chat(f"(stub audio-video, {n_img} frames, {n_aud} audio parts) The speaker explains the point while the board is shown. [{tag[-1] if tag else 'none'}]", 100 * max(1, n_img), 30)

    def audio(body: bytes):
        return 200, {"text": "(stub audio) The speaker explains how repeated work is avoided. [user_audio]", "latency_ms": 5}

    def video(body: bytes):
        return 200, {"text": "(stub video) The lecturer explains at the board. [user_video]", "latency_ms": 5}

    def text(body: bytes):
        return 200, {"text": '{"text_required": true, "visual_required": false, "speech_required": false, "native_audio_required": false}', "latency_ms": 5}

    return StubServer(port, {("GET", "/health"): health, ("POST", "/v1/chat/completions"): av, ("POST", "/generate_audio"): audio, ("POST", "/generate_video"): video, ("POST", "/generate_text"): text},
                      delay_s, serial=True)
