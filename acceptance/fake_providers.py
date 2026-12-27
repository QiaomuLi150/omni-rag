"""Stand-in model services for rehearsal.

They rank by shared words and answer only from what a request actually carries,
so that retrieval, page expansion, delivery and fencing can be tested against a
real vector store.  They prove nothing about any model.
"""

import base64
import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ocr_eval

DIM = 2048
_STOP = frozenset("a an and are as at be by did for from how in is it its of on or the this to what which with".split())
_DATA_URI = re.compile(r"data:[a-z/+.-]+;base64,([A-Za-z0-9+/=]+)")
_USER_TURN = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in _STOP]


def vector(tokens):
    v = [0.0] * DIM
    for token in tokens:
        v[int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    if not norm:
        v[0], norm = 1.0, 1.0
    return [x / norm for x in v]


def _shas(text):
    return [hashlib.sha256(base64.b64decode(b)).hexdigest() for b in _DATA_URI.findall(text)]


def _content_words(content, image_words):
    """Words of a message or document: its text parts and what is written on its images."""
    if isinstance(content, str):
        return words(content)
    found = []
    for part in content or []:
        if part.get("type") == "image_url":
            for sha in _shas(part["image_url"]["url"]):
                found += image_words.get(sha, [sha])
        elif part.get("type") == "text":
            found += words(part.get("text", "").split("<|im_end|>")[0])
    return found


def embedding_words(item, image_words):
    if isinstance(item, str):
        turn = _USER_TURN.search(item)
        return words(turn.group(1) if turn else item)
    return [w for message in item if message.get("role") == "user"
            for w in _content_words(message.get("content"), image_words)]


def rerank_score(query, document, image_words):
    asked = re.search(r"<Query>: (.*?)\n<Document>", query, re.S)
    asked = set(words(asked.group(1) if asked else query))
    if isinstance(document, str):
        found = words(document.split("<|im_end|>")[0])
    else:
        found = _content_words(document.get("content"), image_words)
    return min(0.99, 0.2 + 0.2 * len(asked & set(found)))


def _answer(request, seen):
    """``seen`` holds the words written on the images this request carries."""
    if "telephone" in request:
        return "Insufficient evidence."
    if "code word" in request:
        return "MARIGOLD."
    if "gate code" in request:
        return "5924." if "5924" in seen else "Insufficient evidence."
    if "vault code" in request:
        return "KESTREL ZQV-7341." if "ZQV-7341" in request else "Insufficient evidence."
    for asked, written, reply in (("berth number for Project Tern", "17", "BERTH 17."),
                                  ("locker number", "83", "LOCKER 83."), ("access code", "6082", "DUNLIN 6082."),
                                  ("mooring flag", "ochre", "OCHRE.")):
        if asked in request:                       # answered only by a model that was shown that page
            return reply if written in seen else "Insufficient evidence."
    if "dispatch bay" in request or "berth number" in request or "key number" in request:
        return "Insufficient evidence."
    for question, expected, _ in ocr_eval.SCANNED + ocr_eval.TYPED:   # answered only if its value was sent
        if question in request:
            return f"{expected}." if expected.lower() in request.lower() else "Insufficient evidence."
    if any(question in request for question in ocr_eval.UNANSWERABLE):
        return "Insufficient evidence."
    if "rootstock" in request:
        return "The Q7 rootstock."
    if "South region" in request:
        return "3175."
    if "beeps" in request:
        return "Three beeps."
    if "colour" in request:
        return "Red first, then blue."
    return "Rehearsal answer."


def _labelled(request, marker):
    """The citation token of the first evidence block that holds ``marker``, or ``""``."""
    for block in request.split("citation_id: ")[1:]:
        token = re.match(r"\[[^\]\s]+\]", block)
        if token and marker in block.split("</EVIDENCE>")[0]:
            return token.group(0)
    return ""


def _token(request, answer):
    """A citation token the prompt offers, as a model following it would use: the one that holds the answer.

    Prompts name evidence by a short label (E1, E2), so the block is found by what it holds, not by its token.
    """
    tokens = re.findall(r"\[[A-Za-z][A-Za-z0-9_.:@#-]+\]", request)
    held = ""
    if "7341" in answer:
        held = _labelled(request, "ZQV-7341")
    elif answer.startswith(("BERTH", "LOCKER", "DUNLIN", "OCHRE")):
        held = _labelled(request, "page: 2")        # the value is written on the picture of page 2
    if held:
        return held
    named = re.search(r"(?i)citation tokens?[^\[]{0,80}(\[[^\]\n]+\])", request)
    return named.group(1) if named else (tokens[0] if tokens else "")


def _reply_text(request, seen=()):
    answer = _answer(request, seen)
    return answer if "[" in answer else f"{answer} {_token(request, answer)}".strip()


class _Handler(BaseHTTPRequestHandler):
    image_words = {}

    def log_message(self, *args):
        return

    def _send(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._send({"status": "healthy", "data": [{"id": "rehearsal"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        path = self.path.split("?")[0]
        usage = {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
        if path == "/v1/embeddings":
            return self._send({"model": body["model"], "usage": usage, "data": [
                {"index": i, "embedding": vector(embedding_words(item, self.image_words))}
                for i, item in enumerate(body["input"])]})
        if path == "/v2/rerank":
            return self._send({"model": body["model"], "usage": usage, "results": [
                {"index": i, "relevance_score": rerank_score(body["query"], document, self.image_words)}
                for i, document in enumerate(body["documents"])]})
        if path == "/v1/chat/completions":
            request = json.dumps(body["messages"])
            seen = {w for sha in _shas(request) for w in self.image_words.get(sha, [])}
            return self._send({"model": body["model"], "usage": usage, "choices": [
                {"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": _reply_text(request, seen)}}]})
        if path == "/generate_video":
            return self._send({"text": _reply_text(body.get("prompt", "")), "latency_ms": 1.0, "frames_sampled": 8,
                               "video_seconds": 8.0})
        if path == "/generate_audio":
            return self._send({"text": _reply_text(body.get("prompt", "")), "latency_ms": 1.0})
        self._send({"detail": "Not Found"}, 404)


def start(kind, image_words=None):
    handler = type(f"H_{kind}", (_Handler,), {"image_words": dict(image_words or {})})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
