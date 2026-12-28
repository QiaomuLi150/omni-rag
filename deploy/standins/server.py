"""Stand-in model services for the CPU demonstration.

They let the whole request path run on a laptop with no GPU and no model
weights: the embedding stand-in hashes words into a 2,048-dimensional vector,
the reranker counts shared words, and the readers answer by quoting the one
delivered sentence that shares the most words with the question, followed by
that block's citation label.  When no sentence shares enough words they
decline.  Every reply comes from evidence the request actually carried, so the
delivery plan, citation check and refusals behave as they do with real models.

They prove nothing about model quality.

    python deploy/standins/server.py [--host 127.0.0.1] [--ports 8001,8002,8003,8004]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterable, List, Sequence, Tuple

DIM = 2048
DECLINE = "Insufficient evidence."
STANDIN_MODEL = "standin"
_STOP = frozenset(
    "a an and are as at be by can could did do does for from had has have how i if in into is it its "
    "me my of on or our should that the their them then there these they this to was we were what when "
    "where which who whom whose why will with would you your about tell please answer question".split()
)
_EVIDENCE = re.compile(r"<EVIDENCE>(.*?)</EVIDENCE>", re.S)
_LABEL = re.compile(r"citation_id:\s*(\[[^\]\s]+\])")
_QUESTION = re.compile(r"(?:User )?Question:\s*(.+)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def words(text: Any) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in _STOP]


def vector(tokens: Iterable[str]) -> List[float]:
    v = [0.0] * DIM
    for token in tokens:
        v[int(hashlib.sha256(token.encode()).hexdigest(), 16) % DIM] += 1.0
    norm = math.sqrt(sum(x * x for x in v))
    if not norm:
        v[0], norm = 1.0, 1.0
    return [x / norm for x in v]


def _text_of(content: Any) -> str:
    """The text parts of a chat message or of an embedding/rerank item."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "content" in content:
            return _text_of(content["content"])
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "\n".join(_text_of(part) for part in content)
    return ""


def _user_text(messages: Sequence[Any]) -> str:
    return "\n".join(_text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user")


def _question(prompt: str) -> str:
    asked = _QUESTION.findall(_EVIDENCE.sub("", prompt))
    if asked:
        return asked[-1]
    return _EVIDENCE.sub("", prompt)


def _blocks(prompt: str) -> List[Tuple[str, str]]:
    found = []
    for body in _EVIDENCE.findall(prompt):
        label = _LABEL.search(body)
        content = body.split("content:", 1)[1] if "content:" in body else body
        found.append((label.group(1) if label else "", content.strip()))
    return found


def answer(prompt: str) -> str:
    """Quote the delivered sentence that best matches the question, with its label; else decline."""
    asked = set(words(_question(prompt)))
    best: Tuple[int, str, str] = (0, "", "")
    for label, content in _blocks(prompt):
        for sentence in _SENTENCE.split(content):
            sentence = sentence.strip(" #*-\t")
            if not re.search(r"[A-Za-z]", sentence):
                continue
            score = len(asked & set(words(sentence)))
            if score > best[0]:
                best = (score, sentence, label)
    score, sentence, label = best
    if score < min(2, len(asked)) or not sentence:
        return DECLINE
    if sentence[-1] not in ".!?":
        sentence += "."
    return f"{sentence} {label}".strip()


def rerank_score(query: str, document: Any) -> float:
    asked = re.search(r"<Query>: (.*?)\n<Document>", query, re.S)
    asked_words = set(words(asked.group(1) if asked else query))
    return min(0.99, 0.2 + 0.2 * len(asked_words & set(words(_text_of(document)))))


class Handler(BaseHTTPRequestHandler):
    server_version = "omnirag-standin/1"

    def log_message(self, *args: Any) -> None:
        return

    def _send(self, obj: Any, status: int = 200) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path.split("?")[0] == "/v1/models":
            return self._send({"object": "list", "data": [{"id": STANDIN_MODEL, "object": "model"}]})
        self._send({"status": "healthy", "data": [{"id": STANDIN_MODEL}]})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._send({"detail": "invalid JSON"}, 400)
        path = self.path.split("?")[0]
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        model = body.get("model", STANDIN_MODEL)
        if path == "/v1/embeddings":
            items = body.get("input") or []
            if isinstance(items, str):
                items = [items]
            return self._send({"object": "list", "model": model, "usage": usage, "data": [
                {"object": "embedding", "index": i, "embedding": vector(words(_text_of(item)))}
                for i, item in enumerate(items)]})
        if path in ("/v2/rerank", "/v1/rerank", "/rerank"):
            return self._send({"model": model, "usage": usage, "results": [
                {"index": i, "relevance_score": rerank_score(str(body.get("query", "")), document)}
                for i, document in enumerate(body.get("documents") or [])]})
        if path == "/v1/chat/completions":
            reply = answer(_user_text(body.get("messages") or []))
            return self._send({"id": "standin", "object": "chat.completion", "model": model, "usage": usage,
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": reply}}]})
        if path in ("/generate_text", "/generate_image", "/generate_audio", "/generate_video"):
            return self._send({"text": answer(str(body.get("prompt", ""))), "latency_ms": 1.0})
        self._send({"detail": "Not Found"}, 404)


def serve(host: str, ports: Sequence[int]) -> List[ThreadingHTTPServer]:
    servers = []
    for port in ports:
        server = ThreadingHTTPServer((host, port), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    return servers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--ports", default="8001,8002,8003,8004")
    args = parser.parse_args()
    servers = serve(args.host, [int(p) for p in args.ports.split(",") if p])
    print(f"stand-in models on {args.host}: {', '.join(str(s.server_address[1]) for s in servers)}", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    stop.wait()


if __name__ == "__main__":
    main()
