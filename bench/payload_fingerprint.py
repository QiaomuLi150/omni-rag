"""Exact fingerprints of what a replay sends to the reasoner.

Token counts do not show that two requests are the same: the sum of the tokens of five pages does not
depend on their order, and two page images of similar size cost about the same.  (In the S0 pilot the
live and replayed token counts were equal for 15 of 15 comparable questions although the page order
differed in all 16 and the first page, hence the image, in 6.)  A fingerprint is a hash of the bytes of
the request, so equality means equality:

* ``payload``    the JSON body posted to the reasoner, each image's data URI replaced by the hash of its bytes
* ``text``       the prompt text, alone
* ``images``     the hash, size and type of each image, in order
* ``params``     everything in the body except the messages: model, max_tokens, temperature (a cache salt is
                 recorded as ``salted`` and not hashed: it changes where the server looks for a cached prefix, not the request)
* ``sequence``   the hashes of every request body posted for one question, in order, so a retry (a shortened
                 prompt, a longer token limit, the provider's one re-post after an HTTP 500) is part of it
* ``evidence``   the evidence the arm handed to the controller: page id, hash of its text, hash of its image file

``compare`` says which components differ between two fingerprints, which is how an arm is checked to
have changed only what it is meant to change.

What a fingerprint can show: that a replay sent the same bytes as another replay, and that an arm differs
from the baseline in exactly the intended component.  What it cannot show: that the replay sent the same
bytes as the live gateway, which does not report its request body; for that the live side supplies only
the delivered page ids and order and the token counts, and the verdict "same input" is never drawn from them alone.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_DATA_URI = re.compile(r"^data:([^;,]+)?(?:;[^,]*)?;base64,(.*)$", re.S)


def sha(data: Any) -> str:
    raw = data if isinstance(data, bytes) else str(data).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def image_record(uri: str) -> Dict[str, Any]:
    """Hash of the image bytes behind a data URI (the base64 text itself is hashed when it is not decodable)."""
    import base64

    m = _DATA_URI.match(uri or "")
    if not m:
        return {"sha256": sha(uri), "bytes": None, "mime": None, "kind": "url"}
    try:
        raw = base64.b64decode(m.group(2), validate=False)
    except Exception:
        return {"sha256": sha(m.group(2)), "bytes": None, "mime": m.group(1), "kind": "data-undecodable"}
    return {"sha256": sha(raw), "bytes": len(raw), "mime": m.group(1), "kind": "data"}


# Request fields that exist only to steer the server's cache and carry no content: a per-request salt would make every
# fingerprint unique, so it is recorded (``salted``) and left out of the hash.
CACHE_ONLY = ("cache_salt",)


def canonical_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """The body with each image replaced by its record: small enough to store, exact enough to hash."""
    out = {k: v for k, v in payload.items() if k != "messages" and k not in CACHE_ONLY}
    messages = []
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "image_url":
                    parts.append({"type": "image_url", "image": image_record((part.get("image_url") or {}).get("url", ""))})
                else:
                    parts.append(part)
            content = parts
        messages.append({"role": msg.get("role"), "content": content})
    out["messages"] = messages
    return out


def fingerprint(payload: Dict[str, Any]) -> Dict[str, Any]:
    canon = canonical_payload(payload)
    texts, images = [], []
    for msg in canon["messages"]:
        content = msg["content"]
        if isinstance(content, str):
            texts.append(content)
            continue
        for part in content or []:
            if part.get("type") == "image_url":
                images.append(part["image"])
            elif part.get("type") == "text":
                texts.append(part.get("text", ""))
    params = {k: v for k, v in canon.items() if k != "messages"}
    return {
        "payload": sha(_canonical(canon)),
        "text": sha("\n".join(texts)), "text_chars": sum(map(len, texts)),
        "images": [{"sha256": i["sha256"], "bytes": i["bytes"], "mime": i["mime"]} for i in images],
        "params": sha(_canonical(params)), "param_values": params, "salted": any(payload.get(k) for k in CACHE_ONLY),
        "parts": [("image" if p.get("type") == "image_url" else p.get("type")) for m in canon["messages"] for p in (m["content"] if isinstance(m["content"], list) else [{"type": "text"}])],
    }


def rebuild_payload(model: str, prompt: str, media: Optional[Iterable[Any]], max_tokens: int, temperature: float) -> Dict[str, Any]:
    """The body ``VLLMProvider.generate`` builds (images first, then the text, one user message), for a client whose
    posts cannot be captured.  A test posts through the real provider and compares, so the two cannot drift apart."""
    from src.gateway.base import encode_image_to_data_uri

    parts: List[Dict[str, Any]] = []
    for item in media or []:
        try:
            uri = encode_image_to_data_uri(image_bytes=item) if isinstance(item, bytes) else encode_image_to_data_uri(image_path=str(item))
        except Exception:
            uri = f"unreadable:{item}"
        parts.append({"type": "image_url", "image_url": {"url": uri}})
    parts.append({"type": "text", "text": prompt})
    return {"model": model, "messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": temperature}


def sequence(fingerprints: Iterable[Dict[str, Any]]) -> str:
    """One hash for every body posted for a question, in order: a different retry path gives a different hash."""
    return sha(_canonical([f["payload"] for f in fingerprints]))


def file_sha(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    try:
        return sha(Path(path).read_bytes())
    except OSError:
        return "unreadable"


def evidence_record(evidence: Iterable[Any]) -> Dict[str, Any]:
    """What the arm handed to the controller, in order: id, text hash, image-file hash."""
    items = [{"id": str(e.candidate_id), "text": sha(getattr(e, "text", "") or ""), "image": file_sha(getattr(e, "image_path", None))} for e in evidence]
    return {"items": items, "sha256": sha(_canonical(items))}


def compare(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, bool]:
    """Which components differ between two fingerprints (True = differs)."""
    return {
        "payload": a["payload"] != b["payload"], "text": a["text"] != b["text"],
        "images": [i["sha256"] for i in a["images"]] != [i["sha256"] for i in b["images"]],
        "params": a["params"] != b["params"], "parts": a["parts"] != b["parts"],
    }


def compare_evidence(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Pagewise difference of two evidence records: order, which texts changed, which images changed."""
    ia, ib = a["items"], b["items"]
    same_set = sorted(x["id"] for x in ia) == sorted(x["id"] for x in ib)
    out: Dict[str, Any] = {"same_pages": same_set, "same_order": [x["id"] for x in ia] == [x["id"] for x in ib]}
    if same_set:
        by_b = {x["id"]: x for x in ib}
        out["text_changed"] = [x["id"] for x in ia if x["text"] != by_b[x["id"]]["text"]]
        out["image_changed"] = [x["id"] for x in ia if x["image"] != by_b[x["id"]]["image"]]
    return out
