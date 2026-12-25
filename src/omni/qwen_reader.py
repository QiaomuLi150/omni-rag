"""The final reader as a Qwen service with a reasoning parser needs it to be audited (M7): the same call as ``QwenFinalReader`` plus what the call must record - the model that ANSWERED, why it stopped, the token counts - and a
defensive extraction of the final answer.  Nothing here changes a prompt, a limit or a request; it reads the reply.

Why: the Qwen reader is started with a reasoning parser and thinking off by default.  With thinking off the reply's ``content`` is the answer; if thinking were ever on, the reasoning would be split off by the parser
and ``content`` could be empty or (on a server without the parser) start with a ``<think>`` block.  The gateway provider returns only ``content``.  This reader therefore (a) turns a missing ``content`` into an explicit
empty answer with a flag instead of a crash, (b) removes a leading ``<think>...</think>`` block from the answer text while keeping the removed text in the record, and (c) records ``reasoning_removed`` so a reasoning leak
is visible in the trace.  The raw reply text is always kept.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.omni.multichannel import QwenFinalReader

THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.S | re.I)
UNCLOSED = re.compile(r"^\s*<think>", re.I)


def extract_answer(raw: Optional[str]) -> Dict[str, Any]:
    """``text`` the final answer; ``reasoning_removed`` the removed reasoning (or None); ``flags`` what was unusual."""
    flags: List[str] = []
    if raw is None:
        return {"text": "", "reasoning_removed": None, "flags": ["content_missing"]}
    m = THINK.match(raw)
    if m:
        flags.append("reasoning_block_in_content")
        return {"text": raw[m.end():], "reasoning_removed": m.group(0).strip(), "flags": flags}
    if UNCLOSED.match(raw):
        flags.append("unclosed_reasoning_block_in_content")
        return {"text": "", "reasoning_removed": raw.strip(), "flags": flags}
    return {"text": raw, "reasoning_removed": None, "flags": flags}


def deployment_from_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """What config/model_services.yaml says the generation service is (identity, revision, context, parser, default thinking).  A statement of the configuration, not a probe of the running server."""
    import yaml

    cfg = yaml.safe_load((path or Path(__file__).resolve().parents[2] / "config" / "model_services.yaml").read_text())
    g = (cfg.get("services") or cfg).get("generation") or {}
    args = [str(a) for a in g.get("extra_args", [])]

    def after(flag: str) -> Optional[str]:
        return args[args.index(flag) + 1] if flag in args and args.index(flag) + 1 < len(args) else None

    kw = after("--default-chat-template-kwargs")
    return {"model_id": g.get("model_id"), "model_revision": g.get("model_revision"), "max_model_len": g.get("max_model_len"), "reasoning_parser": after("--reasoning-parser"),
            "default_chat_template_kwargs": kw, "thinking": "off (server default %s)" % kw if kw else "server default (not configured)", "mm_limits": after("--limit-mm-per-prompt")}


class AuditedQwenReader(QwenFinalReader):
    """``deployment``: what the operator knows about the serving deployment (model revision, vLLM version, thinking default, context); it is copied into every call record, never sent to the server.
    The effective thinking mode is the server's default (the client sets nothing per request); a reply that carries reasoning - separate or inline - is flagged, kept in the record and kept out of the answer."""

    def __init__(self, provider: Any, max_tokens: int = 420, deployment: Optional[Dict[str, Any]] = None, response_format: Optional[Dict[str, Any]] = None):
        super().__init__(provider, max_tokens)
        self.deployment = dict(deployment or {})
        self.response_format = dict(response_format) if response_format is not None else None

    def read(self, prompt: str, media: Optional[List[str]] = None) -> Dict[str, Any]:
        kwargs = {"media": media or None, "max_tokens": self.max_tokens}
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format
        g = self.provider.generate(prompt, **kwargs)
        raw = getattr(g, "text", None)
        ex = extract_answer(raw)
        flags = list(ex["flags"])
        separate = getattr(g, "reasoning_content", None)
        if separate:
            flags.append("separate_reasoning_content")
        finish, ctoks = getattr(g, "finish_reason", None), getattr(g, "completion_tokens", None)
        if finish == "length" or (ctoks is not None and ctoks >= self.max_tokens > 0):
            flags.append("output_truncated")
        if not ex["text"].strip():
            flags.append("empty_answer")
        return {"text": ex["text"], "model": getattr(g, "model", None), "finish_reason": finish, "prompt_tokens": getattr(g, "prompt_tokens", None), "completion_tokens": ctoks,
                "raw_content": raw, "reasoning_removed": ex["reasoning_removed"], "reasoning_content": separate, "reader_flags": flags, "max_tokens": self.max_tokens,
                "system_fingerprint": getattr(g, "system_fingerprint", None), "deployment": self.deployment,
                "structured_output_requested": self.response_format is not None,
                "thinking": {"requested_by_client": None, "effective": self.deployment.get("thinking", "server default (not set per request)"), "reasoning_seen": bool(separate or ex["reasoning_removed"])}}
