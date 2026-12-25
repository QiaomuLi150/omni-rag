"""The smallest cross-backend Omni-RAG workflow (M4): one request, document evidence from the live retrieval backend and temporal audio/video evidence from the lecture backend, one grounded answer.

    plan      the request names its channels (``channels=[{"channel": "document", "corpus_scope": ...}, {"channel": "lecture", "lectures": [...]}]``): that list IS the authorisation; a channel that is not
              configured or not authorised is excluded and recorded, never silently replaced.  The query text is never used to guess a backend.
    retrieve  the channels run concurrently, each with a bounded candidate quota, each with its own deadline share (``src.omni.channels``).  A channel failure is data, not an exception.
    fuse      rank-only reciprocal-rank fusion, deterministic de-duplication, selection with a per-channel minimum (``src.omni.fusion``).  Native scores are carried, never compared.
    read      at most TWO reader calls, each timed out against the request deadline:
                1. observer (MiniCPM-o): the selected lecture moment's audio+video clip -> a few source-linked OBSERVATIONS.  They are new manifest entries marked ``model_derived``.
                2. final reader (Qwen): the observations (labelled as a model's reading, not as the source) plus the selected document text -> the answer, with citations.
              If there is no lecture evidence there is no observer call; if there is no deliverable evidence there is no reader call at all and the answer says so.
    record    every piece of evidence has a manifest entry with its backend, source, locator, native modality, text shadow, ACL and licence, original or model-derived, and the states it went through.

Honest limits: a request that has already been sent to a model service cannot be cancelled from here.  On a timeout the call is abandoned (its thread is a daemon and its reply discarded), the budget it used is
still counted, and the response says so.  The deadline is passed on where the callee supports one (the live controller's ``custom_deadline_seconds``; the observer's transport timeout is the lecture service's own).
"""

from __future__ import annotations

import re
import math
import json
import os
import shutil
import threading
import tempfile
from pathlib import Path
import time
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.omni import citations as cit
from src.omni import claims as claims_mod
from src.omni import evidence_adapter
from src.omni import evidence_diagnostics
from src.omni import relevance
from src.omni.av_channel import AV
from src.omni.av_contract import AVAccessError
from src.omni.channels import DENIED, DOCUMENT, EMPTY, ERROR, LECTURE, OK, TIMEOUT, UNAVAILABLE, UNSUPPORTED, ChannelResult
from src.omni.fusion import FusionResult, fuse
from src.omni.grounding import ground_answer
from src.omni.manifest import Manifest
from src.omni import media as media_mod
from src.omni import native_inference_policy
from src.omni import native_direct
from src.omni import native_slot
from src.omni import question_obs
from src.omni import reader_contract
from src.omni.observer import (NO_OBSERVATION, PROMPT_DESCRIBE, PROMPT_QUESTION, LectureObserver, ObserverResult, diagnose_observations, parse_observations)  # noqa: F401
from src.omni.support import citation_support
from src.omni.execution import ExecutionContext, ExecutionStopped
from src.gateway.omni_inputs import InputRejected

SCHEMA = "omni.multichannel/v1"
UNAVAILABLE_TEXT = "The requested information is not available in the retrieved evidence."
CITE_ID = re.compile(r"\[([^\]\s]{3,})\]")
ANSWERED, ANSWERED_PARTIAL, ANSWERED_UNSUPPORTED, ABSTAINED, FAILED = "answered", "answered_partial", "answered_unsupported", "abstained", "failed"
AV_NATIVE = ("audio_video_segment", "video_segment", "audio_segment")        # what the av channel's candidates natively are
READER_CONTEXT_ESTIMATOR_VERSION = "m14-b-v1"
_READER_TOKENIZER_CACHE: Dict[str, Any] = {}


def _reader_text_tokens(prompt: str, cfg: "MultiConfig") -> Tuple[int, Dict[str, Any]]:
    """Count the text portion when an explicitly supplied local tokenizer exists.

    The live provider applies the chat template and vision processor remotely.
    A local tokenizer can therefore make the text-only portion exact, but it
    cannot make media accounting exact without the deployed processor.  The
    caller records that boundary and keeps the conservative character fallback
    when no local files are available.
    """
    fallback = int(math.ceil(len(prompt) / max(0.1, cfg.chars_per_token)))
    configured = cfg.reader_tokenizer_path or os.environ.get("MMR_QWEN_TOKENIZER_PATH")
    meta: Dict[str, Any] = {
        "mode": "chars_per_token_fallback",
        "available": False,
        "source": "not_configured" if not configured else "configured_path_unavailable",
        "exact_for": "none",
        "prompt_chars": len(prompt),
    }
    if not configured:
        return fallback, meta
    path = Path(configured)
    if not path.exists():
        return fallback, meta
    key = str(path.resolve())
    tokenizer = _READER_TOKENIZER_CACHE.get(key)
    if tokenizer is None:
        try:
            if path.is_file():
                from tokenizers import Tokenizer
                tokenizer = ("raw", Tokenizer.from_file(str(path)))
            else:
                from transformers import AutoTokenizer
                tokenizer = ("transformers", AutoTokenizer.from_pretrained(str(path), local_files_only=True, use_fast=True))
            _READER_TOKENIZER_CACHE[key] = tokenizer
        except Exception as exc:  # local optional instrumentation must never break serving
            meta.update(source="local_load_failed", error=type(exc).__name__)
            return fallback, meta
    try:
        kind, tok = tokenizer
        if kind == "transformers" and getattr(tok, "chat_template", None):
            ids = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
            # Transformers may return a list of token IDs, a dict-like
            # BatchEncoding, or a mapping containing a batch.  ``len`` on a
            # BatchEncoding counts fields, not tokens, so unwrap input_ids
            # before measuring the text portion.
            if hasattr(ids, "input_ids"):
                ids = ids.input_ids
            elif isinstance(ids, dict) and "input_ids" in ids:
                ids = ids["input_ids"]
            if ids and isinstance(ids[0], (list, tuple)):
                ids = ids[0]
            count = len(ids)
            meta.update(mode="local_chat_template", available=True, source="local_transformers_tokenizer", exact_for="text_plus_text_chat_template")
            return int(count), meta
        ids = tok.encode(prompt).ids if kind == "raw" else tok.encode(prompt, add_special_tokens=True)
        meta.update(mode="local_text_tokenizer", available=True, source="local_tokenizer_json", exact_for="text_only")
        return len(ids), meta
    except Exception as exc:  # fall back conservatively if a local file is incompatible
        meta.update(source="local_encode_failed", error=type(exc).__name__)
        return fallback, meta


class BudgetExhausted(RuntimeError):
    pass


class ReaderBudget:
    """At most ``max_calls`` reader calls per request, counted when a call is MADE (a timed-out call still counts: it may still be running)."""

    def __init__(self, max_calls: int = 2, per_stage: Optional[Dict[str, int]] = None):
        self.max_calls, self.per_stage = max_calls, dict(per_stage or {"observer": 1, "final_reader": 1})
        self.spent: List[str] = []

    def spend(self, stage: str) -> None:
        if len(self.spent) >= self.max_calls or self.spent.count(stage) >= self.per_stage.get(stage, 0):
            raise BudgetExhausted(f"reader call budget: {stage} call refused ({self.spent} already made; max {self.max_calls})")
        self.spent.append(stage)


@dataclass
class MultiConfig:
    quotas: Dict[str, int] = field(default_factory=lambda: {DOCUMENT: 6, LECTURE: 3, AV: 3})
    max_selected: int = 4
    max_per_channel: Dict[str, int] = field(default_factory=lambda: {DOCUMENT: 3, LECTURE: 1, AV: 1})
    per_channel_min: int = 1
    doc_block_chars: int = 2400                 # same size the live controller's packer gives five pages
    doc_head_chars: int = evidence_adapter.HEAD_CHARS
    observer_timeout_s: float = 75.0
    reader_timeout_s: float = 75.0
    retrieval_timeout_s: float = 30.0
    max_reader_calls: int = 2
    observer_max_lines: int = 6
    final_max_tokens: int = 420
    transcript_fallback: bool = True            # observer unavailable/failed -> the moment's own transcript (original text) goes to the final reader, recorded as a degraded delivery
    reserve_s: float = 3.0                      # kept back for post-processing when stages are budgeted against the deadline
    context_tokens: int = 16384                 # the reader service's --max-model-len
    safety_tokens: int = 250
    chars_per_token: float = 3.0                # conservative text estimate (English is ~4)
    image_scales: tuple = (1.0, 0.75, 0.5)      # pictures are shrunk before text or frames are dropped
    support_gate: bool = False                  # M5-D: OFF by default. The M5-C pre-observer assessment (src.omni.relevance) false-abstained on a legitimate request (C7); it stays as an explicit opt-in DIAGNOSTIC and never abstains unless enabled
    max_query_observer_calls: int = 1           # M5-D: native reading of the user's OWN video / sound attachment: one MiniCPM-o request, bounded clip (query_segments); counted separately from the retrieved-evidence observer
    observation_guided_retrieval: bool = True   # M5-D: after the user's attachment was read, a short model-derived text of it is ADDED to the text query of text-retrieving channels (document, lecture); recorded, never replaces the question
    document_page_images: bool = True           # M6: a retrieved document page that has an image reaches the final reader AS the image (its text shadow, when it has one, is delivered too); False restores the earlier text-shadow-only slice
    max_page_images: int = 2                    # at most this many page images per request (the 16,384-token context keeps the established conservative page cap)
    page_image_scales: tuple = (1.0, 0.75, 0.5, 0.35, 0.25)      # page pictures are shrunk before one is dropped; a picture that fits at no scale is omitted with the reason recorded
    native_slot_policy: str = "legacy"            # M9: which selected recording is read natively when several are selected (src.omni.native_slot): 'legacy' (best fused rank) | 'champion' (rank-1 of an informative list first); one native read either way
    guard_derived_figures: bool = False         # M9: keep a computed figure whose operands, operation, unit and rounding verify deterministically (src.omni.derived); arithmetic validity, not operand appropriateness
    guard_typed_attribution: bool = False       # M9: the 'attributes it to the recording's metadata' rule applies to audio/video evidence only, not to a document page picture
    media_roots: tuple = ()                     # the approved media roots for page images; empty = MMR_MEDIA_ROOTS (src.omni.media.approved_roots), which has NO default: a page image outside the roots is not sent
    max_component_recordings: int = 3           # M5-C: a mixed request keeps the best recording of each of its inputs, at most this many; ONE is read natively, the others are delivered as their own text
    native_inference_mode: str = native_inference_policy.LEGACY  # M12-D: legacy | shadow | enforce; legacy preserves historical behavior
    native_direct_enabled: bool = False                       # M14-Q: opt-in only; native observer -> deterministic answer assembly, no Qwen reader
    native_guided_fallback_enabled: bool = False               # M19-B: opt-in; use the existing native contract only after a clean guided abstention
    native_direct_tasks: tuple = tuple(sorted(native_direct.DEFAULT_TASKS))
    require_native_observer: bool = False      # M14-D: explicit integration/evaluation profile; refuse before query encoding or retrieval if AV native reading is unavailable
    reader_tokenizer_path: Optional[str] = None  # optional local tokenizer files; never downloaded by the runner

    def __post_init__(self) -> None:
        if self.native_inference_mode not in native_inference_policy.MODES:
            raise ValueError(f"native_inference_mode must be one of {native_inference_policy.MODES}")
        unknown_direct = set(self.native_direct_tasks) - set(reader_contract.CONTRACT_TASKS)
        if unknown_direct:
            raise ValueError(f"native_direct_tasks contains unsupported contract tasks: {sorted(unknown_direct)}")


_RANGE_CITE = re.compile(r"\[([^\]\s]+?):(\d+)-(\d+)\]")


def expand_citation_ranges(answer: str, known_ids: Any) -> str:
    """A reader may cite several numbered items of one prefix as ``[obs:x:1-4]``.  When ``obs:x:1`` .. ``obs:x:4`` are all ids that exist, that is the same as citing them one by one; nothing else is rewritten."""
    def one(m: "re.Match") -> str:
        a, b = int(m.group(2)), int(m.group(3))
        ids = [f"{m.group(1)}:{i}" for i in range(a, b + 1)] if 0 < a <= b <= a + 20 else []
        return "".join(f"[{i}]" for i in ids) if ids and all(i in known_ids for i in ids) else m.group(0)

    return _RANGE_CITE.sub(one, answer or "")


_ABSTAIN_PHRASE = re.compile(r"(does not|do not|doesn't|did not|is not|are not|not)\s+(explicitly\s+)?(specif|state|provid|describ|say|address|contain|mention|demonstrat|support|cover|show)|not provided|unavailable|no evidence|cannot be determined|no information", re.I)


def relevance_label(list_key: str) -> str:
    return list_key.split(":")[0] if ":" in list_key else "text"


def unsupported_claims(support: Optional[Dict[str, Any]]) -> List[str]:
    """Answer sentences that carry no citation and are not a statement that the evidence lacks something: they may come from the reader's own knowledge, which the prompt forbids.  Reported, not removed."""
    return [s for s in ((support or {}).get("uncited_sentences") or []) if not _ABSTAIN_PHRASE.search(s)]


def call_with_timeout(fn: Callable[[], Any], timeout_s: float, execution: Optional[ExecutionContext] = None, stage: str = "downstream") -> Tuple[str, Any]:
    """Run ``fn`` in a bounded daemon thread.

    Returns ``ok``/``error``/``timeout``/``cancelled``. A timeout or local
    cancellation abandons the Python call; remote cancellation is unconfirmed
    and any late result is discarded.
    """
    if execution is not None:
        execution.dispatch(stage)
    box: Dict[str, Any] = {}

    def work() -> None:
        try:
            box["v"] = fn()
        except BaseException as exc:                              # carried to the caller
            box["e"] = exc
        finally:
            if execution is not None:
                execution.complete_dispatch()

    from contextvars import copy_context
    t = threading.Thread(target=copy_context().run, args=(work,), daemon=True, name="omni-multi-call")
    t.start()
    deadline = time.monotonic() + max(0.0, timeout_s)
    while t.is_alive():
        t.join(min(0.05, max(0.0, deadline - time.monotonic())))
        if execution is not None and execution.cancelled:
            return "cancelled", None
        if time.monotonic() >= deadline and t.is_alive():
            return "timeout", None
    return ("error", box["e"]) if "e" in box else ("ok", box.get("v"))


# ------------------------------------------------------------------------------------------------- reader stages
# the observer stage lives in src/omni/observer.py (re-exported here)


class QwenFinalReader:
    """Qwen3.8-27B through a provider with ``generate(prompt, media=None, max_tokens=...)`` (the gateway's ``VLLMProvider``)."""

    def __init__(self, provider: Any, max_tokens: int = 420, response_format: Optional[Dict[str, Any]] = None):
        self.provider, self.max_tokens = provider, max_tokens
        self.response_format = dict(response_format) if response_format is not None else None

    def read(self, prompt: str, media: Optional[List[str]] = None) -> Dict[str, Any]:
        kwargs = {"media": media or None, "max_tokens": self.max_tokens}
        if self.response_format is not None:
            kwargs["response_format"] = self.response_format
        g = self.provider.generate(prompt, **kwargs)
        return {"text": g.text, "model": getattr(g, "model", None), "finish_reason": getattr(g, "finish_reason", None), "prompt_tokens": getattr(g, "prompt_tokens", None), "completion_tokens": getattr(g, "completion_tokens", None)}


# ------------------------------------------------------------------------------------------------- the runner
def plan_channels(specs: List[Dict[str, Any]], available: Dict[str, Any]) -> Dict[str, Any]:
    """The explicitly authorised channels that are configured, and those that are not (with the reason).  Deterministic; the question is not looked at."""
    chosen, excluded, seen = [], [], set()
    for s in specs:
        name = s.get("channel")
        if name in seen:
            excluded.append({"channel": name, "reason": "listed twice: the first entry is used"})
        elif name not in available:
            excluded.append({"channel": name, "reason": "not configured on this app" if name in (DOCUMENT, LECTURE, AV) else "unknown channel"})
        else:
            chosen.append(s)
        seen.add(name)
    return {"channels": chosen, "excluded": excluded, "selection": "request-authorised channels only (the query text is not used)"}


class MultiChannelRunner:
    def __init__(self, channels: Dict[str, Any], observer: Optional[LectureObserver], reader: Any, config: Optional[MultiConfig] = None, av_observer: Optional[Any] = None, query_encoder: Optional[Any] = None):
        self.channels, self.observer, self.reader, self.cfg = channels, observer, reader, config or MultiConfig()
        self.encoder = query_encoder                         # M5-B: src.omni.query_plan.QueryEncoder; without one, a request with attachments is refused (typed), never answered from its text alone
        self.av_observer = av_observer                       # M5-A: the general observer of the av channel (src.omni.av_observer); the lecture observer stays the lecture channel's

    def _observer_for(self, it: Any) -> Optional[Any]:
        return self.av_observer if it.candidate.channel == AV else self.observer

    # -- helpers --------------------------------------------------------------------------------
    @staticmethod
    def _remaining(t_start: float, deadline_s: float) -> float:
        return deadline_s - (time.perf_counter() - t_start)

    def _check_native_observer_readiness(self, specs: List[Dict[str, Any]], attached: Sequence[str] = ()) -> None:
        """Fail closed before query encoding/retrieval in an explicit native profile.

        The historical/default profile intentionally keeps its recorded text
        fallback.  The strict profile is used when the request contract says
        native AV observation is required; it prevents a missing transport
        from spending CLAP/embedding or index budget before discovering the
        omission.
        """
        if not self.cfg.require_native_observer:
            return
        plan = plan_channels(specs, self.channels)
        if not any(s.get("channel") == AV for s in plan["channels"]):
            return
        observer = self.av_observer
        report = observer.readiness() if observer is not None and hasattr(observer, "readiness") else {
            "ready": False,
            "missing": [{"mode": "unknown", "code": "AV_OBSERVER_NOT_CONFIGURED", "reason": "no native audio/video observer is configured"}],
        }
        if report.get("ready"):
            return
        missing = report.get("missing") or [{"code": "AV_OBSERVER_NOT_READY", "reason": "native audio/video observation is not ready"}]
        details = "; ".join(f"{m.get('code')}: {m.get('reason')}" for m in missing)
        raise InputRejected(
            503, "AV_OBSERVER_NOT_READY", f"native AV observation is required but not ready ({details}); nothing was encoded or retrieved", attached
        )

    def _source_result(self, specs: List[Dict[str, Any]], source_binding: Optional[Dict[str, str]], inputs: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        if source_binding is None:
            return None
        attached = list(getattr(inputs, "attached", ()) or ())
        if attached:
            raise InputRejected(422, "SOURCE_BINDING_ATTACHMENT_CONFLICT", "a catalogue-bound source request cannot also attach requester media", attached, unusable=attached)
        plan = plan_channels(specs, self.channels)
        av_specs = [s for s in plan["channels"] if s.get("channel") == AV]
        if len(av_specs) != 1 or len(plan["channels"]) != 1:
            raise InputRejected(422, "SOURCE_BINDING_REQUIRES_ONE_AV", "a catalogue-bound source request needs exactly one configured av channel and no other retrieval channel", attached)
        if not source_binding.get("source_id") and not source_binding.get("segment_id"):
            raise InputRejected(422, "AV_SOURCE_REQUIRED", "source-bound av QA needs source_id, segment_id, or both", attached)
        try:
            result = self.channels[AV].source_bound(av_specs[0], int(av_specs[0].get("quota") or self.cfg.quotas.get(AV, 3)), source_binding.get("source_id"), source_binding.get("segment_id"))
        except AVAccessError as exc:
            raise InputRejected(exc.status, exc.code, exc.message, attached) from exc
        if not result.candidates:
            raise InputRejected(422, "AV_SOURCE_EMPTY", "the bound source did not produce an audio segment", attached)
        return {"result": result, "candidate": result.candidates[0]}

    def _check_bound_readiness(self, source: Optional[Dict[str, Any]], attached: Sequence[str] = ()) -> None:
        if source is None or not self.cfg.require_native_observer:
            return
        observer = self.av_observer
        candidate = source["candidate"]
        mode = "joint_av" if candidate.extra.get("has_video") and candidate.extra.get("has_audio") else "audio_only"
        configured = observer is not None and ((mode == "audio_only" and getattr(observer, "audio_transport", None) is not None) or
                                               (mode == "joint_av" and getattr(observer, "av_transport", None) is not None))
        if not configured:
            code = "AUDIO_NOT_CONFIGURED" if mode == "audio_only" else "AV_NOT_CONFIGURED"
            raise InputRejected(503, "AV_OBSERVER_NOT_READY", f"native AV observation is required but the bound source is not ready ({code}); nothing was retrieved", attached)

    def run(self, query: str, specs: List[Dict[str, Any]], request_id: str, deadline_s: float, inputs: Optional[Any] = None, execution: Optional[ExecutionContext] = None,
            source_binding: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """``inputs``: a ``src.omni.query_plan.QueryInputs`` (the text plus the validated attachments).  Without attachments the request is the M4/M5-A text request, unchanged."""
        from src.omni import query_plan as qp

        source = self._source_result(specs, source_binding, inputs)
        if source is None:
            self._check_native_observer_readiness(specs, getattr(inputs, "attached", ()))
        else:
            self._check_bound_readiness(source, getattr(inputs, "attached", ()))

        if execution is not None:
            execution.stop("query_prepare")
        from src.gateway.minicpm_budget import current_budget
        request_budget = current_budget()
        if request_budget is not None:
            reading = inputs.native_reading() if inputs is not None else {}
            query_slots = self.cfg.max_query_observer_calls if any(v['observer_read'] for v in reading.values()) else 0
            # Existing workflow observes at most one retrieved native source.
            retrieved_slot = int(any((s.get('channel') == AV and self.av_observer is not None)
                                     or (s.get('channel') == LECTURE and self.observer is not None) for s in specs))
            request_budget.reserve_native_observers(query_slots + retrieved_slot)
        bundle, t_prep = None, 0.0
        if inputs is not None and inputs.assets:
            if self.encoder is None:
                raise qp.InputRejected(503, qp.QUERY_ENCODER_UNAVAILABLE, "this app cannot encode attached images, audio or video as queries (no query encoder is configured); nothing was retrieved", inputs.attached)
            plan0 = plan_channels(specs, self.channels)
            need = [("image", "image"), ("video", "video")] + ([("audio", "audio")] if inputs.audio_role != "speech" else [])
            usable = [c for c in plan0["channels"] if c["channel"] in self.channels]
            for kind, label in need:
                if kind in inputs.assets and not any(label in getattr(self.channels[c["channel"]], "accepts", {"text"}) for c in usable):
                    raise qp.InputRejected(422, qp.QUERY_MODALITY_NOT_USABLE, f"none of the requested channels ({', '.join(c['channel'] for c in usable) or 'none configured'}) retrieves with an attached {kind}; send it to a channel that does or remove it",
                                           inputs.attached, unusable=[kind])
            t0p = time.perf_counter()
            bundle = self.encoder.prepare(inputs, request_id)               # validation, original-asset storage, and the transcription a spoken question explicitly requires (typed errors)
            t_prep = (time.perf_counter() - t0p) * 1000.0
        try:
            out = self._run(query, specs, request_id, deadline_s, bundle, execution, source)
            if bundle is not None:
                out["stages_ms"]["query_prepare"] = round(t_prep, 1)
            return out
        finally:
            if bundle is not None:
                self.encoder.close(bundle)

    def _run(self, query: str, specs: List[Dict[str, Any]], request_id: str, deadline_s: float, bundle: Optional[Any] = None, execution: Optional[ExecutionContext] = None,
             source: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cfg = self.cfg
        t_start = time.perf_counter()
        trace: Dict[str, Any] = {"schema": SCHEMA, "request_id": request_id, "stages_ms": {}, "reader_calls": [], "degraded": [], "limits": [], "native_policy": None}
        if source is not None:
            c = source["candidate"]
            trace["source_binding"] = {"source_id": c.extra.get("asset_id"), "segment_id": c.extra.get("segment_id"), "corpus": c.extra.get("corpus"), "no_retrieval": True}
        reading = bundle.inputs.native_reading() if bundle is not None else {}
        q_native = [k for k, v in reading.items() if v["observer_read"]]                      # at most one: a video, or a sound (an image is read by the final reader itself)
        budget = ReaderBudget(cfg.max_reader_calls + (cfg.max_query_observer_calls if q_native else 0),
                              {"observer": 1, "final_reader": 1, "query_observer": cfg.max_query_observer_calls if q_native else 0})
        plan = plan_channels(specs, self.channels)
        if execution is not None:
            execution.stop("retrieval")
        trace["plan"] = plan
        question_synthesized = False
        handling: Dict[str, Dict[str, str]] = {}
        if bundle is not None:
            if not bundle.effective_text:
                query = f"What does the retrieved evidence say about the attached {' and '.join(bundle.inputs.attached)}?"                # only the READER sees this question; no channel retrieves with it
                question_synthesized = True
            else:
                query = bundle.effective_text
            for spec in plan["channels"]:
                handling[spec["channel"]] = {k: ("used" if k in getattr(self.channels[spec["channel"]], "accepts", {"text"}) else f"not_used: this channel retrieves with {sorted(getattr(self.channels[spec['channel']], 'accepts', {'text'}))} only")
                                             for k in bundle.kinds}

        man = Manifest()
        delivered_text: Dict[str, str] = {}
        source_text: Dict[str, str] = {}
        q_missing: Dict[str, str] = {}
        qids: Dict[str, str] = {}
        if bundle is not None:
            for kind, a in bundle.inputs.assets.items():
                qid = f"query:{kind}:{a.sha256[:12]}"
                qids[kind] = qid
                man.add_query_asset(qid, kind, request_id, {"request_id": request_id, "sha256": a.sha256, "name": a.name, "bytes": a.size}, {"kind": f"query_{kind}", "audio_role": bundle.inputs.audio_role if kind == "audio" else None,
                                                                                                                                  "stored_as": bundle.records.get(f"stored:{kind}")}, "supplied by the requester with this request")
                man.mark(qid, "selected", "query_encoder", "encoded into bounded query representations (see the request trace)" if not (kind == "audio" and bundle.inputs.audio_role == "speech")
                         else "transcribed: the transcript is a text query part; the audio itself is not embedded")
            for fr in bundle.reader_images:
                if fr["kind"] == "query_video_frame":
                    man.add_query_asset(fr["id"], "video_frame", request_id, {"request_id": request_id, "parent": qids["video"], "t": fr["t"]}, {"kind": "query_video_frame", "parent": qids["video"]}, "a frame of the attached video, cut by the application")
        # ---- reader stage 0 (M5-D): the user's OWN video / sound attachment, read natively ----------------------
        q_obs_blocks: List[str] = []
        q_reading: Dict[str, Any] = {k: {**v, "status": "not_requested" if not v["observer_read"] else "pending"} for k, v in reading.items()}
        for kind in q_native:
            qid, asset = qids[kind], bundle.inputs.assets[kind]
            info = q_reading[kind]
            if self.av_observer is None or not hasattr(self.av_observer, "observe_file"):
                r0 = ObserverResult("unavailable", error={"code": "QUERY_OBSERVER_NOT_CONFIGURED", "message": "no audio/video observer is configured for the user's attachment"})
            else:
                left = self._remaining(t_start, deadline_s) - cfg.reserve_s - 12.0               # keep time for the source observer and the final reader
                if left < 5.0:
                    r0 = ObserverResult("timeout", error={"code": "DEADLINE_BEFORE_QUERY_OBSERVER", "message": f"{left:.1f}s of the deadline available; the attachment was not read"})
                else:
                    try:
                        budget.spend("query_observer")
                    except BudgetExhausted as exc:
                        r0 = ObserverResult("failed", error={"code": "READER_BUDGET", "message": str(exc)})
                    else:
                        st0, val0 = call_with_timeout(lambda: self.av_observer.observe_file(asset.path, kind, query, min(cfg.observer_timeout_s, left), qid), min(cfg.observer_timeout_s, left), execution, "query_observer")
                        if st0 == "cancelled":
                            raise ExecutionStopped("cancelled_locally", "query_observer", "request cancelled during query observation")
                        r0 = ObserverResult("timeout", error={"code": "QUERY_OBSERVER_TIMEOUT", "message": "abandoned, not cancelled"}) if st0 == "timeout" else \
                            ObserverResult("failed", error={"code": type(val0).__name__, "message": str(val0)[:300]}) if st0 == "error" else val0
                        if (r0.status in ("unavailable", "blocked") or (r0.status == "ok" and r0.model_calls == 0)) and "query_observer" in budget.spent:
                            budget.spent.remove("query_observer")                                  # nothing was sent: not charged
            trace["reader_calls"].append({"stage": "query_observer", "attachment": kind, "made": "query_observer" in budget.spent, "status": r0.status, "model": r0.model, "latency_ms": round(r0.latency_ms, 1), "observations": len(r0.observations),
                                          "clip": r0.clip, "error": r0.error, "raw_text": r0.raw_text, "clip_plan": r0.plan, "observations_detail": r0.observations})
            info.update(status=r0.status, model=r0.model, latency_ms=round(r0.latency_ms, 1), windows_read=(r0.clip or {}).get("segments"), plan=r0.plan, error=r0.error, observations=len(r0.observations),
                        heard_nothing_lines=(r0.clip or {}).get("heard_nothing_lines"), model_calls=1 if "query_observer" in budget.spent else 0)
            if r0.status == "ok" and r0.observations:
                producer = f"{r0.model or 'MiniCPM-o'} (native {(r0.clip or {}).get('mode', 'audio-video')}, the requester's attachment)"
                for n, o in sorted(enumerate(r0.observations, 1), key=lambda x: ((x[1]["t0"] if x[1]["t0"] is not None else 0.0), x[0])):
                    oid = f"qobs:{qid}:{n}"
                    man.add_derived(oid, [qid], producer, {"request_id": request_id, "attachment": kind, "t0": o["t0"], "t1": o["t1"], "link": o["link"]}, len(o["text"]), man.entries[qid], f"observation {n} of the user's attached {kind}",
                                    notes={"kind": o.get("kind"), "time_note": "model-written [t=] tags are recorded but never used; the user's file has no timed text, so no observation is placed in time", "prompt_mode": r0.prompt_mode})
                    sense = {"heard": "hearing", "seen": "seeing"}.get(o.get("kind"), "hearing and seeing")
                    q_obs_blocks.append(f"QUERY OBSERVATION [{oid}] - what an automatic model (MiniCPM-o) reported {sense} in the USER'S OWN attached {kind}; this is what the user supplied, NOT a retrieved source; it is a model's reading that may be wrong, "
                                        f"and its time inside the attachment is not established: {o['text']}")
                    delivered_text[oid] = o["text"]
                    source_text[oid] = o["text"]
                    man.mark(oid, "selected", "query_observer", "source-linked observation of the user's attachment")
                man.entries[qid].notes["media_read"] = True
                man.entries[qid].notes["heard_nothing_lines"] = int((r0.clip or {}).get("heard_nothing_lines") or 0)
                man.entries[qid].notes["nothing_despite_measured_sound"] = list((r0.clip or {}).get("nothing_despite_measured_sound") or [])
                man.mark(qid, "delivered", "query_observer", f"the user's {kind} (bounded: windows {(r0.clip or {}).get('segments')}) sent to the audio/video observer", form="native_av_clip", clip=r0.clip)
            elif r0.status == "ok" and not r0.observations and not r0.model_calls:
                # a silent video: nothing for a model to hear; its ORIGINAL keyframes are what the final reader looks at (no model request, not charged)
                man.entries[qid].notes["media_read"] = True
                man.mark(qid, "delivered", "query_observer", "silent video: original keyframes only, no model request", form="native_frames", clip=r0.clip)
                info["status"] = "frames_only_no_model_call"
            else:
                why = (r0.error or {}).get("message") or "the observer reported nothing"
                man.entries[qid].notes["media_read"] = False
                man.entries[qid].notes["media_not_read_reason"] = why
                trace["degraded"].append(f"the user's attached {kind} was not read natively ({r0.status}): {why}")
                q_missing[f"query {kind}"] = f"the user's attached {kind} could not be read ({r0.status}): {why}"
                info["status"] = r0.status if r0.status != "ok" else "empty"

        derived_text = ""
        if cfg.observation_guided_retrieval and q_obs_blocks:
            lines = [delivered_text[i] for i in man.order if i.startswith("qobs:")]
            derived_text = " ".join(" ".join(lines).split())[:400]
            bundle.extra_text = derived_text if bundle.effective_text else ""
            trace["derived_retrieval_text"] = {"text": derived_text, "provenance": "model_derived from the user's attachment (MiniCPM-o); a retrieval hint for text-retrieving channels only", "channels": [], "note": "the question itself is unchanged; this is an ADDITIONAL text part and is recorded"}

        # ---- retrieve (concurrent, bounded) --------------------------------------------------
        t0 = time.perf_counter()
        results: Dict[str, ChannelResult] = {}
        boxes: Dict[str, Dict[str, Any]] = {}
        ths = []
        retr_budget = min(cfg.retrieval_timeout_s, max(1.0, self._remaining(t_start, deadline_s) - cfg.reserve_s))
        for spec in plan["channels"]:
            name = spec["channel"]
            quota = int(spec.get("quota") or cfg.quotas.get(name, 3))
            quota = max(1, min(quota, cfg.quotas.get(name, quota) if spec.get("quota") is None else 12))
            box: Dict[str, Any] = boxes.setdefault(name, {"quota": quota})
            ch = self.channels[name]
            if bundle is not None and not (set(bundle.kinds) & set(getattr(ch, "accepts", {"text"}))):
                box["r"] = ChannelResult(name, getattr(ch, "backend", "?"), UNSUPPORTED, error={"code": "QUERY_MODALITY_NOT_USED", "message": f"none of this request's inputs {bundle.kinds} is a modality the {name} channel retrieves with; it was not run"}, quota=quota)
                results[name] = box["r"]
                continue

            def work(ch=ch, spec=spec, quota=quota, box=box) -> None:
                try:
                    if source is not None and name == AV:
                        box["r"] = source["result"]
                        return
                    if bundle is not None and getattr(ch, "accepts_bundle", False):
                        box["r"] = ch.search(query, spec, quota, retr_budget, request_id, bundle)
                        if derived_text and name != AV and bundle.effective_text:
                            trace["derived_retrieval_text"]["channels"].append(name)
                    else:
                        txt = bundle.effective_text if bundle is not None else query
                        if derived_text and bundle is not None and bundle.effective_text:
                            txt = bundle.text_for_text_channels
                            trace["derived_retrieval_text"]["channels"].append(name)
                        box["r"] = ch.search(txt, spec, quota, retr_budget, request_id)
                except BaseException as exc:                      # a channel must not raise; if it does, that is its failure
                    box["r"] = ChannelResult(spec["channel"], getattr(ch, "backend", "?"), ERROR, error={"code": type(exc).__name__, "message": str(exc)[:300]})

            from contextvars import copy_context
            th = threading.Thread(target=copy_context().run, args=(work,), daemon=True, name=f"omni-channel-{name}")
            th.start()
            ths.append((name, th, box))
        for name, th, box in ths:
            th.join(max(0.05, retr_budget - (time.perf_counter() - t0)))
            if "r" in box:
                results[name] = box["r"]
            else:
                ch = self.channels[name]
                results[name] = ChannelResult(name, getattr(ch, "backend", "?"), TIMEOUT, error={"code": "CHANNEL_TIMEOUT", "message": f"no result within {retr_budget:.0f}s; the call was abandoned, not cancelled"}, quota=box["quota"])
                trace["limits"].append(f"{name} channel: abandoned after {retr_budget:.0f}s; an in-flight service call cannot be cancelled from here and its result is discarded")
        if execution is not None:
            execution.stop("post_retrieval")
        for e in plan["excluded"]:
            n = e["channel"] if isinstance(e["channel"], str) else str(e["channel"])
            results.setdefault(n, ChannelResult(n, "?", UNAVAILABLE, error={"code": "CHANNEL_NOT_CONFIGURED", "message": e["reason"]}))
        trace["stages_ms"]["retrieve"] = round((time.perf_counter() - t0) * 1000.0, 1)

        # ---- fuse + manifest -----------------------------------------------------------------
        t0 = time.perf_counter()
        ordered = [results[s["channel"]] for s in plan["channels"] if s["channel"] in results]
        quotas = {r.channel: (boxes.get(r.channel) or {}).get("quota") or cfg.quotas.get(r.channel, 3) for r in ordered}
        av_res = results.get(AV)
        av_detail = (av_res.detail or {}) if av_res is not None else {}
        comps = av_detail.get("components") or {}
        must_keep = ([f"{AV}:{c.candidate_id}" for c in (av_res.candidates if av_res is not None else []) if (c.extra or {}).get("components")] if len(comps) >= 2 else [])
        must_keep = (must_keep + [f"{AV}:{c.candidate_id}" for c in (av_res.candidates if av_res is not None else []) if (c.extra or {}).get("alternative_of") or ((c.extra or {}).get("champion_of") and cfg.native_slot_policy == "champion")])[:cfg.max_component_recordings]          # M5-E: the other spaces' best recordings when the spaces disagree
        fusion: FusionResult = fuse(ordered, quotas, cfg.max_selected, cfg.per_channel_min, cfg.max_per_channel, must_keep=must_keep)
        # ---- support assessment (M5-C): between retrieval and the expensive native-media readers -----------------------
        sup_a: Optional[Dict[str, Any]] = None
        support_dropped: Dict[str, str] = {}
        if av_res is not None and av_res.status == OK and av_res.candidates:
            labels = sorted({relevance_label(k) for k in (av_res.searched or {}).get("lists", [])})
            texts = [x["text"] for c in av_res.candidates for x in (c.extra or {}).get("shadows", []) if x.get("text")]
            sup_a = relevance.assess_retrieval(bundle.effective_text if bundle is not None else query, labels, texts, av_detail.get("agreement"))
            sup_a["acted_on"] = False                           # M5-D: the assessment is a DIAGNOSTIC unless the operator opts in (MultiConfig.support_gate)
            trace["support"] = sup_a
            if cfg.support_gate and sup_a["verdict"] == relevance.UNSUPPORTED_CLEAR:
                sup_a["acted_on"] = True
                for it in list(fusion.selected):
                    if it.candidate.channel == AV:
                        fusion.selected.remove(it)
                        support_dropped[it.key] = "support assessment: " + sup_a["reason"]
                        fusion.omitted.append({"key": it.key, "reason": support_dropped[it.key]})
        man.channels = {name: {k: v for k, v in r.to_dict().items() if k != "candidates"} | ({"detail": r.detail} if name == AV else {}) for name, r in results.items()}      # av: the per-space hit lists and excluded hits are part of the record
        base = len(man.order)                                          # query entries (M5-B) come first in the manifest; candidates follow in fusion order
        for it in fusion.items:
            self._register(man, it.candidate, it.fused_rank)
        selected_keys = {i.key for i in fusion.selected}
        key_to_id = {i.key: man.order[base + n] for n, i in enumerate(fusion.items)}
        for it in fusion.items:
            eid = key_to_id[it.key]
            if it.key in selected_keys:
                man.mark(eid, "selected", "fusion", f"fused rank {it.fused_rank} of {len(fusion.items)}; channel rank {it.candidate.native_rank}")
            else:
                man.mark(eid, "omitted", "support_assessment" if it.key in support_dropped else "fusion", next((o["reason"] for o in fusion.omitted if o["key"] == it.key), "not selected"))
        for mrg in fusion.merged:
            trace.setdefault("merged_duplicates", []).append(mrg)
        trace["fusion"] = fusion.to_dict()
        trace["stages_ms"]["fuse"] = round((time.perf_counter() - t0) * 1000.0, 1)

        planned = [s["channel"] for s in plan["channels"]] + [e["channel"] for e in plan["excluded"] if e["channel"] in (DOCUMENT, LECTURE, AV) and e["channel"] not in {s["channel"] for s in plan["channels"]}]
        sel_by_channel: Dict[str, List[Any]] = {}
        for it in fusion.selected:
            sel_by_channel.setdefault(it.candidate.channel, []).append(it)
        missing = {c: self._why_missing(results.get(c), sel_by_channel.get(c)) for c in planned if not sel_by_channel.get(c)}
        missing.update(q_missing)
        if support_dropped and AV in missing:
            missing[AV] = "retrieval found recordings, but the support assessment judged the request unsupported (" + sup_a["reason"] + "); no recording was read"

        # ---- reader stage 1: observations from the audio-video moment ------------------------------
        media_word = "recording" if (sel_by_channel.get(AV) and not sel_by_channel.get(LECTURE)) else "lecture" if sel_by_channel.get(LECTURE) else "document"      # wording of the reader's rules; a mixed request keeps the lecture wording (the more specific rules)
        obs_entries: List[str] = []
        obs_render: List[Dict[str, Any]] = []
        reader_contract_context: Optional[Dict[str, Any]] = None
        native_question_result: Optional[Dict[str, Any]] = None
        native_direct_contract: Optional[Dict[str, Any]] = None
        frames_pending: List[Dict[str, Any]] = []
        lecture_for_blocks: Any = None
        payload_record: Optional[Dict[str, Any]] = None
        media_paths: List[str] = []
        blocks: List[str] = []
        is_av_native = lambda it: it.candidate.native_modality in AV_NATIVE if it.candidate.channel == AV else it.candidate.native_modality == "audio_video_segment"
        all_media = [it for ch in (LECTURE, AV) for it in sel_by_channel.get(ch, []) if is_av_native(it)]
        text_rep = lambda i: bool({"text", "speech"} & set((i.candidate.extra or {}).get("components") or []))
        moment_items = native_slot.order([it for it in all_media if self._observer_for(it) is not None], cfg.native_slot_policy)         # items an observer exists for: the best recording of the typed/spoken QUESTION first (the attached item is the subject of the question), then the policy's order (M9: src.omni.native_slot)
        if moment_items:
            # Evaluate the complete selected evidence inventory.  A document
            # or lecture-notes item may cover the question jointly with the
            # native candidate; evaluating the native item alone would make a
            # safe mixed-evidence skip look ambiguous.  Untrusted selected
            # text remains fail-closed because the policy sees it too.
            policy_items = [it for it in fusion.selected if it.candidate.origin == "original"]
            policy_inputs = [native_inference_policy.evidence_view(it, key_to_id[it.key]) for it in policy_items]
            # ``requested_modalities`` describes what the question requires,
            # not which native modalities happen to be available in the
            # selected candidate.  The policy derives the latter itself.
            policy = native_inference_policy.decide(query, policy_inputs, request_id=request_id, mode=cfg.native_inference_mode)
            trace["native_policy"] = policy
        if len(moment_items) > 1:
            trace["native_slot"] = native_slot.decision(moment_items, cfg.native_slot_policy)
        notes_items = [it for it in sel_by_channel.get(LECTURE, []) if it.candidate.native_modality != "audio_video_segment"]
        for it in all_media:                                      # selected audio/video evidence whose channel has no observer: its text goes to the reader, recorded as degraded
            if self._observer_for(it) is None:
                ch = it.candidate.channel
                trace["degraded"].append("no observer configured: the lecture moment's own transcript was used" if ch == LECTURE else f"no observer configured for the {ch} channel: the recording segment's own text shadows were used")
                if cfg.transcript_fallback and it.candidate.text_shadow or (ch == AV and cfg.transcript_fallback):
                    self._deliver_fallback(man, key_to_id[it.key], it, blocks, delivered_text, source_text, query, "no observer configured", missing)
                else:
                    man.mark(key_to_id[it.key], "omitted", "final_reader", "no observer configured")
                    missing[ch] = f"no audio-video observer is configured for the {ch} channel"
        if moment_items and trace.get("native_policy", {}).get("effective_action") == "skip_native_observer":
            # The policy has established that the selected, authorised source
            # text covers the complete textual task.  Deliver that source text
            # directly; do not manufacture observations or mark media as read.
            policy = trace["native_policy"]
            for native_it in moment_items:
                native_eid = key_to_id[native_it.key]
                self._deliver_fallback(man, native_eid, native_it, blocks, delivered_text, source_text, query,
                                       "native_policy " + policy["reason_code"], missing)
                man.mark(native_eid, "omitted", "observer", "native observation skipped by selective policy",
                         policy_decision=policy["policy_decision"], reason_code=policy["reason_code"], policy_version=policy["policy_version"])
            trace["reader_calls"].append({"stage": "observer", "made": False, "status": "skipped", "reason": policy["reason_code"],
                                          "policy_decision": policy["policy_decision"], "evidence_ids": list(policy["evidence_ids"])})
            moment_items = []
        if moment_items:
            it = moment_items[0]
            # a retrieved moment can lie outside the human-approved audio-video windows (lecture) or be unreadable/blocked (av): the observer's local, model-free preflight picks the best-ranked moment
            # (selected first, then the other retrieved ones, quota-bounded) that can yield a clip; if none can, the top selected moment is read as text and the gap is recorded
            rest = [i for i in fusion.items if i.candidate.channel in (LECTURE, AV) and is_av_native(i) and self._observer_for(i) is not None and i not in moment_items]
            tried, chosen = [], None
            for cand_it in moment_items + rest:
                pre = getattr(self._observer_for(cand_it), "preflight", None)
                if pre is None:
                    chosen = cand_it
                    break
                p = pre(cand_it.candidate, query)
                tried.append({"entry": key_to_id[cand_it.key], **{k: v for k, v in p.items() if k not in ("segments", "plan")}})
                if p.get("plan"):
                    trace.setdefault("clip_plans", {})[key_to_id[cand_it.key]] = p["plan"]
                if p["ok"]:
                    chosen = cand_it
                    break
            if tried:
                trace["observer_preflight"] = tried
            if chosen is None:
                ch = it.candidate.channel
                trace["degraded"].append(f"no retrieved {self._noun(it)} can yield an audio-video clip" + (" inside the approved windows" if ch == LECTURE else "") + ": " + "; ".join(f"{t['entry']}: {t['reason']}" for t in tried[:3]))
                if cfg.transcript_fallback and (it.candidate.text_shadow or ch == AV):
                    self._deliver_fallback(man, key_to_id[it.key], it, blocks, delivered_text, source_text, query, "no clip-eligible moment", missing)
                else:
                    man.mark(key_to_id[it.key], "omitted", "final_reader", "no clip-eligible moment")
                    missing[ch] = "no retrieved lecture moment lies inside the approved audio-video windows" if ch == LECTURE else "no retrieved audio/video segment can be read: " + "; ".join(f"{t['reason']}" for t in tried[:2])
                moment_items = []
            elif chosen is not it:
                man.mark(key_to_id[it.key], "omitted", "observer", f"not clip-eligible ({tried[0]['reason']}); the next best-ranked eligible moment was used instead")
                if chosen not in moment_items:
                    man.mark(key_to_id[chosen.key], "selected", "observer", "first clip-eligible audio/video moment by fused rank")
                moment_items = [chosen]
                it = chosen
        if moment_items:
            it = moment_items[0]
            eid = key_to_id[it.key]
            ch = it.candidate.channel
            for extra_it in moment_items[1:]:
                if ((extra_it.candidate.extra or {}).get("components") or (extra_it.candidate.extra or {}).get("alternative_of") or (extra_it.candidate.extra or {}).get("champion_of")) and ch == AV and extra_it.candidate.channel == AV:
                    # M5-C: the best recording of ANOTHER input of this request (e.g. the attached image) is not dropped because the observer budget is one clip: it is delivered as its own original text
                    # and recorded as NOT read natively (the reader is told so and cannot describe what the recording sounds or looks like)
                    alt = (extra_it.candidate.extra or {}).get("alternative_of")
                    trace["limits"].append(f"{key_to_id[extra_it.key]}: " + (f"best recording of the searched space(s) {alt}, which disagree with the fused best" if alt else f"best recording of the request's {'/'.join(extra_it.candidate.extra['components'])} input") +
                                           "; the observer budget is one clip, so it is delivered as its own text only (native media not read)")
                    lost = next((r for r in (trace.get("native_slot") or {}).get("candidates", []) if r["key"] == extra_it.key), None)
                    why_text = ("native_slot_conflict (policy %s, lost on %s): one recording per request is read natively" % (cfg.native_slot_policy, lost["lost_on"])) if cfg.native_slot_policy == "champion" and lost and lost.get("lost_on") else None
                    self._deliver_fallback(man, key_to_id[extra_it.key], extra_it, blocks, delivered_text, source_text, query, why_text or ("alternative from a disagreeing retrieval space: one recording per request is read natively" if alt else "component of a mixed request: one recording per request is read natively"), missing)
                else:
                    man.mark(key_to_id[extra_it.key], "omitted", "observer", "at most one audio-video moment per request goes to the observer")
            obs = self._observe(it, eid, man, query, budget, t_start, deadline_s, trace, execution)
            if obs is not None and obs.status == "ok" and (obs.observations or obs.frames):
                ordered_obs = sorted(enumerate(obs.observations, 1), key=lambda x: ((x[1]['t0'] if x[1]['t0'] is not None else 0.0), x[0]))       # time order (heard lines: caption time; the rest: clip level)
                loc_ids = {k: it.candidate.locator[k] for k in ("lecture_id", "asset_id", "corpus", "segment_id", "moment_id") if k in it.candidate.locator}
                producer = "MiniCPM-o 4.5 (native audio-video)" if ch == LECTURE else f"{obs.model or 'MiniCPM-o'} (native {(obs.clip or {}).get('mode', 'audio-video')})"
                for n, o in ordered_obs:
                    oid = f"obs:{eid}:{n}"
                    notes = {k: o.get(k) for k in ("kind", "caption_check", "caption_overlap", "question_overlap", "echo_suspect", "time_source", "model_tag", "cue_share")} | {
                        "prompt_mode": obs.prompt_mode, "ablation": obs.ablation, "caption_check_note": "lexical overlap with the timed text of the same seconds; not verification",
                        "time_note": "model-written [t=] tags are recorded but never used; heard lines are placed by the timed text, picture lines are not placed in time"}
                    man.add_derived(oid, [eid], producer, {**loc_ids, "moment_id": eid, "t0": o["t0"], "t1": o["t1"], "link": o["link"]},
                                    len(o["text"]), man.entries[eid], f"observation {n} of {len(obs.observations)} extracted from the delivered clip", notes=notes)
                    obs_entries.append(oid)
                    obs_render.append({"oid": oid, "o": o})
                    delivered_text[oid] = o["text"]
                    source_text[oid] = o["text"]
                    man.mark(oid, "selected", "observer", "source-linked observation (" + {"captions": "placed in time by the captions", "time_tag": "time tag inside the delivered clip"}.get(o["link"], "linked to the whole delivered clip; its time is not established") + ")")
                question_result = obs.question_result if isinstance(obs.question_result, dict) else None
                native_question_result = dict(question_result) if question_result is not None else None
                task_type = question_obs.task_type(query)
                if question_result and task_type in reader_contract.CONTRACT_TASKS and question_result.get("request_type") not in (None, "descriptive", "general"):
                    answer_value = question_result.get("count") if task_type == "count" else question_result.get("answer")
                    answer_text = "null" if answer_value is None else str(answer_value)
                    answer_eid = f"obs:{eid}:answer"
                    answer_summary = f"task_type={task_type}; status={question_result.get('status')}; answer={answer_text}; verified=false"
                    if it.candidate.extra.get("asset_sha256"):
                        loc_ids["asset_sha256"] = it.candidate.extra["asset_sha256"]
                    man.add_derived(
                        answer_eid, [eid], producer,
                        {**loc_ids, "moment_id": eid, "link": "native_answer_field"}, len(answer_summary), man.entries[eid],
                        "compact parsed task-aware answer from the native observer; model-derived and unverified",
                        notes={"kind": "heard", "native_answer_field": True, "task_type": task_type,
                               "question_result_status": question_result.get("status"), "verified": False},
                    )
                    man.mark(answer_eid, "selected", "observer", "compact native answer field for the final-reader contract")
                    delivered_text[answer_eid] = answer_summary
                    source_text[answer_eid] = answer_summary
                    obs_render.append({"oid": answer_eid, "answer_field": True, "o": {"kind": "heard", "text": answer_summary,
                                                                                         "t0": (obs.clip or {}).get("t0"), "t1": (obs.clip or {}).get("t1"),
                                                                                         "link": "clip"}})
                    reader_contract_context = {"task_type": task_type, "native_answer_evidence_id": answer_eid,
                                              "native_status": question_result.get("status"), "native_answer": answer_value,
                                              "native_verified": False}
                    trace["reader_contract"] = {"schema": reader_contract.SCHEMA, "enabled": True, **reader_contract_context}
                    if cfg.native_direct_enabled or cfg.native_guided_fallback_enabled:
                        native_direct_contract = native_direct.build_contract(
                            task_type,
                            question_result,
                            answer_eid,
                            observations=obs.observations,
                            enabled_tasks=cfg.native_direct_tasks,
                        )
                        answer_entry = man.entries.get(answer_eid)
                        parent_id = next(iter(answer_entry.derived_from), None) if answer_entry is not None else None
                        parent = man.entries.get(parent_id) if parent_id else None
                        provenance_ok = bool(
                            answer_entry is not None and parent is not None
                            and native_direct.provenance_is_valid(answer_entry.to_dict(), parent.to_dict())
                        )
                        if native_direct_contract.get("valid") and not provenance_ok:
                            native_direct_contract = {
                                **native_direct_contract,
                                "valid": False,
                                "reason_code": "native_answer_provenance_invalid",
                            }
                        trace["native_direct"] = {
                            "enabled": bool(cfg.native_direct_enabled),
                            "fallback_candidate_enabled": bool(cfg.native_guided_fallback_enabled),
                            "source_binding_valid": provenance_ok,
                            "task_type": task_type,
                            "candidate": native_direct_contract,
                            "answer_evidence_id": answer_eid,
                        }
                frames_pending = list(obs.frames)
                man.entries[eid].notes["media_read"] = True
                man.entries[eid].notes["heard_nothing_lines"] = int((obs.clip or {}).get("heard_nothing_lines") or 0)
                man.entries[eid].notes["nothing_despite_measured_sound"] = list((obs.clip or {}).get("nothing_despite_measured_sound") or [])
                lecture_for_blocks = (it, eid, obs)
                man.mark(eid, "transformed", "observer", f"native audio-video clip turned into {len(obs_entries)} model-derived observation(s)" if obs_entries else "native video turned into original keyframes (no model reading was needed)", into=obs_entries)
                if ch == LECTURE and it.candidate.text_shadow and getattr(obs, "ablation", None) != "audio":
                    # A selected lecture moment has two distinct authorized
                    # representations: its native clip and its original timed
                    # transcript.  A successful native read must not erase
                    # the source passage selected for this moment.
                    self._deliver_transcript(man, eid, it, blocks, delivered_text, source_text, query,
                                             "delivered beside the successful native reading", native_read=True)
                if ch == AV:                                       # the asset's own words (title, curator text, caption track) are delivered beside the reading; an ASR shadow only replaces a failed reading
                    self._deliver_av_text(man, eid, it, blocks, delivered_text, source_text, query, "delivered beside the native reading", include_model=False)
            elif obs is not None:
                why = (obs.error or {}).get("message") or ("the observer reported nothing relevant in the clip" if obs.status == "ok" else obs.status)
                missing_note = f"native audio-video observation unavailable ({obs.status}): {why}"
                trace["degraded"].append(missing_note)
                if cfg.transcript_fallback and (it.candidate.text_shadow or ch == AV):
                    self._deliver_fallback(man, eid, it, blocks, delivered_text, source_text, query, "observer " + obs.status, missing)
                    trace["degraded"].append("the lecture moment's own transcript (original text, not the audio/video) was delivered instead" if ch == LECTURE else "the recording segment's own text shadows (not the audio/video) were delivered instead")
                else:
                    man.mark(eid, "omitted", "final_reader", missing_note)
                    missing[ch] = missing_note
        for it in notes_items:                                  # lecture notes are original text: delivered as text, no observer needed
            eid = key_to_id[it.key]
            self._deliver_transcript(man, eid, it, blocks, delivered_text, source_text, query, "lecture notes are text")

        # ---- the document text (and, M6, the page IMAGE) -----------------------------------------------
        page_cands: List[Tuple[str, Any, Path]] = []                          # (entry id, candidate item, image file) of the pages whose picture may go to the reader
        for it in sel_by_channel.get(DOCUMENT, []):
            eid = key_to_id[it.key]
            text = (it.candidate.text_shadow or "").strip()
            img = it.candidate.extra.get("image_path")
            img_note = None
            if img and cfg.document_page_images:
                if len(page_cands) >= cfg.max_page_images:
                    img_note = f"not sent: at most {cfg.max_page_images} page images per request"
                else:
                    try:
                        roots = [Path(r) for r in cfg.media_roots] or media_mod.approved_roots()
                        media_mod.check_asset("image", str(img), roots)
                        page_cands.append((eid, it, Path(img)))
                    except media_mod.MediaCoverageError as exc:
                        img_note = f"not sent: {exc.code} ({Path(str(img)).name})"
            if not text:
                if img and any(c[0] == eid for c in page_cands):
                    continue                                                   # delivered below as an image
                man.mark(eid, "omitted", "final_reader", "the page has no extracted text and its image " + (img_note or ("is not delivered (page images are off)" if img else "does not exist")))
                continue
            win, start = evidence_adapter.query_window(text, query, cfg.doc_block_chars, head=cfg.doc_head_chars)
            loc = it.candidate.locator
            blocks.append(f"SOURCE TEXT [{eid}] - {it.candidate.source_id}, page {loc.get('page')}: {win}")
            delivered_text[eid] = win
            source_text[eid] = text
            man.mark(eid, "delivered", "final_reader", "page text shadow delivered" + (f" (window from character {start}; {len(win)} of {len(text)} characters)" if len(win) < len(text) else " (whole page text)"),
                     form="text_shadow", delivered_chars=len(win), source_chars=len(text))
            if img:
                man.entries[eid].states[-1]["native_image_delivered"] = False
                if img_note:
                    man.entries[eid].states[-1]["native_image_note"] = img_note

        # ---- observation + keyframe blocks, fitted to the reader's context ---------------------------
        tmp_media = None
        have_evidence = bool(blocks) or bool(obs_render) or bool(frames_pending) or bool(q_obs_blocks) or bool(page_cands)
        qimgs = list(bundle.reader_images) if (bundle is not None and have_evidence) else []          # the requester's pictures reach the reader only if there is evidence to read them against
        qpaths: List[str] = []
        for k, qi in enumerate(qimgs, 1):
            blocks.insert(k - 1, f"QUERY IMAGE [{qi['id']}] - image {k} attached to this request: {qi['label']}; it is what the USER is asking about, NOT evidence from a source")
            delivered_text[qi["id"]] = f"{qi['label']} (image {k}; no text)"
            source_text[qi["id"]] = delivered_text[qi["id"]]
            qpaths.append(qi["path"])
            man.mark(qi["id"] if qi["kind"] == "query_video_frame" else qids["image"], "delivered", "final_reader", f"the requester's own picture sent to the final reader as image {k}", form="native_image", image_index=k)
        if q_obs_blocks:
            blocks[len(qimgs):len(qimgs)] = q_obs_blocks                       # the user's own material first (pictures, then the observations of the attachment), then the sources
            for oid in [i for i in man.order if i.startswith("qobs:")]:
                man.mark(oid, "delivered", "final_reader", "model-derived observation of the user's attachment, labelled as such in the prompt", form="observation_text")
        page_imgs: List[Dict[str, Any]] = []
        ppaths: List[str] = []
        if page_cands:
            page_tmp = tempfile.mkdtemp(prefix="omni_pages_")
            page_imgs, ppaths = self._page_images(page_cands, query, man, blocks, missing, delivered_text, source_text, page_tmp, qimgs, trace, reader_contract_context=reader_contract_context)
        if obs_render or frames_pending:
            tmp_media = tempfile.mkdtemp(prefix="omni_frames_")
            it0, eid0, obs0 = lecture_for_blocks
            lec_blocks, media_paths, payload_record = self._lecture_blocks(query, man, eid0, it0, obs_render, frames_pending, blocks, missing, delivered_text, source_text, tmp_media, media_word, lead_images=list(qimgs) + page_imgs, reader_contract_context=reader_contract_context)
            blocks.extend(lec_blocks)
            trace["payload"] = payload_record
        n_frames = len(media_paths)
        if qpaths or ppaths:
            media_paths = qpaths + ppaths + media_paths
            if payload_record is None:
                payload_record = {"frames_delivered": 0, "image_ids_in_order": [qi["id"] for qi in qimgs] + [pi["id"] for pi in page_imgs], "fits": True,
                                  "note": "only the requester's own pictures and retrieved page images" if page_imgs else "only the requester's own pictures"}
                trace["payload"] = payload_record
        # ---- reader stage 2: the answer ------------------------------------------------------------
        answer, final = None, None
        trace["reader_input_status"] = "not_dispatched"
        mixed = None
        unmatched: List[str] = []
        direct_allowed = bool(
            cfg.native_direct_enabled and native_direct_contract and native_direct_contract.get("valid")
        )
        if direct_allowed:
            answer = reader_contract.render_for_grounding(
                native_direct_contract,
                {reader_contract_context["native_answer_evidence_id"]: {"origin": man.entries[reader_contract_context["native_answer_evidence_id"]].origin}},
            )
            final = {
                "status": "native_direct",
                "raw_text": json.dumps(native_direct_contract, separators=(",", ":")),
                "text": answer,
                "structured_contract": native_direct_contract,
                "latency_ms": 0.0,
                "model": None,
            }
            direct_eid = reader_contract_context["native_answer_evidence_id"]
            man.mark(direct_eid, "delivered", "final_reader", "native-direct answer assembled from the authorized native observation; no Qwen reader call", form="native_direct_answer", native_direct=True)
            trace["reader_input_status"] = "native_direct"
            trace["reader_calls"].append({"stage": "final_reader", "made": False, "status": "skipped", "reason": "native_direct", "latency_ms": 0.0,
                                          "native_direct": True, "evidence_ids": [direct_eid]})
            trace["native_direct"].update({"released_to_grounding": True, "reader_calls": 0})
        elif not blocks:
            trace["reader_input_status"] = "no_evidence"
            trace["reader_calls"].append({"stage": "final_reader", "made": False, "reason": "no deliverable evidence"})
        else:
            unread = [e for e, en in man.entries.items() if (en.notes or {}).get("media_read") is False and "delivered" in [s["state"] for s in en.states if s["stage"] == "final_reader"]]
            text_q = bundle.effective_text if bundle is not None else query
            unmatched: List[str] = []
            if sel_by_channel.get(AV) and text_q and not question_synthesized:
                cov = relevance.coverage(text_q, [t for i, t in delivered_text.items() if i in man.entries and man.entries[i].channel != "query"])
                trace["question_term_coverage"] = cov
                unmatched = cov["missing"] if (len(cov["terms"]) >= relevance.MIN_TERMS and cov["missing"]) else []
            mixed = self._mixed_query(comps, man, key_to_id, fusion)
            disagree = self._disagreement(av_detail, man, key_to_id, fusion)
            silent = [e for e, en in man.entries.items() if (en.notes or {}).get("heard_nothing_lines") and "delivered" in [st["state"] for st in en.states if st["stage"] == "final_reader"]]
            measured = {e: man.entries[e].notes["nothing_despite_measured_sound"] for e in silent if man.entries[e].notes.get("nothing_despite_measured_sound")}
            has_timestamped_window_obs = any(r.get("o", {}).get("link") == "timestamped_input_window" for r in obs_render)
            prompt = self._final_prompt(query, blocks, missing, with_frames=bool(qpaths) or n_frames > 0, page_images=bool(ppaths), media=media_word, unread=unread, user_images=bool(qpaths), unmatched=unmatched, mixed=mixed, silent=silent, query_obs=bool(q_obs_blocks), measured=measured, disagree=disagree, reader_contract_context=reader_contract_context,
                                        timestamped_audio_windows=has_timestamped_window_obs)
            context_estimate = self._reader_context_estimate(prompt, media_paths, cfg)
            trace["reader_context"] = context_estimate
            if not context_estimate["fits"]:
                trace["reader_input_status"] = "not_dispatched_context_overflow"
                man.retract_stage_deliveries("final_reader", "prepared but not sent: final reader context overflow")
                final = {"status": "failed", "error": {"code": "READER_CONTEXT_OVERFLOW",
                                                           "message": (f"estimated reader input {context_estimate['total_tokens_est']} tokens exceeds "
                                                                       f"the configured {context_estimate['available_tokens']}-token prompt budget; the final reader was not called")},
                         "latency_ms": 0.0}
                trace["limits"].append("final reader: input exceeded the configured context budget; no downstream call was made")
            else:
                try:
                    budget.spend("final_reader")
                except BudgetExhausted as exc:
                    trace["reader_input_status"] = "not_dispatched_budget"
                    man.retract_stage_deliveries("final_reader", "prepared but not sent: final reader budget refused")
                    final = {"status": "failed", "error": {"code": "READER_BUDGET", "message": str(exc)}}
                else:
                    if execution is not None:
                        execution.stop("final_reader", minimum_seconds=1.0)
                    left = self._remaining(t_start, deadline_s) - 1.0
                    if left < 3.0:
                        trace["reader_input_status"] = "not_dispatched_deadline"
                        man.retract_stage_deliveries("final_reader", "prepared but not sent: deadline before final reader dispatch")
                        final = {"status": "timeout", "error": {"code": "DEADLINE_BEFORE_FINAL_READER", "message": f"{left:.1f}s of the deadline left; the final reader was not called"}}
                        budget.spent.remove("final_reader")
                    else:
                        trace["reader_input_status"] = "dispatched"
                        t1 = time.perf_counter()
                        st, val = call_with_timeout(lambda: self.reader.read(prompt, media_paths or None), min(cfg.reader_timeout_s, left), execution, "final_reader")
                        if st == "cancelled":
                            man.retract_stage_deliveries("final_reader", "dispatch started but was locally cancelled; remote cancellation is unconfirmed")
                            raise ExecutionStopped("cancelled_locally", "final_reader", "request cancelled during final reader dispatch")
                        ms = round((time.perf_counter() - t1) * 1000.0, 1)
                        if st == "ok":
                            raw_text = (val.get("text") or "").strip()
                            image_ids = list((payload_record or {}).get("image_ids_in_order") or [])
                            cleaned, dangling = cit.strip_dangling(raw_text)                       # a citation cut off by the output limit is reported and removed; the raw text is kept
                            expanded, image_refs = cit.expand_image_refs(cleaned, image_ids)       # [images 1-4] -> the full ids, nothing shortened in the answer
                            final = {"status": "ok", "raw_text": raw_text, "text": expand_citation_ranges(expanded, set(delivered_text)), "model": val.get("model"), "finish_reason": val.get("finish_reason"), "latency_ms": ms,
                                     "answer_truncated": bool(dangling) or val.get("finish_reason") == "length", "dangling_citation": dangling, "image_refs_expanded": [r.to_dict() for r in image_refs],
                                     "accounting": {k: val.get(k) for k in ("prompt_tokens", "completion_tokens", "max_tokens", "system_fingerprint", "reader_flags", "thinking", "deployment") if k in val}, "reasoning_chars": len(val.get("reasoning_content") or "") + len(val.get("reasoning_removed") or "")}
                            answer = final["text"]
                            if reader_contract_context:
                                parsed_contract = reader_contract.parse_reader_contract(
                                    raw_text, reader_contract_context["task_type"], delivered_text.keys()
                                )
                                native_consistency = native_direct.validate_reader_consistency(
                                    reader_contract_context["task_type"], native_question_result, parsed_contract
                                )
                                parsed_contract["native_consistency"] = native_consistency
                                if parsed_contract.get("valid") and not native_consistency.get("consistent"):
                                    parsed_contract = {
                                        **parsed_contract,
                                        "valid": False,
                                        "parse_state": "invalid",
                                        "status": "invalid",
                                        "reason_code": native_consistency["reason_code"],
                                    }
                                final["structured_contract"] = parsed_contract
                                if parsed_contract["valid"]:
                                    answer = reader_contract.render_for_grounding(
                                        parsed_contract,
                                        {i: {"origin": man.entries[i].origin} for i in delivered_text if i in man.entries},
                                    )
                                else:
                                    answer = reader_contract.SAFE_ABSTENTION_TEXT
                                if cfg.native_guided_fallback_enabled:
                                    native_trace = trace.get("native_direct") or {}
                                    native_candidate = native_trace.get("candidate")
                                    native_source_binding_valid = native_trace.get("source_binding_valid") is True
                                    decision = native_direct.choose_guided_fallback(
                                        parsed_contract,
                                        native_candidate,
                                        enabled=True,
                                        task_type=reader_contract_context["task_type"],
                                        native_source_binding_valid=native_source_binding_valid,
                                        reader_status=final.get("status"),
                                        finish_reason=final.get("finish_reason"),
                                        answer_truncated=bool(final.get("answer_truncated")),
                                    )
                                    trace["native_guided_routing"] = {
                                        "enabled": True,
                                        "guided_contract_status": parsed_contract.get("status"),
                                        "guided_contract_valid": parsed_contract.get("valid") is True,
                                        "guided_contract_reason": parsed_contract.get("reason_code"),
                                        "native_candidate_valid": bool(native_candidate and native_candidate.get("valid") is True),
                                        "native_candidate_reason": (native_candidate or {}).get("reason_code"),
                                        "native_source_binding_valid": native_source_binding_valid,
                                        **decision,
                                    }
                                    if decision.get("selected_route") == "native_direct_fallback":
                                        answer_eid = reader_contract_context["native_answer_evidence_id"]
                                        answer = reader_contract.render_for_grounding(
                                            native_candidate,
                                            {answer_eid: {"origin": man.entries[answer_eid].origin}},
                                        )
                                        final = {
                                            **final,
                                            "raw_text": json.dumps(native_candidate, separators=(",", ":")),
                                            "text": answer,
                                            "structured_contract": native_candidate,
                                            "native_guided_fallback": True,
                                            "selected_answer_source": "native_direct_fallback",
                                        }
                                        trace["native_guided_routing"]["native_answer_evidence_id"] = answer_eid
                                        native_trace["fallback_selected"] = True
                                        native_trace["released_to_grounding"] = True
                        elif st == "timeout":
                            final = {"status": "timeout", "error": {"code": "FINAL_READER_TIMEOUT", "message": "abandoned, not cancelled"}, "latency_ms": ms}
                            trace["limits"].append("final reader: abandoned after the timeout; the call may still complete upstream")
                        else:
                            final = {"status": "failed", "error": {"code": type(val).__name__, "message": str(val)[:300]}, "latency_ms": ms}
            trace["reader_calls"].append({"stage": "final_reader", "made": "final_reader" in budget.spent, "status": final["status"], "model": final.get("model"), "latency_ms": final.get("latency_ms"),
                                          "finish_reason": final.get("finish_reason"), "prompt_tokens": (final.get("accounting") or {}).get("prompt_tokens"), "completion_tokens": (final.get("accounting") or {}).get("completion_tokens"), "accounting": final.get("accounting"), "reasoning_chars": final.get("reasoning_chars"), "answer_truncated": final.get("answer_truncated"), "dangling_citation": final.get("dangling_citation"), "image_refs_expanded": final.get("image_refs_expanded"), "prompt_chars": len(prompt), "error": final.get("error"), "raw_text": final.get("raw_text"), "images": len(media_paths), "payload": payload_record})
            if tmp_media:
                shutil.rmtree(tmp_media, ignore_errors=True)
            if ppaths:
                shutil.rmtree(Path(ppaths[0]).parent, ignore_errors=True)
        trace["stages_ms"]["read"] = round((time.perf_counter() - t_start) * 1000.0 - trace["stages_ms"]["retrieve"] - trace["stages_ms"]["fuse"], 1)

        if (cfg.native_guided_fallback_enabled and reader_contract_context
                and not trace.get("native_guided_routing")):
            native_candidate = (trace.get("native_direct") or {}).get("candidate")
            native_source_binding_valid = (trace.get("native_direct") or {}).get("source_binding_valid") is True
            decision = native_direct.choose_guided_fallback(
                None,
                native_candidate,
                enabled=True,
                task_type=reader_contract_context["task_type"],
                native_source_binding_valid=native_source_binding_valid,
                reader_status=(final or {}).get("status"),
                finish_reason=(final or {}).get("finish_reason"),
                answer_truncated=bool((final or {}).get("answer_truncated")),
            )
            trace["native_guided_routing"] = {
                "enabled": True,
                "guided_contract_status": None,
                "guided_contract_valid": False,
                "guided_contract_reason": "guided_generation_unresolved",
                "native_candidate_valid": bool(native_candidate and native_candidate.get("valid") is True),
                "native_candidate_reason": (native_candidate or {}).get("reason_code"),
                "native_source_binding_valid": native_source_binding_valid,
                **decision,
            }

        # ---- ground the answer -----------------------------------------------------------------------
        answer_raw = ((final or {}).get("raw_text") if reader_contract_context and final else answer)
        grounding = None
        claim_status = None
        if answer:
            delivered_map = {i: {"text": t, "channel": man.entries[i].channel, "origin": man.entries[i].origin, "kind": (man.entries[i].notes or {}).get("kind"), "t0": man.entries[i].locator.get("t0"), "t1": man.entries[i].locator.get("t1"),
                                                  "time_source": (man.entries[i].notes or {}).get("time_source"), "media_read": (man.entries[i].notes or {}).get("media_read"),
                                                  "heard_nothing": (man.entries[i].notes or {}).get("heard_nothing_lines"), "nothing_despite_measured_sound": (man.entries[i].notes or {}).get("nothing_despite_measured_sound")} for i, t in delivered_text.items() if i in man.entries}
            grounding = ground_answer(answer, query, delivered_map, derived=cfg.guard_derived_figures, typed_attribution=cfg.guard_typed_attribution)
            answer = grounding["kept_answer"]                  # sentences the delivered evidence cannot back are withheld; the reader's raw answer stays in `answer_raw`
            reference = {oid: {"text": r["o"]["text"], "origin": "model_derived", "kind": r["o"].get("kind")} for r in obs_render for oid in [r["oid"]] if oid not in delivered_map}          # readings produced but not delivered (a picture note replaced by the frames): conflict detection only
            producers = {i: e.producer for i, e in man.entries.items() if e.producer}
            claim_status = claims_mod.assess(grounding, delivered_map, reference, producers)
            positive_statuses = (claims_mod.TEXT_ATTRIBUTED, claims_mod.MODEL_OBSERVATION, claims_mod.VISUAL_UNVERIFIED, claims_mod.CONFLICTING, claims_mod.CONTRADICTED)
            has_explicit_abstention = any(row.get("kept") and "is_an_abstention" in (row.get("flags") or []) for row in claim_status.get("claims", []))
            if claim_status.get("claims") and not has_explicit_abstention and not any(row.get("kept") and row.get("status") in positive_statuses for row in claim_status["claims"]):
                # A reader response with no usable citation/support must not
                # survive as the public answer merely because lexical overlap
                # let an ``uncited_overlap`` diagnostic row remain inspectable.
                # Keep the raw answer and claim rows for audit; the user-facing
                # answer is the explicit unsupported-evidence response.
                answer = UNAVAILABLE_TEXT
        abstains = False                                            # M5-C: the kept answer is a decline (it says the evidence does not support the request) and asserts nothing else
        if claim_status and claim_status["claims"]:
            kept_rows = [c for c in claim_status["claims"] if c["kept"]]
            positive = [c for c in kept_rows if c["status"] in (claims_mod.TEXT_ATTRIBUTED, claims_mod.MODEL_OBSERVATION, claims_mod.VISUAL_UNVERIFIED, claims_mod.CONFLICTING, claims_mod.CONTRADICTED)]
            lead_declines = bool(kept_rows) and "is_an_abstention" in kept_rows[0]["flags"]           # M5-D: an answer that OPENS by declining the requested claim is a decline, even if it then describes a retrieved distractor
            abstains = bool(kept_rows) and ((not positive and any("is_an_abstention" in c["flags"] for c in kept_rows)) or lead_declines)
        mixed = self._mixed_query(comps, man, key_to_id, fusion)
        disagree = self._disagreement(av_detail, man, key_to_id, fusion)
        answer_notes: List[Dict[str, Any]] = []
        if answer and answer != UNAVAILABLE_TEXT:
            if disagree and not abstains:
                answer_notes.append({"kind": "retrieval_spaces_disagree", "text": "The searched spaces ranked different recordings first (" + "; ".join(f"{sp} -> {v.get('title') or v['asset']} [{v['status'].replace('_', ' ')}]" for row in disagree["inputs"].values() for sp, v in sorted(row["spaces"].items())) +
                                                                                    "); which one matches the request was not established" + ("" if disagree["complete"] else ", and not every one of them was read by a model") + "."})
            if len(unmatched) >= 2 and not abstains and not q_obs_blocks:
                answer_notes.append({"kind": "question_terms_no_literal_match", "terms": list(unmatched), "text": "No literal match in the evidence for: " + ", ".join(unmatched) + " (word match only: this does not show that the idea is absent)."})
            if mixed and mixed["relation"] == "different_recordings":
                answer_notes.append({"kind": "mixed_query_different_recordings", "text": "The parts of this request matched different recordings (" + "; ".join(f"{k}: {v.get('title') or v['top_asset']} - {v['status'].replace('_', ' ')}" for k, v in sorted(mixed["components"].items())) +
                                                                                           "). They may be complementary; whether they are consistent was not established."})
            if answer_notes:
                answer = answer + "\n" + "\n".join(n["text"] for n in answer_notes)
        cites = self._citations(answer, man, delivered_text)
        support = citation_support(re.sub(r"\[t=[^\]]*\]", "", answer or ""), delivered_text, source_text, list(delivered_text), {c["id"]: c["valid"] for c in cites["items"]}) if answer else None
        coverage = self._coverage(man, planned, missing)
        outcome, reasons = self._classify(answer, final, cites, planned, results, missing, coverage, abstains)
        loose = [w["sentence"] for w in (grounding or {}).get("withheld", [])]
        if loose:
            reasons.append(f"{len(loose)} answer sentence(s) withheld by the grounding guard ({', '.join(sorted({w['status'] for w in grounding['withheld']}))}): {loose[:2]}")
        trace["stages_ms"]["total"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        man_d = man.to_dict()
        qtrace = None
        if bundle is not None:
            qtrace = bundle.trace() | {"handling_per_channel": handling, "question_synthesized": question_synthesized, "effective_question": query,
                                       "unused_inputs": sorted({k for h in handling.values() for k, v in h.items() if v != "used"} - {k for h in handling.values() for k, v in h.items() if v == "used"})}
        agreement = (results.get(AV).detail.get("agreement") if results.get(AV) is not None and results[AV].detail else None)
        if agreement and agreement.get("disjoint"):
            reasons.append("the parts of the query (e.g. its text and its attachment) retrieved DIFFERENT assets: " + "; ".join(f"{k}: {v}" for k, v in agreement["top3_assets"].items()))
        outcome_code = self._outcome_code(outcome, results, planned, missing, final, coverage, sup_a, abstains)
        if disagree and not disagree["complete"] and outcome_code == "ANSWERED":
            outcome_code = "ANSWERED_ALTERNATIVE_EVIDENCE_NOT_READ"          # M5-E: complete as far as it goes, but an alternative the retrieval spaces disagreed about was only delivered as text
            reasons.append("incomplete evidence coverage: the retrieval spaces disagreed and " + ", ".join(disagree["unread_recordings"]) + " was not read by a model (observer budget)")
        abstention = None
        if outcome == ABSTAINED and outcome_code == "ABSTAINED_NO_SUPPORT":
            abstention = {"code": outcome_code, "message": "the retrieved recordings were not found to contain what the request asks for" + (": " + sup_a["reason"] if (sup_a and sup_a.get("acted_on")) else
                                                                                                                                    "; the answer states that the evidence does not support it"), "assessment": sup_a, "calibrated": False}
        if execution is not None:
            state = execution.snapshot()
            if state["cancelled"]:
                terminal_status = "deadline_exceeded" if state["cancellation_source"] == "deadline" else "cancelled_locally"
            elif final is not None and (final.get("status") == "timeout" or (final.get("error") or {}).get("code") in {"READER_TIMEOUT", "DEADLINE_BEFORE_FINAL_READER"}):
                terminal_status = "downstream_timeout"
            elif outcome == ANSWERED:
                terminal_status = "answered"
            else:
                terminal_status = "completed_degraded"
            execution.terminal(terminal_status)
        windows = {m["entry_id"]: {"considered": [w for c in (results[AV].candidates if results.get(AV) else []) if c.extra.get("segment_id") == m["entry_id"] for w in c.extra.get("windows", [])],
                                   "read_by_the_observer": (next((c.get("clip") or {} for c in trace["reader_calls"] if c.get("stage") == "observer"), {}) or {}).get("segments")}
                   for m in self._media_reading(man) if m["status"] == "read"}
        reader_plan = {"observer": ({"segment": next((m["entry_id"] for m in self._media_reading(man)), None), "mode": ((obs_call_mode(trace)) or None), "model_calls": [c for c in budget.spent if c == "observer"]} if any(c["stage"] == "observer" for c in trace["reader_calls"]) else None),
                       "final_reader": {"called": "final_reader" in budget.spent, "text_blocks": sum(1 for b in blocks if not b.startswith(("FRAME [", "QUERY IMAGE ["))), "images": len(media_paths), "query_images": len(qpaths), "native_direct": direct_allowed,
                                         "native_guided_fallback": (trace.get("native_guided_routing") or {}).get("selected_route") == "native_direct_fallback"},
                       "query_attachments": q_reading or None,
                       "limits": {"max_reader_calls": budget.max_calls, "observer_clip_s": 36, "keyframes": 6, "query_reader_images": 2, "query_observer_calls": cfg.max_query_observer_calls if q_native else 0},
                       "reasons": ["native audio/video evidence selected: observed once by its channel's observer" if any(c["stage"] == "observer" for c in trace["reader_calls"]) else "no native audio/video evidence needed an observer",
                                   "the requester's own pictures are shown to the final reader beside the evidence" if qpaths else "no query picture was shown to the final reader"]}
        # Structural modality coverage is safe to record; it is not a semantic
        # relevance or answer-sufficiency judgment. A native observer result
        # remains model-derived, while original text/frame delivery remains
        # source evidence.
        covered_modalities = set()
        for entry in man.entries.values():
            if not any(s.get("state") == "delivered" and s.get("stage") == "final_reader" for s in entry.states):
                continue
            if entry.text_shadow_kind or entry.native_modality in ("TEXT", "text", "document_page", "document_passage"):
                covered_modalities.add("text")
            if entry.native_modality == "video_frame" or (entry.notes or {}).get("kind") == "seen":
                covered_modalities.add("video")
            if (entry.notes or {}).get("kind") == "heard":
                covered_modalities.add("audio")
        for call in trace["reader_calls"]:
            if call.get("stage") not in ("observer", "query_observer") or call.get("status") != "ok":
                continue
            mode = str((call.get("clip") or {}).get("mode") or "")
            if mode in ("audio_only", "joint_av"):
                covered_modalities.add("audio")
            if mode in ("frames_only", "joint_av"):
                covered_modalities.add("video")
        final_stage_ids = [i for i in man.order if any(s.get("stage") == "final_reader" for s in man.entries[i].states)]
        final_delivered_ids = man.final_reader_ids()
        final_omitted_ids = [i for i in final_stage_ids if i not in set(final_delivered_ids) and any(s.get("state") == "omitted" and s.get("stage") == "final_reader" for s in man.entries[i].states)]
        final_truncated_ids = [i for i in final_delivered_ids if any(s.get("state") == "delivered" and s.get("stage") == "final_reader" and s.get("delivered_chars", 0) < s.get("source_chars", 0) for s in man.entries[i].states)]
        evidence_types = [{"entry_id": i, "channel": man.entries[i].channel, "origin": man.entries[i].origin,
                           "forms": sorted({s.get("form") or s.get("planned_form") for s in man.entries[i].states if s.get("stage") == "final_reader" and (s.get("form") or s.get("planned_form"))})}
                          for i in final_stage_ids]
        # Privacy-aware live funnel summary.  It records stage presence, counts,
        # statuses and opaque evidence IDs, but never duplicates source text,
        # user media or the raw/guarded answer content.
        evidence_funnel = {
            "schema": "omni.evidence_funnel_trace/v1",
            "retrieval": {
                "channels": {
                    ch: {"status": r.status, "candidate_count": len(r.candidates),
                         "candidate_ids": [str(c.candidate_id) for c in r.candidates]}
                    for ch, r in results.items()
                },
                "planned_channels": list(planned),
            },
            "selection": {
                "selected_entry_ids": [key_to_id[i.key] for i in fusion.selected],
                "omitted_entry_ids": [key_to_id[i.key] for i in fusion.items if i.key not in selected_keys],
            },
            "native_observation": {
                "calls": [{"stage": c.get("stage"), "made": c.get("made"), "status": c.get("status"),
                           "observations": c.get("observations"), "error_code": (c.get("error") or {}).get("code") if isinstance(c.get("error"), dict) else None}
                          for c in trace["reader_calls"] if c.get("stage") == "observer"],
                "model_derived_entry_count": sum(1 for e in man.entries.values() if e.origin == "model_derived"),
                "policy": trace.get("native_policy"),
            },
            "reader_input": {
                "packing_status": trace.get("reader_input_status"),
                "prepared_entry_ids": final_stage_ids,
                "delivered_entry_ids": final_delivered_ids,
                "omitted_entry_ids": final_omitted_ids,
                "truncated_entry_ids": final_truncated_ids,
                "evidence_types": evidence_types,
                "text_block_count": sum(1 for b in blocks if not b.startswith(("FRAME [", "QUERY IMAGE ["))),
                "media_count": len(media_paths),
                "context_estimate": trace.get("reader_context"),
                "missing_channels": sorted(missing),
            },
            "raw_answer": {"present": bool(answer_raw), "chars": len(answer_raw or ""),
                           "reader_status": next((c.get("status") for c in reversed(trace["reader_calls"]) if c.get("stage") == "final_reader"), None)},
            "guarded_answer": {"present": bool(answer), "chars": len(answer or ""), "outcome_code": outcome_code,
                               "withheld_count": len((grounding or {}).get("withheld", [])),
                               "withheld_statuses": sorted({w.get("status") for w in (grounding or {}).get("withheld", []) if w.get("status")}),
                               "unsupported_claim_count": len(loose), "invalid_citation_count": len(cites.get("invalid_ids", []))},
        }
        if trace.get("source_binding") is not None:
            evidence_funnel["source_binding"] = trace["source_binding"]
        evidence_funnel["evidence_diagnostic"] = evidence_diagnostics.diagnose(
            entries=[e.to_dict() for e in man.entries.values()],
            selected_ids=[key_to_id[i.key] for i in fusion.selected],
            delivered_ids=man.final_reader_ids(),
            required_modality_coverage=(trace.get("native_policy") or {}).get("required_modality_coverage"),
            covered_modalities=sorted(covered_modalities),
            channel_coverage=coverage,
            missing_channels=missing,
            outcome_code=outcome_code,
            native_policy_sufficiency=(trace.get("native_policy") or {}).get("evidence_sufficiency"),
            question_available=bool(query),
        )
        evidence_levels = {i: claims_mod.evidence_level(d) for i, d in (delivered_map if answer else {}).items()}
        actual_final_ids = set(man.final_reader_ids())
        return {"schema": SCHEMA, "outcome": outcome, "outcome_code": outcome_code, "abstention": abstention, "evidence_levels": evidence_levels, "retrieval_disagreement": disagree,
                "delivered_evidence": {i: {"channel": man.entries[i].channel, "origin": man.entries[i].origin, "forms": [st.get("form") for st in man.entries[i].states if st["state"] == "delivered" and st["stage"] == "final_reader"], "text": t}
                                       for i, t in delivered_text.items() if i in actual_final_ids},          # M6: exactly the text each delivered item carried into the reader's prompt (a reviewer needs it; images are listed by their forms)
                "support_assessment": sup_a, "mixed_query": mixed, "query_attachment_reading": q_reading or None, "answer_notes": answer_notes, "temporal_windows": windows,
                "question_term_coverage": trace.get("question_term_coverage"), "query": qtrace, "reader_plan": reader_plan, "outcome_reasons": reasons, "answer": answer, "answer_raw": answer_raw, "grounding": grounding, "claim_status": claim_status, "answer_with_claim_status": claims_mod.annotate(answer, claim_status) if (claim_status and answer) else answer, "citations": cites, "citation_support": support, "plan": plan, "channels": man.channels,
                "missing_channels": missing, "coverage": coverage, "unsupported_claims": loose, "unverified_claims": (grounding or {}).get("unverified", []), "fusion": trace["fusion"], "evidence_funnel": evidence_funnel, "manifest": man_d, "reader_budget": {"max_calls": budget.max_calls, "made": list(budget.spent), "per_stage": budget.per_stage},
                "deadline": {"budget_s": deadline_s, "elapsed_s": round(time.perf_counter() - t_start, 3), "propagation": {
                    "document": "custom_deadline_seconds to the live controller", "lecture": "local retrieval (no upstream deadline); the embedding call has the lecture service's provider timeout",
                    "observer": "thread timeout; the AV transport has the lecture service's own timeout", "final_reader": "thread timeout against the remaining request deadline"},
                    "cancellation": "best effort only: an upstream request already sent is not cancelled; a timed-out call is abandoned and its budget stays counted"},
                "source_binding": trace.get("source_binding"), "clip_plans": trace.get("clip_plans", {}), "native_slot": trace.get("native_slot"), "observer_preflight": trace.get("observer_preflight"), "native_policy": trace.get("native_policy"), "native_direct": trace.get("native_direct"), "reader_contract": {"context": trace.get("reader_contract"), "result": (final or {}).get("structured_contract")}, "degraded": trace["degraded"], "limits": trace["limits"], "stages_ms": trace["stages_ms"], "reader_calls": trace["reader_calls"], "merged_duplicates": trace.get("merged_duplicates", []),
                "native_guided_routing": trace.get("native_guided_routing"),
                "delivered_to_final_reader": man.final_reader_ids(), "media_reading": self._media_reading(man), "answer_truncated": bool((final or {}).get("answer_truncated"))}

    # -- pieces ---------------------------------------------------------------------------------
    @staticmethod
    def _register(man: Manifest, cand: Any, fused_rank: int) -> None:
        eid = cand.candidate_id
        if eid in man.entries:                                        # ids are unique per backend; across backends the channel disambiguates
            cand.evidence.candidate_id = f"{cand.channel}:{eid}"
        man.add_candidate(cand, fused_rank)

    @staticmethod
    def _span(t0: Optional[float], t1: Optional[float]) -> str:
        clock = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
        if t0 is None:
            return "an unknown time"
        return clock(t0) if t1 is None or int(t1) == int(t0) else f"{clock(t0)}-{clock(t1)}"

    @staticmethod
    def _reader_context_estimate(prompt: str, media_paths: Sequence[str], cfg: MultiConfig) -> Dict[str, Any]:
        """Check the final reader budget before dispatch using aggregate counts only.

        The page/frame packers fit their own payloads, but independently
        prepared text and media can still exceed the final context together.
        A provider may truncate that request without preserving which evidence
        was lost, so the application fails closed at this boundary.
        """
        from src.lectures.packer import fit_size, image_tokens as image_token_cost

        text_tokens, tokenizer = _reader_text_tokens(prompt, cfg)
        media_tokens = 0
        unreadable_media = 0
        if media_paths:
            try:
                import cv2
            except Exception:
                cv2 = None
            for path in media_paths:
                image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if cv2 is not None else None
                if image is None:
                    unreadable_media += 1
                    continue
                h, w = image.shape[:2]
                sw, sh = fit_size(int(w), int(h), 1.0)
                media_tokens += image_token_cost(sw, sh)
        available = cfg.context_tokens - cfg.final_max_tokens - cfg.safety_tokens
        total = text_tokens + media_tokens
        return {"estimator_version": READER_CONTEXT_ESTIMATOR_VERSION,
                "text_tokens_est": text_tokens, "media_tokens_est": media_tokens, "total_tokens_est": total,
                "available_tokens": available, "configured_context_tokens": cfg.context_tokens,
                "reserved_output_tokens": cfg.final_max_tokens, "safety_tokens": cfg.safety_tokens,
                "chars_per_token_fallback": cfg.chars_per_token, "prompt_chars": len(prompt),
                "tokenizer": tokenizer,
                "media_count": len(media_paths),
                "media_accounting": "heuristic image patch estimate; deployed vision processor and remote chat serialization are not available in-process",
                "media_unreadable": unreadable_media, "fits": total <= available}

    @staticmethod
    def _why_missing(r: Optional[ChannelResult], selected: Optional[List[Any]]) -> str:
        if r is None:
            return "channel was not run"
        if r.status == OK:
            return "retrieved candidates were not selected"
        return f"{r.status}: {(r.error or {}).get('message') or '; '.join(r.notes) or 'no evidence'}"

    def _observe(self, it: Any, eid: str, man: Manifest, query: str, budget: ReaderBudget, t_start: float, deadline_s: float, trace: Dict[str, Any], execution: Optional[ExecutionContext] = None) -> Optional[ObserverResult]:
        left = self._remaining(t_start, deadline_s) - self.cfg.reserve_s - 8.0           # keep time for the final reader
        if left < 5.0:
            r = ObserverResult("timeout", error={"code": "DEADLINE_BEFORE_OBSERVER", "message": f"{left:.1f}s of the deadline available for the observer; it was not called"})
            trace["reader_calls"].append({"stage": "observer", "made": False, "status": r.status, "error": r.error})
            return r
        try:
            budget.spend("observer")
        except BudgetExhausted as exc:
            return ObserverResult("failed", error={"code": "READER_BUDGET", "message": str(exc)})
        ob = self._observer_for(it)
        if execution is not None:
            execution.stop("observer")
        st, val = call_with_timeout(lambda: ob.observe(it.candidate, query, min(self.cfg.observer_timeout_s, left)), min(self.cfg.observer_timeout_s, left), execution, "observer")
        if st == "cancelled":
            raise ExecutionStopped("cancelled_locally", "observer", "request cancelled during native observation")
        if st == "timeout":
            r = ObserverResult("timeout", error={"code": "OBSERVER_TIMEOUT", "message": "abandoned, not cancelled"})
            trace["limits"].append("observer: abandoned after the timeout; the MiniCPM-o request may still complete upstream")
        elif st == "error":
            r = ObserverResult("failed", error={"code": type(val).__name__, "message": str(val)[:300]})
        else:
            r = val
        if (r.status in ("unavailable", "blocked") or (r.status == "ok" and r.model_calls == 0)) and "observer" in budget.spent:
            budget.spent.remove("observer")                          # refused before any model request, or no model request was needed (frames-only video): nothing was sent, nothing is charged
        trace["reader_calls"].append({"stage": "observer", "made": "observer" in budget.spent, "status": r.status, "model": r.model, "latency_ms": round(r.latency_ms, 1), "observations": len(r.observations),
                                      "clip": r.clip, "error": r.error, "raw_text": r.raw_text, "clip_plan": r.plan, "prompt_mode": r.prompt_mode, "question_result": r.question_result, "ablation": r.ablation,
                                      "observations_detail": r.observations})
        if r.status == "ok":
            man.mark(eid, "delivered", "observer", ("native audio-video clip (frames + audio) sent to the observer" if (r.clip or {}).get("mode", "joint_av") == "joint_av" else f"native {(r.clip or {}).get('mode')} media processed by the observer"), form="native_av_clip", clip=r.clip, delivered_manifest=r.delivered)
        elif r.status in ("timeout", "failed"):                      # a failed or abandoned call may or may not have reached the model: it is not recorded as delivered
            man.mark(eid, "omitted", "observer", f"observer call {r.status}: whether the clip reached the model is unconfirmed, so it is not recorded as delivered", unconfirmed_send=True)
        return r

    @staticmethod
    def _outcome_code(outcome: str, results: Dict[str, ChannelResult], planned: List[str], missing: Dict[str, str], final: Optional[Dict[str, Any]], coverage: Dict[str, str],
                      support: Optional[Dict[str, Any]] = None, abstains: bool = False) -> str:
        """A typed, stable reason for the outcome (M5-B).  Nothing here is a similarity threshold: it names what happened."""
        if outcome == ABSTAINED and (abstains or (support and support.get("acted_on"))):
            return "ABSTAINED_NO_SUPPORT"                      # M5-C: retrieval returned something, but the request was judged unsupported (before any reader) or the answer itself declined
        if outcome == ANSWERED:
            return "ANSWERED"
        if outcome == ANSWERED_PARTIAL:
            if any(k.startswith("query ") for k in missing):
                return "ANSWERED_DEGRADED_ATTACHMENT_NOT_READ"            # M5-D: the user's own video/sound could not be read; the answer says so
            return "ANSWERED_DEGRADED_MEDIA_NOT_READ" if any(v == "transcript_fallback" for v in coverage.values()) else "ANSWERED_PARTIAL_CHANNELS"
        if outcome == ANSWERED_UNSUPPORTED:
            return "ANSWER_NOT_SUPPORTED_BY_DELIVERED_EVIDENCE"
        stats = [results[c].status for c in planned if c in results]
        if outcome == ABSTAINED or (outcome == FAILED and final is None):
            if stats and all(s == UNSUPPORTED for s in stats):
                return "QUERY_MODALITY_NOT_USED_BY_ANY_CHANNEL"
            if stats and all(s == DENIED for s in stats):
                return "ALL_CHANNELS_DENIED"
            if stats and all(s in (EMPTY, UNSUPPORTED) for s in stats):
                return "NO_EVIDENCE_RETRIEVED"
            if any(s in (ERROR, TIMEOUT, UNAVAILABLE) for s in stats):
                return "CHANNELS_UNAVAILABLE"
            return "EVIDENCE_NOT_DELIVERABLE"
        if final is not None and final.get("status") != "ok":
            return "READER_BUDGET_EXHAUSTED" if (final.get("error") or {}).get("code") == "READER_BUDGET" else "READER_FAILED"
        return "FAILED"

    @staticmethod
    def _mixed_query(comps: Dict[str, Any], man: Manifest, key_to_id: Dict[str, str], fusion: FusionResult) -> Optional[Dict[str, Any]]:
        """Per INPUT of a mixed request (M5-C): which recording its own lists ranked best, and what became of that recording (read natively, delivered as its own text only, not delivered).  Different top
        recordings are reported as such: they do NOT prove that the inputs contradict each other (they may be complementary), and nothing here decides which input is right."""
        if len(comps or {}) < 2:
            return None
        titles = {(i.candidate.extra or {}).get("segment_id"): (i.candidate.text_shadow or "").strip() for i in fusion.items}
        rows: Dict[str, Any] = {}
        for label, c in sorted(comps.items()):
            e = man.entries.get(c["top_segment"])
            delivered = bool(e) and any(st["state"] == "delivered" and st["stage"] == "final_reader" for st in e.states)
            read = (e.notes or {}).get("media_read") if e else None
            rows[label] = {"top_asset": c["top_asset"], "top_segment": c["top_segment"], "title": titles.get(c["top_segment"]) or None, "lists": c["lists"], "lists_voting_for_top": c["lists_voting_for_top"],
                           "status": "read_natively" if read is True else "delivered_as_text_only" if (delivered and read is False) else "delivered" if delivered else "not_delivered"}
        distinct = sorted({r["top_asset"] for r in rows.values()})
        rel = "same_recording" if len(distinct) == 1 else "different_recordings"
        return {"components": rows, "relation": rel,
                "note": ("the inputs retrieved the same recording" if rel == "same_recording" else
                         "the inputs retrieved DIFFERENT recordings; that does not show that the inputs contradict each other (they may be complementary) and no input is treated as the correct one")}

    @staticmethod
    def _disagreement(av_detail: Dict[str, Any], man: Manifest, key_to_id: Dict[str, str], fusion: FusionResult) -> Optional[Dict[str, Any]]:
        """M5-E: where the searched spaces of ONE input ranked DIFFERENT recordings first, per input and per space: the recording, its within-space cosine and margin (comparable inside one space only), and what became of
        it (read natively, delivered as its own text only, delivered, not delivered).  Neither space is declared right; the recordings are kept, not merged into one fused rank."""
        sd = (av_detail or {}).get("space_disagreement") or {}
        if not sd:
            return None
        titles = {(i.candidate.extra or {}).get("segment_id"): (i.candidate.text_shadow or "").strip() for i in fusion.items}
        inputs: Dict[str, Any] = {}
        unread: List[str] = []
        for comp, tops in sorted(sd.items()):
            spaces = {}
            for key, t in sorted(tops.items()):
                e = man.entries.get(t["segment"])
                dlv = bool(e) and any(st["state"] == "delivered" and st["stage"] == "final_reader" for st in e.states)
                read = (e.notes or {}).get("media_read") if e else None
                status = "read_natively" if read is True else "delivered_as_text_only" if (dlv and read is False) else "delivered" if dlv else "not_delivered"
                if status != "read_natively":
                    unread.append(t["segment"])
                spaces[key] = {"asset": t["asset"], "segment": t["segment"], "title": titles.get(t["segment"]) or None, "cosine_within_space": t["cosine"], "margin_within_space": t.get("margin"), "status": status}
            inputs[comp] = {"spaces": spaces}
        return {"inputs": inputs, "unread_recordings": sorted(set(unread)), "complete": not unread,
                "note": "the searched spaces ranked different recordings first; cosines are comparable only inside one space; neither space is treated as right, and the recordings not read by a model are incompletely examined"}

    @staticmethod
    def _media_reading(man: Manifest) -> List[Dict[str, Any]]:
        """Per audio/video segment that reached the reader stage: was its NATIVE media read by a model (``read``), or only text about it delivered (``not_read``), or neither (``not_delivered``)?  A title or a
        transcript is never reported as an understanding of the audio."""
        out = []
        for eid in man.order:
            e = man.entries[eid]
            if e.origin == "original" and e.native_modality in ("audio_video_segment", "video_segment", "audio_segment") and e.channel in (LECTURE, AV) and any(s["stage"] in ("observer", "final_reader") for s in e.states):
                mr = (e.notes or {}).get("media_read")
                out.append({"entry_id": eid, "channel": e.channel, "native_modality": e.native_modality, "status": "read" if mr is True else "not_read" if mr is False else "not_delivered",
                            "reason": (e.notes or {}).get("media_not_read_reason") if mr is False else None})
        return out

    @staticmethod
    def _noun(it: Any) -> str:
        return "recording segment" if it.candidate.channel == AV else "lecture moment"

    def _deliver_fallback(self, man: Manifest, eid: str, it: Any, blocks: List[str], delivered_text: Dict[str, str], source_text: Dict[str, str], query: str, why: str, missing: Dict[str, str]) -> None:
        """The audio/video could not be read natively: the item's own text goes to the final reader (lecture: its transcript; av: its original text shadows and, here only, its ASR shadow), recorded as degraded."""
        if it.candidate.channel == AV:
            if not self._deliver_av_text(man, eid, it, blocks, delivered_text, source_text, query, why, include_model=True):
                missing[AV] = f"the recording segment could not be read ({why}) and it has no text shadow"
        else:
            self._deliver_transcript(man, eid, it, blocks, delivered_text, source_text, query, why)
        man.entries[eid].notes["media_read"] = False                       # explicit: the audio/video of this segment was NOT read by any model; only text ABOUT it was delivered
        man.entries[eid].notes["media_not_read_reason"] = why

    def _deliver_av_text(self, man: Manifest, eid: str, it: Any, blocks: List[str], delivered_text: Dict[str, str], source_text: Dict[str, str], query: str, why: str, include_model: bool) -> bool:
        """Text shadows of an av segment.  ORIGINAL shadows (caption track, the asset's title, a curator's description) are quotations of somebody's words: one SOURCE TEXT block on the segment's own entry.
        MODEL-DERIVED shadows (an ASR transcript) are a machine's reading: each kind becomes its own ``model_derived`` manifest entry, labelled AUTOMATIC TRANSCRIPT, and only when ``include_model``."""
        loc, ex = it.candidate.locator, it.candidate.extra
        shadows = ex.get("shadows") or []
        orig = [x for x in shadows if x["origin"] == "original"]
        delivered = False
        span = self._span(loc.get("t0"), loc.get("t1"))
        text_o = " ".join(x["text"] for x in orig).strip()
        if text_o:
            win, start = evidence_adapter.query_window(text_o, query, self.cfg.doc_block_chars, head=0)
            kinds = sorted({x["kind"] for x in orig})
            blocks.append(f"SOURCE TEXT [{eid}] - the recording's own text ({', '.join(kinds)}) for asset {loc.get('asset_id')} at {span} (words written or spoken by the source or its curator, not a reading of the media): {win}")
            delivered_text[eid], source_text[eid] = win, text_o
            man.entries[eid].notes["kind"] = "transcript" if "caption_track" in kinds else "description"      # a title / curator description: somebody's words about what the recording shows or sounds like
            man.mark(eid, "delivered", "final_reader", f"original text shadow(s) delivered ({why}); the native audio/video was " + ("also read by the observer" if "beside" in why else "not delivered"), form="text_shadow",
                     delivered_chars=len(win), source_chars=len(text_o), shadow_kinds=kinds)
            delivered = True
        if include_model:
            for kind in sorted({x["kind"] for x in shadows if x["origin"] != "original"}):
                grp = [x for x in shadows if x["kind"] == kind]
                text = " ".join(x["text"] for x in grp).strip()
                sid = f"shadow:{eid}:{kind}"
                man.add_derived(sid, [eid], grp[0].get("producer") or "unknown model", {k: loc[k] for k in ("asset_id", "corpus") if k in loc} | {"moment_id": eid, "t0": loc.get("t0"), "t1": loc.get("t1"), "link": "shadow"}, len(text), man.entries[eid],
                                f"{kind} text shadow computed at ingestion from the asset", notes={"kind": "transcript", "shadow_kind": kind, "time_source": "shadow time (application-owned)"})
                win, _ = evidence_adapter.query_window(text, query, self.cfg.doc_block_chars, head=0)
                blocks.append(f"AUTOMATIC TRANSCRIPT [{sid}] - a machine's transcript ({grp[0].get('producer')}) of the recording's audio at {span}; it is NOT the source's own text and may contain errors: {win}")
                delivered_text[sid], source_text[sid] = win, text
                man.mark(sid, "selected", "observer", "text shadow of the segment (ingestion-time model output)")
                man.mark(sid, "delivered", "final_reader", f"model-derived text shadow delivered ({why})", form="text_shadow_model")
                man.mark(eid, "transformed", "ingestion", f"audio turned into a {kind} at ingestion time", into=[sid])
                delivered = True
        if not delivered:
            man.mark(eid, "omitted", "final_reader", f"{why}; and the segment has no text shadow to deliver")
        return delivered

    def _deliver_transcript(self, man: Manifest, eid: str, it: Any, blocks: List[str], delivered_text: Dict[str, str], source_text: Dict[str, str], query: str, why: str, native_read: bool = False) -> None:
        text = (it.candidate.text_shadow or "").strip()
        if not text:
            man.mark(eid, "omitted", "final_reader", f"{why}; and the moment has no text")
            return
        win, start = evidence_adapter.query_window(text, query, self.cfg.doc_block_chars, head=0)
        loc = it.candidate.locator
        blocks.append(f"SOURCE TEXT [{eid}] - the spoken words / notes of lecture {loc.get('lecture_id')} at {self._span(loc.get('t0'), loc.get('t1'))} (the lecture's own transcript, not a reading of the video): {win}")
        delivered_text[eid] = win
        source_text[eid] = text
        native_note = "the native audio/video was also read by the observer" if native_read else "the native audio/video was not"
        man.mark(eid, "delivered", "final_reader", f"transcript text shadow delivered ({why}); {native_note}", form="text_shadow", delivered_chars=len(win), source_chars=len(text))

    @staticmethod
    def _final_prompt(query: str, blocks: List[str], missing: Dict[str, str], with_frames: bool = False, media: str = "lecture", unread: Sequence[str] = (), user_images: bool = False,
                      unmatched: Sequence[str] = (), mixed: Optional[Dict[str, Any]] = None, silent: Sequence[str] = (), query_obs: bool = False, measured: Optional[Dict[str, List[float]]] = None,
                      disagree: Optional[Dict[str, Any]] = None, page_images: bool = False, reader_contract_context: Optional[Dict[str, Any]] = None,
                      timestamped_audio_windows: bool = False) -> str:
        gap = ""
        if page_images:
            gap += ("\n15. PAGE IMAGE items are the ORIGINAL pictures of retrieved document pages, attached to this request as numbered images (the number is in the item). Read the picture itself for anything on the page "
                    "(a value in a chart, a heading, a number in a table) and cite the PAGE IMAGE id. A page's SOURCE TEXT, when present, is only a machine's extraction of the same page and may be wrong or incomplete. If the "
                    "picture does not show the answer, say so; never guess a value.")
        if query_obs:
            gap += ("\n13. QUERY OBSERVATION items are what a model reported about the USER'S OWN attached video or sound: they are facts about the USER'S attachment, never about a retrieved source. Facts about the "
                    "attachment may come only from QUERY OBSERVATION items (and the user's pictures); facts about retrieved sources only from the other items. Keep the two apart in the answer (for example 'In your video ...' "
                    "versus 'The retrieved documentation ...'). To compare them, state each side separately first; do not say they agree or conflict unless the items show it.")
        if silent:
            gap += ("\n12. The audio observer reported hearing NOTHING in some seconds of " + ", ".join(f"[{u}]" for u in silent) + ": the model detected no sound there, which is not proof that none exists. "
                    "Do not state that a specific sound was heard unless an OBSERVATION item says so.")
            if measured:
                gap += (" The application MEASURED sound in the audio it sent for " + ", ".join(f"[{k}] (around clip second(s) {', '.join(f'{t:g}' for t in v[:4])})" for k, v in sorted(measured.items())) +
                        ", so the model's report of hearing nothing is contradicted by that measurement: never describe such a recording as silent or as containing no sound.")
        if user_images:
            gap += ("\n9. QUERY IMAGE items are pictures the USER attached to the question; they are the subject of the question, not evidence. What the user's picture shows may be stated from the picture itself "
                    "(cite its id); a retrieved source's title, description or transcript says what THAT SOURCE is, never what the user's picture is. Describe the best-matching recordings separately, as recordings, "
                    "and say so if the evidence does not match what the user's picture shows. Do not cite a QUERY IMAGE as proof of what a source contains.")
        if unmatched:
            gap += ("\n10. HINT only: these words of the question have no literal match in the evidence items: " + ", ".join(unmatched) + ". A missing word is NOT a missing idea (synonyms, and recordings whose media was not read, "
                    "are not matched): judge by meaning, and never tell the user that something is absent merely because a word is. If, by meaning, the evidence does not contain what the question asks, begin by saying so "
                    "in one sentence; then, only if useful, say what the evidence does contain, without presenting it as the answer.")
        if disagree:
            gap += ("\n14. The retrieval spaces searched for this request DISAGREE about the best recording: " + "; ".join(f"{k}: " + ", ".join(f"{sp} -> {v.get('title') or v['asset']} ({v['status'].replace('_', ' ')})" for sp, v in sorted(row['spaces'].items())) for k, row in sorted(disagree['inputs'].items())) +
                    ". Which one answers the question is NOT established. Describe each recording only from its own evidence items (a recording marked 'delivered as text only' was not heard or seen by any model: say what its title/description "
                    "says, never what it sounds or looks like), and do not present the one that was read as the better match.")
        if mixed and mixed.get("relation") == "different_recordings":
            gap += ("\n11. The parts of this request matched DIFFERENT recordings: " + "; ".join(f"the {k} part -> {v.get('title') or v['top_asset']} ({v['status'].replace('_', ' ')})" for k, v in sorted(mixed["components"].items())) +
                    ". They may be complementary rather than inconsistent. For each, say which part of the request it answers and what it contains; do not claim that the parts agree or conflict unless an evidence item says so.")
        if unread:
            gap += ("\n8. The audio/video of " + ", ".join(f"[{u}]" for u in unread) + " could NOT be read by any model. The text of such an item is only what its source says ABOUT it (a title, a description, a transcript): "
                    "do not state what the recording sounds or looks like, and say that its content was not examined.")
        if missing:
            gap += ("\n7. No evidence was available from: " + "; ".join(f"the {c} source ({why})" for c, why in sorted(missing.items())) +
                   ". Do not state anything that would have to come from those sources; say that it is unavailable.")
        if reader_contract_context:
            gap += reader_contract.instruction(reader_contract_context["task_type"], reader_contract_context["native_answer_evidence_id"])
        frames = ("5. FRAME items are original pictures from the video, attached to this request as images in the order listed (the first FRAME is image 1). For anything that is SEEN, look at the frames and "
                  "cite the FRAME ids; an OBSERVATION about what is seen is a model's description whose time is not established. To relate what is seen to what is said, use the frames from the seconds in which "
                  "it was said (listed with each heard observation). If the frames do not show it, show different things, or you cannot tell, say that it cannot be determined; never guess. To cite several "
                  "frames at once write their image numbers, e.g. [images 1-4] or [image 3], instead of repeating every frame id.\n") if with_frames else (
                  "5. Nothing seen can be located in time: do not relate what is seen to what is said unless an item states it.\n")
        return ("You answer ONE question using ONLY the evidence items below. Each item has an id in square brackets.\nRules:\n"
                "1. End every factual statement with the id(s) of the item(s) it comes from, written exactly as given, e.g. [item-id]. Do not cite time tags.\n"
                + ("2. SOURCE TEXT items are quotations from a document or a lecture transcript. OBSERVATION items are what an automatic model reported seeing and hearing in a lecture video clip: they are NOT "
                   "quotations and may be wrong. When you use one, say it is what the lecture clip was observed to show or say.\n" if media == "lecture" else
                   "2. SOURCE TEXT items are quotations from a document. No recording, lecture or video is part of this evidence.\n" if media == "document" else
                   "2. SOURCE TEXT items are quotations from a document or from the text that accompanies a recording (its title, a curator's description, a caption track). AUTOMATIC TRANSCRIPT items are a machine's "
                   "transcript of the audio. OBSERVATION items are what an automatic model reported seeing and hearing in a recording: they are NOT quotations and may be wrong. When you use one, say it is what the "
                   "recording was observed to show or say.\n") +
                "3. If part of the question is not supported by any item, say plainly which part is not supported. Do not use outside knowledge and do not guess.\n"
                + ("4. Heard observations are placed in time by the lecture's captions and listed in time order.\n" if media == "lecture" else
                   "4. Nothing was heard or seen: do not describe any sound, speech or picture of a recording.\n" if media == "document" else
                   "4. For timestamped input-window observations, interval bounds are application-measured; MiniCPM's association of a sound with a window is not verified. Do not infer more precise timing than the delivered window.\n" if timestamped_audio_windows else
                   "4. Heard observations are placed in time by the recording's timed text when it has any and are listed in time order; otherwise their time is not established.\n") + frames +
                "6. Answer in at most five sentences." + gap + f"\n\nQuestion: {query}\n\nEvidence:\n" + "\n\n".join(blocks) + "\n\nAnswer:")

    def _page_images(self, cands: List[Tuple[str, Any, Path]], query: str, man: Manifest, blocks: List[str], missing: Dict[str, str], delivered_text: Dict[str, str], source_text: Dict[str, str], tmp: str,
                     qimgs: Sequence[Dict[str, Any]], trace: Dict[str, Any], reader_contract_context: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
        """The ORIGINAL picture of each selected document page, shrunk (never cropped) until the prompt, the requester's own pictures and the answer allowance fit the reader's context; the last page is dropped before any
        text is.  Each page keeps its entry (origin, ACL, license, text shadow) and gets a ``PAGE IMAGE`` block and a ``native_image`` delivered state with its image number and the size actually sent.  A page whose picture
        fits at no scale, or that cannot be decoded, is omitted with the reason in the manifest (its text shadow, if any, was already delivered)."""
        import cv2

        from src.lectures.packer import fit_size, image_tokens

        cfg = self.cfg
        loaded: List[Tuple[str, Any, Path, Any]] = []
        for eid, it, path in cands:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                man.mark(eid, "omitted", "final_reader", f"the page image could not be decoded ({path.name}); not sent")
                if eid in man.entries and man.entries[eid].has("delivered"):
                    man.entries[eid].states[-1]["native_image_note"] = "undecodable"
                continue
            loaded.append((eid, it, path, img))
        lead_tokens = sum(image_tokens(*fit_size(int(x["width"]), int(x["height"]), 1.0)) for x in qimgs)
        limit = cfg.context_tokens - cfg.final_max_tokens - cfg.safety_tokens - lead_tokens
        record: Dict[str, Any] = {"limit_for_prompt": limit, "attempts": []}
        chosen, scale = list(loaded), None
        while chosen:
            probe = blocks + [f"PAGE IMAGE [{e}] - image {len(qimgs) + k} attached" for k, (e, _, _, _) in enumerate(chosen, 1)]
            text_tokens = int(len(self._final_prompt(query, probe, missing, page_images=True, reader_contract_context=reader_contract_context)) / cfg.chars_per_token) + 1
            for sc in cfg.page_image_scales:
                imgs = sum(image_tokens(*fit_size(im.shape[1], im.shape[0], sc)) for _, _, _, im in chosen)
                record["attempts"].append({"pages": len(chosen), "scale": sc, "image_tokens": imgs, "text_tokens_est": text_tokens, "total_est": text_tokens + imgs})
                if text_tokens + imgs <= limit:
                    scale = sc
                    break
            if scale is not None:
                break
            dropped = chosen.pop()
            man.mark(dropped[0], "omitted", "final_reader", "the page image fits the reader's context at no scale together with the rest of the prompt; not sent")
        imgs_meta: List[Dict[str, Any]] = []
        paths: List[str] = []
        for k, (eid, it, path, im) in enumerate(chosen, 1):
            w, h = fit_size(im.shape[1], im.shape[0], scale)
            pic = im if (w, h) == (im.shape[1], im.shape[0]) else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            out = f"{tmp}/page_{k:02d}.jpg"
            cv2.imwrite(out, pic, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n = len(qimgs) + k
            loc = it.candidate.locator
            has_text = eid in delivered_text and bool(man.entries[eid].has("delivered"))
            blocks.append(f"PAGE IMAGE [{eid}] - image {n} attached to this request: the original picture of page {loc.get('page')} of {it.candidate.source_id}, as the source's own page image (not a machine's extraction)"
                          + ("; its text extraction is in the SOURCE TEXT item with the same id" if has_text else "; this page has no text extraction, so the picture is the only evidence"))
            if not has_text:
                delivered_text[eid] = f"page image of {it.candidate.source_id}, page {loc.get('page')} (image {n}; no text)"
                source_text[eid] = delivered_text[eid]
                man.entries[eid].notes["kind"] = "page_image"
            else:
                man.entries[eid].states[-1]["native_image_delivered"] = True
            man.mark(eid, "delivered", "final_reader", f"the original page image sent to the final reader as image {n}", form="native_image", image_index=n, sent_size=[w, h], scale=scale, original_size=[im.shape[1], im.shape[0]], image_sha256=sha256_of(path))
            imgs_meta.append({"id": eid, "path": out, "width": w, "height": h, "label": f"page image of {it.candidate.source_id}"})
            paths.append(out)
        record.update(pages_delivered=len(chosen), scale=scale)
        trace.setdefault("limits", []).append(f"page images: {len(chosen)} of {len(cands)} sent" + (f" at scale {scale}" if chosen else ""))
        trace["page_image_payload"] = record
        return imgs_meta, paths

    def _lecture_blocks(self, query: str, man: Manifest, eid: str, it: Any, obs_render: List[Dict[str, Any]], frames: List[Dict[str, Any]], other_blocks: List[str], missing: Dict[str, str],
                        delivered_text: Dict[str, str], source_text: Dict[str, str], tmp: str, media_word: str = "lecture", lead_images: Sequence[Dict[str, Any]] = (),
                        reader_contract_context: Optional[Dict[str, Any]] = None) -> Tuple[List[str], List[str], Dict[str, Any]]:
        """OBSERVATION blocks (heard lines with the frames of their seconds named) and FRAME blocks, with the frames written to ``tmp`` and the whole payload fitted to the reader's context: pictures are shrunk
        first (scales), then frames are dropped (evenly), never the text.  Returns (blocks, image paths in prompt order, payload record)."""
        import cv2
        import numpy as np

        from src.lectures.packer import fit_size, image_tokens
        from src.omni.clip_select import select_frame_indices

        cfg = self.cfg
        is_av = it.candidate.channel == AV
        lecture = it.candidate.locator.get("asset_id") if is_av else it.candidate.locator.get("lecture_id")
        clip_noun = "recording" if is_av else "lecture clip"
        lead_tokens = sum(image_tokens(*fit_size(int(x["width"]), int(x["height"]), 1.0)) for x in lead_images)               # the requester's own pictures (shown first) are never dropped: their tokens are reserved
        limit = cfg.context_tokens - cfg.final_max_tokens - cfg.safety_tokens - lead_tokens
        off = len(lead_images)
        decoded = []
        for f in frames:
            img = cv2.imdecode(np.frombuffer(f["jpeg"], np.uint8), cv2.IMREAD_COLOR)
            decoded.append((f, img))

        def render(chosen: List[Tuple[Dict[str, Any], Any]], fids: List[str]) -> List[str]:
            out: List[str] = []
            for r in obs_render:
                o, oid = r["o"], r["oid"]
                if r.get("answer_field"):
                    out.append(f"TASK ANSWER FIELD [{oid}] - compact parsed answer from the native audio observer; model-derived, unverified, and bound to the full question: {o['text']}")
                    continue
                if chosen and o.get("kind") == "seen":                  # a model's picture note has no established time; the original frames replace it (it stays in the manifest and the trace)
                    continue
                sense = {"heard": "hearing", "seen": "seeing"}.get(o.get("kind"), "hearing and seeing")
                tt = "timed text" if is_av else "captions"
                chk = {"consistent": f"; the {tt} of the same seconds contain most of these words", "weak": f"; the {tt} of the same seconds do NOT contain most of these words"}.get(o.get("caption_check"), "")
                if o.get("link") == "captions":
                    when = f"{self._span(o['t0'], o['t1'])} (placed by the {tt})"
                elif o.get("link") == "timestamped_input_window":
                    when = (f"input window {o.get('window_index')} at source-relative {float(o['t0']):.3f}-{float(o['t1']):.3f} s "
                            "(application-measured interval; the model's sound-to-window association is unverified)")
                else:
                    when = "an unknown time in the clip (its time is not established)"
                near = [fid for (f, _), fid in zip(chosen, fids) if o.get("link") == "captions" and o["t0"] - 0.5 <= f["t"] <= o["t1"] + 0.5]
                with_frames = (f" Frames from these seconds: {' '.join('[' + x + ']' for x in near)}." if near else "")
                out.append(f"OBSERVATION [{oid}] - what an automatic model (MiniCPM-o) reported {sense} in the {clip_noun} {lecture} at {when}{chk}; "
                           f"this is a model's reading of the clip, not a quotation of the source and it may be wrong: {o['text']}{with_frames}")
            for j, ((f, _), fid) in enumerate(zip(chosen, fids), 1):
                out.append(f"FRAME [{fid}] - image {off + j} of {off + len(chosen)} attached to this request: " + (f"the recording's own picture of asset {lecture}" if is_av else f"the lecture video's own picture of lecture {lecture}") + f" at {f['t']:.1f} s (clip step {f['t0']:.1f}-{f['t1']:.1f} s); "
                           f"the source's original frame, not a model's description")
            return out

        record: Dict[str, Any] = {"context_tokens": cfg.context_tokens, "answer_tokens": cfg.final_max_tokens, "safety_tokens": cfg.safety_tokens, "limit_for_prompt": limit, "frames_available": len(decoded), "attempts": []}
        n, chosen_final, fids_final, scale_final, blocks_final = len(decoded), [], [], None, None
        while True:
            idx = select_frame_indices([f["t"] for f, _ in decoded], [], n) if 0 < n < len(decoded) else list(range(len(decoded))) if n else []
            chosen = [decoded[i] for i in idx]
            fids = [f"frame:{eid}@{f['t']:.1f}s" for f, _ in chosen]
            blocks_try = render(chosen, fids)
            text_tokens = int(len(self._final_prompt(query, other_blocks + blocks_try, missing, with_frames=bool(chosen), media=media_word, reader_contract_context=reader_contract_context)) / cfg.chars_per_token) + 1
            fit = None
            for sc in (cfg.image_scales if chosen else (1.0,)):
                imgs = sum(image_tokens(*fit_size(img.shape[1], img.shape[0], sc)) for _, img in chosen)
                record["attempts"].append({"frames": len(chosen), "scale": sc, "image_tokens": imgs, "text_tokens_est": text_tokens, "total_est": text_tokens + imgs})
                if text_tokens + imgs <= limit:
                    fit = (sc, imgs)
                    break
            if fit is not None or n == 0:
                chosen_final, fids_final, scale_final, blocks_final = chosen, fids, (fit[0] if fit else None), blocks_try
                record.update(frames_delivered=len(chosen), scale=scale_final, image_tokens=fit[1] if fit else 0, text_tokens_est=text_tokens, fits=fit is not None, image_ids_in_order=[x["id"] for x in lead_images] + list(fids), lead_image_tokens=lead_tokens)
                break
            n -= 1
        for r in obs_render:
            oid = r["oid"]
            if chosen_final and r["o"].get("kind") == "seen":
                man.mark(oid, "omitted", "final_reader", "a picture note whose time is not established: replaced by the original frames delivered to the final reader (kept here and in the trace for debugging)")
                delivered_text.pop(oid, None)
                source_text.pop(oid, None)
            else:
                man.mark(oid, "delivered", "final_reader", "model-derived observation text, labelled as such in the prompt", form="observation_text")
        media: List[str] = []
        for j, ((f, img), fid) in enumerate(zip(chosen_final, fids_final), 1):
            w, h = fit_size(img.shape[1], img.shape[0], scale_final or 1.0)
            pic = img if (w, h) == (img.shape[1], img.shape[0]) else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            path = f"{tmp}/frame_{j:02d}.jpg"
            cv2.imwrite(path, pic, [cv2.IMWRITE_JPEG_QUALITY, 90])
            media.append(path)
            e = man.add_frame(fid, man.entries[eid], {("asset_id" if is_av else "lecture_id"): lecture, "moment_id": eid, "t0": f["t0"], "t1": f["t1"], "t": f["t"], "link": "step"},
                              {"kind": "frame", "parent": eid, "sha256": f["sha256"], "image_index": j, "sent_size": [w, h], "time_source": "clip step (application-owned)"}, "keyframe cut from the delivered clip at its own step time")
            man.mark(fid, "selected", "observer", "keyframe of the seconds the question's topic was said (or the matching caption window)")
            man.mark(fid, "delivered", "final_reader", f"original frame sent to the final reader as image {j}", form="native_image", image_index=j, sent_size=[w, h])
            delivered_text[fid] = f"original video frame of {'asset' if is_av else 'lecture'} {lecture} at {f['t']:.1f} s (image {j}; no text)"
            source_text[fid] = delivered_text[fid]
        for f, _ in decoded:
            if f["sha256"] not in {c[0]["sha256"] for c in chosen_final}:
                record.setdefault("frames_dropped_for_context", []).append([f["t0"], f["t1"]])
        return blocks_final if blocks_final is not None else render([], []), media, record

    @staticmethod
    def _citations(answer: Optional[str], man: Manifest, delivered_text: Dict[str, str]) -> Dict[str, Any]:
        items, seen = [], set()
        for m in CITE_ID.finditer(re.sub(r"\[t=[^\]]*\]", "", answer or "")):
            cid = m.group(1)
            if cid in seen:
                continue
            seen.add(cid)
            e = man.entries.get(cid)
            roots = [cid] if e is None or not e.derived_from else list(e.derived_from)
            items.append({"id": cid, "valid": cid in delivered_text, "channel": e.channel if e else None, "origin": e.origin if e else None, "derived_from": list(e.derived_from) if e else [],
                          "source_entries": roots})
        by_channel: Dict[str, List[str]] = {}
        for c in items:
            if c["valid"] and c["channel"]:
                by_channel.setdefault(c["channel"], []).append(c["id"])
        return {"items": items, "valid_ids": [c["id"] for c in items if c["valid"]], "invalid_ids": [c["id"] for c in items if not c["valid"]], "by_channel": by_channel,
                "note": "a citation is valid only if the id was delivered to the final reader; an observation citation counts for the lecture channel as MODEL-DERIVED support"}

    @staticmethod
    def _coverage(man: Manifest, planned: List[str], missing: Dict[str, str]) -> Dict[str, str]:
        """How each planned channel reached the final reader: ``native`` (document text; or the lecture's audio-video read into model-derived observations), ``transcript_fallback`` (the lecture's own text only; the
        audio/video was NOT read), ``none``."""
        out: Dict[str, str] = {}
        for c in planned:
            ents = [e for e in man.entries.values() if e.channel == c]
            fin = [e for e in ents if any(s["state"] == "delivered" and s["stage"] == "final_reader" for s in e.states)]
            if not fin:
                out[c] = "none"
            elif c in (LECTURE, AV) and any((e.notes or {}).get("media_not_read_reason", "").startswith("native_policy ") for e in fin):
                out[c] = "text_sufficient"
            elif c in (LECTURE, AV) and not any((e.origin == "model_derived" and (e.notes or {}).get("shadow_kind") is None) or e.native_modality == "video_frame" for e in fin):
                out[c] = "transcript_fallback"
            else:
                out[c] = "native"
        return out

    def _classify(self, answer: Optional[str], final: Optional[Dict[str, Any]], cites: Dict[str, Any], planned: List[str], results: Dict[str, ChannelResult], missing: Dict[str, str],
                  coverage: Optional[Dict[str, str]] = None, abstains: bool = False) -> Tuple[str, List[str]]:
        reasons: List[str] = []
        if answer is not None and abstains:
            return ABSTAINED, ["the answer is a statement that the retrieved evidence does not support the request; it asserts nothing else (a genuine abstention, not a successful answer)"]
        if answer is None:
            if final is not None and final["status"] != "ok":
                return FAILED, [f"the final reader {final['status']}: {(final.get('error') or {}).get('message')}"]
            reasons.append(("no deliverable evidence from any channel: " + "; ".join(f"{c}: {w}" for c, w in sorted(missing.items()))) if missing else "no deliverable evidence")
            hard = (ERROR, TIMEOUT, UNAVAILABLE, DENIED)
            if planned and all(results.get(c) is not None and results[c].status in hard for c in planned):
                return FAILED, reasons
            return ABSTAINED, reasons
        if not cites["valid_ids"]:
            return ANSWERED_UNSUPPORTED, ["the answer cites no evidence id that was delivered to the final reader"]
        if cites["invalid_ids"]:
            reasons.append(f"the answer cites ids that were not delivered: {cites['invalid_ids']}")
        absent = [c for c in planned if c not in cites["by_channel"] and c not in missing]
        fallback = [c for c, v in (coverage or {}).items() if v == "transcript_fallback"]
        if fallback:
            reasons.append("partial coverage: " + ", ".join(fallback) + " reached the reader as its own transcript text only; the native audio/video was not read")
        if missing or absent or fallback:
            if missing:
                reasons.append("planned channel(s) without deliverable evidence: " + ", ".join(sorted(missing)))
            if absent:
                reasons.append("planned channel(s) delivered evidence but the answer cites none of it: " + ", ".join(absent))
            return ANSWERED_PARTIAL, reasons
        return ANSWERED, reasons or ["every planned channel contributed delivered evidence that the answer cites"]


def sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def obs_call_mode(trace: Dict[str, Any]) -> Optional[str]:
    for c in trace.get("reader_calls", []):
        if c.get("stage") == "observer":
            return (c.get("clip") or {}).get("mode") or ("joint_av" if c.get("made") else None)
    return None


# ------------------------------------------------------------------------------------------------- the unified envelope
def to_unified(native: Dict[str, Any], dispatch: Optional[Dict[str, Any]], omni_timings: Dict[str, float], request_id: Optional[str]) -> Any:
    from src.omni.evidence import ABSTAINED as U_ABSTAINED, ANSWERED as U_ANSWERED, FAILED as U_FAILED, UnifiedResponse

    oc = native["outcome"]
    unified_class = {ANSWERED: U_ANSWERED, ANSWERED_PARTIAL: "answered_partial", ANSWERED_UNSUPPORTED: "answered_unsupported", ABSTAINED: U_ABSTAINED, FAILED: U_FAILED}[oc]
    man = native["manifest"]
    sel_ids = [e["entry_id"] for e in man["entries"] if "selected" in e["state_set"] and e["origin"] == "original"]
    items = [{"candidate_id": e["entry_id"], "channel": e["channel"], "backend": e["backend"], "origin": e["origin"], "native_modality": e["native_modality"], "locator": e["locator"], "state_set": e["state_set"],
              "native_rank": e["native_rank"], "fused_rank": e["fused_rank"]} for e in man["entries"]]
    errors = [{"source": "multichannel", "code": "MULTICHANNEL_FAILED", "message": "; ".join(native["outcome_reasons"]), "client_fault": False}] if oc == FAILED else []
    cites = [{"id": c["id"], "id_kind": "manifest_entry_id", "delivered": c["valid"], "valid": c["valid"], "native": c} for c in native["citations"]["items"]]
    direct = native.get("native_direct") or {}
    routing = native.get("native_guided_routing") or {}
    if routing.get("selected_route") == "native_direct_fallback":
        reader_route = "MiniCPM-o (observer) -> Qwen3.8-27B -> native-direct fallback after guided abstention"
    else:
        reader_route = "MiniCPM-o (observer) -> native-direct contract" if direct.get("released_to_grounding") else "MiniCPM-o (observer) -> Qwen3.8-27B (final reader)"
    return UnifiedResponse(
        backend="multi", request_id=request_id, ok=oc != FAILED, outcome_class=unified_class, status=None, outcome=oc, answer=native.get("answer"), abstained=oc == ABSTAINED,
        route={"backend_route": "multichannel", "channels": native["plan"]["channels"], "reader": reader_route, "reader_calls": native["reader_budget"]["made"]},
        citations=cites, citation_issues={"invalid": native["citations"]["invalid_ids"], "support": native.get("citation_support"), "note": "lexical support only; semantic_verification is not performed"},
        evidence={"candidate_ids": [e["entry_id"] for e in man["entries"] if e["origin"] == "original"], "candidate_granularity": "page (document) + assembled moment (lecture) + model-derived observation", "selected_ids": sel_ids,
                  "delivered_ids": native["delivered_to_final_reader"], "items": items, "manifest": man, "fusion": native["fusion"], "channels": native["channels"], "missing_channels": native["missing_channels"]},
        modalities={"reported": True, "source": "multichannel manifest", "delivered_to_final_reader": native["delivered_to_final_reader"], "degraded": native["degraded"]},
        fallbacks=list(native["degraded"]), failures=[native["outcome"]] if oc in (FAILED, ANSWERED_UNSUPPORTED) else [], errors=errors,
        timings_ms={"backend": native["stages_ms"], "omni": dict(omni_timings)}, provenance_gaps=list(native["limits"]), native_format="MultiChannelRunner.run", native=native, dispatch=dispatch)
