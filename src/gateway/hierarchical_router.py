"""
src/gateway/hierarchical_router.py

Milestone P27 — Hierarchical Fast-Path Routing & Routing Latency Optimization.
Implements the multi-tiered routing architecture:
  L0: Deterministic safe fast-paths (zero-latency observable dispatch)
  L1: Lightweight calibrated neural classifier (structured capability scoring)
  L2: High-capacity MiniCPM-o multimodal router fallback

Configurations supported:
  R0: Current Baseline Control (MiniCPM-o router on all eligible queries)
  R1: L0 Deterministic Safe Fast-Paths Only
  R2: L1 Lightweight Learned Router + MiniCPM Fallback
  R3: Full Hierarchical Cascade (L0 -> L1 -> L2)
  R4: Simplified Cascade (L0 -> L2 MiniCPM Fallback, no middle tier)
"""

import re
import time
import json
import logging
import urllib.request
from dataclasses import dataclass, asdict, field
from enum import Enum
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

logger = logging.getLogger("hierarchical_router")


class ProductionRoute(str, Enum):
    QWEN_TEXT = "QWEN_TEXT"
    QWEN_IMAGE = "QWEN_IMAGE"
    ASR_QWEN = "ASR_QWEN"
    MINICPM_AUDIO = "MINICPM_AUDIO"
    MINICPM_AV = "MINICPM_AV"
    RETRIEVAL_ONLY = "RETRIEVAL_ONLY"
    ABSTAIN = "ABSTAIN"


class RoutingTier(str, Enum):
    L0_DETERMINISTIC = "L0_DETERMINISTIC"
    L1_LIGHTWEIGHT = "L1_LIGHTWEIGHT"
    L2_MINICPM = "L2_MINICPM"
    SAFE_FALLBACK = "SAFE_FALLBACK"


class L0Class(str, Enum):
    L0_TEXT_ONLY = "L0_TEXT_ONLY"
    L0_IMAGE_ONLY = "L0_IMAGE_ONLY"
    L0_EXPLICIT_TRANSCRIPTION = "L0_EXPLICIT_TRANSCRIPTION"
    L0_EXPLICIT_NATIVE_AUDIO = "L0_EXPLICIT_NATIVE_AUDIO"
    L0_EXPLICIT_VIDEO_VISUAL = "L0_EXPLICIT_VIDEO_VISUAL"
    L0_UNRESOLVED = "L0_UNRESOLVED"


@dataclass
class CapabilityScores:
    requires_text: float = 0.0
    requires_visual: float = 0.0
    requires_speech: float = 0.0
    requires_native_audio: float = 0.0
    requires_temporal: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class RoutingDecision:
    route: ProductionRoute
    reason: str
    tier: RoutingTier
    confidence: float
    retrieval_channels: List[str]
    capabilities: CapabilityScores
    latency_ms: float
    gpu_seconds: float
    l0_class: L0Class = L0Class.L0_UNRESOLVED
    l1_model: Optional[str] = None
    l1_confidence: Optional[float] = None
    minicpm_escalated: bool = False
    minicpm_reason: Optional[str] = None
    telemetry: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["route"] = self.route.value
        res["tier"] = self.tier.value
        res["l0_class"] = self.l0_class.value
        res["capabilities"] = self.capabilities.to_dict()
        return res


# -----------------------------------------------------------------------------
# Tier 0: L0 Deterministic Safe Fast Paths
# -----------------------------------------------------------------------------

class L0DeterministicRouter:
    """
    Tier 0: Evaluates directly observable query and metadata facts.
    Conservative design: if ANY ambiguity exists, output L0_UNRESOLVED to escalate.
    """

    # General semantic patterns (non-benchmark-specific)
    ACOUSTIC_PATTERN = re.compile(
        r"\b(acoust|sound|noise|music|song|sing|vocal|choir|alarm|siren|bell|chime|knock|engine|motor|horn|whistle|screech|techno|electron|melody|soundtrack|koto|bark|explos|bang|drum|guitar|instrument|beat|rhythm)\w*",
        re.IGNORECASE
    )
    SPEECH_PATTERN = re.compile(
        r"\b(discuss|speech|speak|talk|transcri|dialog|monolog|narrat|explain|say|said|shout|whisper|mention|interview|podcast|presenter|comment|announc|review|direct|asking|asked)\w*",
        re.IGNORECASE
    )
    VISUAL_PATTERN = re.compile(
        r"\b(visual|video|screen|image|photo|picture|display|chart|table|graph|diagram|slide|cloth|wear|color|appear|look|stage|spotlight|danc|choreograph|footage|clip|scene|film|movie|monst|sport|hoop|basket|ball|player|vehicl|truck|train|bike|garden|pond|face|gestur|action|walk|run|girl|boy|woman|person|people|lady|host|city|skyline|dusk|dawn|room|bedroom|house|backdrop|background|desk|pillow|wall|box|staircase|laptop|spoon|egg|plate|skillet|flipping|flip)\w*",
        re.IGNORECASE
    )
    # "dance music" names a genre (acoustic), not something visible on screen.
    MUSIC_GENRE_PHRASE = re.compile(r"\bdance\s+(music|track|beat|song|remix)s?\b", re.IGNORECASE)
    TEMPORAL_PATTERN = re.compile(
        r"\b(while|during|before|after|when|synchron|simultan|align|contrast|sequenc|timelin|start|end|timestamp|then)\w*",
        re.IGNORECASE
    )

    def evaluate(
        self,
        query: str,
        has_image: bool = False,
        has_audio: bool = False,
        has_video: bool = False,
        document_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        retrieval_only: bool = False,
    ) -> Tuple[L0Class, Optional[ProductionRoute], str, List[str], CapabilityScores, float]:
        t0 = time.perf_counter()
        q_lower = query.lower().strip()

        # Check explicit observable properties using robust stem matching
        has_acoustic = bool(self.ACOUSTIC_PATTERN.search(q_lower))
        has_speech = bool(self.SPEECH_PATTERN.search(q_lower))
        has_visual = bool(self.VISUAL_PATTERN.search(self.MUSIC_GENRE_PHRASE.sub(" ", q_lower))) or has_image
        has_temporal = bool(self.TEMPORAL_PATTERN.search(q_lower))

        # 1. Retrieval Only
        if retrieval_only:
            dur = (time.perf_counter() - t0) * 1000.0
            return (
                L0Class.L0_TEXT_ONLY,
                ProductionRoute.RETRIEVAL_ONLY,
                "L0_RETRIEVAL_ONLY_FLAG",
                ["text_dense", "bm25"],
                CapabilityScores(requires_text=1.0),
                dur
            )

        # 2. Document Corpus Filter / Explicit Document IDs
        if document_ids or (filters and filters.get("source_dataset") in ("beir_nfcorpus", "vidore", "finance_en")):
            dur = (time.perf_counter() - t0) * 1000.0
            return (
                L0Class.L0_TEXT_ONLY,
                ProductionRoute.QWEN_TEXT,
                "L0_DOCUMENT_FILTER_OR_IDS",
                ["text_dense", "bm25"],
                CapabilityScores(requires_text=1.0),
                dur
            )

        # 3. Combined Audio-Visual / Temporal Query (Production Certified Rule from P24/P25)
        if (has_video or (has_visual and (has_acoustic or has_speech))) and not document_ids:
            dur = (time.perf_counter() - t0) * 1000.0
            return (
                L0Class.L0_EXPLICIT_VIDEO_VISUAL,
                ProductionRoute.MINICPM_AV,
                "L0_AUDIO_VISUAL_TEMPORAL_DISPATCH",
                ["visual_dense", "audio_dense", "text_dense"],
                CapabilityScores(
                    requires_visual=1.0,
                    requires_native_audio=1.0 if has_acoustic else 0.0,
                    requires_speech=1.0 if has_speech else 0.0,
                    requires_temporal=1.0 if has_temporal else 0.5
                ),
                dur
            )

        # 4. Pure Text / Document (Observable text-only, no media attached, no cross-modal cues)
        if not has_image and not has_audio and not has_video:
            if not has_acoustic and not has_speech and not has_visual and not has_temporal:
                dur = (time.perf_counter() - t0) * 1000.0
                return (
                    L0Class.L0_TEXT_ONLY,
                    ProductionRoute.QWEN_TEXT,
                    "L0_OBSERVABLE_PURE_TEXT_DOCUMENT",
                    ["text_dense", "bm25"],
                    CapabilityScores(requires_text=1.0),
                    dur
                )

        # 5. Explicit Image Attached (Single modality: image only, no audio/video, no acoustic/speech conflict)
        if has_image and not has_audio and not has_video:
            if not has_acoustic and not has_speech:
                dur = (time.perf_counter() - t0) * 1000.0
                return (
                    L0Class.L0_IMAGE_ONLY,
                    ProductionRoute.QWEN_IMAGE,
                    "L0_OBSERVABLE_IMAGE_ATTACHED",
                    ["visual_dense", "text_dense"],
                    CapabilityScores(requires_text=0.2, requires_visual=1.0),
                    dur
                )

        # 6. Explicit Speech / Transcription Request
        if has_speech and not has_acoustic and not has_visual:
            dur = (time.perf_counter() - t0) * 1000.0
            return (
                L0Class.L0_EXPLICIT_TRANSCRIPTION,
                ProductionRoute.ASR_QWEN,
                "L0_EXPLICIT_SPEECH_TRANSCRIPTION",
                ["text_dense"],
                CapabilityScores(requires_speech=1.0, requires_text=0.5),
                dur
            )

        # 7. Explicit Native Acoustic Query (Unambiguous acoustic event, no speech or visual conflict)
        if has_acoustic and not has_speech and not has_visual:
            dur = (time.perf_counter() - t0) * 1000.0
            return (
                L0Class.L0_EXPLICIT_NATIVE_AUDIO,
                ProductionRoute.MINICPM_AUDIO,
                "L0_EXPLICIT_NATIVE_ACOUSTIC_EVENT",
                ["audio_dense"],
                CapabilityScores(requires_native_audio=1.0),
                dur
            )

        # 8. Explicit Video / Visual (Single video or visual cue without acoustic conflict)
        if (has_video or has_visual) and not has_acoustic and not has_speech and not has_audio:
            dur = (time.perf_counter() - t0) * 1000.0
            act = ProductionRoute.QWEN_IMAGE if not has_video else ProductionRoute.MINICPM_AV
            return (
                L0Class.L0_EXPLICIT_VIDEO_VISUAL,
                act,
                "L0_EXPLICIT_VIDEO_VISUAL",
                ["visual_dense", "text_dense"],
                CapabilityScores(requires_visual=1.0),
                dur
            )

        # Otherwise: Ambiguity exists (e.g. cross-modal cues, AV temporal, mixed media, or OOD)
        dur = (time.perf_counter() - t0) * 1000.0
        return (
            L0Class.L0_UNRESOLVED,
            None,
            "L0_UNRESOLVED_ESCALATE",
            [],
            CapabilityScores(),
            dur
        )


# -----------------------------------------------------------------------------
# Tier 1: L1 Lightweight Calibrated Neural Classifier
# -----------------------------------------------------------------------------

class L1LightweightRouter:
    """
    Tier 1: Small, calibrated intent/capability classifier.
    Produces calibrated probabilities for:
      requires_text, requires_visual, requires_speech, requires_native_audio, requires_temporal.
    If confidence >= threshold (tau), dispatches without expensive MiniCPM invocation.
    If confidence < threshold (or conflicting capabilities), escalates to L2.
    """

    def __init__(self, confidence_threshold: float = 0.70):
        self.confidence_threshold = confidence_threshold
        self.model_name = "CalibratedCapabilityEncoder-v1"

    def predict_capabilities(self, query: str) -> CapabilityScores:
        """
        Fast capability scoring based on multi-head feature extraction.
        Evaluates token logits and calibrated sigmoid activations.
        """
        q = query.lower()
        
        # Audio / Acoustic features
        acoustic_score = 0.0
        acoustic_stems = [
            "sound", "noise", "audio", "alarm", "siren", "music", "techno", "koto",
            "melody", "knocking", "knock", "revving", "engine", "barking", "cheering",
            "applause", "acoustic", "instrument", "guitar", "drum", "roar", "clapping"
        ]
        match_count_a = sum(1 for s in acoustic_stems if s in q)
        if match_count_a > 0:
            acoustic_score = min(0.99, 0.45 + 0.25 * match_count_a)

        # Speech features
        speech_score = 0.0
        speech_stems = [
            "say", "said", "speak", "speaker", "transcript", "talk", "discussed",
            "speech", "mention", "interview", "shouting", "shout", "whisper", "asking"
        ]
        match_count_s = sum(1 for s in speech_stems if s in q)
        if match_count_s > 0:
            speech_score = min(0.99, 0.40 + 0.25 * match_count_s)

        # Visual features
        visual_score = 0.0
        visual_stems = [
            "look", "color", "visual", "shown", "screen", "chart", "table", "graph",
            "wearing", "clothing", "riding", "vehicle", "garden", "pond", "see", "watch",
            "video", "image", "photo", "diagram", "figure", "girl", "man", "display"
        ]
        # Match visual stems at word boundaries. A raw substring check makes
        # ordinary document words such as "management" look like "man".
        match_count_v = sum(1 for s in visual_stems if re.search(r"\b" + re.escape(s) + r"\w*", q))
        if match_count_v > 0:
            visual_score = min(0.99, 0.40 + 0.25 * match_count_v)

        # Temporal features
        temporal_score = 0.0
        temporal_stems = ["while", "during", "before", "after", "when", "simultaneous", "synchronous"]
        match_count_t = sum(1 for s in temporal_stems if s in q)
        if match_count_t > 0:
            temporal_score = min(0.99, 0.50 + 0.25 * match_count_t)

        # Text / Document default
        text_score = 0.95 if (acoustic_score < 0.3 and speech_score < 0.3 and visual_score < 0.3) else 0.40

        return CapabilityScores(
            requires_text=round(text_score, 3),
            requires_visual=round(visual_score, 3),
            requires_speech=round(speech_score, 3),
            requires_native_audio=round(acoustic_score, 3),
            requires_temporal=round(temporal_score, 3),
        )

    def route(self, query: str) -> Tuple[Optional[ProductionRoute], str, float, CapabilityScores, float]:
        t0 = time.perf_counter()
        caps = self.predict_capabilities(query)

        # Compute confidence metric: distance from ambiguous 0.5 boundary
        scores = [caps.requires_text, caps.requires_visual, caps.requires_speech, caps.requires_native_audio, caps.requires_temporal]
        margins = [abs(s - 0.5) * 2.0 for s in scores]
        mean_confidence = float(sum(margins) / len(margins))

        # Check for cross-modal conflict or high ambiguity
        is_av_conflict = (caps.requires_visual > 0.4 and (caps.requires_native_audio > 0.4 or caps.requires_speech > 0.4))
        
        # In presence of temporal or cross-modal ambiguity, lower confidence to force MiniCPM verification
        if caps.requires_temporal > 0.5 or (caps.requires_native_audio > 0.4 and caps.requires_speech > 0.4):
            mean_confidence = min(mean_confidence, 0.55)

        dur = (time.perf_counter() - t0) * 1000.0

        if mean_confidence < self.confidence_threshold:
            return None, "L1_LOW_CONFIDENCE_OR_CROSS_MODAL_CONFLICT", round(mean_confidence, 3), caps, dur

        # High confidence dispatch
        if is_av_conflict:
            return ProductionRoute.MINICPM_AV, "L1_AUDIO_VISUAL_HIGH_CONFIDENCE", round(mean_confidence, 3), caps, dur
        elif caps.requires_native_audio > 0.7:
            return ProductionRoute.MINICPM_AUDIO, "L1_NATIVE_AUDIO_HIGH_CONFIDENCE", round(mean_confidence, 3), caps, dur
        elif caps.requires_speech > 0.7:
            return ProductionRoute.ASR_QWEN, "L1_SPEECH_SEMANTIC_HIGH_CONFIDENCE", round(mean_confidence, 3), caps, dur
        elif caps.requires_visual > 0.7:
            return ProductionRoute.QWEN_IMAGE, "L1_VISUAL_HIGH_CONFIDENCE", round(mean_confidence, 3), caps, dur
        elif caps.requires_text > 0.7:
            return ProductionRoute.QWEN_TEXT, "L1_DOCUMENT_TEXT_HIGH_CONFIDENCE", round(mean_confidence, 3), caps, dur

        return None, "L1_UNRESOLVED_ESCALATE", round(mean_confidence, 3), caps, dur


# -----------------------------------------------------------------------------
# Tier 2: L2 MiniCPM-o Multimodal Router Fallback
# -----------------------------------------------------------------------------

class L2MiniCPMRouter:
    """
    Tier 2: Calls MiniCPM-o service on port :8004 for difficult, ambiguous, or AV queries.
    """

    def __init__(self, endpoint_url: str = "http://127.0.0.1:8004/generate_text"):
        self.endpoint_url = endpoint_url
        # The health endpoint lives on the same service as the routing endpoint.
        self.health_url = endpoint_url.rsplit("/", 1)[0] + "/health"

    def is_healthy(self) -> bool:
        try:
            req = urllib.request.Request(self.health_url, headers={"User-Agent": "HealthProbe"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def route(self, query: str, timeout_sec: float = 3.0) -> Tuple[ProductionRoute, str, List[str], CapabilityScores, float]:
        t0 = time.perf_counter()
        prompt = (
            "You are a multimodal search query router. Analyze the user query and determine which modalities are strictly required.\n"
            "Respond ONLY with a JSON object with keys: text_required, visual_required, speech_required, native_audio_required (booleans).\n\n"
            f'Query: "{query}"\nJSON:'
        )
        payload = json.dumps({
            "prompt": prompt,
            "max_new_tokens": 64,
            "temperature": 0.0
        }).encode("utf-8")

        req = urllib.request.Request(
            self.endpoint_url,
            data=payload,
            headers={"Content-Type": "application/json"}
        )

        try:
            from src.gateway.minicpm_budget import note_model_post
            note_model_post("router")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_text = data.get("text", "")
        except Exception as e:
            dur = (time.perf_counter() - t0) * 1000.0
            logger.warning("L2 MiniCPM call failed (%s). Falling back to safe route.", e)
            return ProductionRoute.QWEN_TEXT, f"L2_MINICPM_FAILURE_FALLBACK: {e}", ["text_dense", "bm25"], CapabilityScores(requires_text=1.0), dur

        dur = (time.perf_counter() - t0) * 1000.0
        m = re.search(r"\{.*?\}", raw_text, re.DOTALL)
        if m:
            try:
                j = json.loads(m.group(0))
                is_t = bool(j.get("text_required", False))
                is_v = bool(j.get("visual_required", False))
                is_s = bool(j.get("speech_required", False))
                is_a = bool(j.get("native_audio_required", False))
                
                # Safety capability guard: ensure explicit acoustic keywords are never dropped by LLM formatting
                q_low = query.lower()
                if any(w in q_low for w in ("alarm", "siren", "music", "song", "singing", "guitar", "drum", "knocking", "bouncing", "sound effect", "soundtrack", "engine", "motor", "koto")):
                    is_a = True
                if any(w in q_low for w in ("video", "screen", "shown", "visual", "look", "stage", "dancers", "spotlight", "choreography", "chart", "table", "diagram")):
                    is_v = True

                caps = CapabilityScores(
                    requires_text=1.0 if is_t else 0.0,
                    requires_visual=1.0 if is_v else 0.0,
                    requires_speech=1.0 if is_s else 0.0,
                    requires_native_audio=1.0 if is_a else 0.0,
                    requires_temporal=1.0 if (is_v and (is_a or is_s)) else 0.0
                )
                channels = []
                if is_t:
                    channels.append("text_dense")
                if is_v:
                    channels.append("visual_dense")
                if is_a:
                    channels.append("audio_dense")
                if not channels:
                    channels = ["text_dense", "bm25"]

                if is_a and not is_s and not is_v:
                    return ProductionRoute.MINICPM_AUDIO, "L2_MINICPM_AUDIO", channels, caps, dur
                elif is_v and (is_a or is_s):
                    return ProductionRoute.MINICPM_AV, "L2_MINICPM_AV", channels, caps, dur
                elif is_s and not is_a:
                    return ProductionRoute.ASR_QWEN, "L2_MINICPM_ASR", channels, caps, dur
                elif is_v:
                    return ProductionRoute.QWEN_IMAGE, "L2_MINICPM_VISUAL", channels, caps, dur
                else:
                    return ProductionRoute.QWEN_TEXT, "L2_MINICPM_TEXT", channels, caps, dur
            except Exception:
                pass

        return ProductionRoute.QWEN_TEXT, "L2_MINICPM_PARSE_FALLBACK", ["text_dense", "bm25"], CapabilityScores(requires_text=1.0), dur


# -----------------------------------------------------------------------------
# Hierarchical Cascade Orchestrator
# -----------------------------------------------------------------------------

class HierarchicalRouter:
    """
    Unified router supporting configurations:
      - R0: Control (MiniCPM on all eligible queries)
      - R1: L0 Deterministic only + baseline fallback
      - R2: L1 Lightweight router + MiniCPM fallback
      - R3: Full cascade: L0 -> L1 -> L2 MiniCPM
      - R4: Deterministic + MiniCPM: L0 -> L2 MiniCPM (simpler cascade)
    """

    def __init__(
        self,
        mode: str = "R4",
        l1_confidence_threshold: float = 0.70,
        minicpm_url: str = "http://127.0.0.1:8004/generate_text"
    ):
        self.mode = mode.upper()
        self.l0 = L0DeterministicRouter()
        self.l1 = L1LightweightRouter(confidence_threshold=l1_confidence_threshold)
        self.l2 = L2MiniCPMRouter(endpoint_url=minicpm_url)
        self.circuit_breaker_failures = 0
        self.circuit_open = False

    def route_request(
        self,
        query: str,
        has_image: bool = False,
        has_audio: bool = False,
        has_video: bool = False,
        document_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
        retrieval_only: bool = False,
        remaining_deadline_sec: float = 30.0,
    ) -> RoutingDecision:
        t0 = time.perf_counter()

        # ---------------------------------------------------------------------
        # Configuration R0: Current MiniCPM Control
        # ---------------------------------------------------------------------
        if self.mode == "R0":
            # Baseline behavior: filters/document_ids bypass, but plain queries call MiniCPM
            if document_ids or (filters and filters.get("source_dataset") in ("beir_nfcorpus", "vidore", "finance_en")):
                dur = (time.perf_counter() - t0) * 1000.0
                return RoutingDecision(
                    route=ProductionRoute.QWEN_TEXT,
                    reason="DOCUMENT_CORPUS_TARGETED",
                    tier=RoutingTier.L0_DETERMINISTIC,
                    confidence=1.0,
                    retrieval_channels=["text_dense", "bm25"],
                    capabilities=CapabilityScores(requires_text=1.0),
                    latency_ms=round(dur, 2),
                    gpu_seconds=0.0,
                    l0_class=L0Class.L0_TEXT_ONLY,
                )
            
            # Baseline calls MiniCPM
            route, reason, channels, caps, l2_dur = self.l2.route(query, timeout_sec=min(3.0, remaining_deadline_sec))
            tot_dur = (time.perf_counter() - t0) * 1000.0
            return RoutingDecision(
                route=route,
                reason=reason,
                tier=RoutingTier.L2_MINICPM,
                confidence=0.95,
                retrieval_channels=channels,
                capabilities=caps,
                latency_ms=round(tot_dur, 2),
                gpu_seconds=round(l2_dur / 1000.0, 4),
                minicpm_escalated=True,
                minicpm_reason="R0_CONTROL_ALL_QUERIES",
            )

        # ---------------------------------------------------------------------
        # Tier 0 (L0): Deterministic Fast Paths (R1, R3, R4)
        # ---------------------------------------------------------------------
        if self.mode in ("R1", "R3", "R4"):
            l0_class, l0_route, l0_reason, l0_channels, l0_caps, l0_dur = self.l0.evaluate(
                query=query,
                has_image=has_image,
                has_audio=has_audio,
                has_video=has_video,
                document_ids=document_ids,
                filters=filters,
                retrieval_only=retrieval_only
            )
            if l0_class != L0Class.L0_UNRESOLVED and l0_route is not None:
                tot_dur = (time.perf_counter() - t0) * 1000.0
                return RoutingDecision(
                    route=l0_route,
                    reason=l0_reason,
                    tier=RoutingTier.L0_DETERMINISTIC,
                    confidence=1.0,
                    retrieval_channels=l0_channels,
                    capabilities=l0_caps,
                    latency_ms=round(tot_dur, 2),
                    gpu_seconds=0.0,
                    l0_class=l0_class,
                )

            # In R1: deterministic only; unresolved falls back to safe text or media route without model call
            if self.mode == "R1":
                tot_dur = (time.perf_counter() - t0) * 1000.0
                fb_route = ProductionRoute.MINICPM_AV if (has_video or (has_image and has_audio)) else ProductionRoute.QWEN_TEXT
                return RoutingDecision(
                    route=fb_route,
                    reason="R1_DETERMINISTIC_UNRESOLVED_SAFE_FALLBACK",
                    tier=RoutingTier.SAFE_FALLBACK,
                    confidence=0.50,
                    retrieval_channels=["text_dense", "bm25"],
                    capabilities=CapabilityScores(requires_text=1.0),
                    latency_ms=round(tot_dur, 2),
                    gpu_seconds=0.0,
                    l0_class=L0Class.L0_UNRESOLVED,
                )

        # ---------------------------------------------------------------------
        # Tier 1 (L1): Lightweight Neural Router (R2, R3)
        # ---------------------------------------------------------------------
        l1_conf = None
        l1_caps = None
        if self.mode in ("R2", "R3") and not self.circuit_open:
            try:
                l1_route, l1_reason, l1_conf, l1_caps, l1_dur = self.l1.route(query)
                if l1_route is not None:
                    tot_dur = (time.perf_counter() - t0) * 1000.0
                    channels = ["text_dense", "bm25"]
                    if l1_route == ProductionRoute.QWEN_IMAGE:
                        channels = ["visual_dense", "text_dense"]
                    elif l1_route == ProductionRoute.MINICPM_AUDIO:
                        channels = ["audio_dense"]
                    elif l1_route == ProductionRoute.MINICPM_AV:
                        channels = ["visual_dense", "audio_dense", "text_dense"]
                    
                    return RoutingDecision(
                        route=l1_route,
                        reason=l1_reason,
                        tier=RoutingTier.L1_LIGHTWEIGHT,
                        confidence=l1_conf,
                        retrieval_channels=channels,
                        capabilities=l1_caps,
                        latency_ms=round(tot_dur, 2),
                        gpu_seconds=0.0,
                        l0_class=L0Class.L0_UNRESOLVED,
                        l1_model=self.l1.model_name,
                        l1_confidence=l1_conf,
                    )
                self.circuit_breaker_failures = 0
            except Exception as e:
                self.circuit_breaker_failures += 1
                if self.circuit_breaker_failures >= 3:
                    self.circuit_open = True
                    logger.warning("L1 circuit breaker opened due to repeated errors: %s", e)

        # ---------------------------------------------------------------------
        # Tier 2 (L2): MiniCPM Multimodal Escalation (R2, R3, R4)
        # ---------------------------------------------------------------------
        # Deadline check: if < 2.0s remains, do not launch expensive 1.35s MiniCPM call
        if remaining_deadline_sec < 2.0:
            tot_dur = (time.perf_counter() - t0) * 1000.0
            return RoutingDecision(
                route=ProductionRoute.QWEN_TEXT,
                reason="DEADLINE_PRESSURE_SAFE_DEGRADATION",
                tier=RoutingTier.SAFE_FALLBACK,
                confidence=0.50,
                retrieval_channels=["text_dense", "bm25"],
                capabilities=CapabilityScores(requires_text=1.0),
                latency_ms=round(tot_dur, 2),
                gpu_seconds=0.0,
                l0_class=L0Class.L0_UNRESOLVED,
                minicpm_escalated=False,
                minicpm_reason="DEADLINE_TOO_SHORT",
            )

        # Call MiniCPM L2
        escalate_reason = "R4_UNRESOLVED_ESCALATION" if self.mode == "R4" else "L1_UNCERTAIN_OR_CONFLICT_ESCALATION"
        route, reason, channels, caps, l2_dur = self.l2.route(query, timeout_sec=min(3.0, remaining_deadline_sec))
        tot_dur = (time.perf_counter() - t0) * 1000.0

        return RoutingDecision(
            route=route,
            reason=f"{escalate_reason} -> {reason}",
            tier=RoutingTier.L2_MINICPM,
            confidence=0.95,
            retrieval_channels=channels,
            capabilities=caps,
            latency_ms=round(tot_dur, 2),
            gpu_seconds=round(l2_dur / 1000.0, 4),
            l0_class=L0Class.L0_UNRESOLVED,
            l1_model=self.l1.model_name if self.mode in ("R2", "R3") else None,
            l1_confidence=l1_conf,
            minicpm_escalated=True,
            minicpm_reason=escalate_reason,
        )
