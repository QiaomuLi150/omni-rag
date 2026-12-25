from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.gateway.base import (
    BaseModelProvider,
    EmbeddingResult,
    GatewayError,
    GenerationResult,
    ModelUnavailableError,
    MultimodalInputItem,
    RerankResult,
    ScoredGatewayCandidate,
)
from src.gateway.vllm_provider import VLLMProvider

logger = logging.getLogger("model_gateway")


class ModelGateway:
    """
    Application-facing gateway exposing typed model invocation methods.
    
    Encapsulates endpoint routing, request serialization, retry policies,
    and strict fallback semantics. Zero model weights are loaded in-process.
    """

    def __init__(
        self,
        provider: Optional[BaseModelProvider] = None,
        embedding_url: str = "http://127.0.0.1:8001",
        reranker_url: str = "http://127.0.0.1:8002",
        generation_url: str = "http://127.0.0.1:8003",
        embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B",
        reranker_model: str = "Qwen/Qwen3-VL-Reranker-2B",
        generation_model: Optional[str] = None,
        timeout_sec: float = 60.0,
    ):
        configured_max_retries = int(os.environ.get("MMR_PROVIDER_MAX_RETRIES", "2"))
        configured_resend = os.environ.get("MMR_PROVIDER_RESEND_ON_500", "1").strip().lower() not in {"0", "false", "no"}
        self.provider = provider or VLLMProvider(
            embedding_url=embedding_url,
            reranker_url=reranker_url,
            generation_url=generation_url,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            generation_model=generation_model,
            timeout_sec=timeout_sec,
            max_retries=configured_max_retries,
            resend_on_500=configured_resend,
            reranker_endpoint_policy=os.environ.get(
                "MMR_RERANKER_ENDPOINT_POLICY", "compat_v2_then_v1"
            ).strip().lower(),
        )

        # Operational counters
        self._stats_lock = threading.Lock()
        self._stats = {
            "requests_total": 0,
            "requests_success": 0,
            "requests_failed": 0,
            "degradations_total": 0,
            "total_latency_ms": 0.0,
        }

    def _record_metric(self, success: bool, latency_ms: float, degraded: bool = False):
        with self._stats_lock:
            self._stats["requests_total"] += 1
            if success:
                self._stats["requests_success"] += 1
            else:
                self._stats["requests_failed"] += 1
            if degraded:
                self._stats["degradations_total"] += 1
            self._stats["total_latency_ms"] += latency_ms

    def get_metrics(self) -> Dict[str, Any]:
        """Return gateway operational metrics."""
        with self._stats_lock:
            tot = self._stats["requests_total"]
            avg_lat = self._stats["total_latency_ms"] / tot if tot > 0 else 0.0
            return {
                **self._stats,
                "avg_latency_ms": round(avg_lat, 2),
            }

    def embed_text(self, texts: List[str], instruction: Optional[str] = None) -> EmbeddingResult:
        """
        Embed text query or document strings.
        
        Strict failure semantic: if service is unreachable, raises ModelUnavailableError.
        Does NOT silently synthesize random or zero vectors.
        """
        t0 = time.time()
        try:
            res = self.provider.embed_text(texts=texts, instruction=instruction)
            self._record_metric(success=True, latency_ms=res.latency_ms)
            return res
        except Exception as exc:
            lat = (time.time() - t0) * 1000.0
            self._record_metric(success=False, latency_ms=lat)
            logger.error("Embedding request failed: %s", exc)
            if isinstance(exc, GatewayError):
                raise
            raise ModelUnavailableError(f"Embedding service failure: {exc}") from exc

    def embed_multimodal(
        self,
        items: List[MultimodalInputItem],
        instruction: Optional[str] = None,
    ) -> EmbeddingResult:
        """
        Embed multimodal input units (text + image).
        
        Strict failure semantic: raises ModelUnavailableError on service failure.
        """
        t0 = time.time()
        try:
            res = self.provider.embed_multimodal(items=items, instruction=instruction)
            self._record_metric(success=True, latency_ms=res.latency_ms)
            return res
        except Exception as exc:
            lat = (time.time() - t0) * 1000.0
            self._record_metric(success=False, latency_ms=lat)
            logger.error("Multimodal embedding request failed: %s", exc)
            if isinstance(exc, GatewayError):
                raise
            raise ModelUnavailableError(f"Multimodal embedding service failure: {exc}") from exc

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        instruction: Optional[str] = None,
        top_k: Optional[int] = None,
        allow_fallback: bool = True,
        timeout_sec: Optional[float] = None,
    ) -> RerankResult:
        """
        Rerank first-stage candidate documents against search query.
        
        Fallback semantic:
        If reranker service is unavailable and allow_fallback=True:
        Safely returns the frozen first-stage ordering with degraded=True metadata.
        If allow_fallback=False: raises ModelUnavailableError.
        """
        t0 = time.time()
        try:
            res = self.provider.rerank(
                query=query,
                candidates=candidates,
                instruction=instruction,
                top_k=top_k,
                timeout_sec=timeout_sec,
            )
            self._record_metric(success=True, latency_ms=res.latency_ms)
            return res
        except Exception as exc:
            lat = (time.time() - t0) * 1000.0
            if allow_fallback:
                logger.warning(
                    "Reranker service unavailable (%s). Falling back safely to first-stage candidate order.",
                    exc,
                )
                self._record_metric(success=True, latency_ms=lat, degraded=True)
                # Build fallback candidates from original first-stage order
                fallback_scored = []
                for idx, c in enumerate(candidates, 1):
                    cid = str(c.get("id") or c.get("candidate_id") or idx)
                    content = c.get("content") or c.get("text") or c.get("ocr_text") or c.get("asr_transcript") or ""
                    media = c.get("media_path") or c.get("image_path")
                    if not media and c.get("frame_paths"):
                        media = str(c.get("frame_paths")[0]) if c.get("frame_paths") else None
                    meta = {k: v for k, v in c.items() if k not in ("id", "candidate_id", "content", "text", "media_path")}
                    # Monotonically decreasing dummy score to reflect first-stage rank
                    score = float(c.get("score", 1.0 / idx))
                    fallback_scored.append(
                        ScoredGatewayCandidate(
                            id=cid,
                            score=score,
                            rank=idx,
                            content=content,
                            media_path=media,
                            metadata=meta,
                        )
                    )
                k = top_k or len(fallback_scored)
                return RerankResult(
                    query=query,
                    candidates=fallback_scored[:k],
                    model="fallback-first-stage",
                    backend="local-fallback",
                    latency_ms=lat,
                    request_id="rrk-fallback",
                    degraded=True,
                    degradation_reason=f"Reranker unavailable: {exc}",
                )
            else:
                self._record_metric(success=False, latency_ms=lat)
                if isinstance(exc, GatewayError):
                    raise
                raise ModelUnavailableError(f"Reranker service failure: {exc}") from exc

    def generate(
        self,
        prompt: str,
        media: Optional[List[Union[str, Path, bytes]]] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        """
        Generate completion or multimodal response from the local VLM.
        
        Strict failure semantic: raises ModelUnavailableError if service is unreachable.
        Does NOT fabricate an answer.
        """
        t0 = time.time()
        try:
            provider_kwargs: Dict[str, Any] = {
                "prompt": prompt,
                "media": media,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if response_format is not None:
                provider_kwargs["response_format"] = response_format
            res = self.provider.generate(**provider_kwargs)
            self._record_metric(success=True, latency_ms=res.latency_ms)
            return res
        except Exception as exc:
            lat = (time.time() - t0) * 1000.0
            self._record_metric(success=False, latency_ms=lat)
            logger.error("Generation request failed: %s", exc)
            if isinstance(exc, GatewayError):
                raise
            raise ModelUnavailableError(f"Generation service failure: {exc}") from exc

    def inspect_visual(self, image_path: Union[str, Path], query: str) -> str:
        """Convenience method for visual inspection tasks."""
        res = self.generate(prompt=query, media=[image_path])
        return res.text
