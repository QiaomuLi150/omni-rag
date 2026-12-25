from __future__ import annotations

import logging
import hashlib
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import threading
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.gateway.base import (
    BaseModelProvider,
    EmbeddingResult,
    GenerationResult,
    ModelUnavailableError,
    MultimodalInputItem,
    RerankResult,
    ScoredGatewayCandidate,
    StructuredOutputUnsupportedError,
    encode_image_to_data_uri,
    validate_media_url_security,
)

logger = logging.getLogger("vllm_provider")


class VLLMProvider(BaseModelProvider):
    """
    Provider implementation calling local vLLM model service endpoints over HTTP.
    
    Adheres strictly to the architectural constraint: zero model weights inside the client process.
    """

    def __init__(
        self,
        embedding_url: str = "http://127.0.0.1:8001",
        reranker_url: str = "http://127.0.0.1:8002",
        generation_url: str = "http://127.0.0.1:8003",
        embedding_model: str = "Qwen/Qwen3-VL-Embedding-2B",
        reranker_model: str = "Qwen/Qwen3-VL-Reranker-2B",
        generation_model: Optional[str] = None,
        timeout_sec: float = 60.0,
        max_retries: int = 2,
        resend_on_500: bool = True,
        reranker_endpoint_policy: str = "compat_v2_then_v1",
    ):
        self.resend_on_500 = resend_on_500      # False: exactly one POST per generate() call (load tests and call-counted runs); the default keeps the image-cache-drift resend below
        self.embedding_url = embedding_url.rstrip("/")
        self.reranker_url = reranker_url.rstrip("/")
        self.generation_url = generation_url.rstrip("/")

        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.generation_model = generation_model or os.environ.get("GENERATION_MODEL_ID") or "Qwen/Qwen3.8-27B"

        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        if reranker_endpoint_policy not in {"compat_v2_then_v1", "score_v1_only"}:
            raise ValueError("reranker_endpoint_policy must be compat_v2_then_v1 or score_v1_only")
        self.reranker_endpoint_policy = reranker_endpoint_policy
        # A second reader for requests that carry images, when the main one has no vision.
        self.vision_url = (os.environ.get("GENERATION_VISION_URL") or "").rstrip("/")
        self.vision_model = os.environ.get("GENERATION_VISION_MODEL_ID") or ""
        self.health_get = requests.get      # no retry adapter: one try, bounded by its timeout
        self._local = threading.local()

    @property
    def session(self) -> requests.Session:
        """Thread-local requests.Session ensuring complete worker thread safety."""
        if not hasattr(self._local, "session"):
            s = requests.Session()
            retries = Retry(
                total=self.max_retries,
                backoff_factor=0.3,
                status_forcelist=[502, 503, 504],
                raise_on_status=False,
            )
            adapter = HTTPAdapter(max_retries=retries)
            s.mount("http://", adapter)
            s.mount("https://", adapter)
            self._local.session = s
        return self._local.session

    def _post_with_retry(
        self,
        url: str,
        payload: Dict[str, Any],
        request_id: str,
        timeout: Optional[float] = None,
    ) -> requests.Response:
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        }
        try:
            resp = self.session.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout or self.timeout_sec,
            )
            return resp
        except requests.exceptions.ConnectionError as exc:
            raise ModelUnavailableError(f"Connection failed to endpoint {url}: {exc}") from exc
        except requests.exceptions.Timeout as exc:
            raise ModelUnavailableError(f"Request to endpoint {url} timed out after {self.timeout_sec}s") from exc
        except Exception as exc:
            raise ModelUnavailableError(f"Unexpected network failure contacting {url}: {exc}") from exc

    def embed_text(self, texts: List[str], instruction: Optional[str] = None) -> EmbeddingResult:
        req_id = f"emb-{uuid.uuid4().hex[:10]}"
        t0 = time.time()
        endpoint = f"{self.embedding_url}/v1/embeddings"

        # Apply official Qwen3-VL embedding chat template if instruction or raw text provided
        formatted_inputs = []
        for t in texts:
            if "<|im_start|>" in t:
                formatted_inputs.append(t)
            else:
                instr = (instruction or "Represent the user's input.").strip()
                if instr and not instr.endswith((".", "!", "?")):
                    instr += "."
                formatted = f"<|im_start|>system\n{instr}<|im_end|>\n<|im_start|>user\n{t.strip()}<|im_end|>\n<|im_start|>assistant\n"
                formatted_inputs.append(formatted)

        payload = {
            "model": self.embedding_model,
            "input": formatted_inputs,
        }

        resp = self._post_with_retry(endpoint, payload, req_id)
        latency_ms = (time.time() - t0) * 1000.0

        if resp.status_code != 200:
            raise ModelUnavailableError(
                f"Embedding service returned HTTP {resp.status_code}: {resp.text}"
            )

        data = resp.json()
        raw_items = data.get("data", [])
        raw_items.sort(key=lambda x: x.get("index", 0))
        vectors = [item["embedding"] for item in raw_items]
        dim = len(vectors[0]) if vectors else 0

        return EmbeddingResult(
            vectors=vectors,
            dimension=dim,
            model=data.get("model", self.embedding_model),
            backend="vllm",
            latency_ms=latency_ms,
            request_id=req_id,
        )

    def embed_multimodal(
        self,
        items: List[MultimodalInputItem],
        instruction: Optional[str] = None,
    ) -> EmbeddingResult:
        req_id = f"emb-mm-{uuid.uuid4().hex[:10]}"
        t0 = time.time()
        endpoint = f"{self.embedding_url}/v1/embeddings"

        formatted_inputs = []
        for it in items:
            parts = []
            if it.image_path or it.image_bytes or it.image_base64:
                if it.image_base64:
                    uri = f"data:{it.mime_type or 'image/png'};base64,{it.image_base64}"
                else:
                    uri = encode_image_to_data_uri(it.image_path, it.image_bytes, it.mime_type)
                validate_media_url_security(uri)
                parts.append({"type": "image_url", "image_url": {"url": uri}})
            if it.text:
                parts.append({"type": "text", "text": it.text})

            messages = []
            if instruction:
                instr = instruction.strip()
                if instr and not instr.endswith((".", "!", "?")):
                    instr += "."
                messages.append({"role": "system", "content": instr})
            messages.append({"role": "user", "content": parts})
            formatted_inputs.append(messages)

        payload = {
            "model": self.embedding_model,
            "input": formatted_inputs,
        }

        resp = self._post_with_retry(endpoint, payload, req_id)
        latency_ms = (time.time() - t0) * 1000.0

        if resp.status_code != 200:
            raise ModelUnavailableError(
                f"Multimodal embedding service returned HTTP {resp.status_code}: {resp.text}"
            )

        data = resp.json()
        raw_items = data.get("data", [])
        raw_items.sort(key=lambda x: x.get("index", 0))
        vectors = [item["embedding"] for item in raw_items]
        dim = len(vectors[0]) if vectors else 0

        return EmbeddingResult(
            vectors=vectors,
            dimension=dim,
            model=data.get("model", self.embedding_model),
            backend="vllm",
            latency_ms=latency_ms,
            request_id=req_id,
        )

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        instruction: Optional[str] = None,
        top_k: Optional[int] = None,
        timeout_sec: Optional[float] = None,
    ) -> RerankResult:
        req_id = f"rrk-{uuid.uuid4().hex[:10]}"
        t0 = time.time()
        
        if not candidates:
            return RerankResult(
                query=query,
                candidates=[],
                model=self.reranker_model,
                backend="vllm",
                latency_ms=0.0,
                request_id=req_id,
            )

        # Apply official Qwen3-VL reranker prompt template
        if "<|im_start|>" in query:
            formatted_query = query
        else:
            instr = (instruction or "Given a search query, retrieve relevant candidates that answer the query.").strip()
            if instr and not instr.endswith((".", "!", "?")):
                instr += "."
            formatted_query = (
                f"<|im_start|>system\n"
                f"Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                f"Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                f"<|im_start|>user\n"
                f"<Instruct>: {instr}\n"
                f"<Query>: {query.strip()}\n"
                f"<Document>: "
            )

        # Format candidates with multimodal awareness
        documents: List[Any] = []
        native_media_observations: List[Dict[str, Any]] = []
        for c in candidates:
            native_count = 0
            has_media_reference = bool(c.get("frame_paths") or c.get("image_path") or c.get("media_path"))
            # 1. Video segment with frame paths
            if c.get("frame_paths"):
                content_parts = []
                for fp in c.get("frame_paths", []):
                    p = Path(fp)
                    if p.exists():
                        uri = encode_image_to_data_uri(p)
                        validate_media_url_security(uri)
                        content_parts.append({"type": "image_url", "image_url": {"url": uri}})
                        native_count += 1
                asr = c.get("asr_transcript") or c.get("text") or c.get("content") or ""
                closing_text = f"\n{asr}<|im_end|>\n<|im_start|>assistant\n" if asr else "<|im_end|>\n<|im_start|>assistant\n"
                content_parts.append({"type": "text", "text": closing_text})
                documents.append({"content": content_parts})
            # 2. Image or PDF page with image_path / media_path
            elif c.get("image_path") or c.get("media_path"):
                img_p = c.get("image_path") or c.get("media_path")
                p = Path(img_p) if img_p else None
                if p and p.exists() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                    uri = encode_image_to_data_uri(p)
                    validate_media_url_security(uri)
                    content_parts = [{"type": "image_url", "image_url": {"url": uri}}]
                    native_count = 1
                    text_str = c.get("ocr_text") or c.get("text") or c.get("content") or ""
                    closing_text = f"\n{text_str}<|im_end|>\n<|im_start|>assistant\n" if text_str else "<|im_end|>\n<|im_start|>assistant\n"
                    content_parts.append({"type": "text", "text": closing_text})
                    documents.append({"content": content_parts})
                else:
                    text_str = c.get("text") or c.get("content") or c.get("ocr_text") or ""
                    documents.append(f"{text_str}<|im_end|>\n<|im_start|>assistant\n")
            # 3. Standard text candidate
            else:
                text_str = c.get("text") or c.get("content") or c.get("ocr_text") or c.get("asr_transcript") or ""
                documents.append(f"{text_str}<|im_end|>\n<|im_start|>assistant\n")
            native_media_observations.append({
                "count": native_count,
                "status": "SERIALIZED" if native_count else (
                    "REFERENCE_NOT_SERIALIZED" if has_media_reference else "TEXT_ONLY"
                ),
            })

        rerank_endpoint = f"{self.reranker_url}/v2/rerank"
        score_endpoint = f"{self.reranker_url}/v1/score"

        payload_v2 = {
            "model": self.reranker_model,
            "query": formatted_query,
            "documents": documents,
            "top_n": len(candidates),
        }
        from src.gateway.native_media_integrity import guard_payload
        guard_payload(payload_v2,'reranker',[
            str(c.get('id') or c.get('candidate_id')) for c in candidates
            if str(c.get('modality','')).upper() in {'IMAGE','PDF_PAGE','DOCUMENT_PAGE'}])

        resp = None
        if self.reranker_endpoint_policy == "compat_v2_then_v1":
            try:
                resp = self._post_with_retry(rerank_endpoint, payload_v2, req_id, timeout=timeout_sec)
            except ModelUnavailableError:
                pass

        scores: List[float] = []
        if resp is not None and resp.status_code == 200:
            data = resp.json()
            res_items = data.get("results", [])
            # Map index -> relevance score
            idx_to_score = {item["index"]: float(item.get("relevance_score", item.get("score", 0.0))) for item in res_items}
            scores = [idx_to_score.get(i, 0.0) for i in range(len(candidates))]
        else:
            # Fallback to /v1/score pairs
            score_payload = {
                "model": self.reranker_model,
                "text_1": [formatted_query] * len(documents),
                "text_2": documents,
            }
            resp_score = self._post_with_retry(score_endpoint, score_payload, req_id, timeout=timeout_sec)
            if resp_score.status_code == 200:
                score_data = resp_score.json()
                raw_data = score_data.get("data", [])
                raw_data.sort(key=lambda x: x.get("index", 0))
                scores = [float(x.get("score", 0.0)) for x in raw_data]
            else:
                raise ModelUnavailableError(
                    f"Reranker service endpoints returned {resp.status_code if resp else 'error'} and {resp_score.status_code}: {resp_score.text}"
                )

        latency_ms = (time.time() - t0) * 1000.0

        # Build scored candidates preserving all input identity metadata
        scored_candidates = []
        for i, cand in enumerate(candidates):
            cid = str(cand.get("id") or cand.get("candidate_id") or i)
            c_content = cand.get("content") or cand.get("text") or cand.get("ocr_text") or cand.get("asr_transcript") or ""
            c_media = cand.get("media_path") or cand.get("image_path")
            if not c_media and cand.get("frame_paths"):
                c_media = str(cand.get("frame_paths")[0]) if cand.get("frame_paths") else None
            c_meta = {k: v for k, v in cand.items() if k not in ("id", "candidate_id", "content", "text", "media_path")}
            media_observation = native_media_observations[i]
            c_meta["provider_native_media_serialization"] = {
                **media_observation,
                "provider_consumption": "UNOBSERVABLE",
            }
            s = scores[i] if i < len(scores) else 0.0
            scored_candidates.append(
                ScoredGatewayCandidate(
                    id=cid,
                    score=s,
                    rank=0,
                    content=c_content,
                    media_path=c_media,
                    metadata=c_meta,
                )
            )

        # Sort descending by score with deterministic candidate id tie-breaking
        scored_candidates.sort(key=lambda c: (-float(c.score), str(c.id)))
        for rank_idx, c in enumerate(scored_candidates, 1):
            c.rank = rank_idx

        k = top_k or len(scored_candidates)
        final_candidates = scored_candidates[:k]

        return RerankResult(
            query=query,
            candidates=final_candidates,
            model=self.reranker_model,
            backend="vllm",
            latency_ms=latency_ms,
            request_id=req_id,
            degraded=False,
        )

    def vision_ready(self, timeout_sec: float = 1.0) -> bool:
        """Whether the vision reader answers its health check.  Not a model call."""
        if not self.vision_url:
            return False
        try:
            return self.health_get(f"{self.vision_url}/health", timeout=timeout_sec).status_code == 200
        except requests.exceptions.RequestException:
            return False

    def reader_for(self, media: Optional[List[Any]]) -> Tuple[str, str]:
        """(address, model) that answers a request: the vision reader if it carries images and one is set."""
        if media and self.vision_url:
            return self.vision_url, self.vision_model or self.generation_model
        return self.generation_url, self.generation_model

    def generate(
        self,
        prompt: str,
        media: Optional[List[Union[str, Path, bytes]]] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        req_id = f"gen-{uuid.uuid4().hex[:10]}"
        t0 = time.time()
        url, model = self.reader_for(media)
        endpoint = f"{url}/v1/chat/completions"

        content_parts = []
        native_image_parts_serialized = 0
        if media:
            for item in media:
                if isinstance(item, bytes):
                    uri = encode_image_to_data_uri(image_bytes=item)
                else:
                    uri = encode_image_to_data_uri(image_path=str(item))
                validate_media_url_security(uri)
                content_parts.append({"type": "image_url", "image_url": {"url": uri}})
                native_image_parts_serialized += 1

        content_parts.append({"type": "text", "text": prompt})

        payload = {
            "model": model,
            "messages": [
                {"role": "user", "content": content_parts}
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            # Optional and request-scoped: legacy callers send exactly the
            # historical payload, while guided callers use the vLLM/OpenAI
            # response_format contract without changing server configuration.
            payload["response_format"] = dict(response_format)

        physical_posts = 0
        from src.gateway.native_media_integrity import guard_payload
        guard_payload(payload,'reader')
        from src.gateway.minicpm_budget import note_model_post
        posts_exact = getattr(self,'max_retries',None) == 0
        role = "vision_reader" if media and self.vision_url else "reader"
        def post():
            nonlocal physical_posts, posts_exact
            physical_posts += 1
            note_model_post(role)
            try:
                response = self._post_with_retry(endpoint, payload, req_id)
            except Exception as exc:
                exc.provider_call_count = physical_posts
                exc.provider_call_count_exact = getattr(self,'max_retries',None) == 0
                raise
            retry = getattr(getattr(response,'raw',None),'retries',None)
            if retry is not None:
                physical_posts += len(retry.history)
                note_model_post(role, len(retry.history))
                posts_exact = True
            return response
        resp = post()
        if resp.status_code in (400, 404, 422) and response_format is not None:
            error = StructuredOutputUnsupportedError(
                f"generation endpoint rejected request-level structured output with HTTP {resp.status_code}: {resp.text}"
            )
            error.provider_status=resp.status_code
            error.provider_call_count=physical_posts
            error.provider_call_count_exact=posts_exact
            error.provider_response_sha256=hashlib.sha256(resp.content).hexdigest()
            error.provider_response_classification="PROVIDER_HTTP_ERROR"
            raise error
        if resp.status_code == 500 and media and self.resend_on_500 and response_format is None:
            # vLLM 0.28 sometimes loses an image from its multi-modal cache
            # between the API server and the engine ("P0/P1 cache drift") and
            # answers 500; the same request sent again succeeds.
            resp = post()
        latency_ms = (time.time() - t0) * 1000.0
        response_sha256 = hashlib.sha256(resp.content).hexdigest()

        if resp.status_code != 200:
            error = ModelUnavailableError(f"Generation service returned HTTP {resp.status_code}: {resp.text}")
            error.provider_status = resp.status_code
            error.provider_call_count = physical_posts
            error.provider_call_count_exact = posts_exact
            error.provider_response_sha256 = response_sha256
            error.provider_response_classification = "PROVIDER_HTTP_ERROR"
            raise error

        def response_error(classification: str, message: str, cause: Optional[BaseException] = None):
            error = ValueError(message)
            error.provider_call_count = physical_posts
            error.provider_call_count_exact = posts_exact
            error.provider_status = resp.status_code
            error.provider_response_sha256 = response_sha256
            error.provider_response_classification = classification
            if cause is not None:
                raise error from cause
            raise error

        try:
            data = resp.json()
        except Exception as exc:
            response_error("UNPARSEABLE_PROVIDER_ENVELOPE", "generation provider returned malformed JSON", exc)
        if not isinstance(data, dict):
            response_error("INCOMPLETE_PROVIDER_ENVELOPE", "generation provider envelope is not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            response_error("INCOMPLETE_PROVIDER_ENVELOPE", "generation provider envelope has no valid choice")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or "content" not in message:
            response_error("INCOMPLETE_PROVIDER_CONTENT", "generation provider choice has no message content")
        text_out = message.get("content")
        if not isinstance(text_out, str) or not text_out.strip():
            response_error("EMPTY_PROVIDER_CONTENT", "generation provider returned empty or non-text content")
        reasoning = message.get("reasoning_content") or message.get("reasoning")      # a server with a reasoning parser sends it apart from the answer
        finish = choice.get("finish_reason", "stop")
        usage = data.get("usage") or {}

        return GenerationResult(
            text=text_out,
            model=data.get("model", model),
            backend="vllm",
            finish_reason=finish,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            request_id=req_id,
            reasoning_content=reasoning if isinstance(reasoning, str) else None,
            system_fingerprint=data.get("system_fingerprint"),
            provider_status=resp.status_code,
            usage_available=isinstance(data.get('usage'), dict) and all(
                isinstance(data['usage'].get(key), int) for key in ('prompt_tokens','completion_tokens')),
            provider_call_count=physical_posts,
            provider_call_count_exact=posts_exact,
            provider_response_sha256=response_sha256,
            native_image_parts_serialized=native_image_parts_serialized,
        )

    def check_health(self, profile: str) -> Dict[str, Any]:
        url_map = {
            "embedding": self.embedding_url,
            "reranker": self.reranker_url,
            "generation": self.generation_url,
        }
        base_url = url_map.get(profile)
        if not base_url:
            return {"profile": profile, "ready": False, "message": "Unknown profile"}
        try:
            r = self.session.get(f"{base_url}/health", timeout=2.0)
            return {
                "profile": profile,
                "endpoint": base_url,
                "status_code": r.status_code,
                "ready": r.status_code == 200,
            }
        except Exception as e:
            return {
                "profile": profile,
                "endpoint": base_url,
                "ready": False,
                "message": str(e),
            }
