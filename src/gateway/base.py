from __future__ import annotations

import base64
import mimetypes
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urlparse


class GatewayError(RuntimeError):
    """Base exception for all ModelGateway errors."""
    pass


class ModelUnavailableError(GatewayError):
    """Raised when a required model service endpoint is unreachable, unhealthy, or timed out."""
    pass


class StructuredOutputUnsupportedError(ModelUnavailableError):
    """The provider rejected an optional guided-output request."""

    pass


class SecurityValidationError(GatewayError):
    """Raised when request payload violates security constraints (e.g. SSRF attempted)."""
    pass


@dataclass
class MultimodalInputItem:
    text: Optional[str] = None
    image_path: Optional[Union[str, Path]] = None
    image_bytes: Optional[bytes] = None
    image_base64: Optional[str] = None
    mime_type: Optional[str] = "image/png"


@dataclass
class EmbeddingResult:
    vectors: List[List[float]]
    dimension: int
    model: str
    backend: str
    latency_ms: float
    request_id: str


@dataclass
class ScoredGatewayCandidate:
    id: str
    score: float
    rank: int
    content: str
    media_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RerankResult:
    query: str
    candidates: List[ScoredGatewayCandidate]
    model: str
    backend: str
    latency_ms: float
    request_id: str
    degraded: bool = False
    degradation_reason: Optional[str] = None


@dataclass
class GenerationResult:
    text: str
    model: str
    backend: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    request_id: str
    reasoning_content: Optional[str] = None      # the separate reasoning the server's parser split off (never part of ``text``); None when the server sent none
    system_fingerprint: Optional[str] = None     # the deployment fingerprint the server returned, when it returns one
    provider_status: Optional[int] = None
    usage_available: Optional[bool] = None
    provider_call_count: int = 1
    provider_call_count_exact: bool = True
    provider_response_sha256: Optional[str] = None
    # Number of native image parts serialized into the provider request body.
    # This says nothing about internal model attention or consumption.
    native_image_parts_serialized: Optional[int] = None


def encode_image_to_data_uri(
    image_path: Optional[Union[str, Path]] = None,
    image_bytes: Optional[bytes] = None,
    mime_type: Optional[str] = None,
) -> str:
    """Safely convert a local image or in-memory bytes to a data URI for HTTP serialization."""
    if image_bytes is None:
        if image_path is None:
            raise ValueError("Either image_path or image_bytes must be provided")
        p = Path(image_path)
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
        image_bytes = p.read_bytes()
        if not mime_type:
            mime_type, _ = mimetypes.guess_type(str(p))
            if not mime_type:
                mime_type = "image/png"
    else:
        if not mime_type:
            mime_type = "image/png"

    # Corpus filenames occasionally retain .jpg for original PNG bytes.
    # Preserve the bytes; use their actual standard signature for the URI.
    if image_bytes.startswith(b'\x89PNG\r\n\x1a\n'):
        mime_type = 'image/png'
    elif image_bytes.startswith(b'\xff\xd8\xff'):
        mime_type = 'image/jpeg'
    elif image_bytes[:6] in (b'GIF87a', b'GIF89a'):
        mime_type = 'image/gif'
    elif image_bytes.startswith(b'RIFF') and image_bytes[8:12] == b'WEBP':
        mime_type = 'image/webp'
    elif image_bytes.startswith(b'BM'):
        mime_type = 'image/bmp'
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


def validate_media_url_security(url: str, allowed_domains: Optional[List[str]] = None) -> None:
    """
    Prevent Server-Side Request Forgery (SSRF) vulnerabilities.
    
    Rejects loopback, internal private subnets, and non-whitelisted domains.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https", "data"):
        raise SecurityValidationError(f"Disallowed URL scheme '{parsed.scheme}': only http/https/data are permitted")

    if parsed.scheme == "data":
        return  # Data URIs carry inline bytes and cannot execute external socket calls

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise SecurityValidationError(f"Missing hostname in URL: {url}")

    # Reject localhost and internal network identifiers
    blocked_hosts = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
    if hostname in blocked_hosts or hostname.startswith("127.") or hostname.endswith(".local") or hostname.endswith(".internal"):
        raise SecurityValidationError(f"SSRF prevention: forbidden internal target hostname '{hostname}'")

    if allowed_domains is not None and hostname not in [d.lower() for d in allowed_domains]:
        raise SecurityValidationError(
            f"SSRF prevention: hostname '{hostname}' is not in allowed domains list {allowed_domains}"
        )


class BaseModelProvider(ABC):
    """Abstract interface defining required provider contract."""

    @abstractmethod
    def embed_text(self, texts: List[str], instruction: Optional[str] = None) -> EmbeddingResult:
        pass

    @abstractmethod
    def embed_multimodal(
        self,
        items: List[MultimodalInputItem],
        instruction: Optional[str] = None,
    ) -> EmbeddingResult:
        pass

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        instruction: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RerankResult:
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        media: Optional[List[Union[str, Path, bytes]]] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> GenerationResult:
        pass

    @abstractmethod
    def check_health(self, profile: str) -> Dict[str, Any]:
        pass
