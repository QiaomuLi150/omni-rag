"""
Dedicated HTTP API Client for Search Gateway (Milestone P9).

Interacts exclusively with the FastAPI Gateway (POST /v1/search, GET /health/ready, etc.).
Never makes direct calls to Qdrant or backend model services.
"""

from contextlib import nullcontext
from typing import Any, Dict, Optional, Union
import json
import logging
import time

import httpx

from ui.config import get_ui_config
from ui.models import (
    DependencyStatus,
    HealthStatus,
    RequestOptions,
    SearchRequestPayload,
    SearchResponseData,
)

logger = logging.getLogger(__name__)
CONFIG = get_ui_config()


class APIError(Exception):
    """Base exception for Search API errors."""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        error_code: Optional[str] = None,
        request_id: Optional[str] = None,
        details: Optional[Any] = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.request_id = request_id
        self.details = details

    def __str__(self) -> str:
        parts = [self.message]
        if self.status_code:
            parts.append(f"(Status: {self.status_code})")
        if self.request_id:
            parts.append(f"[Request ID: {self.request_id}]")
        return " ".join(parts)


class BackendUnavailableError(APIError):
    """Raised when FastAPI gateway cannot be reached or returns malformed data."""

    def __init__(self, message: str = "Search backend is currently unavailable.", **kwargs):
        super().__init__(message=message, status_code=503, **kwargs)


class AdmissionRejectedError(APIError):
    """Raised on HTTP 429 when admission controller rejects query."""

    def __init__(
        self,
        message: str = "Search service is currently busy. Please retry shortly.",
        retry_after: Optional[float] = None,
        reason: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(message=message, status_code=429, **kwargs)
        self.retry_after = retry_after
        self.reason = reason or "CONCURRENCY_LIMIT_EXCEEDED"


class DeadlineExceededError(APIError):
    """Raised on HTTP 504 when request exceeds time budget."""

    def __init__(
        self,
        message: str = "The search exceeded its time limit.",
        **kwargs,
    ):
        super().__init__(message=message, status_code=504, **kwargs)


class ValidationError(APIError):
    """Raised on HTTP 422 for invalid request parameters."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message=message, status_code=422, **kwargs)


class DependencyUnavailableError(APIError):
    """Raised on HTTP 503 when backend dependency is down."""

    def __init__(self, message: str, **kwargs):
        super().__init__(message=message, status_code=503, **kwargs)


class SearchAPIClient:
    """HTTP Client communicating strictly with the FastAPI Gateway."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        client: Optional[httpx.Client] = None,
        api_key: Optional[str] = None,
    ):
        self.base_url = (base_url or CONFIG.api_base_url).rstrip("/")
        self.default_timeout = timeout_seconds or CONFIG.request_timeout_seconds
        self.client = client
        self.api_key = (CONFIG.api_key if api_key is None else api_key).strip()

    def _get_client(self, timeout: Optional[float] = None):
        if self.client is not None:
            return nullcontext(self.client)
        t = timeout or self.default_timeout
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout=t, connect=5.0),
            headers={"User-Agent": "StreamlitSearchUI/1.0.0"},
        )

    def health_live(self) -> bool:
        """Fast liveness check: GET /health/live."""
        try:
            with self._get_client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/health/live")
                return resp.status_code == 200
        except Exception:
            return False

    def check_live(self) -> bool:
        """Alias for health_live."""
        return self.health_live()

    def health_ready(self) -> HealthStatus:
        """Deep readiness check: GET /health/ready."""
        try:
            with self._get_client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/health/ready")
                if resp.status_code == 200:
                    data = resp.json()
                    deps: Dict[str, DependencyStatus] = {}
                    for dep_name, dep_data in data.get("dependencies", {}).items():
                        is_ready = bool(dep_data.get("ready", False) or dep_data.get("status") in ("healthy", "ready", "ok"))
                        deps[dep_name] = DependencyStatus(
                            name=dep_name,
                            ready=is_ready,
                            endpoint=str(dep_data.get("endpoint", "")),
                            model_id=dep_data.get("model_id"),
                            latency_ms=dep_data.get("latency_ms"),
                            error=dep_data.get("error"),
                        )
                    return HealthStatus(
                        live=True,
                        ready=bool(data.get("ready", False)),
                        timestamp=data.get("timestamp", ""),
                        dependencies=deps,
                    )
                else:
                    return HealthStatus(
                        live=True,
                        ready=False,
                        timestamp="",
                        error=f"HTTP {resp.status_code}: {resp.text}",
                    )
        except httpx.ConnectError:
            return HealthStatus(live=False, ready=False, timestamp="", error="Connection refused")
        except httpx.TimeoutException:
            return HealthStatus(live=False, ready=False, timestamp="", error="Readiness check timed out")
        except Exception as exc:
            return HealthStatus(live=False, ready=False, timestamp="", error=str(exc))

    def check_ready(self) -> HealthStatus:
        """Alias for health_ready."""
        return self.health_ready()

    def search(
        self,
        request_or_query: Union[str, SearchRequestPayload],
        filters: Optional[Dict[str, Any]] = None,
        request_options: Optional[RequestOptions] = None,
        timeout_seconds: Optional[float] = None,
    ) -> SearchResponseData:
        """Executes search via POST /v1/search."""
        if isinstance(request_or_query, SearchRequestPayload):
            payload = request_or_query
        else:
            payload = SearchRequestPayload(
                query=request_or_query,
                filters=filters,
                request_options=request_options or RequestOptions(),
            )

        timeout = timeout_seconds or self.default_timeout
        headers = {"X-Request-Timeout": str(timeout)}
        if self.api_key:
            headers["X-API-Key"] = self.api_key

        t0 = time.time()
        try:
            with self._get_client(timeout=timeout + 5.0) as client:
                resp = client.post(f"{self.base_url}/v1/search", json=payload.to_dict(), headers=headers)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise BackendUnavailableError(f"Failed to connect to search backend at {self.base_url}: {exc}")
        except httpx.ReadTimeout:
            raise DeadlineExceededError(f"HTTP request timed out after {timeout:.1f}s")
        except Exception as exc:
            raise BackendUnavailableError(f"Transport error connecting to {self.base_url}: {exc}")

        client_roundtrip_ms = (time.time() - t0) * 1000.0

        # Handle HTTP status codes
        if resp.status_code == 200:
            try:
                data = resp.json()
                return SearchResponseData.from_dict(data, client_roundtrip_ms=client_roundtrip_ms)
            except Exception as exc:
                raise BackendUnavailableError(f"Invalid JSON received from search backend: {exc}")

        # Non-200 Error Handling
        req_id = resp.headers.get("X-Request-ID")
        error_code = "UNKNOWN_ERROR"
        error_msg = resp.text
        details = None
        reason = None

        try:
            err_json = resp.json()
            if isinstance(err_json, dict):
                error_code = err_json.get("error_code", error_code)
                detail_val = err_json.get("detail")
                if isinstance(detail_val, list):
                    err_lines = [f"{'.'.join(str(x) for x in d.get('loc', []))}: {d.get('msg', '')}" for d in detail_val if isinstance(d, dict)]
                    error_msg = f"Validation error: {'; '.join(err_lines)}"
                elif detail_val:
                    error_msg = str(detail_val)
                elif err_json.get("message"):
                    error_msg = str(err_json["message"])

                req_id = err_json.get("request_id", req_id)
                details = err_json.get("details")
                reason = err_json.get("reason")
        except Exception:
            pass

        if resp.status_code == 401:
            hint = "Set SEARCH_API_KEY for the UI to a key the gateway accepts."
            raise APIError(
                message=f"{error_msg} {hint}", status_code=401, error_code=error_code or "UNAUTHORIZED",
                request_id=req_id, details=details,
            )
        if resp.status_code == 422:
            raise ValidationError(message=error_msg, details=details, request_id=req_id)
        elif resp.status_code == 429:
            retry_raw = resp.headers.get("Retry-After")
            retry_after = float(retry_raw) if retry_raw else 5.0
            raise AdmissionRejectedError(message=error_msg, retry_after=retry_after, reason=reason, request_id=req_id)
        elif resp.status_code == 504:
            raise DeadlineExceededError(message=error_msg, request_id=req_id)
        elif resp.status_code == 503:
            raise DependencyUnavailableError(message=error_msg, request_id=req_id)
        else:
            raise APIError(
                message=error_msg,
                status_code=resp.status_code,
                error_code=error_code,
                request_id=req_id,
                details=details,
            )
