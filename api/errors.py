"""
Production Application Error Hierarchy & Exception Handlers.
Maps internal application errors to clean HTTP responses with structured error codes.
"""

from typing import Any, Optional
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from api.schemas import ErrorResponse


class AppError(Exception):
    """Base class for all API application errors."""

    def __init__(
        self,
        message: str,
        error_code: str = "AGENT_INTERNAL_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: Optional[Any] = None,
    ):
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details


class AdmissionRejectedError(AppError):
    """Raised when request concurrency or queue capacity is exceeded."""

    def __init__(self, message: str = "Server busy; admission queue capacity exceeded", details: Optional[Any] = None):
        super().__init__(
            message=message,
            error_code="ADMISSION_REJECTED",
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            details=details,
        )


class DeadlineExceededError(AppError):
    """Raised when request processing exceeds the configured deadline."""

    def __init__(self, message: str = "Request execution deadline exceeded", details: Optional[Any] = None):
        super().__init__(
            message=message,
            error_code="REQUEST_DEADLINE_EXCEEDED",
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            details=details,
        )


class DependencyUnavailableError(AppError):
    """Raised when a critical dependency (Qdrant, model service) is unavailable."""

    def __init__(self, dependency: str, message: Optional[str] = None, details: Optional[Any] = None):
        msg = message or f"Critical dependency '{dependency}' is unavailable"
        super().__init__(
            message=msg,
            error_code="DEPENDENCY_UNAVAILABLE",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            details=details or {"dependency": dependency},
        )


class DependencyTimeoutError(AppError):
    """Raised when a dependency call times out."""

    def __init__(self, dependency: str, message: Optional[str] = None, details: Optional[Any] = None):
        msg = message or f"Dependency '{dependency}' timed out"
        super().__init__(
            message=msg,
            error_code="DEPENDENCY_TIMEOUT",
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            details=details or {"dependency": dependency},
        )


class UnauthorizedError(AppError):
    """Raised when a request lacks a valid API key."""

    def __init__(self, message: str = "An API key is required", details: Optional[Any] = None):
        super().__init__(
            message=message,
            error_code="UNAUTHORIZED",
            status_code=status.HTTP_401_UNAUTHORIZED,
            details=details,
        )


class ForbiddenError(AppError):
    def __init__(self, message: str):
        super().__init__(
            error_code="FORBIDDEN_SCOPE",
            message=message,
            status_code=status.HTTP_403_FORBIDDEN,
        )


class InvalidRequestError(AppError):
    """Raised when client request fails domain validation."""

    def __init__(self, message: str, details: Optional[Any] = None):
        super().__init__(
            message=message,
            error_code="INVALID_REQUEST",
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details,
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Registers standard exception handlers with the FastAPI application."""

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        err = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            request_id=req_id,
            details=exc.details,
        )
        headers = {"X-Request-ID": req_id} if req_id else {}
        if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
            headers["Retry-After"] = "1"
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse(status_code=exc.status_code, content=err.model_dump(), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        sanitized_details = [
            {
                "loc": [str(x) for x in err_dict.get("loc", [])],
                "msg": str(err_dict.get("msg", "")),
                "type": str(err_dict.get("type", "")),
            }
            for err_dict in exc.errors()
        ]
        err = ErrorResponse(
            error_code="INVALID_REQUEST",
            message="Request body or query parameters failed validation",
            request_id=req_id,
            details=sanitized_details,
        )
        headers = {"X-Request-ID": req_id} if req_id else {}
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, content=err.model_dump(), headers=headers)

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        err = ErrorResponse(
            error_code="AGENT_INTERNAL_ERROR",
            message="An unexpected internal server error occurred",
            request_id=req_id,
        )
        headers = {"X-Request-ID": req_id} if req_id else {}
        return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content=err.model_dump(), headers=headers)
