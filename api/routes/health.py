"""
Health & Readiness Endpoints.
GET /health, /health/live - Process liveness.
GET /ready, /health/ready - Comprehensive dependency readiness check with FULL / DEGRADED / NOT_READY.
"""

from fastapi import APIRouter, Response, status
from api.dependencies import capability_report, check_dependencies
from api.schemas import HealthLiveResponse, HealthReadyResponse

router = APIRouter(tags=["Health & Readiness"])


@router.get(
    "/health",
    response_model=HealthLiveResponse,
    summary="Process Liveness Check",
    description="Fast check confirming that the FastAPI process is alive and accepting connections.",
)
@router.get(
    "/health/live",
    response_model=HealthLiveResponse,
    summary="Process Liveness Check (Alias)",
    description="Fast check confirming that the FastAPI process is alive and accepting connections.",
)
async def health_live() -> HealthLiveResponse:
    return HealthLiveResponse(status="ok")


@router.get(
    "/ready",
    response_model=HealthReadyResponse,
    summary="Dependency Readiness Check",
    description="Validates semantic health of Qdrant, Embedding (:8001), Reranker (:8002), Generation (:8003), MiniCPM (:8004), and ASR.",
    responses={
        200: {"description": "Services are healthy (FULL or DEGRADED)."},
        503: {"description": "Critical dependencies are unavailable (NOT_READY)."},
    },
)
@router.get(
    "/health/ready",
    response_model=HealthReadyResponse,
    summary="Dependency Readiness Check (Alias)",
    description="Validates semantic health of Qdrant, Embedding (:8001), Reranker (:8002), Generation (:8003), MiniCPM (:8004), and ASR.",
    responses={
        200: {"description": "Services are healthy (FULL or DEGRADED)."},
        503: {"description": "Critical dependencies are unavailable (NOT_READY)."},
    },
)
async def health_ready(response: Response) -> HealthReadyResponse:
    deps = await check_dependencies()
    critical_deps = ["qdrant", "embedding", "generation"]
    critical_ready = all(deps.get(k, None) and deps[k].ready for k in critical_deps)

    all_ready = all(status_item.ready for status_item in deps.values())

    if not critical_ready:
        system_status = "NOT_READY"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        is_ready = False
    elif not all_ready:
        system_status = "DEGRADED"
        response.status_code = status.HTTP_200_OK
        is_ready = True
    else:
        system_status = "FULL"
        response.status_code = status.HTTP_200_OK
        is_ready = True

    return HealthReadyResponse(ready=is_ready, status=system_status, dependencies=deps, capabilities=capability_report())

