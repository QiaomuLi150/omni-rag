"""Local-only corpus management API for the Streamlit prototype."""

from __future__ import annotations

import ipaddress
import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status

from api.operator_trace import OperatorTraceStore, build_ingestion_operator_trace

from src.prototype.ingestion import (
    PrototypeIngestionError,
    build_prototype_corpus,
    list_prototype_corpora,
)

router = APIRouter()
logger = logging.getLogger(__name__)


class _IngestionStageCollector:
    """Aggregate repeated batch events into a small, content-free trace."""

    _BATCH_STAGES = {
        "vector_reuse_lookup", "dense_embedding", "index_payload_prepare", "qdrant_upsert",
    }

    def __init__(self):
        self._stages: dict[str, dict[str, Any]] = {}

    def __call__(self, event: dict[str, Any]) -> None:
        stage = event.get("stage")
        state = self._stages.setdefault(stage, {
            "stage": stage, "status": "STARTED", "started_count": 0, "completed_count": 0,
        })
        event_status = event.get("status")
        if event_status == "STARTED":
            state["started_count"] += 1
            return
        if event_status == "COMPLETED":
            state["completed_count"] += 1
            state["status"] = "COMPLETED"
            if stage in self._BATCH_STAGES:
                state["batches"] = state.get("batches", 0) + 1
        else:
            return
        for key, value in event.items():
            if key in {"stage", "status"} or isinstance(value, bool):
                if key not in {"stage", "status"}:
                    state[key] = value
                continue
            if isinstance(value, (int, float)) and value >= 0:
                state[key] = state.get(key, 0) + value
            elif key in {"item_kinds", "embedding_calls"} and isinstance(value, dict):
                counts = state.setdefault(key, {})
                for name, count in value.items():
                    counts[name] = counts.get(name, 0) + count
            elif key == "provider_attempts" and value == "NOT_CAPTURED":
                state[key] = value

    def rows(self, *, failed: bool = False) -> list[dict[str, Any]]:
        result = []
        for state in self._stages.values():
            row = dict(state)
            if row["started_count"] > row["completed_count"]:
                row["status"] = "FAILED" if failed else "STARTED"
            elif row["completed_count"]:
                row["status"] = "COMPLETED"
            # Repetition counts are operator context, not ingestion totals.
            row["repetitions"] = max(row.pop("started_count"), row.pop("completed_count"), 1)
            result.append(row)
        return result


def _require_loopback(request: Request) -> None:
    client = request.client
    try:
        address = ipaddress.ip_address(client.host if client else "")
    except ValueError:
        address = None
    if address is None or not address.is_loopback:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Prototype corpus management is loopback-only.")


@router.get("/corpora")
async def get_prototype_corpora(request: Request) -> dict[str, Any]:
    _require_loopback(request)
    return {"corpora": list_prototype_corpora()}


@router.post("/corpora")
async def create_prototype_corpus(request: Request) -> dict[str, Any]:
    _require_loopback(request)
    request_id = getattr(request.state, "request_id", f"req_{uuid.uuid4().hex[:12]}")
    stages = _IngestionStageCollector()
    response_status = status.HTTP_500_INTERNAL_SERVER_ERROR
    outcome = "FAILED"
    failure_code = None
    result = None
    try:
        try:
            payload = await request.json()
        except Exception as exc:
            response_status = status.HTTP_400_BAD_REQUEST
            outcome = "REJECTED"
            failure_code = "INVALID_JSON"
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Expected a JSON upload request.") from exc
        if not isinstance(payload, dict):
            response_status = status.HTTP_400_BAD_REQUEST
            outcome = "REJECTED"
            failure_code = "INVALID_REQUEST_OBJECT"
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The upload request must be a JSON object.")
        # Parsing and indexing are synchronous; isolate them from the ASGI event loop.
        import asyncio

        result = await asyncio.to_thread(build_prototype_corpus, payload, trace_callback=stages)
        response_status = status.HTTP_200_OK
        outcome = "COMPLETED"
        return result
    except PrototypeIngestionError as exc:
        response_status = status.HTTP_400_BAD_REQUEST
        outcome = "REJECTED"
        failure_code = type(exc).__name__
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        response_status = status.HTTP_502_BAD_GATEWAY
        outcome = "FAILED"
        failure_code = type(exc).__name__
        # Keep failure logging useful without serializing exception text,
        # which can include source filenames, paths, or service details.
        logger.error("Prototype corpus ingestion failed for request %s (%s)", request_id, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Indexing failed ({type(exc).__name__}). No corpus was activated unless the response confirmed success.",
        ) from exc
    finally:
        try:
            store = OperatorTraceStore.from_env()
            if store is not None:
                record = build_ingestion_operator_trace(
                    request_id=request_id,
                    stages=stages.rows(failed=outcome != "COMPLETED"),
                    http_status=response_status,
                    outcome=outcome,
                    result=result,
                    failure_code=failure_code,
                )
                import asyncio

                await asyncio.to_thread(store.append, record)
        except Exception as exc:
            logger.error("Ingestion trace persistence failed for request %s (%s)", request_id, type(exc).__name__)
