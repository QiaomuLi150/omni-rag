"""Separately authenticated read-only access to privacy-aware request traces."""

from fastapi import APIRouter, Depends, HTTPException

from api.operator_trace import find_from_env, require_operator_key

router = APIRouter(
    prefix="/ops",
    tags=["Operator Observability"],
    dependencies=[Depends(require_operator_key)],
)


@router.get(
    "/traces/{request_id}",
    summary="Read an operator-only request trace",
    description=(
        "Returns structural retrieval, selection, packaging, dispatch, and outcome telemetry. "
        "Requires a dedicated operator key; source text, prompts, answers, queries, and media are never stored."
    ),
)
def get_operator_trace(request_id: str):
    record = find_from_env(request_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Request trace not found")
    return record
