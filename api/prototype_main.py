"""Loopback-only API entrypoint for the Streamlit prototype.

The production ``api.main`` entrypoint is unchanged. This process uses a
prototype-only corpus registry and exposes a separate, authenticated-by-key
document-ingestion route.
"""

import hmac
import ipaddress
import os

from starlette.responses import JSONResponse

from src.runtime_config import load_runtime_env

# Typed JSON citations for the Qwen reader routes are opt-in here
# (MMR_PROTOTYPE_TYPED_READER_CONTRACT=1): the live runs used the plain prompts.
# The setting is process-local to this entrypoint.
load_runtime_env()
# A maximum-size AV build is 70 MiB of files and roughly 94 MiB after JSON
# base64 encoding. Raise only this isolated, loopback-only process's request
# body ceiling so its documented decoded-upload limits are reachable. The
# ingestion layer still enforces per-file, aggregate, storage, duration, and
# segment caps before indexing.
try:
    _request_limit_mib = float(os.environ.get("MMR_MAX_REQUEST_MB", "64"))
except ValueError as exc:
    raise RuntimeError("MMR_MAX_REQUEST_MB must be numeric for the prototype API") from exc
if _request_limit_mib < 100:
    os.environ["MMR_MAX_REQUEST_MB"] = "100"

from src.prototype.ingestion import PROTOTYPE_ROOT

# The prototype may read only the configured media roots plus its own uploaded
# originals and derived segment assets. This is process-local and does not edit
# config/runtime.env or the shared gateway environment.
media_roots = [item for item in os.environ.get("MMR_MEDIA_ROOTS", "").split(os.pathsep) if item]
media_roots.extend([
    str((PROTOTYPE_ROOT / "uploads").resolve()),
    str((PROTOTYPE_ROOT / "derived").resolve()),
])
os.environ["MMR_MEDIA_ROOTS"] = os.pathsep.join(dict.fromkeys(media_roots))
if os.environ.get("MMR_PROTOTYPE_TYPED_READER_CONTRACT", "0").strip().lower() in {
    "1", "true", "yes", "on"
}:
    os.environ.setdefault("MMR_READER_TYPED_CONTRACT", "typed_answer_citations_v1")

if os.environ.get("MMR_PRINCIPALS_FILE", "").strip():
    # The prototype API manages every corpus with one key; it has no notion of a caller's permissions.
    raise RuntimeError("The prototype API cannot run with MMR_PRINCIPALS_FILE; serve permissions from api.main")

PROTOTYPE_API_KEY = os.environ.get("MMR_PROTOTYPE_API_KEY", "").strip()
if len(PROTOTYPE_API_KEY) < 24:
    raise RuntimeError("Set MMR_PROTOTYPE_API_KEY to a random value of at least 24 characters before starting the prototype API")

from src.prototype.ingestion import ensure_prototype_registry

os.environ["MMR_CORPUS_REGISTRY"] = str(ensure_prototype_registry())

from fastapi import Depends  # noqa: E402

from api.main import app  # noqa: E402
from api.routes.prototype_ingestion import router as prototype_ingestion_router  # noqa: E402
from api.security import require_api_key  # noqa: E402

app.include_router(
    prototype_ingestion_router,
    prefix="/prototype",
    tags=["Local Prototype Ingestion"],
    dependencies=[Depends(require_api_key)],
)


class LoopbackOnlyMiddleware:
    """Keep every route in the dedicated prototype process private to localhost."""

    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            client = scope.get("client")
            try:
                address = ipaddress.ip_address(client[0] if client else "")
            except ValueError:
                address = None
            if address is None or not address.is_loopback:
                response = JSONResponse(
                    {"detail": "The prototype API accepts loopback connections only."}, status_code=403
                )
                await response(scope, receive, send)
                return
            headers = {key.lower(): value for key, value in scope.get("headers", [])}
            supplied = headers.get(b"x-prototype-api-key", b"").decode("utf-8", "replace")
            if not hmac.compare_digest(supplied.encode("utf-8"), PROTOTYPE_API_KEY.encode("utf-8")):
                response = JSONResponse({"detail": "A valid prototype API key is required."}, status_code=401)
                await response(scope, receive, send)
                return
        await self.application(scope, receive, send)


app.add_middleware(LoopbackOnlyMiddleware)
