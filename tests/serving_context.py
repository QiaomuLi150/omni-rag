"""The serving context limit the CURRENT configuration declares: candidate 2 (config/eval_candidate_2_qwen35.json, written from config/model_services.yaml).  Tests of current behaviour derive their stand-in server's limit from
here; tests of historical M6 behaviour pin 8192 explicitly (M6 ran on a server with --max-model-len 8192)."""

import json
from pathlib import Path

CANDIDATE_2 = Path(__file__).resolve().parents[1] / "config" / "eval_candidate_2_qwen35.json"
PACKAGED_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "serving_context.json"
M6_CONTEXT = 8192


def serving_context() -> int:
    # The source-only release archive excludes the historical evaluation
    # profile. Its sanitized fixture contains only the already-pinned context
    # limit and keeps these deterministic prompt tests runnable offline.
    path = CANDIDATE_2 if CANDIDATE_2.exists() else PACKAGED_FIXTURE
    return int(json.loads(path.read_text())["omni"]["deployment"]["max_model_len"])
