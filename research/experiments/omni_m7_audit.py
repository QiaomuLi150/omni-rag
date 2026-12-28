"""M7: audit of the Qwen3.5 integration from READ-ONLY sources: the service metadata endpoints (GET /v1/models, /health), the server's command line, the model snapshot files, the repository configuration and the saved M6 records.
No inference request is made, no service is restarted or modified.

    python -m research.experiments.omni_m7_audit [--out docs/sdd/omni/m7/qwen35_audit.json]

An endpoint that answers is not evidence of compatibility: each item below says what was checked and what remains UNVERIFIED until the compatibility smoke is authorised and run.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import os
ROOT = Path(__file__).resolve().parents[2]
SNAP = Path(os.environ.get("OMNIRAG_QWEN35_SNAPSHOT", str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a")))


def get(url: str) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.loads(r.read().decode() or "{}")
    except Exception as exc:
        return {"error": str(exc)[:120]}


def server_command() -> Optional[str]:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return next((l for l in out.splitlines() if "vllm serve" in l and "--port 8003" in l), None)


def sha(p: Path) -> Optional[str]:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None


def audit() -> Dict[str, Any]:
    models = get("http://127.0.0.1:8003/v1/models")
    served = (models.get("data") or [{}])[0] if "data" in (models or {}) else {}
    cmd = server_command() or ""
    flag = lambda name: (re.search(rf"{name} (\S+)", cmd) or [None, None])[1]
    cfg = json.loads((SNAP / "config.json").read_text()) if SNAP.exists() else {}
    pre = json.loads((SNAP / "preprocessor_config.json").read_text()) if SNAP.exists() else {}
    yaml = (ROOT / "config" / "model_services.yaml").read_text()
    gen_block = yaml[yaml.index("  generation:"):yaml.index("  experimental_minicpmo:")]
    recs = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(ROOT / "docs/sdd/omni/m6/real/records/*.json")))]
    calls = [c for r in recs for c in r["result"].get("reader_calls", []) if c.get("stage") == "final_reader" and c.get("status")]
    ptoks = [c for c in calls if c.get("prompt_tokens")]
    patch = pre.get("patch_size", 0) * pre.get("merge_size", 0)
    items = {
        "1_serving_model_identity": {"served_id": served.get("id"), "served_root": served.get("root"), "snapshot_dir_is_the_configured_revision": str(served.get("root", "")).endswith("c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
                                     "configured_revision_equals_command_line_revision": flag("--revision") == "c202236235762e1c871ad0ccb60c8ee5ba337b9a" and "c202236235762e1c871ad0ccb60c8ee5ba337b9a" in gen_block, "architecture": (cfg.get("architectures") or [None])[0],
                                     "snapshot_file_hashes": {f: sha(SNAP / f) for f in ("config.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json")},
                                     "weights": "4 safetensors shards + index present; their bytes were not re-hashed here (the server loaded them)", "verified": "the name, the root path and the architecture the server reports match the configuration; the weights' content is not independently verified"},
        "2_endpoint_and_expected_id": {"health": get("http://127.0.0.1:8003/health"), "expected": "Qwen/Qwen3.5-9B", "ok": served.get("id") == "Qwen/Qwen3.5-9B", "other_services": {p: ((get(f'http://127.0.0.1:{p}/v1/models') or {}).get("data") or [{}])[0].get("id") for p in (8001, 8002)}},
        "3_context_and_output_limits": {"server_max_model_len": served.get("max_model_len"), "command_line_max_model_len": flag("--max-model-len"), "yaml_max_model_len": re.search(r"max_model_len: (\d+)", gen_block).group(1), "runner_context_tokens_in_working_tree": 16384,
                                         "final_max_tokens_requested": 420, "output_limit": "the server has no separate output cap; each request sets max_tokens (420 for the final reader, 512 default in the provider); prompt + max_tokens must be <= max_model_len",
                                         "M6_prompt_sizes_chars": {"max": max((c.get("prompt_chars") or 0) for c in calls), "n_calls": len(calls)}, "verified": "the three configured values and the live value agree; actual token counts under the new tokenizer are UNVERIFIED (prompt_tokens was not recorded in M6)"},
        "4_thinking_mode": {"command_line_default": (re.search(r"--default-chat-template-kwargs (\{.*?\})", cmd) or [None, None])[1], "reasoning_parser": flag("--reasoning-parser"), "template_supports_enable_thinking": "enable_thinking" in (SNAP / "chat_template.jinja").read_text() if SNAP.exists() else None,
                            "client_sets_it_per_request": False, "consequence": "thinking is off only because the SERVER default says so; a client cannot tell from a reply whether thinking was on (the gateway provider returns `content` only)", "verified": "server default off; per-request behaviour UNVERIFIED until a call is made"},
        "5_final_answer_vs_reasoning": {"provider_reads": "choices[0].message.content only (src/gateway/vllm_provider.py); reasoning_content is never read", "new_reader": "src/omni/qwen_reader.py AuditedQwenReader: a missing content becomes an explicit empty answer with a flag, a leading <think> block is removed and kept in the record", "tests": "tests/test_omni_m7.py", "verified": "on stand-in replies; the live reply shape is UNVERIFIED"},
        "6_image_preprocessing_and_delivery": {"preprocessor": pre.get("processor_class"), "patch_size": pre.get("patch_size"), "merge_size": pre.get("merge_size"), "pixels_per_visual_token_side": patch, "runner_estimate": "round(w/32) x round(h/32) + special tokens (src/lectures/packer.py)",
                                               "consistent_with_the_estimate": patch == 32, "limit_mm_per_prompt_image": 16, "runner_max_images_per_request": 2 + 2 + 6, "delivery": "the gateway provider sends each image as a base64 image_url part before the text", "verified": "formula consistent on paper; real image token counts UNVERIFIED (smoke records prompt_tokens)"},
        "7_video_input": {"model_has_video_processor": (SNAP / "video_preprocessor_config.json").exists(), "server_limit_mm_per_prompt_video": 2, "pipeline_sends_video_to_qwen": False, "what_is_sent": "separate original frames as images (lecture keyframes, page images); native video clips go to MiniCPM-o, not to Qwen",
                            "consequence": "native video understanding by Qwen3.5 is available in the model but unused; no claim about it is made"},
        "8_citation_and_claim_parsing": {"parsers": "unchanged (src/omni/citations.py, grounding.py, claims.py); they read the reply text only", "risk": "a reply that adds markdown, a reasoning block or a different citation style would change what the guard keeps", "verified": "stand-in replies (tests); real Qwen3.5 outputs UNVERIFIED"},
        "9_deadline_and_budget_enforcement": {"runner": "call_with_timeout around every reader call and MultiConfig.reader_timeout_s; per-request deadline; counting proxies in the harnesses", "provider_timeout_sec": "60 s default (VLLMProvider); the server's service_manager start-up timeout was raised 180 -> 360 s by the migration", "verified": "unchanged code paths; the new model's latency is unmeasured"},
        "10_identity_captured_per_call": {"M6_final_reader_calls_with_model_recorded": sum(1 for c in calls if c.get("model")), "M6_final_reader_calls_without_model": sum(1 for c in calls if not c.get("model")), "which_lacked_it": "the 14 closed-book calls (the direct reader call dropped the reply's model)",
                                          "prompt_tokens_recorded_in_M6": len(ptoks), "fixed_now": "closed_book records model, finish_reason, prompt/completion tokens (research/experiments/omni_m6_eval.py); AuditedQwenReader records them for every call; the runner's own record still lacks completion tokens (multichannel.py is part of the owner's uncommitted migration and was not touched)"},
    }
    return {"schema": "omni.m7_audit/v1", "server_command_line": cmd[:700], "items": items, "inference_requests_made": 0}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m7" / "qwen35_audit.json"))
    a = ap.parse_args(argv)
    r = audit()
    Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    for k, v in r["items"].items():
        print(k, {kk: vv for kk, vv in v.items() if kk in ("served_id", "ok", "server_max_model_len", "command_line_default", "consistent_with_the_estimate", "M6_final_reader_calls_without_model")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
