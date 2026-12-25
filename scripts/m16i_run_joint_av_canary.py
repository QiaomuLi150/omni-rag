#!/usr/bin/env python3
"""Run the bounded direct MiniCPM joint-AV engineering canary.

This is deliberately not an AVQA evaluator.  It sends four matched visual-only
and joint audio-video pairs (eight total generations) for a project-owned
synthetic fixture, with no retry after a started request.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
import wave
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import avsync


QUESTIONS = [
    "At the moments with three tones, which tone has the highest pitch: 220 Hz, 440 Hz, 880 Hz, or no tone?",
    "How many tones are played in the audio portion of the excerpt: one, two, three, or none?",
    "What is the pitch of the middle-frequency tone: 220 Hz, 440 Hz, 880 Hz, or unknown?",
    "At the start of the excerpt, what appears visually on the slide: the hash-table chart, a photograph, a blank screen, or unknown?",
]
MAX_GENERATIONS = 8


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _get_json(url: str) -> Dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "omni-rag-m16i-canary"})
    with urllib.request.urlopen(request, timeout=20.0) as response:
        return {"http_status": int(response.status), "body": json.loads(response.read().decode("utf-8"))}


def _post_json(url: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "User-Agent": "omni-rag-m16i-canary"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return {
                "http_status": int(response.status),
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "body": json.loads(response.read().decode("utf-8")),
            }
    except urllib.error.HTTPError as exc:
        return {
            "http_status": int(exc.code),
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "error_type": "HTTPError",
            "error": exc.read().decode("utf-8", errors="replace")[:2000],
        }
    except Exception as exc:  # a started request is never retried
        return {
            "http_status": None,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _media_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    parts: List[Dict[str, Any]] = []
    for message_index, message in enumerate(payload.get("messages") or []):
        for part_index, part in enumerate(message.get("content") or []):
            kind = part.get("type")
            item: Dict[str, Any] = {"message_index": message_index, "part_index": part_index, "type": kind}
            if kind == "image_url":
                value = str((part.get("image_url") or {}).get("url") or "")
                raw = base64.b64decode(value.split(",", 1)[1]) if value.startswith("data:") else b""
                item.update({"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest() if raw else None})
            elif kind == "audio_url":
                path = Path(str((part.get("audio_url") or {}).get("url") or ""))
                with wave.open(str(path), "rb") as audio:
                    item.update({
                        "path": str(path),
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                        "sample_rate": audio.getframerate(),
                        "frames": audio.getnframes(),
                        "duration_s": round(audio.getnframes() / float(audio.getframerate()), 6),
                        "channels": audio.getnchannels(),
                    })
            parts.append(item)
    return {"message_count": len(payload.get("messages") or []), "parts": parts}


def _visual_payload(joint_payload: Dict[str, Any]) -> Dict[str, Any]:
    payload = deepcopy(joint_payload)
    for message in payload["messages"]:
        message["content"] = [part for part in message["content"] if part.get("type") != "audio_url"]
    return payload


def _answer(body: Dict[str, Any]) -> str | None:
    choices = body.get("choices") or []
    if not choices:
        return None
    return str(((choices[0].get("message") or {}).get("content") or "")).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8004")
    parser.add_argument("--start", type=float, default=99.5)
    parser.add_argument("--end", type=float, default=105.5)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()

    source = args.source.expanduser().resolve(strict=True)
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "fixture").mkdir(parents=True, exist_ok=True)
    (output / "cases").mkdir(parents=True, exist_ok=True)

    before = _get_json(args.endpoint.rstrip("/") + "/health")
    health_body = before.get("body") or {}
    if health_body.get("status") != "healthy":
        raise SystemExit(f"provider is not healthy: {health_body}")
    # Keep the exact observed model in the artifact, but refuse an unknown
    # service rather than silently treating another model as MiniCPM-o.
    expected_models = {"openbmb/MiniCPM-o-4_5", "openbmb/MiniCPM-o_4_5"}
    if health_body.get("model_id") not in expected_models:
        raise SystemExit(f"unexpected provider model: {health_body.get('model_id')}")

    fixture_started = time.perf_counter()
    clip = avsync.assemble_clip_segments(
        source,
        [(args.start, args.end)],
        output / "fixture",
        lecture_id="m16i_project_owned_p2_synthetic_tones",
        step_s=1.0,
        question_tokens=80,
    )
    joint_base = avsync.build_minicpmo_payload(clip, QUESTIONS[0], max_tokens=96, layout="per_message")
    joint_base["num_beams"] = 1
    contract = avsync.server_contract(Path(__file__).resolve().parents[1] / "deploy" / "minicpmo45" / "server.py")
    avsync.check_contract(joint_base, contract)
    verified = avsync.verify_payload(joint_base, clip)
    for question in QUESTIONS:
        # Rebuild the prompt-bearing payload so both arms use exactly the same
        # question while retaining the same already-materialized media parts.
        joint = avsync.build_minicpmo_payload(clip, question, max_tokens=96, layout="per_message")
        joint["num_beams"] = 1
        visual = _visual_payload(joint)
        joint_media = [(p["type"], p.get("sha256")) for p in _media_summary(joint)["parts"] if p["type"] in {"image_url", "audio_url"}]
        base_media = [(p["type"], p.get("sha256")) for p in _media_summary(joint_base)["parts"] if p["type"] in {"image_url", "audio_url"}]
        if joint_media != base_media:
            raise SystemExit("joint media changed across questions")
        pair_index = QUESTIONS.index(question) + 1
        for arm, payload in (("visual_only", visual), ("joint_av", joint)):
            record_path = output / "cases" / f"case_{pair_index:02d}_{arm}.json"
            if record_path.exists():
                prior = json.loads(record_path.read_text(encoding="utf-8"))
                if prior.get("state") == "started":
                    raise SystemExit(f"refusing replay of uncertain request: {record_path}")
                continue
            request_id = f"m16i_canary_case_{pair_index:02d}_{arm}"
            started = {
                "state": "started",
                "request_id": request_id,
                "case_index": pair_index,
                "arm": arm,
                "question": question,
                "provider_endpoint": args.endpoint,
                "source_sha256": _sha256(source),
                "clip_manifest": clip.manifest(),
                "payload_media_summary": _media_summary(payload),
                "generation_config": {"max_tokens": 96, "temperature": 0.0, "num_beams": 1},
                "fixture_preparation_ms": round((time.perf_counter() - fixture_started) * 1000.0, 2),
                "started_at_unix": time.time(),
            }
            _write_json(record_path, started)
            result = _post_json(args.endpoint.rstrip("/") + "/v1/chat/completions", payload, args.timeout)
            completed = {
                **started,
                "state": "completed" if result.get("http_status") == 200 and result.get("body") else "failed",
                "provider_result": {
                    "http_status": result.get("http_status"),
                    "elapsed_ms": result.get("elapsed_ms"),
                    "model": (result.get("body") or {}).get("model"),
                    "answer": _answer(result.get("body") or {}),
                    "finish_reason": ((result.get("body") or {}).get("choices") or [{}])[0].get("finish_reason"),
                    "error_type": result.get("error_type"),
                    "error": result.get("error"),
                },
                "completed_at_unix": time.time(),
            }
            _write_json(record_path, completed)
            print(json.dumps({"request_id": request_id, "state": completed["state"], "status": result.get("http_status"), "elapsed_ms": result.get("elapsed_ms")}))

    after = _get_json(args.endpoint.rstrip("/") + "/health")
    summary = {
        "schema": "omni-rag-m16i-joint-av-engineering-canary-v1",
        "status": "COMPLETED_NO_REPLAY",
        "source": str(source),
        "source_sha256": _sha256(source),
        "provider_before": before,
        "provider_after": after,
        "provider_served_delta": int((after.get("body") or {}).get("served_requests", 0) or 0) - int((before.get("body") or {}).get("served_requests", 0) or 0),
        "expected_generations": MAX_GENERATIONS,
        "arms": ["visual_only", "joint_av"],
        "pair_count": len(QUESTIONS),
        "joint_payload_contract": {"server": contract, "verified": verified},
        "visual_and_joint_share_frames": True,
        "visual_arm_audio_parts": 0,
        "joint_arm_audio_parts_per_step": 1,
        "note": "Engineering canary over project-owned synthetic media; not an AVQA benchmark result and not evidence of causal audio use.",
    }
    _write_json(output / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
