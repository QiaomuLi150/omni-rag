"""
Experimental Client Abstraction for MiniCPM-o 4.5 Service (Milestone P23A-0).
NOT connected to production routing. Feature flagged OFF by default via MMR_ENABLE_MINICPMO=false.
"""

from __future__ import annotations

import os
import json
import hashlib
import time
import base64
import itertools
import threading
import tempfile
import shutil
from io import BytesIO
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
import urllib.request
import urllib.error

# Feature flags & defaults (OFF by default)
ENABLE_MINICPMO = os.environ.get("MMR_ENABLE_MINICPMO", "false").lower() in ("true", "1", "yes")
MINICPMO_BASE_URL = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")


def parse_endpoints(value: Optional[str]) -> List[str]:
    """MMR_MINICPMO_BASE_URL may name several instances, separated by commas."""
    endpoints = [item.strip().rstrip("/") for item in str(value or "").split(",") if item.strip()]
    return endpoints or ["http://127.0.0.1:8004"]


# Each MiniCPM-o instance serves one request at a time, so requests in this
# process go to the instance with the fewest of them in flight.
_IN_FLIGHT: Dict[str, int] = {}
_IN_FLIGHT_LOCK = threading.Lock()
_TIE_BREAK = itertools.count()


def in_flight() -> Dict[str, int]:
    with _IN_FLIGHT_LOCK:
        return dict(_IN_FLIGHT)


# Custom Exception Hierarchy
class MiniCPMOError(Exception):
    """Base exception for MiniCPM-o client."""
    pass


class MiniCPMOConnectionError(MiniCPMOError):
    """Raised when connection to MiniCPM-o service fails."""
    pass


class MiniCPMOHealthCheckError(MiniCPMOError):
    """Raised when MiniCPM-o /health probe fails or reports unhealthy."""
    pass


class MiniCPMOTimeoutError(MiniCPMOError):
    """Raised when request to MiniCPM-o times out."""
    pass


class MiniCPMOBackendError(MiniCPMOError):
    """Raised on 500 error, CUDA OOM, or backend engine failure."""
    pass


class MiniCPMOInvalidMediaError(MiniCPMOError):
    """Raised on 400 error due to invalid media file or encoding."""
    pass


class MiniCPMOMalformedResponseError(MiniCPMOError):
    """Raised when backend returns invalid JSON or missing expected fields."""
    pass


class MiniCPMOProviderResponse(dict):
    """Decoded provider body with client-observed transport metadata."""

    def __init__(self, payload, *, provider_status=None, provider_response_sha256=None,
                 provider_call_count=1, provider_call_count_exact=True):
        super().__init__(payload)
        self.provider_status = provider_status
        self.provider_response_sha256 = provider_response_sha256
        self.provider_call_count = provider_call_count
        self.provider_call_count_exact = provider_call_count_exact


def _attach_provider_attempt(error, *, count=1, exact=True, status=None,
                             response_sha256=None, classification=None):
    error.provider_call_count = count
    error.provider_call_count_exact = bool(exact)
    error.provider_status = status
    error.provider_response_sha256 = response_sha256
    if classification:
        error.provider_response_classification = classification
    return error


class MiniCPMOClient:
    """
    Experimental client for communicating with the local MiniCPM-o 4.5 service.
    Binds strictly to endpoints exposed by deploy/minicpmo45/server.py.
    """

    def __init__(self, base_url: str | None = None, timeout: float = 60.0, num_beams: int | None = None):
        self.base_urls = parse_endpoints(base_url or os.environ.get("MMR_MINICPMO_BASE_URL") or MINICPMO_BASE_URL)
        self.base_url = self.base_urls[0]
        self.timeout = timeout
        # Beam width for deterministic requests.  None leaves the choice to the
        # server; MMR_MINICPM_NUM_BEAMS sets it for every client.
        env_beams = os.environ.get("MMR_MINICPM_NUM_BEAMS", "").strip()
        self.num_beams = num_beams if num_beams is not None else (int(env_beams) if env_beams else None)

    def _with_beams(self, payload: Dict[str, Any], num_beams: Optional[int]) -> Dict[str, Any]:
        beams = num_beams if num_beams is not None else self.num_beams
        if beams is not None:
            payload["num_beams"] = int(beams)
        return payload

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Send to the least busy instance; an instance that cannot be reached is skipped."""
        from src.gateway.minicpm_budget import current_budget
        budget = current_budget()
        if budget is not None:
            # One reservation is one transport attempt. Never fail over/replay
            # an ambiguous sent request inside a budgeted workflow.
            import hashlib
            return budget.invoke(endpoint, lambda: self._post_once(endpoint, payload),
                                 request_sha256=hashlib.sha256(json.dumps(payload).encode('utf-8')).hexdigest())
        tie = next(_TIE_BREAK)
        with _IN_FLIGHT_LOCK:
            n = len(self.base_urls)
            order = sorted(range(n), key=lambda i: (_IN_FLIGHT.get(self.base_urls[i], 0), (i - tie) % n))
        last_error: Optional[MiniCPMOError] = None
        attempts = 0
        for index in order:
            base = self.base_urls[index]
            attempts += 1
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT[base] = _IN_FLIGHT.get(base, 0) + 1
            try:
                response = self._post_to(base, endpoint, payload)
                response.provider_call_count = attempts
                response.provider_call_count_exact = True
                return response
            except MiniCPMOError as exc:
                _attach_provider_attempt(
                    exc,
                    count=attempts,
                    exact=True,
                    status=getattr(exc, "provider_status", None),
                    response_sha256=getattr(exc, "provider_response_sha256", None),
                    classification=getattr(exc, "provider_response_classification", None),
                )
                if isinstance(exc, MiniCPMOConnectionError):
                    last_error = exc
                else:
                    raise
            finally:
                with _IN_FLIGHT_LOCK:
                    _IN_FLIGHT[base] -= 1
        if last_error is not None:
            raise last_error  # every instance was unreachable
        raise MiniCPMOConnectionError("no MiniCPM provider endpoint was attempted")

    def _post_once(self, endpoint, payload):
        tie = next(_TIE_BREAK)
        with _IN_FLIGHT_LOCK:
            n = len(self.base_urls)
            index = min(range(n), key=lambda i: (_IN_FLIGHT.get(self.base_urls[i], 0), (i-tie) % n))
            base = self.base_urls[index]
            _IN_FLIGHT[base] = _IN_FLIGHT.get(base, 0) + 1
        try:
            result = self._post_to(base, endpoint, payload)
            if endpoint.startswith('/generate_') and (not isinstance(result, dict) or 'text' not in result):
                error = MiniCPMOMalformedResponseError('MiniCPM generation response lacks text')
                raise _attach_provider_attempt(
                    error,
                    count=getattr(result, "provider_call_count", 1),
                    exact=getattr(result, "provider_call_count_exact", True),
                    status=getattr(result, "provider_status", None),
                    response_sha256=getattr(result, "provider_response_sha256", None),
                    classification="INCOMPLETE_PROVIDER_CONTENT",
                )
            return result
        finally:
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT[base] -= 1

    def _post_to(self, base_url: str, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{base_url}{endpoint}"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "MiniCPMOClient"}
        )
        try:
            from src.gateway.minicpm_budget import current_budget, note_model_post
            budget = current_budget()
            timeout = self.timeout
            if budget is not None and budget.deadline_at is not None:
                timeout = min(timeout, max(0.001, budget.deadline_at-budget.clock()))
            note_model_post("minicpm")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_bytes = resp.read()
                response_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                try:
                    raw = raw_bytes.decode("utf-8")
                except UnicodeDecodeError as e:
                    error = MiniCPMOMalformedResponseError("MiniCPM response is not valid UTF-8")
                    raise _attach_provider_attempt(
                        error, count=1, exact=True, status=getattr(resp, "status", None),
                        response_sha256=response_sha256,
                        classification="UNPARSEABLE_PROVIDER_ENVELOPE",
                    ) from e
                try:
                    decoded = json.loads(raw)
                except Exception as e:
                    error = MiniCPMOMalformedResponseError(f"Failed to parse JSON response: {e}, raw: {raw[:200]}")
                    raise _attach_provider_attempt(
                        error,
                        count=1,
                        exact=True,
                        status=getattr(resp, "status", None),
                        response_sha256=response_sha256,
                        classification="UNPARSEABLE_PROVIDER_ENVELOPE",
                    )
                if not isinstance(decoded, dict):
                    error = MiniCPMOMalformedResponseError("MiniCPM response envelope must be an object")
                    raise _attach_provider_attempt(
                        error, count=1, exact=True, status=getattr(resp, "status", None),
                        response_sha256=response_sha256,
                        classification="INCOMPLETE_PROVIDER_ENVELOPE",
                    )
                return MiniCPMOProviderResponse(
                    decoded,
                    provider_status=getattr(resp, "status", None),
                    provider_response_sha256=response_sha256,
                )
        except MiniCPMOError:
            raise
        except urllib.error.HTTPError as e:
            err_raw = e.read()
            err_body = err_raw.decode("utf-8", errors="replace")
            response_sha256 = hashlib.sha256(err_raw).hexdigest()
            if e.code == 400:
                error = MiniCPMOInvalidMediaError(f"HTTP 400 Invalid Media / Request: {err_body}")
            elif e.code == 500 or e.code == 503:
                error = MiniCPMOBackendError(f"HTTP {e.code} Backend Error / OOM: {err_body}")
            else:
                error = MiniCPMOError(f"HTTP {e.code} Error: {err_body}")
            raise _attach_provider_attempt(error, count=1, exact=True, status=e.code,
                                           response_sha256=response_sha256,
                                           classification="PROVIDER_HTTP_ERROR")
        except urllib.error.URLError as e:
            if "timed out" in str(e).lower():
                error = MiniCPMOTimeoutError(f"Request to {url} timed out after {self.timeout}s: {e}")
            else:
                error = MiniCPMOConnectionError(f"Connection failed to {url}: {e}")
            raise _attach_provider_attempt(error, count=1, exact=True, classification="PROVIDER_INTERRUPTED")
        except TimeoutError as e:
            error = MiniCPMOTimeoutError(f"Request to {url} timed out after {self.timeout}s: {e}")
            raise _attach_provider_attempt(error, count=1, exact=True, classification="PROVIDER_INTERRUPTED")
        except Exception as e:
            if hasattr(e, "provider_call_count"):
                raise
            error = MiniCPMOError(f"Unexpected error calling {url}: {e}")
            raise _attach_provider_attempt(error, count=1, exact=True)

    def health(self) -> Dict[str, Any]:
        """Status of the first healthy instance; raises if none is healthy."""
        last_error: Optional[Exception] = None
        for base in self.base_urls:
            try:
                return self._health_of(base)
            except MiniCPMOError as exc:
                last_error = exc
        raise last_error

    def _health_of(self, base_url: str) -> Dict[str, Any]:
        url = f"{base_url}/health"
        req = urllib.request.Request(url, headers={"User-Agent": "MiniCPMOClient"})
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") != "healthy":
                    raise MiniCPMOHealthCheckError(f"Service returned unhealthy status: {data}")
                return data
        except (MiniCPMOHealthCheckError, MiniCPMOConnectionError, MiniCPMOTimeoutError):
            raise
        except urllib.error.HTTPError as e:
            raise MiniCPMOHealthCheckError(f"Health check failed with HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}")
        except urllib.error.URLError as e:
            raise MiniCPMOConnectionError(f"Could not connect to health endpoint at {url}: {e}")
        except Exception as e:
            raise MiniCPMOError(f"Health probe error: {e}")

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send plain text prompt to /generate_text."""
        payload = {
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature
        }
        res = self._post("/generate_text", self._with_beams(payload, num_beams))
        if "text" not in res:
            raise MiniCPMOMalformedResponseError(f"Missing 'text' field in response: {res}")
        return res

    def generate_image(
        self,
        prompt: str,
        image_path: Optional[str] = None,
        image_base64: Optional[str] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send image and prompt to /generate_image."""
        payload = {
            "prompt": prompt,
            "image_path": image_path,
            "image_base64": image_base64,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature
        }
        res = self._post("/generate_image", self._with_beams(payload, num_beams))
        if "text" not in res:
            raise MiniCPMOMalformedResponseError(f"Missing 'text' field in response: {res}")
        return res

    def generate_audio(
        self,
        prompt: str,
        audio_path: Optional[str] = None,
        audio_base64: Optional[str] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send native audio and prompt to /generate_audio."""
        payload = {
            "prompt": prompt,
            "audio_path": audio_path,
            "audio_base64": audio_base64,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature
        }
        res = self._post("/generate_audio", self._with_beams(payload, num_beams))
        if "text" not in res:
            raise MiniCPMOMalformedResponseError(f"Missing 'text' field in response: {res}")
        return res

    def generate_timestamped_audio_windows(
        self,
        prompt: str,
        windows: List[Dict[str, Any]],
        max_new_tokens: int = 220,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send up to four authenticated, ordered audio windows in one POST.

        This explicit experimental method uses the deployed OpenAI-compatible
        audio_url parser. It refuses multi-endpoint clients, incomplete source
        coverage, altered WAV files, or missing paths before dispatch. It then
        makes exactly one transport attempt through ``_post_once``: no endpoint
        failover, retry, or resend is possible from this method.
        """
        if len(self.base_urls) != 1:
            raise MiniCPMOError("timestamped audio requires exactly one configured provider endpoint")
        if not isinstance(windows, list) or not 1 <= len(windows) <= 4:
            raise MiniCPMOError("timestamped audio requires one to four windows")
        if not 1 <= int(max_new_tokens) <= 220:
            raise MiniCPMOError("timestamped audio generation ceiling must be in [1, 220]")
        if float(temperature) != 0.0:
            raise MiniCPMOError("timestamped audio pilot requires temperature 0")

        content: List[Dict[str, Any]] = [{
            "type": "text",
            "text": "The following audio parts are contiguous windows of one source recording, in source order. "
                    "Each window label is an application-measured source-relative interval. Do not invent or extend timestamps.",
        }]
        source_id = None
        source_sha = None
        prior_end_frame = 0
        prior_end_s = 0.0
        total_frames = None
        for expected_index, window in enumerate(windows, 1):
            try:
                index = int(window["index"])
                start_frame, end_frame = int(window["start_frame"]), int(window["end_frame"])
                start_s, end_s = float(window["start_s"]), float(window["end_s"])
                sample_rate = int(window["sample_rate"])
                current_total_frames = int(window["total_frames"])
                current_id, current_sha = str(window["source_asset_id"]), str(window["source_sha256"])
                audio_path = Path(str(window["audio_path"])).resolve(strict=True)
                expected_file_sha = str(window["audio_sha256"])
            except (KeyError, TypeError, ValueError, OSError) as exc:
                raise MiniCPMOError(f"invalid timestamped audio window metadata: {type(exc).__name__}") from exc
            if index != expected_index or start_frame != prior_end_frame or end_frame <= start_frame:
                raise MiniCPMOError("timestamped audio windows are reordered, overlapping, or incomplete")
            if current_total_frames <= 0 or (total_frames is not None and current_total_frames != total_frames):
                raise MiniCPMOError("timestamped audio windows disagree about full source coverage")
            if sample_rate != 16000 or abs(start_s - start_frame / sample_rate) > 1e-7 or abs(end_s - end_frame / sample_rate) > 1e-7:
                raise MiniCPMOError("timestamped audio window timestamps do not match sample boundaries")
            if abs(start_s - prior_end_s) > 1e-7:
                raise MiniCPMOError("timestamped audio windows contain a time gap or overlap")
            if source_id is not None and (current_id != source_id or current_sha != source_sha):
                raise MiniCPMOError("timestamped audio windows do not share one authenticated source")
            if len(current_sha) != 64:
                raise MiniCPMOError("timestamped audio source SHA-256 is malformed")
            found_sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
            if found_sha != expected_file_sha:
                raise MiniCPMOError(f"timestamped audio window hash mismatch: part {index}")
            content.append({"type": "text", "text": f"[window={index}; source-relative {start_s:.6f}-{end_s:.6f} seconds]"})
            content.append({"type": "audio_url", "audio_url": {"url": str(audio_path)}})
            source_id, source_sha = current_id, current_sha
            total_frames = current_total_frames
            prior_end_frame, prior_end_s = end_frame, end_s
        if prior_end_frame != total_frames:
            raise MiniCPMOError("timestamped audio windows do not cover the full source waveform")
        content.append({"type": "text", "text": str(prompt)})
        payload: Dict[str, Any] = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(max_new_tokens),
            "temperature": 0.0,
        }
        payload = self._with_beams(payload, num_beams)
        started = time.perf_counter()
        from src.gateway.minicpm_budget import current_budget

        budget = current_budget()
        request_sha = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        body = (budget.invoke("/v1/chat/completions", lambda: self._post_once("/v1/chat/completions", payload), request_sha256=request_sha)
                if budget is not None else self._post_once("/v1/chat/completions", payload))
        choices = body.get("choices") or []
        if len(choices) != 1 or not isinstance(choices[0].get("message"), dict):
            raise MiniCPMOMalformedResponseError("timestamped audio response must contain one chat choice")
        text = str(choices[0]["message"].get("content") or "").strip()
        if not text:
            raise MiniCPMOMalformedResponseError("timestamped audio response has empty content")
        return {
            "text": text,
            "model": body.get("model"),
            "finish_reason": choices[0].get("finish_reason"),
            "usage": body.get("usage"),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "request_sha256": request_sha,
            "audio_window_count": len(windows),
            "source_asset_id": source_id,
            "source_sha256": source_sha,
        }

    def generate_video(
        self,
        prompt: str,
        video_path: str,
        max_frames: int = 8,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Send video file path and prompt to /generate_video."""
        payload = {
            "prompt": prompt,
            "video_path": video_path,
            "max_frames": max_frames,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature
        }
        res = self._post("/generate_video", self._with_beams(payload, num_beams))
        if "text" not in res:
            error = MiniCPMOMalformedResponseError(f"Missing 'text' field in response: {res}")
            raise _attach_provider_attempt(
                error,
                count=getattr(res, "provider_call_count", None),
                exact=getattr(res, "provider_call_count_exact", False),
                status=getattr(res, "provider_status", None),
                response_sha256=getattr(res, "provider_response_sha256", None),
                classification="INCOMPLETE_PROVIDER_CONTENT",
            )
        return res

    def generate_joint_video(
        self,
        prompt: str,
        video_path: str,
        max_frames: int = 8,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        num_beams: Optional[int] = None,
        intervals: Optional[List[List[float]]] = None,
        workdir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send one source video's synchronized frames and audio to ``/chat``.

        This is an explicit opt-in path.  ``/generate_video`` is intentionally
        left unchanged: its server contract samples frames only.  The joint
        path uses the existing ``avsync`` assembler and the server's
        ``image_url`` + ``audio_url`` message parts, so it fails closed when
        the source has no audio instead of silently degrading to video-only.
        """
        source = Path(video_path).expanduser().resolve(strict=True)
        if max_frames < 1:
            raise ValueError("max_frames must be positive")
        try:
            import cv2
            from src.lectures import avsync

            cap = cv2.VideoCapture(str(source))
            try:
                if not cap.isOpened():
                    raise ValueError(f"video cannot be decoded: {source}")
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            finally:
                cap.release()
            if fps <= 0 or frame_count <= 0:
                raise ValueError("video has no usable frames")
            duration = frame_count / fps
            selected = intervals or [[0.0, duration]]
            owned_workdir = workdir is None
            root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="omni_joint_av_"))
            root.mkdir(parents=True, exist_ok=True)
            # Bound the assembler's one-second step count to the requested
            # frame cap while retaining its source-time/audio alignment.
            context = (
                avsync.SCAFFOLD_TOKENS
                + avsync.ANSWER_TOKENS
                + max(1, len(prompt) // 4)
                + max_frames * avsync.step_tokens(1.0)
            )
            clip = avsync.assemble_clip(
                source,
                [(float(a), float(b)) for a, b in selected],
                root / "clip",
                lecture_id=source.stem,
                step_s=1.0,
                question_tokens=max(1, len(prompt) // 4),
                context=context,
            )
            payload = avsync.build_minicpmo_payload(
                clip, prompt, max_tokens=max_new_tokens, layout="per_message"
            )
            avsync.check_contract(payload, avsync.server_contract(Path(__file__).resolve().parents[1] / "deploy" / "minicpmo45" / "server.py"))
            summary = avsync.verify_payload(payload, clip)
            started = time.time()
            body = self._post("/v1/chat/completions", self._with_beams(payload, num_beams))
            choices = body.get("choices") or []
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise MiniCPMOMalformedResponseError(f"Missing chat choice in response: {body}")
            text = str(choices[0]["message"].get("content") or "").strip()
            if not text:
                raise MiniCPMOMalformedResponseError(f"Missing chat content in response: {body}")
            manifest = clip.manifest()
            return {
                "text": text,
                "latency_ms": round((time.time() - started) * 1000.0, 2),
                "frames_sampled": len(clip.steps),
                "video_seconds": clip.duration(),
                "audio_seconds": clip.duration(),
                "modality": "joint_av",
                "model": body.get("model"),
                "provider_call_count": getattr(body, "provider_call_count", None),
                "provider_call_count_exact": getattr(body, "provider_call_count_exact", False),
                "provider_status": getattr(body, "provider_status", None),
                "provider_response_sha256": getattr(body, "provider_response_sha256", None),
                "joint_av_delivery": {
                    "status": "VERIFIED_INPUT",
                    "steps": len(clip.steps),
                    "frames": len(clip.steps),
                    "audio_parts": len(clip.steps),
                    "source_sha256": _sha256_file(source),
                    "source_intervals_s": manifest["segments"],
                    "timestamp_mapping": [
                        {
                            "step_index": index,
                            "source_frame_timestamp_s": step["frame_time"],
                            "audio_start_s": step["audio_t0"],
                            "audio_end_s": step["audio_t1"],
                            "frame_sha256": step["frame_sha"],
                            "audio_sha256": step["audio_sha"],
                        }
                        for index, step in enumerate(manifest["steps"])
                    ],
                    "request_contract": summary,
                },
            }
        except MiniCPMOError:
            raise
        except Exception as exc:
            raise MiniCPMOInvalidMediaError(f"Joint audio-visual preparation failed: {exc}") from exc
        finally:
            # The caller may supply a durable evaluator work directory.  The
            # default request-local directory is removed after the post.
            if 'owned_workdir' in locals() and owned_workdir and 'root' in locals():
                shutil.rmtree(root, ignore_errors=True)


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
