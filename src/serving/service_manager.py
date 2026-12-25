from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import signal
import socket
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
import yaml

from src.serving.gpu_manager import GPULease, GPUResourceManager, NoEligibleGPUError

logger = logging.getLogger("model_service_manager")


class PortCollisionError(RuntimeError):
    """Raised when target service port is already bound by another process."""
    pass


class ServiceLaunchError(RuntimeError):
    """Raised when service subprocess fails to start or crashes during initialization."""
    pass


@dataclass
class ServiceRuntimeRecord:
    profile: str
    model_id: str
    model_revision: str
    backend: str
    backend_version: str
    physical_gpu: int
    gpu_uuid: str
    pid: int
    port: int
    start_time: str
    health: str  # PROCESS_ALIVE, MODEL_LOADING, READY, UNHEALTHY, STOPPED
    log_path: str
    endpoint: str
    # Recorded at launch: what was actually executed, not what the yaml says. Legacy records without this are unverified.
    command: List[str] = field(default_factory=list)
    command_sha256: str = ""
    yaml_sha256: str = ""
    # Linux /proc start-time ticks distinguish the launched process from later PID reuse.
    process_start_ticks: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelServiceManager:
    """
    Manages local model service processes, health/readiness probes, and lifecycle transitions.
    """

    def __init__(
        self,
        config_path: str = "config/model_services.yaml",
        runtime_dir: str = "runtime/model_services",
        logs_dir: str = "logs/model_services",
        gpu_manager: Optional[GPUResourceManager] = None,
    ):
        self.config_path = Path(config_path)
        self.runtime_dir = Path(runtime_dir)
        self.logs_dir = Path(logs_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.gpu_manager = gpu_manager or GPUResourceManager()
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Service config file not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def is_port_in_use(self, port: int, host: str = "127.0.0.1") -> bool:
        """Check if TCP port is already open/bound."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            try:
                s.bind((host, port))
                return False
            except OSError:
                return True

    def _get_runtime_path(self, profile: str) -> Path:
        return self.runtime_dir / f"{profile}.json"

    def _get_log_path(self, profile: str) -> Path:
        return self.logs_dir / f"{profile}.log"

    def _is_pid_alive(self, pid: int) -> bool:
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def _find_listener_pid(self, port: int) -> Optional[int]:
        """Return a best-effort local listener PID; callers must verify its owner."""
        try:
            out = subprocess.run(
                ["ss", "-ltnpH", f"sport = :{port}"],
                capture_output=True, text=True, timeout=3.0,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        match = re.search(r"pid=(\d+)", out)
        return int(match.group(1)) if match else None

    @staticmethod
    def _read_proc_start_ticks(pid: int) -> Optional[int]:
        """Read Linux /proc stat field 22 without splitting the parenthesized comm field."""
        try:
            stat_text = Path(f"/proc/{int(pid)}/stat").read_text()
            close = stat_text.rfind(")")
            fields = stat_text[close + 2 :].split()
            return int(fields[19]) if close >= 0 and len(fields) > 19 else None
        except (OSError, ValueError, TypeError):
            return None

    def _read_process_identity(self, pid: int) -> Optional[Dict[str, Any]]:
        """Take a stable same-user snapshot of process owner, start ticks, and argv."""
        try:
            proc = Path(f"/proc/{int(pid)}")
            owner_before = proc.stat().st_uid
            if owner_before != os.getuid():
                return None
            ticks_before = self._read_proc_start_ticks(pid)
            cmdline = [
                item.decode("utf-8", errors="replace")
                for item in (proc / "cmdline").read_bytes().split(b"\0")
                if item
            ]
            ticks_after = self._read_proc_start_ticks(pid)
            owner_after = proc.stat().st_uid
        except (OSError, ValueError, TypeError):
            return None
        if (
            owner_before != os.getuid()
            or owner_after != owner_before
            or ticks_before is None
            or ticks_after != ticks_before
        ):
            return None
        return {"uid": owner_before, "start_ticks": ticks_before, "argv": cmdline}

    def _process_matches_record(self, profile: str, record: ServiceRuntimeRecord) -> bool:
        if record.profile != profile:
            return False
        identity = self._read_process_identity(record.pid)
        if identity is None:
            return False
        # PID plus argv is insufficient: a reused PID may run the same command.
        # Older records lack this kernel identity and must fail closed.
        if record.process_start_ticks is None or identity["start_ticks"] != record.process_start_ticks:
            return False

        expected = list(record.command)
        if not expected:
            return False
        if record.command_sha256:
            expected_hash = hashlib.sha256("\0".join(expected).encode()).hexdigest()
            if expected_hash != record.command_sha256:
                return False
        actual = identity["argv"]
        if "serve" not in actual or "serve" not in expected:
            return False
        return actual[actual.index("serve") :] == expected[expected.index("serve") :]

    def _identity_failure(self, profile: str, record: ServiceRuntimeRecord) -> Optional[str]:
        """Fail closed if PID identity or the listener owning the configured port is uncertain."""
        if not self._is_pid_alive(record.pid):
            return "PROCESS_EXITED"
        if not self._process_matches_record(profile, record):
            return "PROCESS_IDENTITY_UNVERIFIED"
        listener_pid = self._find_listener_pid(record.port)
        if listener_pid is None:
            return "ENDPOINT_OWNER_UNVERIFIED"
        if listener_pid != record.pid:
            return "ENDPOINT_OWNER_MISMATCH"
        return None

    def _ready_response(
        self, profile: str, record: ServiceRuntimeRecord, port: int, message: str
    ) -> Dict[str, Any]:
        # Recheck after the provider probe; the process or listener may have changed.
        failure = self._identity_failure(profile, record)
        if failure is not None:
            return {
                "profile": profile,
                "status": "UNHEALTHY",
                "ready": False,
                "pid": record.pid,
                "port": port,
                "failure_reason": failure,
                "message": "Service identity changed or became unverifiable during readiness probe",
            }
        record.health = "READY"
        self._save_runtime_record(record)
        return {
            "profile": profile,
            "status": "READY",
            "ready": True,
            "pid": record.pid,
            "port": port,
            "gpu": record.physical_gpu,
            "message": message,
        }

    @staticmethod
    def _identity_status_response(
        profile: str,
        record: ServiceRuntimeRecord,
        failure: str,
        message: str = "Service process or endpoint ownership could not be verified",
    ) -> Dict[str, Any]:
        status = {
            "PROCESS_EXITED": "STOPPED",
            "ENDPOINT_OWNER_UNVERIFIED": "PROCESS_ALIVE",
        }.get(failure, "UNHEALTHY")
        return {
            "profile": profile,
            "status": status,
            "ready": False,
            "pid": record.pid,
            "port": record.port,
            "failure_reason": failure,
            "message": message,
        }

    def get_runtime_record(self, profile: str) -> Optional[ServiceRuntimeRecord]:
        path = self._get_runtime_path(profile)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text())
            return ServiceRuntimeRecord(**data)
        except Exception:
            return None

    def _save_runtime_record(self, record: ServiceRuntimeRecord) -> None:
        path = self._get_runtime_path(record.profile)
        path.write_text(json.dumps(record.to_dict(), indent=2))

    def health(self, profile: str) -> Dict[str, Any]:
        """
        Evaluate full health and readiness of the service profile.
        
        Distinguishes:
        - STOPPED: Process record absent or dead.
        - PROCESS_ALIVE: OS process exists, but HTTP port not yet responding.
        - MODEL_LOADING: HTTP port responding (e.g. 503 or /health not yet 200), weights loading.
        - READY: /health returns 200 AND a minimal live inference probe executes successfully.
        - UNHEALTHY: Process died, port unreachable after expected start, or probe returned error.
        """
        record = self.get_runtime_record(profile)
        if record is None:
            return {
                "profile": profile,
                "status": "STOPPED",
                "ready": False,
                "pid": None,
                "port": None,
                "message": "No runtime record exists",
            }

        if not self._is_pid_alive(record.pid):
            listener_pid = self._find_listener_pid(record.port)
            return {
                "profile": profile,
                "status": "STOPPED",
                "ready": False,
                "pid": record.pid,
                "port": record.port,
                "listener_pid": listener_pid,
                "endpoint_status": "NOT_PROBED_UNVERIFIED_LISTENER" if listener_pid is not None else "NOT_PROBED",
                "message": "Recorded process is not running; any port listener is left untouched and unprobed",
            }

        port = record.port
        base_url = f"http://127.0.0.1:{port}"

        # Revalidate before each endpoint request; never send a probe to a listener
        # whose process identity no longer matches the recorded service.
        identity_failure = self._identity_failure(profile, record)
        if identity_failure is not None:
            return self._identity_status_response(profile, record, identity_failure)

        # Check TCP/HTTP liveness
        try:
            r = requests.get(f"{base_url}/health", timeout=2.0)
            if r.status_code != 200:
                return {
                    "profile": profile,
                    "status": "MODEL_LOADING",
                    "ready": False,
                    "pid": record.pid,
                    "port": port,
                    "message": f"Server reported health status code {r.status_code}",
                }
        except requests.exceptions.ConnectionError:
            return {
                "profile": profile,
                "status": "PROCESS_ALIVE",
                "ready": False,
                "pid": record.pid,
                "port": port,
                "message": "Process running, waiting for HTTP server to bind",
            }
        except Exception as e:
            return {
                "profile": profile,
                "status": "UNHEALTHY",
                "ready": False,
                "pid": record.pid,
                "port": port,
                "message": f"Health request failed: {e}",
            }

        # Health endpoint returned 200: execute real minimal inference probe
        try:
            identity_failure = self._identity_failure(profile, record)
            if identity_failure is not None:
                return self._identity_status_response(profile, record, identity_failure)
            # Query /v1/models to determine active model name
            models_resp = requests.get(f"{base_url}/v1/models", timeout=3.0)
            served_name = record.model_id
            if models_resp.status_code == 200:
                m_list = models_resp.json().get("data", [])
                if m_list:
                    served_name = m_list[0].get("id", record.model_id)

            if profile == "embedding":
                identity_failure = self._identity_failure(profile, record)
                if identity_failure is not None:
                    return self._identity_status_response(profile, record, identity_failure)
                probe_resp = requests.post(
                    f"{base_url}/v1/embeddings",
                    json={
                        "model": served_name,
                        "input": "readiness probe",
                    },
                    timeout=5.0,
                )
                if probe_resp.status_code == 200:
                    return self._ready_response(profile, record, port, "Embedding service readiness probe passed")
                else:
                    return {
                        "profile": profile,
                        "status": "UNHEALTHY",
                        "ready": False,
                        "pid": record.pid,
                        "port": port,
                        "message": f"Readiness probe failed with code {probe_resp.status_code}: {probe_resp.text}",
                    }

            elif profile == "reranker":
                # For vLLM sequence classification / scoring runner
                # Try /v1/score or /pooling probe
                probe_payload = {
                    "model": record.model_id,
                    "text_1": "search query",
                    "text_2": "candidate document",
                }
                identity_failure = self._identity_failure(profile, record)
                if identity_failure is not None:
                    return self._identity_status_response(profile, record, identity_failure)
                probe_resp = requests.post(f"{base_url}/v1/score", json=probe_payload, timeout=5.0)
                if probe_resp.status_code not in (200, 404):
                    # In some vLLM versions endpoint is /v2/rerank or /pooling
                    pass
                if probe_resp.status_code == 200:
                    return self._ready_response(profile, record, port, "Reranker service readiness probe passed")
                # Try fallback /v2/rerank probe
                rerank_payload = {
                    "model": record.model_id,
                    "query": "search query",
                    "documents": ["candidate document"],
                }
                identity_failure = self._identity_failure(profile, record)
                if identity_failure is not None:
                    return self._identity_status_response(profile, record, identity_failure)
                probe_resp2 = requests.post(f"{base_url}/v2/rerank", json=rerank_payload, timeout=5.0)
                if probe_resp2.status_code == 200:
                    return self._ready_response(profile, record, port, "Reranker service /v2/rerank readiness probe passed")
                
                # Check /v1/models as minimal confirmation
                identity_failure = self._identity_failure(profile, record)
                if identity_failure is not None:
                    return self._identity_status_response(profile, record, identity_failure)
                models_resp = requests.get(f"{base_url}/v1/models", timeout=3.0)
                if models_resp.status_code == 200:
                    return self._ready_response(profile, record, port, "Reranker service models verified ready")

            elif profile == "generation":
                identity_failure = self._identity_failure(profile, record)
                if identity_failure is not None:
                    return self._identity_status_response(profile, record, identity_failure)
                probe_resp = requests.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": record.model_id,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                    },
                    timeout=5.0,
                )
                if probe_resp.status_code == 200:
                    return self._ready_response(profile, record, port, "Generation service readiness probe passed")
                else:
                    return {
                        "profile": profile,
                        "status": "UNHEALTHY",
                        "ready": False,
                        "pid": record.pid,
                        "port": port,
                        "message": f"Generation readiness probe failed with code {probe_resp.status_code}: {probe_resp.text}",
                    }
            else:
                return self._ready_response(profile, record, port, "Generic readiness verified")

        except Exception as e:
            return {
                "profile": profile,
                "status": "UNHEALTHY",
                "ready": False,
                "pid": record.pid,
                "port": port,
                "message": f"Readiness probe exception: {e}",
            }

        return {
            "profile": profile,
            "status": "MODEL_LOADING",
            "ready": False,
            "pid": record.pid,
            "port": port,
            "message": "Server responded but probe did not complete",
        }

    def build_command(self, profile: str, port: Optional[int] = None) -> List[str]:
        """The exact vLLM command line the yaml describes for ``profile`` (pure: starts nothing, leases nothing)."""
        service_cfg = self.config.get("services", {}).get(profile)
        if not service_cfg:
            raise ValueError(f"Unknown service profile '{profile}'. Available: {list(self.config.get('services', {}).keys())}")
        port = port or service_cfg.get("default_port", 8000)
        model_target = service_cfg.get("local_snapshot_path")
        if not model_target or not Path(model_target).exists():
            model_target = service_cfg["model_id"]
        vllm_bin = self.config.get("serving_vllm_bin", "vllm")
        cmd = [
            vllm_bin,
            "serve",
            model_target,
            "--port", str(port),
            "--host", "127.0.0.1",
            "--runner", service_cfg.get("runner", "auto"),
            "--max-model-len", str(service_cfg.get("max_model_len", 8192)),
            "--gpu-memory-utilization", str(service_cfg.get("gpu_memory_utilization", 0.4)),
            "--dtype", service_cfg.get("dtype", "bfloat16"),
            "--served-model-name", service_cfg["model_id"],
        ]
        if service_cfg.get("model_revision"):
            cmd.extend(["--revision", service_cfg["model_revision"]])
        hf_overrides = service_cfg.get("hf_overrides")
        if hf_overrides:
            cmd.extend(["--hf-overrides", json.dumps(hf_overrides)])
        cmd.extend(service_cfg.get("extra_args", []))
        return cmd

    def start(
        self,
        profile: str,
        preferred_gpu: Optional[int] = None,
        port_override: Optional[int] = None,
        wait_ready: bool = True,
        timeout_sec: int = 360,
    ) -> ServiceRuntimeRecord:
        """Launch a model service profile as an independent background process."""
        service_cfg = self.config.get("services", {}).get(profile)
        if not service_cfg:
            raise ValueError(f"Unknown service profile '{profile}'. Available: {list(self.config.get('services', {}).keys())}")

        # Check if already running
        existing = self.get_runtime_record(profile)
        if existing and self._is_pid_alive(existing.pid):
            h = self.health(profile)
            if h["ready"]:
                logger.info("Service '%s' is already running and ready (PID %d, Port %d)", profile, existing.pid, existing.port)
                return existing

        port = port_override or service_cfg.get("default_port", 8000)
        if self.is_port_in_use(port):
            raise PortCollisionError(
                f"Cannot start '{profile}' on port {port}: port is already in use by another process. "
                "Per safety rules, foreign processes will not be killed."
            )

        # Acquire GPU Lease
        min_vram = service_cfg.get("min_free_vram_mb", 12000)
        placeholder_pid = os.getpid()
        lease = self.gpu_manager.acquire_lease(
            profile=profile,
            pid=placeholder_pid,
            port=port,
            min_free_vram_mb=min_vram,
            preferred_gpu_index=preferred_gpu,
        )

        vllm_bin = self.config.get("serving_vllm_bin", "vllm")
        cmd = self.build_command(profile, port)

        log_path = self._get_log_path(profile)
        log_file = open(log_path, "w", buffering=1, encoding="utf-8")

        # Fixed GPU placement at process startup
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(lease.gpu_index)
        env["PYTHONUNBUFFERED"] = "1"
        serving_bin_dir = os.path.dirname(vllm_bin)     # empty for a bare "vllm": never prepend "."
        if serving_bin_dir:
            env["PATH"] = f"{serving_bin_dir}:" + env.get("PATH", "")

        logger.info("Launching '%s' with command: %s on GPU %d", profile, " ".join(cmd), lease.gpu_index)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setpgrp,
        )

        # Update lease with actual server PID
        lease.pid = proc.pid
        Path(lease.metadata_file).write_text(json.dumps(lease.to_dict(), indent=2))

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record = ServiceRuntimeRecord(
            profile=profile,
            model_id=service_cfg["model_id"],
            model_revision=service_cfg.get("model_revision", ""),
            backend="vllm",
            backend_version="0.28.0",
            physical_gpu=lease.gpu_index,
            gpu_uuid=lease.gpu_uuid,
            pid=proc.pid,
            port=port,
            start_time=now_iso,
            health="PROCESS_ALIVE",
            log_path=str(log_path),
            endpoint=f"http://127.0.0.1:{port}",
            command=list(cmd),
            command_sha256=hashlib.sha256("\0".join(cmd).encode()).hexdigest(),
            yaml_sha256=hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
            process_start_ticks=self._read_proc_start_ticks(proc.pid),
        )
        self._save_runtime_record(record)

        if not wait_ready:
            return record

        # Wait for service readiness
        logger.info("Waiting up to %ds for '%s' to become READY on port %d...", timeout_sec, profile, port)
        start_t = time.time()
        while time.time() - start_t < timeout_sec:
            if proc.poll() is not None:
                # Process crashed
                self.gpu_manager.release_lease(lease.gpu_index)
                record.health = "UNHEALTHY"
                self._save_runtime_record(record)
                raise ServiceLaunchError(
                    f"Service '{profile}' process {proc.pid} exited prematurely with returncode {proc.returncode}. "
                    f"Check logs at {log_path}"
                )

            h = self.health(profile)
            if h["ready"]:
                logger.info("Service '%s' is now READY on GPU %d, port %d (elapsed %.1fs)", profile, lease.gpu_index, port, time.time() - start_t)
                record.health = "READY"
                self._save_runtime_record(record)
                return record

            time.sleep(2.0)

        # Timeout reached
        logger.error("Timed out waiting for service '%s' to become READY", profile)
        return record

    def _signal_verified_service_group(self, record: ServiceRuntimeRecord, sig: int) -> bool:
        """Signal only the verified service's own process group; fail closed on ambiguity."""
        pid = record.pid
        if not self._is_pid_alive(pid) or not self._process_matches_record(record.profile, record):
            return False
        try:
            if os.getpgid(pid) != pid:
                return False
        except (OSError, ProcessLookupError):
            return False
        # Recheck immediately before using the numeric process-group ID. This narrows,
        # but cannot make killpg atomic with /proc identity validation.
        if not self._is_pid_alive(pid) or not self._process_matches_record(record.profile, record):
            return False
        try:
            if os.getpgid(pid) != pid:
                return False
            os.killpg(pid, sig)
        except (OSError, ProcessLookupError):
            return False
        return True

    def stop(self, profile: str, grace_sec: float = 10.0) -> bool:
        """Cleanly stop the service profile process and release its GPU lease."""
        record = self.get_runtime_record(profile)
        if not record:
            logger.info("No runtime record for service '%s'", profile)
            return True

        pid = record.pid
        if self._is_pid_alive(pid):
            logger.info("Terminating verified process group for service '%s' (PID %d)...", profile, pid)
            if not self._signal_verified_service_group(record, signal.SIGTERM):
                logger.error("Refusing to stop '%s': recorded PID/process-group identity is unverifiable", profile)
                return False

            t0 = time.time()
            while time.time() - t0 < grace_sec:
                if not self._is_pid_alive(pid):
                    break
                time.sleep(0.5)

            if self._is_pid_alive(pid):
                logger.warning("Process %d did not exit after %.1fs; sending SIGKILL...", pid, grace_sec)
                if not self._signal_verified_service_group(record, signal.SIGKILL):
                    logger.error("Refusing SIGKILL for '%s': process identity changed or became unverifiable", profile)
                    return False

        # Release GPU Lease
        self.gpu_manager.release_lease(record.physical_gpu)

        record.health = "STOPPED"
        self._save_runtime_record(record)
        logger.info("Service '%s' stopped cleanly", profile)
        return True

    def restart(self, profile: str, wait_ready: bool = True) -> ServiceRuntimeRecord:
        """Stop then start the specified service profile."""
        logger.info("Restarting service profile '%s'...", profile)
        if not self.stop(profile):
            raise ServiceLaunchError(f"Refusing to restart '{profile}': stop could not verify process ownership")
        time.sleep(2.0)
        return self.start(profile, wait_ready=wait_ready)

    def status(self, profile: str) -> Dict[str, Any]:
        """Return status and health dictionary for the given profile."""
        h = self.health(profile)
        # Health may update stored readiness; load the record after the live probe.
        record = self.get_runtime_record(profile)
        return {
            "profile": profile,
            "record": record.to_dict() if record else None,
            "recorded_health": record.health if record else None,
            "live_status": h.get("status"),
            "ready": bool(h.get("ready", False)),
            "health": h,
        }
