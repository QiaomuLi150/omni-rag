"""Status of the stack and the lifecycle of this folder's gateway.

Usage:
  python scripts/service_manager.py status
  python scripts/service_manager.py start      (alias: start_all)
  python scripts/service_manager.py stop       (alias: stop_all)
  python scripts/service_manager.py restart

``start`` launches the gateway (api.main:app) from this folder, records its
process in runtime/gateway_<port>.pid and writes its output to
logs/gateway_<port>.log.  ``stop`` ends that process and no other: it never
searches for gateways by name, because other copies of this project may be
serving from the same machine.

The model services are neither started nor stopped here.  The vLLM servers and
the vector store are shared; MiniCPM-o has its own scripts in
deploy/minicpmo45.

Settings (process environment, or config/runtime.env):
  MMR_GATEWAY_HOST / MMR_GATEWAY_PORT   listen address (default 127.0.0.1:8000)
  MMR_GATEWAY_PYTHON                    interpreter to run the gateway with
  QDRANT_URL, EMBEDDING_SERVICE_URL, RERANKER_SERVICE_URL,
  GENERATION_SERVICE_URL, MMR_MINICPMO_BASE_URL   where the services are
"""

import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runtime_config import load_runtime_env  # noqa: E402

GATEWAY_MODULE = "api.main:app"


def gateway_address() -> tuple:
    return os.environ.get("MMR_GATEWAY_HOST", "127.0.0.1"), int(os.environ.get("MMR_GATEWAY_PORT", "8000"))


def pid_file(port: int, root: Optional[Path] = None) -> Path:
    return (root or ROOT) / "runtime" / f"gateway_{port}.pid"


def log_file(port: int, root: Optional[Path] = None) -> Path:
    return (root or ROOT) / "logs" / f"gateway_{port}.log"


def services() -> Dict[str, Dict[str, Any]]:
    """The stack as configured: name, health URL and whether serving needs it."""
    env = os.environ
    host, port = gateway_address()

    def base(name: str, default: str) -> str:
        return env.get(name, default).split(",")[0].strip().rstrip("/")

    return {
        "qdrant": {"name": "Qdrant vector store", "url": base("QDRANT_URL", "http://127.0.0.1:6333") + "/healthz", "critical": True},
        "embedding": {"name": "Embedding (Qwen3-VL-Embedding-2B)", "url": base("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001") + "/health", "critical": True},
        "reranker": {"name": "Reranker (Qwen3-VL-Reranker-2B)", "url": base("RERANKER_SERVICE_URL", "http://127.0.0.1:8002") + "/health", "critical": True},
        "generation": {"name": f"Reasoner ({env.get('GENERATION_MODEL_ID', 'Qwen3.8-27B')})", "url": base("GENERATION_SERVICE_URL", "http://127.0.0.1:8003") + "/health", "critical": True},
        # Without it questions about sounds and video are declined; the rest keeps working.
        "minicpm": {"name": "Audio/video reasoner (MiniCPM-o 4.5)", "url": base("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004") + "/health", "critical": False},
        "gateway": {"name": "Gateway", "url": f"http://{host}:{port}/health/live", "critical": True},
    }


def check_service_health(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    """Probes HTTP health endpoint."""
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ServiceManager"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed_ms = (time.time() - t0) * 1000.0
            return {"healthy": resp.status in (200, 204), "status_code": resp.status, "latency_ms": round(elapsed_ms, 2), "error": None}
    except Exception as e:
        return {"healthy": False, "status_code": None, "latency_ms": round((time.time() - t0) * 1000.0, 2), "error": str(e)}


# ---------------------------------------------------------------------------
# The gateway process started from this folder
# ---------------------------------------------------------------------------

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A finished child that has not been waited for still answers the signal.
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def _command_line(pid: int) -> List[str]:
    try:
        return [part for part in Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").split("\x00") if part]
    except OSError:
        return []


def _working_directory(pid: int) -> Optional[Path]:
    try:
        return Path(os.readlink(f"/proc/{pid}/cwd")).resolve()
    except OSError:
        return None


def is_our_gateway(pid: int, root: Optional[Path] = None) -> bool:
    """True when ``pid`` is a gateway that was started from ``root`` (this folder by default)."""
    command = _command_line(pid)
    return (
        _alive(pid) and "uvicorn" in command and GATEWAY_MODULE in command
        and _working_directory(pid) == (root or ROOT).resolve()
    )


def recorded_gateway(port: int, root: Optional[Path] = None) -> Optional[int]:
    """The process recorded for this folder's gateway, if it is still that gateway."""
    path = pid_file(port, root)
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return None
    return pid if is_our_gateway(pid, root) else None


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((host, port)) == 0


def _python_for_gateway() -> Path:
    configured = os.environ.get("MMR_GATEWAY_PYTHON")
    if configured and Path(configured).exists():
        return Path(configured)
    # The shared environment sits beside the project tree; search upward so the
    # lookup works wherever this folder is nested.
    relative = Path("MultiModalRAG") / "venv" / "bin" / "python"
    for parent in ROOT.parents:
        if (parent / relative).exists():
            return parent / relative
    return Path(sys.executable)


def get_status() -> Dict[str, Any]:
    """Audits health across all services and reports who serves the gateway port."""
    host, port = gateway_address()
    print("=" * 70)
    print("Multimodal search stack: status")
    print("=" * 70)
    overall = "FULL"
    statuses: Dict[str, Any] = {}
    for key, info in services().items():
        result = check_service_health(info["url"])
        statuses[key] = {"name": info["name"], "url": info["url"], "critical": info["critical"], **result}
        badge = "[HEALTHY]" if result["healthy"] else "[OFFLINE]"
        detail = f"{result['latency_ms']:.1f} ms" if result["healthy"] else f"({result['error']})"
        print(f"  {badge:<10} {info['name']:<38} {info['url']} -> {detail}")
        if not result["healthy"]:
            if info["critical"]:
                overall = "NOT_READY"
            elif overall != "NOT_READY":
                overall = "DEGRADED"
    print("-" * 70)
    ours = recorded_gateway(port)
    if ours is not None:
        print(f"Gateway on {host}:{port}: started from this folder (PID {ours}), log {log_file(port)}")
    elif statuses["gateway"]["healthy"]:
        print(f"Gateway on {host}:{port}: served by a process that was NOT started from this folder.")
        print("  Set MMR_GATEWAY_PORT to another port to run this folder's gateway beside it.")
    else:
        print(f"Gateway on {host}:{port}: not running.")
    print(f"Overall readiness: {overall}")
    print("=" * 70)
    return {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status": overall, "services": statuses, "gateway_pid": ours}


def start_gateway(wait_seconds: float = 90.0) -> int:
    """Start this folder's gateway; returns a process exit code."""
    host, port = gateway_address()
    running = recorded_gateway(port)
    if running is not None:
        print(f"This folder's gateway is already running on {host}:{port} (PID {running}).")
        return 0
    if _port_in_use(host, port):
        print(f"ERROR: {host}:{port} is in use by a process that was not started from this folder.")
        print("  Stop that process where it was started, or set MMR_GATEWAY_PORT to a free port.")
        return 1
    for path in (pid_file(port), log_file(port)):
        path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    command = [str(_python_for_gateway()), "-m", "uvicorn", GATEWAY_MODULE, "--host", host, "--port", str(port), "--log-level", "info"]
    with log_file(port).open("ab") as output:
        output.write(f"\n=== gateway start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode())
        output.flush()
        process = subprocess.Popen(command, cwd=str(ROOT), env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file(port).write_text(f"{process.pid}\n")
    print(f"Gateway launched on {host}:{port} with PID {process.pid}; log: {log_file(port)}")
    # Importing the serving code and connecting to the services takes several
    # seconds on a busy host; wait for the liveness endpoint.
    url = f"http://{host}:{port}/health/live"
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if process.poll() is not None:
            print(f"ERROR: the gateway exited during start-up (code {process.returncode}). Last log lines:")
            print("\n".join(log_file(port).read_text(errors="replace").splitlines()[-25:]))
            pid_file(port).unlink(missing_ok=True)
            return 1
        if check_service_health(url, timeout=1.0)["healthy"]:
            print("Gateway is answering.")
            return 0
        time.sleep(0.5)
    print(f"ERROR: the gateway did not answer within {wait_seconds:.0f} s; it is still starting or stuck. See {log_file(port)}")
    return 1


def stop_gateway(grace_seconds: float = 20.0) -> int:
    """Stop the gateway this folder started, and nothing else."""
    host, port = gateway_address()
    path = pid_file(port)
    if not path.exists():
        print(f"No gateway was started from this folder on port {port} (no {path.name}); nothing to stop.")
        return 0
    pid = recorded_gateway(port)
    if pid is None:
        print(f"The process recorded in {path.name} is no longer this folder's gateway; removing the stale record.")
        path.unlink(missing_ok=True)
        return 0
    print(f"Stopping this folder's gateway (PID {pid}) ...")
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + grace_seconds
    while time.time() < deadline and _alive(pid):
        time.sleep(0.25)
    if _alive(pid):
        print(f"It did not stop within {grace_seconds:.0f} s; killing it.")
        os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
    path.unlink(missing_ok=True)
    print("Gateway stopped.")
    return 0


# Older names, kept for scripts that call them.
start_all = start_gateway
stop_all = stop_gateway


def main() -> int:
    load_runtime_env()
    action = sys.argv[1] if len(sys.argv) > 1 else "status"
    if action == "status":
        get_status()
        return 0
    if action in ("start", "start_all"):
        return start_gateway()
    if action in ("stop", "stop_all"):
        return stop_gateway()
    if action == "restart":
        return stop_gateway() or start_gateway()
    print("Usage: python scripts/service_manager.py {status|start|stop|restart}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
