"""What a model service is ACTUALLY running with, read from the live process, versus what ``config/model_services.yaml`` says.

An evaluation that records only the yaml (its hash, or ``deployment_from_config``) states the configuration the operator intended; it does not know whether the service was restarted
since. ``effective_serving`` reads the running process (``/proc/<pid>/cmdline``), compares it with the command the yaml would launch, and returns a fingerprint of the argument list
that is really in effect. Read-only: no network, no process or GPU is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.serving.service_manager import ModelServiceManager

ROOT = Path(__file__).resolve().parents[2]
FLAGS = ("--served-model-name", "--revision", "--port", "--max-model-len", "--gpu-memory-utilization", "--dtype", "--reasoning-parser",
         "--default-chat-template-kwargs", "--limit-mm-per-prompt", "--structured-outputs-config", "--runner")


def _sha(parts: List[str]) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def _after_serve(argv: List[str]) -> List[str]:
    return argv[argv.index("serve"):] if "serve" in argv else []


def _flags(argv: List[str]) -> Dict[str, Optional[str]]:
    return {f: (argv[argv.index(f) + 1] if f in argv and argv.index(f) + 1 < len(argv) else None) for f in FLAGS}


def effective_serving(profile: str = "generation", root: Optional[Path] = None, manager: Optional[ModelServiceManager] = None) -> Dict[str, Any]:
    root = Path(root or ROOT)
    mgr = manager or ModelServiceManager(config_path=str(root / "config/model_services.yaml"), runtime_dir=str(root / "runtime/model_services"), logs_dir=str(root / "logs/model_services"))
    out: Dict[str, Any] = {"profile": profile, "source": "live process (/proc/<pid>/cmdline), compared with the yaml and the launch-time record"}
    record = mgr.get_runtime_record(profile)
    expected = mgr.build_command(profile, record.port if record else None)
    out["yaml"] = {"path": str(mgr.config_path), "sha256": hashlib.sha256(Path(mgr.config_path).read_bytes()).hexdigest(), "expected_command_after_serve": _after_serve(expected),
                   "expected_command_sha256": _sha(_after_serve(expected))}
    if record is None:
        out.update(running=False, reason="no runtime record")
        return out
    out["record"] = {"pid": record.pid, "port": record.port, "physical_gpu": record.physical_gpu, "start_time": record.start_time, "recorded_command_sha256": record.command_sha256 or None,
                     "recorded_yaml_sha256": record.yaml_sha256 or None}
    try:
        argv = [x.decode() for x in Path(f"/proc/{record.pid}/cmdline").read_bytes().split(b"\0") if x]
        env = dict(kv.split(b"=", 1) for kv in Path(f"/proc/{record.pid}/environ").read_bytes().split(b"\0") if b"=" in kv)
    except OSError:
        out.update(running=False, reason=f"process {record.pid} is not running")
        return out
    live = _after_serve(argv)
    out.update(running=True, live_command_after_serve=live, live_command_sha256=_sha(live), live_flags=_flags(live),
               cuda_visible_devices=env.get(b"CUDA_VISIBLE_DEVICES", b"").decode() or None)
    out["structured_outputs_config_live"] = out["live_flags"]["--structured-outputs-config"]
    out["yaml_matches_running"] = live == _after_serve(expected)
    out["differences"] = {"in_yaml_not_running": [a for a in _after_serve(expected) if a not in live], "running_not_in_yaml": [a for a in live if a not in _after_serve(expected)]}
    out["launch_record_matches_running"] = (list(record.command)[1:] == live) if record.command else None   # None: record written before launch-time recording existed
    out["fingerprint"] = hashlib.sha256(json.dumps({"after_serve": live, "physical_gpu": record.physical_gpu, "model": record.model_id, "revision": record.model_revision}, sort_keys=True).encode()).hexdigest()
    return out
