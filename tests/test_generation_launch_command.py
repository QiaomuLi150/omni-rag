"""The command ModelServiceManager generates for the shared `generation` profile (a private Qwen3.8-27B reader on :8003).

Offline and safe: the manager runs against a temp runtime/log directory with a fake GPU lease and a recording Popen, so no process starts, no GPU is leased and the real
logs/model_services/generation.log (which a real start would truncate) is never opened.
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.serving import service_manager as sm

VLLM = "vllm"
SNAP = "Qwen/Qwen3.8-27B"
REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
BASE = [VLLM, "serve", SNAP, "--port", "8003", "--host", "127.0.0.1", "--runner", "generate", "--max-model-len", "16384", "--gpu-memory-utilization", "0.75",
        "--dtype", "bfloat16", "--served-model-name", "Qwen/Qwen3.8-27B", "--revision", REV, "--trust-remote-code", "--max-num-seqs", "4",
        "--max-num-batched-tokens", "4096", "--language-model-only", "--enable-prefix-caching", "--enforce-eager", "--reasoning-parser", "qwen3",
        "--default-chat-template-kwargs", '{"enable_thinking": false}']
XGRAMMAR = ["--structured-outputs-config", '{"backend":"xgrammar","disable_any_whitespace":true}']
CONFIG = Path(__file__).resolve().parents[1] / "config" / "model_services.yaml"


class _Captured(Exception):
    pass


class _FakeGPU:
    def __init__(self, tmp):
        self.tmp, self.asked = tmp, []

    def acquire_lease(self, profile, pid, port, min_free_vram_mb=12000, preferred_gpu_index=None):
        self.asked.append((profile, port, min_free_vram_mb, preferred_gpu_index))
        return SimpleNamespace(gpu_index=preferred_gpu_index if preferred_gpu_index is not None else 0, metadata_file=str(self.tmp / "lease.json"), to_dict=lambda: {})

    def release_lease(self, *a, **k):
        pass


def generated(tmp_path, monkeypatch, profile="generation", preferred_gpu=6, config=CONFIG):
    gpu = _FakeGPU(tmp_path)
    mgr = sm.ModelServiceManager(config_path=str(config), runtime_dir=str(tmp_path / "rt"), logs_dir=str(tmp_path / "logs"), gpu_manager=gpu)
    monkeypatch.setattr(mgr, "is_port_in_use", lambda *a, **k: False)
    seen = {}

    def fake_popen(cmd, env=None, **kw):
        seen["cmd"], seen["env"] = list(cmd), dict(env or {})
        raise _Captured()

    monkeypatch.setattr(sm.subprocess, "Popen", fake_popen)
    with pytest.raises(_Captured):
        mgr.start(profile, preferred_gpu=preferred_gpu, wait_ready=False)
    return seen["cmd"], seen["env"], gpu


def test_generation_command_is_the_running_one_plus_the_structured_output_setting(tmp_path, monkeypatch):
    cmd, env, gpu = generated(tmp_path, monkeypatch)
    assert cmd == BASE + XGRAMMAR
    assert cmd[2] == SNAP and cmd[cmd.index("--revision") + 1] == REV and "--port" in cmd and cmd[cmd.index("--port") + 1] == "8003"
    assert env["CUDA_VISIBLE_DEVICES"] == "6" and gpu.asked == [("generation", 8003, 62000, 6)]        # GPU 6 only when the caller pins it (restart() does not)
    assert env["PATH"] == os.environ.get("PATH", "")                                                     # a bare "vllm" adds nothing, in particular not "."


def test_the_flag_is_one_argument_with_valid_json(tmp_path, monkeypatch):
    cmd, _, _ = generated(tmp_path, monkeypatch)
    value = cmd[cmd.index("--structured-outputs-config") + 1]
    assert json.loads(value) == {"backend": "xgrammar", "disable_any_whitespace": True} and cmd.count("--structured-outputs-config") == 1


def test_other_services_are_unchanged(tmp_path, monkeypatch):
    import yaml
    cfg = yaml.safe_load(CONFIG.read_text())
    assert set(cfg["services"]) == {"embedding", "reranker", "generation", "experimental_minicpmo"}
    for name, svc in cfg["services"].items():
        flagged = "--structured-outputs-config" in (svc.get("extra_args") or [])
        assert flagged == (name == "generation")
    emb, _, _ = generated(tmp_path, monkeypatch, profile="embedding", preferred_gpu=1)
    assert "--structured-outputs-config" not in emb and emb[emb.index("--port") + 1] == "8001"


def test_restart_without_a_pinned_gpu_would_not_ask_for_gpu_6(tmp_path, monkeypatch):
    """Documents why the rollout calls stop() then start(preferred_gpu=6): restart() passes no preference, so the lease logic chooses by load."""
    _, env, gpu = generated(tmp_path, monkeypatch, preferred_gpu=None)
    assert gpu.asked[0][3] is None and env["CUDA_VISIBLE_DEVICES"] != "6"


@pytest.mark.skipif(not Path("runtime/model_services/generation.json").exists(), reason="no generation runtime record")
def test_running_service_cmdline_matches_the_generated_command_except_the_new_flag(tmp_path, monkeypatch):
    pid = json.loads(Path("runtime/model_services/generation.json").read_text())["pid"]
    try:
        live = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]
    except OSError:
        pytest.skip("generation service not running")
    live = [x.decode() for x in live]
    cmd, _, _ = generated(tmp_path, monkeypatch)
    if "--structured-outputs-config" in live:
        assert live[1:] == cmd[1:] or live == cmd or live[-len(cmd) + 1:] == cmd[1:]
    else:
        assert live[-(len(BASE) - 1):] == BASE[1:] and cmd[:len(BASE)] == BASE                     # same arguments after the interpreter/vllm entry
