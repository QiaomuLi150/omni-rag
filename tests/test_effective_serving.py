"""``effective_serving`` reports what a service is really running with (the live process), not what the yaml says; the manager records the executed command at launch."""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.serving import service_manager as sm
from src.serving.effective_config import effective_serving

CONFIG = Path(__file__).resolve().parents[1] / "config" / "model_services.yaml"
FLAG = ["--structured-outputs-config", '{"backend":"xgrammar","disable_any_whitespace":true}']


class _GPU:
    def __init__(self, tmp):
        self.tmp = tmp

    def acquire_lease(self, profile, pid, port, min_free_vram_mb=0, preferred_gpu_index=None):
        return SimpleNamespace(gpu_index=6, gpu_uuid="GPU-test", metadata_file=str(self.tmp / "lease.json"), to_dict=lambda: {})

    def release_lease(self, *a, **k):
        pass


@pytest.fixture
def mgr(tmp_path):
    cfg = tmp_path / "model_services.yaml"
    shutil.copy(CONFIG, cfg)
    return sm.ModelServiceManager(config_path=str(cfg), runtime_dir=str(tmp_path / "rt"), logs_dir=str(tmp_path / "logs"), gpu_manager=_GPU(tmp_path))


def spawn(argv_after_serve):
    """A harmless process whose command line contains the given arguments after 'serve' (what /proc shows for a vllm server).

    Popen can return before the child has exec'd, when /proc/<pid>/cmdline still shows the test runner's command
    line, so wait until it shows the child's.
    """
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *argv_after_serve])
    cmdline = Path(f"/proc/{p.pid}/cmdline")
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            if b"time.sleep(60)" in cmdline.read_bytes():
                break
        except OSError:
            pass
        time.sleep(0.01)
    return p


def write_record(mgr, pid, **extra):
    rec = {"profile": "generation", "model_id": "Qwen/Qwen3.5-9B", "model_revision": "r1", "backend": "vllm", "backend_version": "0.28.0", "physical_gpu": 6, "gpu_uuid": "GPU-test",
           "pid": pid, "port": 8003, "start_time": "2026-11-05T00:00:00Z", "health": "READY", "log_path": "x", "endpoint": "http://127.0.0.1:8003", **extra}
    (mgr.runtime_dir / "generation.json").write_text(json.dumps(rec))


def test_an_applied_configuration_is_reported_as_applied_with_the_live_flag(mgr):
    expected = mgr.build_command("generation", 8003)
    p = spawn(expected[1:])
    try:
        write_record(mgr, p.pid)
        r = effective_serving("generation", manager=mgr)
        assert r["running"] and r["yaml_matches_running"] is True and r["structured_outputs_config_live"] == FLAG[1]
        assert r["differences"] == {"in_yaml_not_running": [], "running_not_in_yaml": []} and len(r["fingerprint"]) == 64
    finally:
        p.kill()


def test_a_committed_but_not_applied_yaml_is_not_reported_as_applied(mgr):
    expected = mgr.build_command("generation", 8003)
    p = spawn(expected[1:-2])                                            # the process was started before the flag was added to the yaml
    try:
        write_record(mgr, p.pid)
        r = effective_serving("generation", manager=mgr)
        assert r["running"] and r["yaml_matches_running"] is False and r["structured_outputs_config_live"] is None
        assert r["differences"]["in_yaml_not_running"] == FLAG and r["differences"]["running_not_in_yaml"] == []
        applied = spawn(expected[1:])
        try:
            write_record(mgr, applied.pid)
            assert effective_serving("generation", manager=mgr)["fingerprint"] != r["fingerprint"]       # a different effective configuration has a different fingerprint
        finally:
            applied.kill()
    finally:
        p.kill()


def test_records_written_before_launch_recording_still_load_and_new_ones_are_compared(mgr):
    expected = mgr.build_command("generation", 8003)
    p = spawn(expected[1:])
    try:
        write_record(mgr, p.pid)                                         # old format: no command / sha fields
        assert mgr.get_runtime_record("generation").command == [] and effective_serving("generation", manager=mgr)["launch_record_matches_running"] is None
        write_record(mgr, p.pid, command=expected, command_sha256="x", yaml_sha256="y")
        assert effective_serving("generation", manager=mgr)["launch_record_matches_running"] is True
        write_record(mgr, p.pid, command=expected[:-2], command_sha256="x", yaml_sha256="y")
        assert effective_serving("generation", manager=mgr)["launch_record_matches_running"] is False     # restarted outside the manager, or recorded wrongly
    finally:
        p.kill()


def test_a_dead_process_or_missing_record_is_reported_not_guessed(mgr):
    assert effective_serving("generation", manager=mgr)["running"] is False
    p = spawn([])
    pid = p.pid
    p.kill()
    p.wait()
    write_record(mgr, pid)
    r = effective_serving("generation", manager=mgr)
    assert r["running"] is False and "not running" in r["reason"]


def test_start_records_the_executed_command_and_the_yaml_fingerprint(mgr, monkeypatch, tmp_path):
    monkeypatch.setattr(mgr, "is_port_in_use", lambda *a, **k: False)
    seen = {}

    class FakeProc:
        pid = 424242

        def poll(self):
            return None

    def fake_popen(cmd, **kw):
        seen["cmd"] = list(cmd)
        return FakeProc()

    monkeypatch.setattr(sm.subprocess, "Popen", fake_popen)
    rec = mgr.start("generation", preferred_gpu=6, wait_ready=False)
    assert rec.command == seen["cmd"] and rec.command_sha256 == hashlib.sha256("\0".join(seen["cmd"]).encode()).hexdigest()
    assert rec.yaml_sha256 == hashlib.sha256(mgr.config_path.read_bytes()).hexdigest() and rec.physical_gpu == 6
    assert json.loads((mgr.runtime_dir / "generation.json").read_text())["command"] == seen["cmd"]
