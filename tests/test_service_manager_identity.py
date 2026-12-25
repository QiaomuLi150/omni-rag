"""Readiness identity regressions; all processes and HTTP responses are local fakes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
import pytest

from src.serving.service_manager import ModelServiceManager, ServiceLaunchError, ServiceRuntimeRecord


CONFIG = Path(__file__).resolve().parents[1] / "config" / "model_services.yaml"
CONFIG_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "model_services_identity.yaml"


def _manager(tmp_path):
    config = tmp_path / "model_services.yaml"
    shutil.copyfile(CONFIG if CONFIG.is_file() else CONFIG_FIXTURE, config)
    return ModelServiceManager(
        config_path=str(config),
        runtime_dir=str(tmp_path / "runtime"),
        logs_dir=str(tmp_path / "logs"),
        gpu_manager=object(),
    )


def _record(manager, pid, *, command=None, start_ticks=None):
    command = list(command or manager.build_command("generation", 8003))
    service = manager.config["services"]["generation"]
    record = ServiceRuntimeRecord(
        profile="generation",
        model_id=service["model_id"],
        model_revision=str(service.get("model_revision") or ""),
        backend="vllm",
        backend_version="test",
        physical_gpu=6,
        gpu_uuid="GPU-test",
        pid=pid,
        port=8003,
        start_time="2026-11-21T00:00:00Z",
        health="READY",
        log_path="test.log",
        endpoint="http://127.0.0.1:8003",
        command=command,
        command_sha256=hashlib.sha256("\0".join(command).encode()).hexdigest(),
        process_start_ticks=start_ticks,
    )
    manager._save_runtime_record(record)
    return record


def _spawn(argv_after_serve):
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)", *argv_after_serve],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _stop(process):
    if process.poll() is None:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=5)


def test_dead_recorded_pid_never_adopts_or_probes_another_listener(tmp_path):
    manager = _manager(tmp_path)
    expected = manager.build_command("generation", 8003)
    dead = _spawn(expected[1:])
    dead_ticks = manager._read_proc_start_ticks(dead.pid)
    _stop(dead)
    unrelated = _spawn(["serve", "unrelated-model", "--port", "8003"])
    try:
        _record(manager, dead.pid, command=expected, start_ticks=dead_ticks)
        before = manager._get_runtime_path("generation").read_bytes()
        with patch.object(manager, "_find_listener_pid", return_value=unrelated.pid), \
             patch.object(requests, "get") as get, patch.object(requests, "post") as post:
            status = manager.status("generation")
        assert status["live_status"] == "STOPPED" and not status["ready"]
        assert status["health"]["listener_pid"] == unrelated.pid
        assert status["health"]["endpoint_status"] == "NOT_PROBED_UNVERIFIED_LISTENER"
        assert manager._get_runtime_path("generation").read_bytes() == before
        get.assert_not_called()
        post.assert_not_called()
    finally:
        _stop(unrelated)


def test_pid_reuse_with_same_command_is_rejected_by_start_ticks(tmp_path):
    manager = _manager(tmp_path)
    expected = manager.build_command("generation", 8003)
    process = _spawn(expected[1:])
    try:
        live_ticks = manager._read_proc_start_ticks(process.pid)
        assert live_ticks is not None
        _record(manager, process.pid, command=expected, start_ticks=live_ticks + 1)
        with patch.object(manager, "_find_listener_pid", return_value=process.pid), \
             patch.object(requests, "get") as get, patch.object(requests, "post") as post:
            status = manager.status("generation")
        assert status["live_status"] == "UNHEALTHY" and not status["ready"]
        assert status["health"]["failure_reason"] == "PROCESS_IDENTITY_UNVERIFIED"
        get.assert_not_called()
        post.assert_not_called()
    finally:
        _stop(process)


def test_legacy_record_without_kernel_start_ticks_fails_closed(tmp_path):
    manager = _manager(tmp_path)
    expected = manager.build_command("generation", 8003)
    process = _spawn(expected[1:])
    try:
        record = _record(manager, process.pid, command=expected, start_ticks=None)
        assert not manager._process_matches_record("generation", record)
        with patch.object(manager, "_find_listener_pid", return_value=process.pid), \
             patch.object(requests, "get") as get, patch.object(requests, "post") as post:
            status = manager.status("generation")
        assert status["live_status"] == "UNHEALTHY" and not status["ready"]
        assert status["health"]["failure_reason"] == "PROCESS_IDENTITY_UNVERIFIED"
        get.assert_not_called()
        post.assert_not_called()
    finally:
        _stop(process)


def test_process_identity_read_fails_closed_when_uid_is_unverifiable(tmp_path):
    manager = _manager(tmp_path)
    pid = os.getpid()
    original_stat = Path.stat

    def foreign_owner(path, *args, **kwargs):
        if path == Path(f"/proc/{pid}"):
            return SimpleNamespace(st_uid=os.getuid() + 1)
        return original_stat(path, *args, **kwargs)

    with patch("src.serving.service_manager.Path.stat", new=foreign_owner), \
         patch("src.serving.service_manager.Path.read_bytes") as read_bytes:
        assert manager._read_process_identity(pid) is None
        read_bytes.assert_not_called()


def test_process_identity_snapshot_rejects_pid_change_during_read(tmp_path):
    manager = _manager(tmp_path)
    pid = os.getpid()
    ticks = manager._read_proc_start_ticks(pid)
    assert ticks is not None
    with patch.object(manager, "_read_proc_start_ticks", side_effect=[ticks, ticks + 1]):
        assert manager._read_process_identity(pid) is None


def test_verified_same_user_process_can_pass_mocked_readiness(tmp_path):
    manager = _manager(tmp_path)
    expected = manager.build_command("generation", 8003)
    process = _spawn(expected[1:])
    health_response = SimpleNamespace(status_code=200)
    models_response = SimpleNamespace(
        status_code=200,
        json=lambda: {"data": [{"id": manager.config["services"]["generation"]["model_id"]}]},
    )
    generation_response = SimpleNamespace(status_code=200, text="ok")
    try:
        ticks = manager._read_proc_start_ticks(process.pid)
        _record(manager, process.pid, command=expected, start_ticks=ticks)
        with patch.object(manager, "_find_listener_pid", return_value=process.pid), \
             patch.object(requests, "get", side_effect=[health_response, models_response]), \
             patch.object(requests, "post", return_value=generation_response):
            status = manager.status("generation")
        assert status["live_status"] == "READY" and status["ready"]
        assert status["record"]["pid"] == process.pid
    finally:
        _stop(process)


def test_endpoint_owner_change_after_probe_prevents_ready_transition(tmp_path):
    manager = _manager(tmp_path)
    record = _record(manager, os.getpid(), start_ticks=1)
    health_response = SimpleNamespace(status_code=200)
    models_response = SimpleNamespace(status_code=200, json=lambda: {"data": []})
    generation_response = SimpleNamespace(status_code=200, text="ok")
    with patch.object(manager, "_identity_failure", side_effect=[None, None, None, "ENDPOINT_OWNER_MISMATCH"]), \
         patch.object(requests, "get", side_effect=[health_response, models_response]), \
         patch.object(requests, "post", return_value=generation_response):
        status = manager.status("generation")
    assert status["live_status"] == "UNHEALTHY" and not status["ready"]
    assert status["health"]["failure_reason"] == "ENDPOINT_OWNER_MISMATCH"


def test_refused_and_loading_endpoints_do_not_report_ready(tmp_path):
    manager = _manager(tmp_path)
    _record(manager, os.getpid(), start_ticks=1)
    with patch.object(manager, "_identity_failure", return_value=None), \
         patch.object(requests, "get", side_effect=requests.exceptions.ConnectionError("closed")):
        status = manager.status("generation")
    assert status["live_status"] == "PROCESS_ALIVE" and not status["ready"]

    loading = SimpleNamespace(status_code=503)
    with patch.object(manager, "_identity_failure", return_value=None), \
         patch.object(requests, "get", return_value=loading), patch.object(requests, "post") as post:
        status = manager.status("generation")
    assert status["live_status"] == "MODEL_LOADING" and not status["ready"]
    post.assert_not_called()


def test_failed_generation_probe_is_unhealthy(tmp_path):
    manager = _manager(tmp_path)
    _record(manager, os.getpid(), start_ticks=1)
    health_response = SimpleNamespace(status_code=200)
    models_response = SimpleNamespace(status_code=200, json=lambda: {"data": []})
    failed_probe = SimpleNamespace(status_code=503, text="not ready")
    with patch.object(manager, "_identity_failure", return_value=None), \
         patch.object(requests, "get", side_effect=[health_response, models_response]), \
         patch.object(requests, "post", return_value=failed_probe):
        status = manager.status("generation")
    assert status["live_status"] == "UNHEALTHY" and not status["ready"]


def test_stop_refuses_pid_reuse_without_signaling_or_releasing_lease(tmp_path):
    manager = _manager(tmp_path)
    record = _record(manager, os.getpid(), start_ticks=1)
    release = Mock()
    manager.gpu_manager = SimpleNamespace(release_lease=release)
    before = manager._get_runtime_path("generation").read_bytes()
    with patch.object(manager, "_is_pid_alive", return_value=True), \
         patch.object(manager, "_process_matches_record", return_value=False), \
         patch("src.serving.service_manager.os.killpg") as killpg:
        assert not manager.stop("generation")
    killpg.assert_not_called()
    release.assert_not_called()
    assert manager._get_runtime_path("generation").read_bytes() == before


def test_stop_signals_only_verified_service_group_and_restart_aborts_on_uncertainty(tmp_path):
    manager = _manager(tmp_path)
    record = _record(manager, 12345, start_ticks=42)
    release = Mock()
    manager.gpu_manager = SimpleNamespace(release_lease=release)
    with patch.object(manager, "_is_pid_alive", return_value=True), \
         patch.object(manager, "_process_matches_record", return_value=True), \
         patch("src.serving.service_manager.os.getpgid", return_value=12345), \
         patch("src.serving.service_manager.os.killpg") as killpg:
        assert manager.stop("generation", grace_sec=0)
    assert [call.args[1] for call in killpg.call_args_list] == [signal.SIGTERM, signal.SIGKILL]
    release.assert_called_once_with(record.physical_gpu)

    with patch.object(manager, "stop", return_value=False), patch.object(manager, "start") as start:
        with pytest.raises(ServiceLaunchError, match="Refusing to restart"):
            manager.restart("generation")
        start.assert_not_called()
