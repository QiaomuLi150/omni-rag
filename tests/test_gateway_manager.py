"""The gateway manager stops the gateway this folder started, and nothing else."""

import socket
import subprocess
import sys
import time

import pytest

import scripts.service_manager as manager


def _spawn(cwd, *extra_args):
    """A harmless process; ``extra_args`` only shape its command line."""
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", *extra_args], cwd=str(cwd))


def _free_loopback_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@pytest.fixture()
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(manager, "ROOT", tmp_path)
    port = _free_loopback_port()
    monkeypatch.setenv("MMR_GATEWAY_PORT", str(port))
    monkeypatch.setenv("MMR_GATEWAY_HOST", "127.0.0.1")
    (tmp_path / "runtime").mkdir()
    started = []
    yield tmp_path, started, port
    for process in started:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)


def _wait_gone(process, seconds=5.0):
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        return False
    return True


def test_only_a_gateway_started_from_this_folder_is_recognised(folder, tmp_path_factory):
    root, started, _ = folder
    elsewhere = tmp_path_factory.mktemp("another_copy")
    ours = _spawn(root, "-m", "uvicorn", "api.main:app")
    other_copy = _spawn(elsewhere, "-m", "uvicorn", "api.main:app")
    unrelated = _spawn(root, "worker")
    started.extend([ours, other_copy, unrelated])
    time.sleep(0.2)

    assert manager.is_our_gateway(ours.pid)
    assert not manager.is_our_gateway(other_copy.pid), "same command line, different folder"
    assert not manager.is_our_gateway(unrelated.pid), "same folder, not a gateway"
    assert not manager.is_our_gateway(2 ** 22 + 12345), "no such process"


def test_stop_ends_the_recorded_gateway(folder):
    root, started, port = folder
    ours = _spawn(root, "-m", "uvicorn", "api.main:app")
    started.append(ours)
    time.sleep(0.2)
    manager.pid_file(port).write_text(f"{ours.pid}\n")

    assert manager.recorded_gateway(port) == ours.pid
    assert manager.stop_gateway(grace_seconds=5.0) == 0
    assert _wait_gone(ours)
    assert not manager.pid_file(port).exists()


def test_stop_never_touches_a_process_it_did_not_start(folder, tmp_path_factory):
    root, started, port = folder
    other_copy = _spawn(tmp_path_factory.mktemp("another_copy"), "-m", "uvicorn", "api.main:app")
    started.append(other_copy)
    time.sleep(0.2)
    # A stale record that now points at somebody else's gateway.
    manager.pid_file(port).write_text(f"{other_copy.pid}\n")

    assert manager.stop_gateway(grace_seconds=1.0) == 0
    assert other_copy.poll() is None, "the other gateway must still be running"
    assert not manager.pid_file(port).exists(), "the stale record is dropped"


def test_stop_without_a_record_does_nothing(folder, capsys):
    assert manager.stop_gateway() == 0
    assert "nothing to stop" in capsys.readouterr().out


def test_start_refuses_a_port_that_someone_else_serves(folder, capsys):
    root, _, port = folder
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(1)
        assert manager.start_gateway(wait_seconds=1.0) == 1
    assert "not started from this folder" in capsys.readouterr().out
    assert not manager.pid_file(port).exists()


def test_start_reports_a_gateway_that_is_already_running(folder, capsys):
    root, started, port = folder
    ours = _spawn(root, "-m", "uvicorn", "api.main:app")
    started.append(ours)
    time.sleep(0.2)
    manager.pid_file(port).write_text(f"{ours.pid}\n")
    assert manager.start_gateway(wait_seconds=1.0) == 0
    assert "already running" in capsys.readouterr().out


def test_service_addresses_come_from_the_settings(monkeypatch):
    monkeypatch.setenv("MMR_MINICPMO_BASE_URL", "http://10.0.0.5:9004/")
    monkeypatch.setenv("MMR_GATEWAY_PORT", "8100")
    listed = manager.services()
    assert listed["minicpm"]["url"] == "http://10.0.0.5:9004/health" and listed["minicpm"]["critical"] is False
    assert listed["gateway"]["url"] == "http://127.0.0.1:8100/health/live"
    assert listed["qdrant"]["url"].endswith("/healthz")
