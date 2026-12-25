from __future__ import annotations

import os
import subprocess
import pytest
from pathlib import Path

from src.gpu_launcher import (
    GPUSpec,
    NoEligibleGPUError,
    acquire_gpu_lock,
    list_gpus,
    select_best_gpu,
)

_NVIDIA_SMI_GPUS = (
    "0, GPU-aaaa, Test GPU, 81920, 1000, 80920, 0\n"
    "1, GPU-bbbb, Test GPU, 81920, 70000, 11920, 90\n"
)


@pytest.fixture(autouse=True)
def fake_nvidia_smi(monkeypatch):
    """Two GPUs as ``nvidia-smi`` reports them, so the parsing and selection logic runs without a GPU."""
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if not (isinstance(cmd, list) and cmd and cmd[0] == "nvidia-smi"):
            return real_run(cmd, *args, **kwargs)
        out = _NVIDIA_SMI_GPUS if any(part.startswith("--query-gpu") for part in cmd) else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", run)


def test_list_gpus():
    gpus = list_gpus()
    assert isinstance(gpus, list)
    assert len(gpus) > 0
    g = gpus[0]
    assert isinstance(g.index, int)
    assert isinstance(g.uuid, str)
    assert g.total_memory_mb > 0
    assert g.free_memory_mb >= 0
    assert [(x.index, x.free_memory_mb) for x in gpus] == [(0, 80920), (1, 11920)]


def test_select_best_gpu_with_sufficient_memory():
    gpu = select_best_gpu(min_free_memory_mb=1000)
    assert gpu is not None
    assert gpu.free_memory_mb >= 1000
    assert gpu.lock_fd is not None
    gpu.release_lock()


def test_select_best_gpu_raises_when_none_eligible():
    with pytest.raises(NoEligibleGPUError):
        select_best_gpu(min_free_memory_mb=10_000_000)


def test_gpu_advisory_lock():
    lock_fd, lock_file = acquire_gpu_lock(99, lock_dir="/tmp")
    assert lock_fd is not None
    assert lock_file.exists()

    # Second lock on same GPU in same process or thread can be tested or released
    import fcntl
    fcntl.flock(lock_fd, fcntl.LOCK_UN)
    os.close(lock_fd)
    if lock_file.exists():
        try:
            lock_file.unlink()
        except OSError:
            pass
