from __future__ import annotations

import csv
import fcntl
import io
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List, Optional


@dataclass
class GPUSpec:
    index: int
    uuid: str
    name: str
    total_memory_mb: int
    used_memory_mb: int
    free_memory_mb: int
    utilization_gpu_pct: int
    process_count: int = 0
    lock_file: Optional[Path] = None
    lock_fd: Optional[int] = None

    def release_lock(self) -> None:
        if self.lock_fd is not None:
            try:
                fcntl.flock(self.lock_fd, fcntl.LOCK_UN)
                os.close(self.lock_fd)
            except OSError:
                pass
            self.lock_fd = None


class NoEligibleGPUError(RuntimeError):
    pass


def list_gpus() -> List[GPUSpec]:
    """Inspect all physical GPUs via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,gpu_uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except Exception as exc:
        raise RuntimeError(f"nvidia-smi command failed: {exc}") from exc

    # Query active compute processes
    proc_counts: dict[str, int] = {}
    try:
        proc_cmd = [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader",
        ]
        proc_res = subprocess.run(proc_cmd, capture_output=True, text=True, check=False)
        if proc_res.returncode == 0 and proc_res.stdout.strip():
            reader = csv.reader(io.StringIO(proc_res.stdout))
            for row in reader:
                if row and len(row) >= 1:
                    u = row[0].strip()
                    proc_counts[u] = proc_counts.get(u, 0) + 1
    except Exception:
        pass

    gpus: List[GPUSpec] = []
    reader = csv.reader(io.StringIO(res.stdout))
    for row in reader:
        if not row or len(row) < 7:
            continue
        idx = int(row[0].strip())
        uuid = row[1].strip()
        name = row[2].strip()
        total_mb = int(float(row[3].strip()))
        used_mb = int(float(row[4].strip()))
        free_mb = int(float(row[5].strip()))
        util_pct = int(float(row[6].strip()))
        procs = proc_counts.get(uuid, 0)
        gpus.append(
            GPUSpec(
                index=idx,
                uuid=uuid,
                name=name,
                total_memory_mb=total_mb,
                used_memory_mb=used_mb,
                free_memory_mb=free_mb,
                utilization_gpu_pct=util_pct,
                process_count=procs,
            )
        )
    return gpus


def select_best_gpu(
    min_free_memory_mb: int = 10000,
    lock_dir: str = "/tmp",
    force_gpu_index: Optional[int] = None,
) -> GPUSpec:
    """Dynamically find and lock an available GPU.

    If CUDA_VISIBLE_DEVICES is externally set, honors it.
    Otherwise, picks candidate with >= min_free_memory_mb, sorted by lowest utilization & process count.
    """
    external_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if external_env is not None and external_env.strip() != "":
        # Honor external allocation
        target_idx = int(external_env.split(",")[0].strip())
        all_gpus = list_gpus()
        for g in all_gpus:
            if g.index == target_idx:
                return g
        return GPUSpec(
            index=target_idx,
            uuid="external",
            name="External Allocated GPU",
            total_memory_mb=0,
            used_memory_mb=0,
            free_memory_mb=0,
            utilization_gpu_pct=0,
        )

    gpus = list_gpus()
    if force_gpu_index is not None:
        candidates = [g for g in gpus if g.index == force_gpu_index]
    else:
        candidates = [g for g in gpus if g.free_memory_mb >= min_free_memory_mb]

    # Sort candidates: prefer 0 processes, lowest utilization, highest free memory
    candidates.sort(key=lambda g: (g.process_count, g.utilization_gpu_pct, -g.free_memory_mb))

    os.makedirs(lock_dir, exist_ok=True)
    for cand in candidates:
        lock_path = Path(lock_dir) / f"agy_p2_gpu_{cand.index}.lock"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Recheck memory quickly to ensure another unmanaged process didn't just take it
            cand.lock_file = lock_path
            cand.lock_fd = fd
            return cand
        except (BlockingIOError, OSError):
            continue

    raise NoEligibleGPUError(
        f"No eligible GPU found with >= {min_free_memory_mb} MiB free memory or available locks."
    )


@contextmanager
def acquire_gpu_context(
    min_free_memory_mb: int = 10000,
    lock_dir: str = "/tmp",
    force_gpu_index: Optional[int] = None,
) -> Generator[GPUSpec, None, None]:
    """Context manager that sets CUDA_VISIBLE_DEVICES before yielding and releases lock on exit."""
    spec = select_best_gpu(
        min_free_memory_mb=min_free_memory_mb,
        lock_dir=lock_dir,
        force_gpu_index=force_gpu_index,
    )
    old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(spec.index)
    try:
        yield spec
    finally:
        spec.release_lock()
        if old_env is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = old_env
        elif "CUDA_VISIBLE_DEVICES" in os.environ:
            del os.environ["CUDA_VISIBLE_DEVICES"]


def acquire_gpu_lock(gpu_index: int, lock_dir: str = "/tmp") -> tuple[int, Path]:
    """Acquire an advisory file lock for a specific GPU index."""
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = Path(lock_dir) / f"agy_p2_gpu_{gpu_index}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd, lock_path
