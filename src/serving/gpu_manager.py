from __future__ import annotations

import csv
import fcntl
import io
import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

logger = logging.getLogger("gpu_resource_manager")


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


@dataclass
class GPULease:
    gpu_index: int
    gpu_uuid: str
    profile: str
    pid: int
    port: int
    acquired_at: str
    last_heartbeat: str
    lock_file: str
    metadata_file: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NoEligibleGPUError(RuntimeError):
    """Raised when no GPU satisfies requirements or all suitable candidates are leased/busy."""
    pass


class GPULeaseError(RuntimeError):
    """Raised on failure to acquire or release a GPU lease."""
    pass


class GPUResourceManager:
    """
    Manages physical GPU discovery, placement, and inter-process leasing.
    
    IMPORTANT NOTICE ON COORDINATION BOUNDARIES:
    The advisory file leases coordinate OUR project processes only.
    They CANNOT guarantee hardware exclusion against unrelated external researchers
    or processes running on an unmanaged shared server without an authoritative scheduler.
    """

    def __init__(self, lock_dir: str = "/tmp", heartbeat_interval_sec: float = 15.0):
        self.lock_dir = Path(lock_dir)
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self._active_leases: Dict[int, Tuple[int, GPULease]] = {}  # gpu_idx -> (fd, lease)

    def detect_scheduler(self) -> Dict[str, Any]:
        """Detect whether the current environment is controlled by an authoritative scheduler."""
        slurm_job_id = os.environ.get("SLURM_JOB_ID")
        slurm_step_gpus = os.environ.get("SLURM_STEP_GPUS")
        cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
        scontrol = shutil.which("scontrol")
        squeue = shutil.which("squeue")
        
        is_slurm = bool(slurm_job_id or scontrol)
        is_externally_pinned = bool(cuda_vis and cuda_vis.strip() != "")

        mode = "UNMANAGED_SHARED_NODE"
        if is_slurm:
            mode = "SLURM_MANAGED"
        elif is_externally_pinned:
            mode = "ENVIRONMENT_PINNED"

        return {
            "mode": mode,
            "slurm_job_id": slurm_job_id,
            "slurm_step_gpus": slurm_step_gpus,
            "cuda_visible_devices": cuda_vis,
            "has_scontrol": bool(scontrol),
            "has_squeue": bool(squeue),
        }

    def list_physical_gpus(self) -> List[GPUSpec]:
        """Enumerate physical GPUs using nvidia-smi query."""
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,gpu_uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except Exception as exc:
            raise RuntimeError(f"nvidia-smi query failed: {exc}") from exc

        proc_counts: Dict[str, int] = {}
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
        except Exception as e:
            logger.debug("Failed querying compute processes: %s", e)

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

    def _get_lock_and_meta_paths(self, gpu_index: int, profile: Optional[str] = None) -> Tuple[Path, Path]:
        if profile:
            lock_path = self.lock_dir / f"agy_gpu_lease_{gpu_index}_{profile}.lock"
            meta_path = self.lock_dir / f"agy_gpu_lease_{gpu_index}_{profile}.json"
        else:
            lock_path = self.lock_dir / f"agy_gpu_lease_{gpu_index}.lock"
            meta_path = self.lock_dir / f"agy_gpu_lease_{gpu_index}.json"
        return lock_path, meta_path

    def _is_pid_alive(self, pid: int) -> bool:
        """Check if a process ID is currently alive."""
        if pid <= 0:
            return False
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def clean_stale_leases(self) -> List[int]:
        """Inspect existing lease files and clean up stale leases whose owning PID has died."""
        cleaned = []
        for meta_file in self.lock_dir.glob("agy_gpu_lease_*.json"):
            try:
                content = json.loads(meta_file.read_text())
                pid = content.get("pid")
                gpu_idx = content.get("gpu_index")
                if pid is not None and not self._is_pid_alive(pid):
                    logger.warning("Cleaning stale lease for GPU %s (owning PID %d is dead)", gpu_idx, pid)
                    lock_file = self.lock_dir / f"agy_gpu_lease_{gpu_idx}.lock"
                    try:
                        meta_file.unlink(missing_ok=True)
                    except Exception:
                        pass
                    try:
                        lock_file.unlink(missing_ok=True)
                    except Exception:
                        pass
                    if gpu_idx is not None:
                        cleaned.append(gpu_idx)
            except Exception as e:
                logger.debug("Failed checking potential stale lease %s: %s", meta_file, e)
        return cleaned

    def acquire_lease(
        self,
        profile: str,
        pid: int,
        port: int,
        min_free_vram_mb: int = 12000,
        preferred_gpu_index: Optional[int] = None,
    ) -> GPULease:
        """
        Acquire an exclusive advisory lease for a qualified GPU.
        
        Honors external scheduler allocation if set; otherwise selects the best candidate
        meeting the minimum free VRAM threshold and locks it.
        """
        scheduler_info = self.detect_scheduler()
        
        # If external allocation is pinned via CUDA_VISIBLE_DEVICES
        if scheduler_info["cuda_visible_devices"] and scheduler_info["cuda_visible_devices"].strip():
            pinned_idx = int(scheduler_info["cuda_visible_devices"].split(",")[0].strip())
            logger.info("Honoring external CUDA_VISIBLE_DEVICES assignment: GPU %d", pinned_idx)
            gpus = self.list_physical_gpus()
            target = next((g for g in gpus if g.index == pinned_idx), None)
            uuid = target.uuid if target else f"gpu-{pinned_idx}"
            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            lock_path, meta_path = self._get_lock_and_meta_paths(pinned_idx)
            lease = GPULease(
                gpu_index=pinned_idx,
                gpu_uuid=uuid,
                profile=profile,
                pid=pid,
                port=port,
                acquired_at=now_iso,
                last_heartbeat=now_iso,
                lock_file=str(lock_path),
                metadata_file=str(meta_path),
            )
            return lease

        # Unmanaged node: clean stale leases first
        self.clean_stale_leases()

        gpus = self.list_physical_gpus()
        if preferred_gpu_index is not None:
            candidates = [g for g in gpus if g.index == preferred_gpu_index]
        else:
            candidates = [g for g in gpus if g.free_memory_mb >= min_free_vram_mb]

        # Prioritize candidates: 0 compute processes first, then lowest utilization, highest free VRAM
        candidates.sort(key=lambda g: (g.process_count, g.utilization_gpu_pct, -g.free_memory_mb))

        if not candidates:
            raise NoEligibleGPUError(
                f"No eligible GPU found with >= {min_free_vram_mb} MiB free VRAM (candidates searched: {len(gpus)})."
            )

        for cand in candidates:
            lock_path, meta_path = self._get_lock_and_meta_paths(cand.index, profile)
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                
                # Check if metadata file already claimed by an active alive PID
                if meta_path.exists():
                    try:
                        old_meta = json.loads(meta_path.read_text())
                        old_pid = old_meta.get("pid")
                        if old_pid and self._is_pid_alive(old_pid) and old_pid != pid:
                            # Already owned by alive process
                            fcntl.flock(fd, fcntl.LOCK_UN)
                            os.close(fd)
                            continue
                    except Exception:
                        pass

                # Re-validate GPU memory immediately before confirming lease
                fresh_gpus = self.list_physical_gpus()
                fresh_cand = next((g for g in fresh_gpus if g.index == cand.index), None)
                if fresh_cand is None or fresh_cand.free_memory_mb < min_free_vram_mb:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    os.close(fd)
                    continue

                # Write lease metadata
                now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                lease = GPULease(
                    gpu_index=cand.index,
                    gpu_uuid=cand.uuid,
                    profile=profile,
                    pid=pid,
                    port=port,
                    acquired_at=now_iso,
                    last_heartbeat=now_iso,
                    lock_file=str(lock_path),
                    metadata_file=str(meta_path),
                )
                meta_path.write_text(json.dumps(lease.to_dict(), indent=2))

                self._active_leases[(cand.index, profile)] = (fd, lease)
                self._active_leases[cand.index] = (fd, lease)
                logger.info(
                    "Acquired lease on GPU %d (%s) for profile '%s' (PID %d, Port %d)",
                    cand.index, cand.uuid, profile, pid, port
                )
                return lease
            except (BlockingIOError, OSError) as exc:
                logger.debug("GPU %d is locked or busy: %s", cand.index, exc)
                continue

        raise NoEligibleGPUError(
            f"All {len(candidates)} candidate GPUs meeting threshold ({min_free_vram_mb} MiB) are actively locked."
        )

    def heartbeat(self, gpu_index: int, profile: Optional[str] = None) -> Optional[GPULease]:
        """Update heartbeat timestamp on active lease."""
        key = (gpu_index, profile) if (profile and (gpu_index, profile) in self._active_leases) else gpu_index
        if key not in self._active_leases:
            return None
        fd, lease = self._active_leases[key]
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        lease.last_heartbeat = now_iso
        meta_path = Path(lease.metadata_file)
        try:
            meta_path.write_text(json.dumps(lease.to_dict(), indent=2))
        except Exception as e:
            logger.warning("Failed updating heartbeat for GPU %d: %s", gpu_index, e)
        return lease

    def release_lease(self, gpu_index: int, profile: Optional[str] = None) -> bool:
        """Release an advisory lease cleanly."""
        targets = []
        if profile and (gpu_index, profile) in self._active_leases:
            targets.append((gpu_index, profile))
        if gpu_index in self._active_leases:
            targets.append(gpu_index)
        for k in list(self._active_leases.keys()):
            if isinstance(k, tuple) and k[0] == gpu_index and (profile is None or k[1] == profile):
                targets.append(k)

        if not targets:
            lock_path, meta_path = self._get_lock_and_meta_paths(gpu_index, profile)
            if meta_path.exists():
                try:
                    meta_path.unlink(missing_ok=True)
                except Exception:
                    pass
            if lock_path.exists():
                try:
                    lock_path.unlink(missing_ok=True)
                except Exception:
                    pass
            return True

        for k in set(targets):
            item = self._active_leases.pop(k, None)
            if item is None:
                continue
            fd, lease = item
            meta_path = Path(lease.metadata_file)
            try:
                meta_path.unlink(missing_ok=True)
            except Exception as e:
                logger.warning("Failed removing lease metadata %s: %s", meta_path, e)

            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
            except OSError as e:
                logger.warning("Failed releasing file lock fd for GPU %d: %s", gpu_index, e)

            logger.info("Released lease on GPU %d (profile '%s')", gpu_index, lease.profile)
        return True

    def get_lease_info(self, gpu_index: int) -> Optional[Dict[str, Any]]:
        """Read lease info from disk if present."""
        _, meta_path = self._get_lock_and_meta_paths(gpu_index)
        if not meta_path.exists():
            return None
        try:
            return json.loads(meta_path.read_text())
        except Exception:
            return None
