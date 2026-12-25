"""Durable file-based job queue for ingestion (SDD 12.1): no new database, atomic renames, leases, idempotent stages.

Layout: ``<root>/<job_id>/{job.json, lease, stages/<stage>.json}``.  A job is ``(bundle, lecture_id, config_hash)`` and its id is derived from
those three, so enqueueing the same work twice returns the same job.  A worker *claims* a job by creating ``lease`` exclusively; the lease
carries an expiry that the worker extends with ``heartbeat``.  A crashed worker's lease expires and another worker takes the job over (the
stale lease is renamed away first, an operation only one contender can win) and resumes at the first stage without a record.  Stage records
are written with temp file + rename and carry a content hash, so a half-written stage is never mistaken for a finished one.  Failures
retry with exponential backoff and, after ``max_attempts``, the job is **quarantined** (state ``poison``) instead of retried forever.
One job per lecture: a lecture's failure does not touch the others; ``all_done`` tells whether the lectures a collection version needs are complete.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

PRIORITIES = {"interactive": 0, "ingest_cpu": 1, "ingest_gpu": 2, "maintenance": 3}
PENDING, RUNNING, DONE, POISON = "pending", "running", "done", "poison"


def job_id_for(bundle: str, lecture_id: str, config_hash: str) -> str:
    return "job_" + hashlib.sha256(f"{bundle}\n{lecture_id}\n{config_hash}".encode()).hexdigest()[:20]


def _atomic_write(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w") as handle:
        json.dump(data, handle, sort_keys=True, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _read(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


@dataclass
class Job:
    job_id: str
    bundle: str
    lecture_id: str
    config_hash: str
    priority: str = "ingest_cpu"
    stages: List[str] = field(default_factory=list)
    state: str = PENDING
    attempts: int = 0
    not_before: float = 0.0
    last_error: Optional[str] = None
    created: float = 0.0
    payload: Dict[str, Any] = field(default_factory=dict)


class JobQueue:
    def __init__(self, root: Path, clock: Callable[[], float] = time.time, lease_s: float = 60.0, max_attempts: int = 3, backoff_base_s: float = 2.0):
        self.root = Path(root)
        self.clock = clock
        self.lease_s = lease_s
        self.max_attempts = max_attempts
        self.backoff_base_s = backoff_base_s
        self.root.mkdir(parents=True, exist_ok=True)

    # -- records -----------------------------------------------------------
    def _dir(self, job_id: str) -> Path:
        return self.root / job_id

    def get(self, job_id: str) -> Optional[Job]:
        data = _read(self._dir(job_id) / "job.json")
        return Job(**data) if data else None

    def _save(self, job: Job) -> None:
        _atomic_write(self._dir(job.job_id) / "job.json", asdict(job))

    def jobs(self) -> List[Job]:
        out = []
        for d in sorted(self.root.iterdir()):
            if d.is_dir() and (d / "job.json").exists():
                j = self.get(d.name)
                if j:
                    out.append(j)
        return out

    def enqueue(self, bundle: str, lecture_id: str, config_hash: str, stages: Sequence[str], priority: str = "ingest_cpu", payload: Optional[Dict[str, Any]] = None) -> Job:
        if priority not in PRIORITIES:
            raise ValueError(f"unknown priority {priority!r}")
        job_id = job_id_for(bundle, lecture_id, config_hash)
        existing = self.get(job_id)
        if existing:
            return existing                                  # same work: same job (idempotent enqueue)
        job = Job(job_id, bundle, lecture_id, config_hash, priority, list(stages), created=self.clock(), payload=dict(payload or {}))
        self._save(job)
        return job

    # -- leases ------------------------------------------------------------
    def _lease_path(self, job_id: str) -> Path:
        return self._dir(job_id) / "lease"

    def _lease_expired(self, job_id: str) -> bool:
        lease = _read(self._lease_path(job_id))
        return lease is None or lease["expires"] <= self.clock()

    def _take_lease(self, job_id: str, worker: str) -> bool:
        path = self._lease_path(job_id)
        if path.exists():
            if not self._lease_expired(job_id):
                return False
            try:
                os.rename(path, path.with_name(f"lease.expired.{uuid.uuid4().hex[:8]}"))
            except FileNotFoundError:
                return False                                  # another worker took the stale lease first
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as handle:
            json.dump({"worker": worker, "expires": self.clock() + self.lease_s}, handle)
        return True

    def heartbeat(self, job: Job, worker: str) -> bool:
        lease = _read(self._lease_path(job.job_id))
        if not lease or lease["worker"] != worker:
            return False                                      # lost the lease: the caller must stop
        _atomic_write(self._lease_path(job.job_id), {"worker": worker, "expires": self.clock() + self.lease_s})
        return True

    def claim(self, worker: str, priorities: Optional[Iterable[str]] = None) -> Optional[Job]:
        allowed = set(priorities) if priorities is not None else set(PRIORITIES)
        now = self.clock()
        ready = []
        for j in self.jobs():
            if j.priority not in allowed or j.state in (DONE, POISON) or j.not_before > now:
                continue
            if j.state == RUNNING and not self._lease_expired(j.job_id):
                continue
            ready.append(j)
        for j in sorted(ready, key=lambda j: (PRIORITIES[j.priority], j.created, j.job_id)):
            if self._take_lease(j.job_id, worker):
                j = self.get(j.job_id) or j
                if j.state in (DONE, POISON):
                    self._release(j.job_id)
                    continue
                if j.state == RUNNING:                        # a crashed worker's job being resumed
                    j.attempts += 1
                    if j.attempts >= self.max_attempts:
                        j.state, j.last_error = POISON, "lease expired too many times"
                        self._save(j)
                        self._release(j.job_id)
                        continue
                j.state = RUNNING
                self._save(j)
                return j
        return None

    def _release(self, job_id: str) -> None:
        try:
            os.remove(self._lease_path(job_id))
        except FileNotFoundError:
            pass

    # -- stages ------------------------------------------------------------
    def _stage_path(self, job_id: str, stage: str) -> Path:
        return self._dir(job_id) / "stages" / f"{stage}.json"

    def stage_record(self, job_id: str, stage: str) -> Optional[Dict[str, Any]]:
        rec = _read(self._stage_path(job_id, stage))
        if rec is None:
            return None
        body = json.dumps(rec.get("output"), sort_keys=True)
        return rec if hashlib.sha256(body.encode()).hexdigest() == rec.get("output_sha256") else None   # a torn or edited record does not count

    def complete_stage(self, job: Job, stage: str, output: Dict[str, Any]) -> None:
        body = json.dumps(output, sort_keys=True)
        _atomic_write(self._stage_path(job.job_id, stage), {"stage": stage, "output": output, "output_sha256": hashlib.sha256(body.encode()).hexdigest(), "finished": self.clock()})

    def next_stage(self, job: Job) -> Optional[str]:
        for s in job.stages:
            if self.stage_record(job.job_id, s) is None:
                return s
        return None

    # -- outcomes ----------------------------------------------------------
    def finish(self, job: Job) -> None:
        job.state, job.last_error = DONE, None
        self._save(job)
        self._release(job.job_id)

    def fail(self, job: Job, error: str) -> Job:
        job.attempts += 1
        job.last_error = error[:500]
        if job.attempts >= self.max_attempts:
            job.state = POISON
        else:
            job.state = PENDING
            job.not_before = self.clock() + self.backoff_base_s * (2 ** (job.attempts - 1))
        self._save(job)
        self._release(job.job_id)
        return job

    def all_done(self, job_ids: Iterable[str]) -> bool:
        ids = list(job_ids)
        return bool(ids) and all((self.get(i) is not None and self.get(i).state == DONE) for i in ids)

    def active_for_lecture(self, lecture_id: str) -> List[Job]:
        return [j for j in self.jobs() if j.lecture_id == lecture_id and j.state in (PENDING, RUNNING)]


def run_job(queue: JobQueue, job: Job, stages: Dict[str, Callable[[Job, Dict[str, Dict[str, Any]]], Dict[str, Any]]], worker: str) -> Job:
    """Run the stages that have no record yet, in order; a stage gets the job and the outputs of the earlier ones."""
    outputs: Dict[str, Dict[str, Any]] = {}
    try:
        for name in job.stages:
            rec = queue.stage_record(job.job_id, name)
            if rec is not None:
                outputs[name] = rec["output"]
                continue
            if not queue.heartbeat(job, worker):
                return job                                    # lost the lease: another worker owns it now
            outputs[name] = stages[name](job, outputs)
            queue.complete_stage(job, name, outputs[name])
        queue.finish(job)
    except Exception as exc:                                  # a stage failure is the job's failure, never the worker's
        queue.fail(job, f"{type(exc).__name__}: {exc}")
    return queue.get(job.job_id) or job
