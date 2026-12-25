"""Durable job queue: idempotent enqueue, leases and takeover, stage resume, backoff, quarantine, priorities, isolation."""

import json

import pytest

from src.lectures import jobs as jb


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def q(tmp_path):
    c = Clock()
    return jb.JobQueue(tmp_path / "jobs", clock=c, lease_s=30, max_attempts=3, backoff_base_s=2.0), c


STAGES = ["parse", "windows", "frames", "manifest"]


def test_enqueue_is_idempotent_and_claim_is_exclusive(q):
    queue, _ = q
    a = queue.enqueue("b.json", "L1", "cfg1", STAGES)
    b = queue.enqueue("b.json", "L1", "cfg1", STAGES)
    assert a.job_id == b.job_id and len(queue.jobs()) == 1
    assert queue.enqueue("b.json", "L1", "cfg2", STAGES).job_id != a.job_id
    first = queue.claim("w1")
    assert first and first.state == jb.RUNNING
    again = queue.claim("w2", priorities=["ingest_cpu"])
    assert again is None or again.job_id != first.job_id


def test_stages_resume_after_a_crash_and_run_once(q):
    queue, clock = q
    queue.enqueue("b.json", "L1", "c", STAGES)
    ran = []
    boom = {"on": True}

    def stage(name):
        def fn(job, outs):
            if name == "frames" and boom["on"]:
                raise RuntimeError("worker died")
            ran.append(name)
            return {"name": name, "n": len(outs)}
        return fn

    stages = {s: stage(s) for s in STAGES}
    job = queue.claim("w1")
    after = jb.run_job(queue, job, stages, "w1")
    assert after.state == jb.PENDING and after.attempts == 1 and "RuntimeError" in after.last_error and ran == ["parse", "windows"]
    assert queue.claim("w1") is None, "backoff: not before now + 2 s"
    clock.t += 2.5
    boom["on"] = False
    job2 = queue.claim("w2")
    done = jb.run_job(queue, job2, stages, "w2")
    assert done.state == jb.DONE and ran == ["parse", "windows", "frames", "manifest"], "completed stages are not run again"
    assert queue.stage_record(done.job_id, "manifest")["output"]["n"] == 3


def test_an_expired_lease_is_taken_over_and_a_live_one_is_not(q):
    queue, clock = q
    queue.enqueue("b.json", "L1", "c", STAGES)
    j = queue.claim("w1")
    clock.t += 10
    assert queue.claim("w2") is None, "lease still live"
    assert queue.heartbeat(j, "w1")
    clock.t += 31
    taken = queue.claim("w2")
    assert taken and taken.job_id == j.job_id and taken.attempts == 1
    assert not queue.heartbeat(j, "w1"), "the old worker learns it lost the lease"


def test_poison_after_max_attempts_and_a_torn_stage_record_does_not_count(q):
    queue, clock = q
    queue.enqueue("b.json", "L1", "c", ["only"])
    for _ in range(3):
        clock.t += 100
        j = queue.claim("w")
        jb.run_job(queue, j, {"only": lambda job, outs: (_ for _ in ()).throw(ValueError("bad"))}, "w")
    final = queue.jobs()[0]
    assert final.state == jb.POISON and final.attempts == 3
    clock.t += 1000
    assert queue.claim("w") is None, "quarantined jobs are not retried"
    queue2 = jb.JobQueue(queue.root.parent / "j2", clock=clock)
    job = queue2.enqueue("b", "L", "c", ["s"])
    queue2.complete_stage(job, "s", {"x": 1})
    p = queue2._stage_path(job.job_id, "s")
    rec = json.loads(p.read_text()); rec["output"]["x"] = 2; p.write_text(json.dumps(rec))
    assert queue2.stage_record(job.job_id, "s") is None and queue2.next_stage(job) == "s"


def test_priority_order_lecture_isolation_and_all_done(q):
    queue, clock = q
    low = queue.enqueue("b", "L_low", "c", ["s"], priority="maintenance")
    gpu = queue.enqueue("b", "L_gpu", "c", ["s"], priority="ingest_gpu")
    cpu = queue.enqueue("b", "L_cpu", "c", ["s"], priority="ingest_cpu")
    order = []
    for _ in range(3):
        j = queue.claim("w")
        order.append(j.lecture_id)
    assert order == ["L_cpu", "L_gpu", "L_low"]
    assert queue.claim("w", priorities=["ingest_cpu"]) is None
    jobs = {j.lecture_id: j for j in queue.jobs()}
    jb.run_job(queue, jobs["L_cpu"], {"s": lambda j, o: {}}, "w")
    jb.run_job(queue, jobs["L_gpu"], {"s": lambda j, o: (_ for _ in ()).throw(RuntimeError("x"))}, "w")
    state = {j.lecture_id: j.state for j in queue.jobs()}
    assert state["L_cpu"] == jb.DONE and state["L_gpu"] == jb.PENDING, "one lecture's failure leaves the others alone"
    assert queue.all_done([cpu.job_id]) and not queue.all_done([cpu.job_id, gpu.job_id]) and not queue.all_done([])
    assert [j.lecture_id for j in queue.active_for_lecture("L_gpu")] == ["L_gpu"] and queue.active_for_lecture("L_cpu") == []
