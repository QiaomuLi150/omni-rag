"""Deletion plan and action (file side), refusal while a job is active, tombstones, and the retention report."""

import json
from datetime import datetime, timezone

import pytest

from src.lectures import jobs as jb, retention as rt
from src.lectures.provenance import Asset, CorpusManifest, sha256_file


def _corpus(tmp_path):
    root = tmp_path / "corpus"
    for lec in ("L1", "L2"):
        (root / lec).mkdir(parents=True)
        (root / lec / "captions.vtt").write_text(f"captions {lec}")
        (root / "_derived" / lec / "frames").mkdir(parents=True)
        (root / "_derived" / lec / "frames" / "kf_1.jpg").write_bytes(b"jpg" + lec.encode())
        (root / "_derived" / lec / "units.jsonl").write_text("{}")
    assets = [Asset(asset_id=f"{l}:transcript_vtt", lecture_id=l, role="transcript_vtt", path=f"{l}/captions.vtt", source_url="https://x/c.vtt", source_page="https://x/",
                    retrieved_utc="2025-01-01T00:00:00Z", bytes=10, sha256=sha256_file(root / l / "captions.vtt"), license="CC-BY-NC-SA-4.0", attribution="MIT OCW") for l in ("L1", "L2")]
    m = CorpusManifest(corpus_id="c", title="t", description="d", purpose="noncommercial research", assets=assets, created_utc="2025-01-01T00:00:00Z")
    return root, m


def test_plan_lists_everything_and_stays_inside_the_root(tmp_path):
    root, m = _corpus(tmp_path)
    plan = rt.plan_deletion(root, "L1", m, list_points=lambda l: ["p1", "p2"])
    assert plan.points == ["p1", "p2"] and len(plan.derivative_files) == 2 and plan.asset_files == [str(root / "L1/captions.vtt")]
    assert plan.manifest_assets == ["L1:transcript_vtt"]
    m.assets[0].path = "../outside.txt"
    (tmp_path / "outside.txt").write_text("x")
    with pytest.raises(rt.DeletionRefused):
        rt.plan_deletion(root, "L1", m)


def test_execution_removes_in_order_writes_intent_and_tombstone_and_spares_other_lectures(tmp_path):
    root, m = _corpus(tmp_path)
    order = []
    plan = rt.plan_deletion(root, "L1", m, list_points=lambda l: ["p1"])
    before = sha256_file(root / "L1/captions.vtt")
    tomb = rt.execute_deletion(plan, m, "alice", tmp_path / "log" / "deletion_log.jsonl", delete_points=lambda pts: order.append(("points", list(pts), (root / "_derived/L1").exists())))
    assert order == [("points", ["p1"], True)], "collection points go first, while the files still exist"
    assert not (root / "L1/captions.vtt").exists() and not (root / "_derived/L1").exists()
    assert (root / "L2/captions.vtt").exists() and (root / "_derived/L2/units.jsonl").exists()
    assert [a.asset_id for a in m.assets] == ["L2:transcript_vtt"]
    assert tomb["sha256"]["L1/captions.vtt"] == before and tomb["files_removed"] == 3
    events = [json.loads(l) for l in (tmp_path / "log" / "deletion_log.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["intent", "tombstone"] and events[0]["who"] == "alice"


def test_refuses_while_a_job_is_active_and_can_keep_sources(tmp_path):
    root, m = _corpus(tmp_path)
    queue = jb.JobQueue(tmp_path / "jobs")
    queue.enqueue("b", "L1", "c", ["s"])
    plan = rt.plan_deletion(root, "L1", m)
    with pytest.raises(rt.DeletionRefused):
        rt.execute_deletion(plan, m, "alice", tmp_path / "log.jsonl", is_active=lambda l: bool(queue.active_for_lecture(l)))
    assert (root / "L1/captions.vtt").exists() and not (tmp_path / "log.jsonl").exists(), "refusal happens before anything is written or removed"
    derivatives_only = rt.plan_deletion(root, "L2", m, keep_sources=True)
    rt.execute_deletion(derivatives_only, m, "alice", tmp_path / "log.jsonl")
    assert (root / "L2/captions.vtt").exists() and not (root / "_derived/L2").exists() and len(m.assets) == 2


def test_retention_report_only_reports(tmp_path):
    root, m = _corpus(tmp_path)
    pol = rt.RetentionPolicy(retain_days=365, grace_days=30)
    rep = rt.retention_report(m, pol, now=datetime(2026, 6, 1, tzinfo=timezone.utc))
    assert len(rep["due_for_deletion"]) == 2 and rep["license_changed"] == [] and (root / "L1/captions.vtt").exists()
    rep = rt.retention_report(m, pol, now=datetime(2026, 1, 20, tzinfo=timezone.utc), license_changed=["CC-BY-NC-SA-4.0"])
    assert len(rep["in_grace"]) == 2 and not rep["due_for_deletion"] and len(rep["license_changed"]) == 2
    cfg = tmp_path / "retention.json"
    cfg.write_text(json.dumps({"default": {"retain_days": 365}, "corpora": {"c": {"retain_days": 90, "grace_days": 7}}}))
    assert rt.RetentionPolicy.read(cfg, "c").retain_days == 90 and rt.RetentionPolicy.read(cfg, "other").retain_days == 365
