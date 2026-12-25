"""CPU ingestion end to end on a synthetic course: units, alignment, links, idempotence, failure isolation, workload counts."""

import json
import os

import pytest

from src.lectures import ingest_cpu as ic
from src.lectures.schema import Kind, Unit
from tests.lectures_fixtures import make_corpus


def _units(root, lec):
    path = root / "_derived" / lec / "units.jsonl"
    return [Unit.from_payload(json.loads(l)) for l in path.read_text().splitlines()]


def test_end_to_end_units_alignment_links_and_manifest(tmp_path):
    root = make_corpus(tmp_path / "c")
    out = ic.ingest(root)
    assert out["all_done"] and out["lectures"]["L1"]["state"] == "done"
    units = _units(root, "L1")
    kinds = {k: [u for u in units if u.kind == k] for k in Kind}
    assert len(kinds[Kind.NOTES_SECTION]) == 2 and kinds[Kind.TRANSCRIPT_WINDOW] and kinds[Kind.KEYFRAME]
    assert all(u.validate() == [] and u.content_hash and u.acl_scope == "course:fixturecourse" and u.license_keys == ["CC-BY-NC-SA-4.0"] for u in units)
    hashing, sorting = sorted(kinds[Kind.NOTES_SECTION], key=lambda u: u.item_id)
    assert hashing.covered_spans and sorting.covered_spans and hashing.covered_spans[0][0] < sorting.covered_spans[0][0], "the hashing section is covered first"
    first, last = kinds[Kind.TRANSCRIPT_WINDOW][0], kinds[Kind.TRANSCRIPT_WINDOW][-1]
    assert first.links["notes_section"] == [hashing.item_id] and last.links["notes_section"] == [sorting.item_id]
    assert any(u.links.get("keyframes") for u in kinds[Kind.TRANSCRIPT_WINDOW]) and any(f.links.get("windows") for f in kinds[Kind.KEYFRAME])
    assert all((root / f.image_path).exists() for f in kinds[Kind.KEYFRAME]), "frame paths are relative to the corpus root and exist"
    m = json.loads((root / "_derived/L1/ingest_manifest.json").read_text())
    n = m["units_by_kind"]
    assert m["validated"] and m["units"] == len(units) and m["embedding_workload"]["embedding_inputs"] == {"text": n["transcript_window"] + n["notes_section"], "image": n["keyframe"]}
    assert m["embedding_workload"]["embedding_requests"] == -(-(n["transcript_window"] + n["notes_section"]) // 16) + -(-n["keyframe"] // 16)
    summary = ic.corpus_summary(root)
    assert summary["totals"]["units"] == len(units) and "text" not in json.dumps(summary["lectures"]["L1"]["units_by_kind"])


def test_rerun_is_idempotent_and_a_changed_config_is_a_new_job(tmp_path):
    root = make_corpus(tmp_path / "c")
    ic.ingest(root)
    windows_before = sum(u.kind == Kind.TRANSCRIPT_WINDOW for u in _units(root, "L1"))
    unit_file = root / "_derived/L1/units.jsonl"
    before = (unit_file.read_bytes(), os.stat(unit_file).st_mtime_ns)
    again = ic.ingest(root)
    assert again["all_done"] and (unit_file.read_bytes(), os.stat(unit_file).st_mtime_ns) == before, "completed stages are not run again"
    other = ic.ingest(root, cfg=ic.IngestConfig(window_target_s=20.0))
    assert other["all_done"] and other["config_hash"] != again["config_hash"]
    assert sum(u.kind == Kind.TRANSCRIPT_WINDOW for u in _units(root, "L1")) > windows_before, "shorter target windows: more of them"
    assert len({j.job_id for j in ic.JobQueue(root / "_jobs").jobs()}) == 2


def test_a_lecture_without_captions_fails_alone(tmp_path):
    root = make_corpus(tmp_path / "c", lectures=("L1", "L2"), captions_for=("L1",))
    out = ic.ingest(root)
    assert out["lectures"]["L1"]["state"] == "done" and out["lectures"]["L2"]["state"] != "done" and "no captions" in out["lectures"]["L2"]["error"]
    assert not out["all_done"] and (root / "_derived/L1/units.jsonl").exists() and not (root / "_derived/L2/units.jsonl").exists()


def test_no_keyframes_option_and_corrupted_link_target_is_caught(tmp_path):
    root = make_corpus(tmp_path / "c")
    out = ic.ingest(root, cfg=ic.IngestConfig(keyframes=False))
    assert out["all_done"] and not [u for u in _units(root, "L1") if u.kind == Kind.KEYFRAME]
    from src.lectures.jobs import JobQueue
    import src.lectures.ingest_cpu as mod
    ctx = mod.LectureContext(root, mod.load_bundle(root / "bundle.json", mod.CorpusManifest.read(root / "manifest.json"), [root]), mod.CorpusManifest.read(root / "manifest.json"),
                             mod.load_bundle(root / "bundle.json", mod.CorpusManifest.read(root / "manifest.json"), [root]).lectures[0], mod.IngestConfig(keyframes=False))
    path = root / "_derived/L1/units.jsonl"
    lines = path.read_text().splitlines()
    d = json.loads(lines[0]); d.setdefault("links", {})["windows"] = ["L1:tw:999999999"]
    path.write_text("\n".join([json.dumps(d)] + lines[1:]))
    with pytest.raises(RuntimeError, match="unknown unit"):
        mod.stage_write(ctx)


def _audit(root, **status):
    assets = [{"asset_id": f"L1:{role}", "status": status.get(role, "cleared"), "reasons": [f"{role} problem"] if status.get(role) == "blocked" else []}
              for role in ("video", "notes_pdf", "transcript_vtt")]
    (root / "license_audit.json").write_text(json.dumps({"assets": assets}))


def test_licence_gate_blocks_marks_internal_use_and_can_be_required(tmp_path):
    root = make_corpus(tmp_path / "c")
    with pytest.raises(ic.LicenseBlocked, match="no license_audit.json"):
        ic.ingest(root, require_license_audit=True)
    _audit(root, video="blocked")
    with pytest.raises(ic.LicenseBlocked, match="L1:video: blocked"):
        ic.ingest(root)
    assert not (root / "_derived").exists(), "nothing was ingested from a blocked asset"
    _audit(root, video="needs_review")
    assert ic.ingest(root, require_license_audit=True)["all_done"]
    lic = json.loads((root / "_derived/L1/ingest_manifest.json").read_text())["license"]
    assert lic["audited"] and lic["internal_research_only"] and lic["asset_status"]["L1:video"] == "needs_review" and lic["audit_sha256"]
    assert ic.corpus_summary(root)["lectures"]["L1"]["license"]["internal_research_only"] is True
    _audit(root)
    assert ic.ingest(root, cfg=ic.IngestConfig(window_target_s=25.0))["all_done"]
    assert json.loads((root / "_derived/L1/ingest_manifest.json").read_text())["license"]["internal_research_only"] is False
