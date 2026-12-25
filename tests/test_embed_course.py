"""embed_course: the licence gate for real corpora, the frame sample, and a plan that sends nothing."""

import json
import shutil

from bench import embed_course as ec
from bench import e1_embed as e1
from src.lectures import ingest_cpu as ic
from tests.lectures_fixtures import make_corpus


def _course(tmp_path, corpus_id, fixture=False):
    """A tiny course; ``fixture=True`` gives it a verified local-fixture provenance record (what the project's own generators write)."""
    from src.lectures import licensecheck

    root = make_corpus(tmp_path / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    m = root / "manifest.json"
    d = json.loads(m.read_text())
    d["corpus_id"] = corpus_id
    m.write_text(json.dumps(d))
    if fixture:
        licensecheck.write_fixture_provenance(root, "src.lectures.synth_course")
    return root


def test_a_name_never_bypasses_the_clearance_only_verified_fixture_provenance_does(tmp_path, capsys):
    real = _course(tmp_path / "r", "ocw_something")
    assert not ec.is_synthetic(real)
    assert ec.main(["--root", str(real), "--out", str(tmp_path / "o1"), "--plan-only"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["gated_videos"] and rep["frames_gated"] == rep["counts"]["image"] > 0 and rep["inputs_to_embed"]["image"] == 0 and rep["sent"] == 0
    assert rep["frame_requests_if_all_cleared"] >= 1
    named = _course(tmp_path / "n", "synthetic_looks_innocent")
    assert not ec.is_synthetic(named), "a synthetic_ name is not provenance"
    assert ec.main(["--root", str(named), "--out", str(tmp_path / "o3"), "--plan-only"]) == 0
    assert json.loads(capsys.readouterr().out)["frames_gated"] > 0
    syn = _course(tmp_path / "s", "anything_at_all", fixture=True)
    assert ec.is_synthetic(syn)
    assert ec.main(["--root", str(syn), "--out", str(tmp_path / "o2"), "--plan-only"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert not rep["gated_videos"] and rep["inputs_to_embed"]["image"] == rep["counts"]["image"]


def test_the_dry_run_of_a_real_corpus_embeds_no_frames(tmp_path):
    real = _course(tmp_path / "r", "ocw_something")
    out = tmp_path / "o"
    ec.main(["--root", str(real), "--out", str(out), "--dry-run"])
    assert not (out / "vectors_image.npz").exists() or len(__import__("numpy").load(out / "vectors_image.npz")["ids"]) == 0


def test_the_sample_is_even_in_time_deduplicated_and_content_blind(tmp_path):
    root = _course(tmp_path / "r", "synthetic_demo", fixture=True)
    plan = e1.build_plan(root)
    n_all = len(plan.by_group("image"))
    rep = ec.select_frames(plan, 3)
    kept = plan.by_group("image")
    assert rep["frames_kept"] == len(kept) <= 3 * len({f.lecture_id for f in kept}) and rep["frames_dropped"] == n_all - len(kept)
    assert len({f.content_hash for f in kept}) == len(kept)
    for lec in {f.lecture_id for f in kept}:
        ts = sorted(f.meta_dict()["t"] for f in kept if f.lecture_id == lec)
        assert ts == sorted(ts) and len(ts) > 1 and ts[-1] - ts[0] > 0, "spread over the lecture, not clustered"
    assert plan.by_group("text"), "other groups untouched"


def test_the_real_lecture_demo_is_blocked_until_cleared_and_reports_failures_per_question(tmp_path, capsys):
    from bench import mit_demo as md
    from src.lectures import mvp

    (tmp_path / "q.json").write_text('{"questions": []}')
    assert md.main(["--root", str(tmp_path / "none"), "--questions", str(tmp_path / "q.json"), "--out", str(tmp_path / "o")]) == 2, "blocked without cleared videos, frame vectors and an authorization"

    class Budget:
        log = []

    class Pipe:
        def ask(self, q, v):
            if "boom" in q:
                raise RuntimeError("down")
            raise mvp.BudgetExhausted("used up")

    rows = md.run_questions(Pipe(), lambda q: None, [{"id": "a", "question": "boom"}, {"id": "b", "question": "x"}, {"id": "c", "question": "never reached"}], Budget())
    assert [r["id"] for r in rows] == ["a", "b"], "a spent budget stops the run; the next question is not attempted"
    assert rows[0]["failures"] and rows[1]["failures"] and all(r["human_verdict"] is None for r in rows)
    s = md.summarize(rows)
    assert s["with_failures"] == 2 and s["human_verdicts_filled"] == 0 and "NOT assessed" in s["note"]


def test_fixture_provenance_fails_on_unlisted_generator_edited_manifest_or_swapped_file(tmp_path):
    from src.lectures import licensecheck as lc

    root = _course(tmp_path / "a", "x", fixture=True)
    assert lc.verify_fixture(root)[0]
    rec = json.loads((root / lc.FIXTURE_FILE).read_text())
    (root / lc.FIXTURE_FILE).write_text(json.dumps({**rec, "generator": "bench.something_else"}))
    assert "allowlist" in lc.verify_fixture(root)[1]
    (root / lc.FIXTURE_FILE).write_text(json.dumps(rec))
    video = next(root.glob("*/lecture.mp4"))
    original = video.read_bytes()
    video.write_bytes(original + b"\0")                                # a real lecture dropped in under the fixture's name
    assert not lc.verify_fixture(root)[0] and "differs" in lc.verify_fixture(root)[1]
    video.write_bytes(original)
    d = json.loads((root / "manifest.json").read_text())
    d["title"] = "edited"
    (root / "manifest.json").write_text(json.dumps(d))
    assert "manifest changed" in lc.verify_fixture(root)[1]


def test_a_live_run_on_a_real_corpus_needs_the_authorized_plan_hash(tmp_path, capsys):
    real = _course(tmp_path / "r", "ocw_x")
    assert ec.main(["--root", str(real), "--out", str(tmp_path / "o"), "--plan-only"]) == 0
    h = json.loads(capsys.readouterr().out)["plan_hash"]
    assert ec.main(["--root", str(real), "--out", str(tmp_path / "o"), "--authorized-by", "owner", "--plan-hash", "0000"]) == 2
    assert h and len(h) == 16


def test_the_frame_sample_drops_blank_frames_and_reports_content_statistics(tmp_path):
    root = _course(tmp_path / "r", "x", fixture=True)
    plan = e1.build_plan(root)
    rep = ec.select_frames(plan, 4, min_ink=0.0)
    some = next(iter(rep["lectures"].values()))
    assert all(0 <= r["ink"] <= 1 and r["edges"] >= 0 for r in some["selected"]) and some["worst_kept_at_embedder_size"] is not None
    plan2 = e1.build_plan(root)
    assert ec.select_frames(plan2, 4, min_ink=1.01)["frames_kept"] == 0, "frames below the content threshold are never selected"
