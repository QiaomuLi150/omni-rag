"""Demo preparation guards: incremental embedding cap, subset runs that keep other vectors, excluded intervals, per-service budgets, the supplemental human check."""

import hashlib
import json

import numpy as np
import pytest

from bench import demo_prep as dp
from bench import e1_embed as e1
from bench import embed_course as ec
from bench import mit_demo as md
from src.lectures import ingest_cpu as ic
from src.lectures import licensecheck, mvp
from tests.lectures_fixtures import make_corpus


def _fixture_course(tmp_path, lectures=("L1",), fixture=True):
    root = make_corpus(tmp_path / "c", lectures=lectures, seconds=240)
    assert ic.ingest(root)["all_done"]
    if fixture:
        licensecheck.write_fixture_provenance(root, "src.lectures.synth_course")
    return root


def test_per_service_budgets_are_enforced_separately_and_in_total():
    b = mvp.CallBudget(5, {"embed_text": 2, "generate": 2, "minicpmo": 1})
    b.spend("embed_text"), b.spend("embed_text")
    with pytest.raises(mvp.BudgetExhausted, match="embed_text"):
        b.spend("embed_text")
    b.spend("generate"), b.spend("minicpmo")
    with pytest.raises(mvp.BudgetExhausted, match="minicpmo"):
        b.spend("minicpmo")
    b.spend("generate")
    assert b.left == 0 and b.log.count("generate") == 2
    with pytest.raises(mvp.BudgetExhausted):
        b.spend("generate")


def test_the_request_budget_lists_planned_and_maximum_per_port_from_the_routes():
    vis = {"id": "a", "question": "What did the lecturer say while the arrow pointed at the box?"}
    txt = {"id": "b", "question": "What is a hash table?"}
    full = md.request_budget([vis, txt], verifier=True, av=True)
    assert full["totals"] == {"8001": {"planned": 2, "max": 2}, "8003": {"planned": 2, "max": 3}, "8004": {"planned": 1, "max": 1}}, "the maximum counts the Qwen fallback after a failed audio-video request"
    nav = md.request_budget([vis, txt], verifier=True, av=False)
    assert nav["totals"]["8003"] == {"planned": 3, "max": 3} and nav["totals"]["8004"] == {"planned": 0, "max": 0}
    off = md.request_budget([vis, txt], verifier=False, av=False)
    assert off["totals"]["8003"] == {"planned": 2, "max": 2}, "without the verifier a visual-first question is answered text-first: one reader request"
    assert ":8004" in md.format_budget(full)


def test_the_embedding_cap_is_incremental_on_top_of_the_existing_ledger(tmp_path, capsys):
    root = _fixture_course(tmp_path)
    out = tmp_path / "o"
    led = e1.Ledger(out / "ledger.jsonl")
    for k in range(7):                                                      # an earlier workload already used 7 requests in this folder
        led.append({"event": "request", "kind": "e1a", "group": "text", "outcome": "ok", "seconds": 0.1, "n_items": 1, "est_tokens": 10, "attempt": 1, "before": {"running": 0, "waiting": 0, "loadavg1": 1.0}, "after": {}, "ts": 1.0 + k})
    rc = ec.main(["--root", str(root), "--out", str(out), "--dry-run", "--max-new-requests", "1"])
    rep = json.loads((out / "embed_course_report.json").read_text())
    assert rc == 1 and rep["new_requests"] == 1 and rep["cap"] == 8 and "exhausted" in (rep["stop"] or ""), "one new request is allowed, not 'up to a cumulative cap of one'"
    assert any(r.get("event") == "authorized_increment" and r["baseline"] == 7 and r["new_requests"] == 1 for r in e1.Ledger(out / "ledger.jsonl").rows())


def test_a_subset_run_keeps_the_vectors_of_the_other_lectures(tmp_path):
    root = _fixture_course(tmp_path, lectures=("L1", "L2"))
    out = tmp_path / "o"
    assert ec.main(["--root", str(root), "--out", str(out), "--dry-run", "--max-requests", "50"]) == 0
    before = set(np.load(out / "vectors_text.npz")["ids"].tolist())
    assert {i.split(":")[0] for i in before} == {"L1", "L2"}
    assert ec.main(["--root", str(root), "--out", str(out), "--dry-run", "--max-requests", "50", "--lectures", "L2", "--frames-per-lecture", "3"]) == 0
    after = set(np.load(out / "vectors_text.npz")["ids"].tolist())
    assert after == before and (out / "vectors_text.npz.before_embed_course").exists(), "assembling from a subset plan must not drop the other lectures"


def test_a_frozen_selection_must_match_the_plan_and_a_real_corpus_needs_the_supplemental_check(tmp_path, capsys):
    root = _fixture_course(tmp_path, fixture=False)
    plan = e1.build_plan(root)
    frames = plan.by_group("image")[:3]
    sel = {"frame_ids": [f.item_id for f in frames], "frames": [{"item_id": f.item_id, "content_hash": f.content_hash} for f in frames]}
    f = tmp_path / "sel" / "frame_selection.json"
    f.parent.mkdir()
    f.write_text(json.dumps(sel))
    base = ["--root", str(root), "--out", str(tmp_path / "o"), "--frames-file", str(f), "--authorized-by", "owner", "--max-new-requests", "2", "--plan-hash", "x"]
    assert ec.main(base) == 2 and "supplemental" in capsys.readouterr().err, "no network call: refused before anything is sent"
    f.write_text(json.dumps({**sel, "frame_ids": sel["frame_ids"] + ["nope:kf:1"]}))
    assert ec.main(base) == 2 and "not in the plan" in capsys.readouterr().err
    f.write_text(json.dumps({**sel, "frames": [{"item_id": frames[0].item_id, "content_hash": "0" * 8}]}))
    assert ec.main(base) == 2 and "changed since the selection was frozen" in capsys.readouterr().err
    assert ec.main(base[:-2] + ["--max-new-requests", "-1"]) == 2


def test_the_supplemental_check_must_be_a_persons_complete_confirmation_of_the_frozen_selection(tmp_path):
    ids = ["L:kf:1", "L:kf:2"]
    (tmp_path / "frame_selection.json").write_text(json.dumps({"frame_ids": ids}))
    assert "no supplemental_check.json" in dp.supplemental_issues(tmp_path)[0]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    good = {"reviewer": "Pat Example", "date": "2026-10-30", "frame_selection_sha256": digest, "frames_ok": "all", "frames_flagged": []}
    chk = tmp_path / "supplemental_check.json"
    chk.write_text(json.dumps(good))
    assert dp.supplemental_issues(tmp_path) == []
    for bad, why in (({"reviewer": "Claude assistant"}, "person"), ({"frame_selection_sha256": "0"}, "different frame selection"), ({"frames_ok": ["L:kf:1"]}, "not every frozen frame"),
                     ({"frames_flagged": ["L:kf:2"]}, "flagged")):
        chk.write_text(json.dumps({**good, **bad}))
        assert any(why in i for i in dp.supplemental_issues(tmp_path)), bad
    chk.write_text(json.dumps(good))
    assert "no clip_check.json" in dp.supplemental_issues(tmp_path, need_av=True)[0]
    (tmp_path / "clip_check.json").write_text(json.dumps({"checked": [{"id": "q4", "window": "1:00-1:20"}]}))
    chk.write_text(json.dumps({**good, "av_windows_ok": ["q4:1:00-1:20"]}))
    assert dp.supplemental_issues(tmp_path, need_av=True) == []
    chk.write_text(json.dumps({**good, "av_windows_ok": []}))
    assert any("audio-video window" in i for i in dp.supplemental_issues(tmp_path, need_av=True))


def test_reviewed_excluded_intervals_are_not_indexed_and_never_reach_an_audio_video_clip(tmp_path, monkeypatch):
    from bench.lecturebench.staging import StagingIndex
    from tests.test_lectures_mvp import _real_style_root

    root, out, _ = _real_style_root(tmp_path)
    review = {"SYN1:video": {"asset_id": "SYN1:video", "decision": "cleared", "exceptions": [{"start_s": 10.0, "end_s": 20.0, "what": "student voice", "category": "privacy", "status": "excluded"},
                                                                                         {"start_s": 30.0, "end_s": 32.0, "what": "kept", "category": "privacy", "status": "accepted", "rationale": "r"}]}}
    monkeypatch.setattr(licensecheck, "load_reviews", lambda path: review)
    ex = mvp.lecture_exclusions(root)
    assert list(ex) == ["SYN1"] and len(ex["SYN1"]) == 1, "an accepted concern stays in; excluded ones are listed"
    assert mvp.interval_exclusion(ex, "SYN1", 15, 16) and mvp.interval_exclusion(ex, "SYN1", 20, 25) is None and mvp.interval_exclusion(ex, "OTHER", 15, 16) is None
    all_units = StagingIndex.build(root, out, tmp_path / "i1")
    kept = StagingIndex.build(root, out, tmp_path / "i2", exclude=lambda u: u.start_timestamp is not None and bool(mvp.interval_exclusion(ex, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    try:
        gone = set(all_units.units) - set(kept.units)
        assert gone and all(all_units.units[g].start_timestamp < 20 and all_units.units[g].end_timestamp > 10 for g in gone)
    finally:
        all_units.close(), kept.close()
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.exclusions, pipe.av_windows = ex, {}
    res = type("R", (), {"evidence": [{"lecture_id": "SYN1", "t0": 8.0, "t1": 16.0, "units": []}]})()
    with pytest.raises(mvp.ExcludedInterval, match="not sent"):
        pipe._joint("q", res)                                          # only 1.5 s remain before the excluded interval: nothing is sent


def test_the_plan_hash_binds_the_post_review_state_and_says_when_it_is_not_final(tmp_path, capsys):
    root = _fixture_course(tmp_path, fixture=False)
    frames = e1.build_plan(root).by_group("image")[:3]
    f = tmp_path / "sel" / "frame_selection.json"
    f.parent.mkdir()
    f.write_text(json.dumps({"frame_ids": [x.item_id for x in frames], "frames": [{"item_id": x.item_id, "content_hash": x.content_hash} for x in frames]}))
    args = ["--root", str(root), "--out", str(tmp_path / "o"), "--frames-file", str(f), "--max-new-requests", "2", "--plan-only"]

    def plan():
        assert ec.main(args) == 0
        return json.loads(capsys.readouterr().out)

    first = plan()
    assert first["final"] is False and any("not cleared" in w or "no licence audit" in w or "needs_review" in w for w in first["not_final_because"]) and len(first["frames"]) == 3
    assert {x["item_id"] for x in first["frames"]} == {x.item_id for x in frames}
    (root / "reviews.json").write_text("[]")                                   # the review state changed after a hash was authorized
    second = plan()
    assert second["plan_hash"] != first["plan_hash"] and second["review_state"]["reviews_sha256"] != first["review_state"]["reviews_sha256"]
    assert plan()["plan_hash"] == second["plan_hash"], "stable while nothing changes"


def test_a_clip_is_trimmed_around_an_excluded_interval_and_kept_inside_the_approved_windows():
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.exclusions = {"L": [(942.95, 944.62, "privacy: audience question")]}
    pipe.av_windows = {}
    assert pipe.clip_window("L", 930.0, 960.0) == (930.0, 942.45), "a 20 s clip from 930 s stops 0.5 s before the audience question"
    assert pipe.clip_window("L", 945.0, 965.0) == (945.12, 965.0), "after it, it starts 0.5 s after"
    assert pipe.clip_window("L", 940.0, 950.0) is None, "less than the minimum remains on either side"
    assert pipe.clip_window("OTHER", 10.0, 40.0) == (10.0, 30.0)
    pipe.av_windows = {"L": [(875.0, 942.0), (945.0, 1000.0)]}
    assert pipe.clip_window("L", 925.0, 945.0) == (925.0, 942.0) and pipe.clip_window("L", 1010.0, 1030.0) is None, "outside every approved window"
    pipe.exclusions = {}
    assert pipe.clip_window("L", 990.0, 1030.0) == (990.0, 1000.0)


# --- the L15 audience exclusion (942.95-944.62 s, protected 942.45-945.12 s with the 0.5 s margin) --------------------------------------

L15_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1] / "data/lectures/ocw_6006_s2020"
L15_WINDOWS = {"ocw6006s20_l15": [(875.0, 942.0), (946.0, 1000.0)]}
EXCL = {"ocw6006s20_l15": [(942.95, 944.62, "privacy: audience question")]}
real_data = pytest.mark.skipif(not (L15_ROOT / "confirmed_exclusions.json").exists() or not (L15_ROOT / "_demo_prep/frame_selection.json").exists(), reason="needs the L15 data on this machine")


def _pipe():
    pipe = mvp.Pipeline.__new__(mvp.Pipeline)
    pipe.exclusions, pipe.av_windows = EXCL, L15_WINDOWS
    return pipe


def test_the_margin_is_applied_by_the_trimming_and_the_reviewed_timestamps_stay_as_reviewed():
    assert mvp.EXCLUSION_MARGIN_S == 0.5
    pipe = _pipe()
    assert pipe.clip_window("ocw6006s20_l15", 925.0, 945.0) == (925.0, 942.0), "the approved window ends at 942.0, already outside the protected 942.45"
    pipe.av_windows = {}
    assert pipe.clip_window("ocw6006s20_l15", 930.0, 960.0) == (930.0, 942.45)
    assert pipe.clip_window("ocw6006s20_l15", 944.0, 964.0) == (945.12, 964.0)
    assert EXCL["ocw6006s20_l15"][0][:2] == (942.95, 944.62), "the stored interval is the reviewed one, without the margin"


def test_no_selected_clip_ever_overlaps_the_protected_interval_and_a_clip_under_six_seconds_is_not_made():
    pipe = _pipe()
    prot = (942.95 - 0.5, 944.62 + 0.5)
    seen = 0
    for t0 in np.arange(860.0, 1010.0, 0.37):
        for end in (t0 + 8.0, t0 + 20.0, t0 + 31.0):                       # the moment's own end; the clip is capped at 20 s from its start
            w = pipe.clip_window("ocw6006s20_l15", float(t0), float(end))
            if w is None:
                continue
            seen += 1
            assert w[1] - w[0] >= mvp.MIN_CLIP_S and not (w[0] < prot[1] and w[1] > prot[0]), (t0, end, w)
            assert any(a <= w[0] and w[1] <= b for a, b in L15_WINDOWS["ocw6006s20_l15"]), "inside an approved window"
    assert seen > 100
    assert pipe.clip_window("ocw6006s20_l15", 940.0, 950.0) is None and pipe.clip_window("ocw6006s20_l15", 1000.0, 1020.0) is None


def test_the_second_window_starts_at_15_46_because_15_45_would_overlap_the_padded_interval_by_0_12_s():
    assert 945.0 < 944.62 + mvp.EXCLUSION_MARGIN_S and abs((944.62 + mvp.EXCLUSION_MARGIN_S) - 945.0 - 0.12) < 1e-9
    assert L15_WINDOWS["ocw6006s20_l15"][1][0] >= 944.62 + mvp.EXCLUSION_MARGIN_S


@real_data
def test_the_confirmed_exclusion_record_rejects_the_overlapping_1529_frame_and_keeps_the_1505_frame():
    assert licensecheck.load_confirmed_exclusions(L15_ROOT)["ocw6006s20_l15:video"][0][:2] == (942.95, 944.62)
    assert mvp.lecture_exclusions(L15_ROOT)["ocw6006s20_l15"][0][:2] == (942.95, 944.62)
    plan = e1.build_plan(L15_ROOT, lectures=["ocw6006s20_l15"])
    spans = {u.item_id: (u.start_timestamp, u.end_timestamp) for u in mvp.load_units(L15_ROOT) if u.kind.value == "keyframe"}
    old, new = "ocw6006s20_l15:kf:000929929", "ocw6006s20_l15:kf:000905905"
    assert spans[old][0] < 944.62 and spans[old][1] > 942.95, "the 15:29 frame stays on screen through the excluded interval"
    assert old in {e["item_id"] for e in plan.excluded} and old not in {i.item_id for i in plan.items}
    assert spans[new] == (905.905, 929.929) and new in {i.item_id for i in plan.items}, "the 15:05 frame's exposure ends before 942.95"
    with pytest.raises(ValueError, match="not in the plan"):
        ec.select_by_ids(plan, [old, new])
    sel = json.loads((L15_ROOT / "_demo_prep/frame_selection.json").read_text())
    assert old not in sel["frame_ids"] and new in sel["frame_ids"] and sel["frames_in_excluded_or_unresolved_intervals"] == []
    for f in sel["frames"]:
        assert not (f["start"] < 944.62 and f["end"] > 942.95), f"{f['item_id']} overlaps the excluded interval"


@real_data
def test_the_excluded_transcript_window_is_not_indexed_and_the_frozen_clip_windows_and_routes_are_as_approved():
    from bench.lecturebench.staging import StagingIndex

    out = L15_ROOT / "_e1"
    if not (out / "vectors_text.npz").exists():
        pytest.skip("needs the stored text vectors")
    import tempfile

    ex = mvp.lecture_exclusions(L15_ROOT)
    with tempfile.TemporaryDirectory() as d:
        idx = StagingIndex.build(L15_ROOT, out, __import__("pathlib").Path(d) / "i", exclude=lambda u: u.start_timestamp is not None and bool(mvp.interval_exclusion(ex, u.lecture_id, u.start_timestamp, u.end_timestamp)))
        try:
            tw = [(u.start_timestamp, u.end_timestamp) for u in idx.units.values() if u.lecture_id == "ocw6006s20_l15" and u.kind.value == "transcript_window"]
        finally:
            idx.close()
    assert not any(a < 944.62 and b > 942.95 for a, b in tw) and any(abs(a - 904.6) < 0.5 for a, _ in tw) and any(abs(a - 963.6) < 0.5 for a, _ in tw), "only the window holding the audience question is gone"
    qs = {q["id"]: q for q in json.loads((L15_ROOT.parents[2] / "bench/mit_questions_draft.json").read_text())["questions"]}
    assert qs["q4"]["av_windows_s"] == [[875, 942], [946, 1000]]
    assert [md.route_of(qs[k]["question"]) for k in ("q4", "q5", "q6")] == ["visual_first", "text_first", "text_first"]
    b = md.request_budget([qs[k] for k in ("q4", "q5", "q6")], verifier=True, av=True)["totals"]
    assert b == {"8001": {"planned": 3, "max": 3}, "8003": {"planned": 3, "max": 4}, "8004": {"planned": 1, "max": 1}}


def test_the_plan_hash_changes_with_the_confirmed_exclusions_and_the_selection_and_is_stable_otherwise(tmp_path, capsys):
    root = _fixture_course(tmp_path, fixture=False)
    frames = e1.build_plan(root).by_group("image")[:4]
    f = tmp_path / "sel" / "frame_selection.json"
    f.parent.mkdir()

    def write(fs):
        f.write_text(json.dumps({"frame_ids": [x.item_id for x in fs], "frames": [{"item_id": x.item_id, "content_hash": x.content_hash} for x in fs]}))

    def plan_hash():
        assert ec.main(["--root", str(root), "--out", str(tmp_path / "o"), "--frames-file", str(f), "--max-new-requests", "2", "--plan-only"]) == 0
        return json.loads(capsys.readouterr().out)

    write(frames[:3])
    h1 = plan_hash()
    assert plan_hash()["plan_hash"] == h1["plan_hash"], "unchanged inputs: the same hash"
    write(frames)
    h2 = plan_hash()
    assert h2["plan_hash"] != h1["plan_hash"], "an approved selection that changes changes the hash"
    write(frames[:3])
    assert plan_hash()["plan_hash"] == h1["plan_hash"]
    t = frames[0].meta_dict()["t"]
    (root / "confirmed_exclusions.json").write_text(json.dumps({"exclusions": [{"asset_id": frames[0].meta_dict()["asset_id"], "start_s": t, "end_s": t + 0.5, "what": "x", "category": "privacy", "status": "excluded"}]}))
    capsys.readouterr()
    assert ec.main(["--root", str(root), "--out", str(tmp_path / "o"), "--frames-file", str(f), "--max-new-requests", "2", "--plan-only"]) == 2, "a frozen frame inside a confirmed exclusion is refused, not skipped"
