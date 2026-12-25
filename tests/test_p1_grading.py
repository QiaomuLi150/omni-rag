"""Code tests for the P1 grading package builder.  The sheets below are SYNTHETIC FIXTURES that exercise the arithmetic and the validation; they are not human labels and are never written into a package."""

import json
import zipfile

import pytest

from bench import p1_grading as p1


def _item(i, abstain=False):
    ans = "The minimum is over incoming neighbours. [ocw_x@10-20] Infinity covers unreachable vertices. [ocw_x@30-40]" if not abstain else "The retrieved lecture material does not contain the answer."
    return {"src_id": f"p{i:02d}", "category": "SECRET_CATEGORY", "author_note": "SECRET_NOTE", "question": f"Question number {i}?", "reference_answer": "Reference.",
            "rubric": [] if abstain else ["point one", "point two"], "expected_abstain": abstain, "gold": {}, "reference_passages": ["- speech 0:10-0:20: some text"], "answer_final": ans, "answer_raw": "RAW_TEXT_SECRET " + ans,
            "repairs": [{"action": "citation_moved"}] if i == 1 else [], "mixed_answer_and_abstention": i == 2, "citations_final": [] if abstain else ["ocw_x@10-20", "ocw_x@30-40"], "citations_raw": [],
            "moment_times": {"ocw_x@10-20": [10, 20, False], "ocw_x@30-40": [30, 40, False]}, "delivered_blocks": [{"moment": "ocw_x@10-20", "text": "[ocw_x@10-20] lecture text block"}],
            "frames": [], "truncated": [], "dropped_text_budget": [], "chain": None, "clock_example": "0:00"}


@pytest.fixture()
def package(tmp_path):
    files = []
    for r in (1, 2):
        f = tmp_path / f"items{r}.json"
        f.write_text(json.dumps({"source": {"set": f"set{r}", "report": f"rep{r}"}, "dropped": [], "items": [_item(i, abstain=(i == 5)) for i in range(1, 7)]}))
        files.append(f)
    out = tmp_path / "pkg"
    info = p1.assemble(files, out)
    return out, info


def test_kappa_values():
    assert p1.kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert p1.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    assert p1.kappa(["a", "a"], ["a", "a"]) is None, "undefined when both graders use one label throughout"


def test_grader_packages_show_neutral_ids_and_hide_everything_that_could_prime(package):
    out, info = package
    assert info["rounds"] == {"1": 6, "2": 6}
    for g in ("A", "B"):
        text = "\n".join(p.read_text() for p in (out / f"grader_{g}").rglob("*") if p.is_file() and p.suffix in (".md", ".json"))
        for secret in ("SECRET_CATEGORY", "SECRET_NOTE", "RAW_TEXT_SECRET", "citation_moved", "p01", "p02", "MIXED", "COORDINATOR"):
            assert secret not in text, secret
        assert "R1-0" in text and "R2-0" in text
        with zipfile.ZipFile(out / f"P1_grader_{g}.zip") as z:
            names = z.namelist()
            assert not any("COORDINATOR_PRIVATE" in n or f"grader_{'B' if g == 'A' else 'A'}" in n for n in names)


def test_each_grader_gets_a_different_order_and_every_sheet_is_blank(package):
    out, _ = package
    key = json.loads((out / "COORDINATOR_PRIVATE/key.json").read_text())
    a, b = key["rounds"]["1"]["orders"]["A"], key["rounds"]["1"]["orders"]["B"]
    assert sorted(a) == sorted(b) and a != b, "same items, different presentation order"
    assert key["rounds"]["1"]["items"][a[0]]["category"] == "SECRET_CATEGORY", "the withheld information is in the key"
    s1 = json.loads((out / "grader_A/round1/part1_sheet.json").read_text())
    s2 = json.loads((out / "grader_A/round1/part2_sheet.json").read_text())
    assert all(it["J1_correctness"] is None and all(v is None for v in it["J1_rubric_points"].values()) for it in s1["items"])
    assert all(c["support_by_cited"] is None for it in s2["items"] for c in it["J2_claims"])
    assert len(p1.validate(s1, 1)) >= 6 and p1.validate(s2, 2), "a blank sheet is reported as incomplete, not accepted"


def _fill(sheet, part, j1="correct", support="supported", present="fully present"):
    for it in sheet["items"]:
        if part == 1:
            it["J1_correctness"] = j1 if it["J1_rubric_points"] else "correctly abstained"
            it["J1_rubric_points"] = {k: "met" for k in it["J1_rubric_points"]}
            it["J1_contains_a_false_claim"] = "no"
        else:
            for c in it["J2_claims"]:
                c.update(support_by_cited=support, supported_by_other_delivered_evidence="no", claim_split_error="no")
            it["J3_sufficiency"] = {k: ({"present_in_delivered_evidence": present, "where": "transcript"} if k != "control_answer_present_in_delivered_evidence" else "no") for k in it["J3_sufficiency"]}
    return sheet


def test_agreement_report_lists_labels_and_every_disagreement_without_a_threshold(package):
    out, _ = package
    key = json.loads((out / "COORDINATOR_PRIVATE/key.json").read_text())
    load = lambda g, n: json.loads((out / f"grader_{g}/round1/part{n}_sheet.json").read_text())
    a = {1: _fill(load("A", 1), 1), 2: _fill(load("A", 2), 2)}
    b = {1: _fill(load("B", 1), 1, j1="partly correct"), 2: _fill(load("B", 2), 2, support="partly")}
    assert not p1.validate(a[1], 1) and not p1.validate(b[2], 2)
    rep = p1.agree(key, "1", {"A": a, "B": b})
    assert "Descriptive only" in rep and "not a reliability certificate" in rep and "pass" not in rep.lower().replace("passage", "")
    assert "J1 overall" in rep and "J2 citation support (claims)" in rep and "J3 sufficiency (present)" in rep
    assert rep.count("- `R1-") >= 10 and "partly correct" in rep and "partly" in rep and "adjudication" in rep.lower()


def test_an_incomplete_sheet_is_not_analysed(package):
    out, _ = package
    key = json.loads((out / "COORDINATOR_PRIVATE/key.json").read_text())
    blank = json.loads((out / "grader_B/round1/part1_sheet.json").read_text())
    good = _fill(json.loads((out / "grader_A/round1/part1_sheet.json").read_text()), 1)
    rep = p1.agree(key, "1", {"A": {1: good}, "B": {1: blank}})
    assert "empty or invalid cells" in rep and "Not analysed" in rep


def test_claims_are_split_per_sentence_and_keep_their_tags():
    cl = p1.split_claims("First claim. [ocw_x@1-2] Second claim [ocw_x@3-4].\n\n- list item")
    assert len(cl) >= 3 and any("[ocw_x@3-4]" in c for c in cl)


def test_p2_views_are_three_restricted_folders_with_a_manifest(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    from bench import p2_views

    vid = tmp_path / "rec.mp4"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 90))
    for n in range(240):                                           # 24 s: a new colour every 4 s, so the extractor sees changes
        w.write(np.full((90, 160, 3), (40 * ((n // 40) % 6), 255 - 40 * ((n // 40) % 6), 90), dtype=np.uint8))
    w.release()
    (tmp_path / "t.txt").write_text("0:00 spoken words")
    (tmp_path / "n.md").write_text("handout")
    info = p2_views.build(vid, tmp_path / "t.txt", tmp_path / "n.md", tmp_path / "views")
    assert info["keyframes"] >= 1
    v = tmp_path / "views"
    assert (v / "V1_text/transcript.txt").exists() and not list((v / "V1_text").rglob("*.jpg")) and not list((v / "V1_text").rglob("*.mp4"))
    assert list((v / "V2_text_frames/frames").glob("*.jpg")) and not list((v / "V2_text_frames").rglob("*.mp4"))
    assert (v / "V3_full/rec.mp4").exists()
    man = json.loads((v / "MANIFEST.json").read_text())
    assert set(man["views"]) == {"V1_text", "V2_text_frames", "V3_full"} and all(len(h) == 64 for views in man["views"].values() for h in views.values())


def test_the_license_notice_travels_with_each_grader_copy_and_the_report_names_each_rounds_source(tmp_path, package):
    out, _ = package
    notice = tmp_path / "notice.md"
    notice.write_text("# Source attribution\nCC BY-NC-SA 4.0")
    files = [tmp_path / "items1.json", tmp_path / "items2.json"]
    out2 = tmp_path / "pkg2"
    info = p1.assemble(files, out2, attribution=notice)
    for g in ("A", "B"):
        assert "CC BY-NC-SA" in (out2 / f"grader_{g}/ATTRIBUTION_AND_USE.md").read_text()
        assert "ATTRIBUTION_AND_USE.md" in "\n".join(zipfile.ZipFile(out2 / f"P1_grader_{g}.zip").namelist())
    key = json.loads((out2 / "COORDINATOR_PRIVATE/key.json").read_text())
    rep = p1.agree(key, "2", {"A": {}, "B": {}})
    assert "set2" in rep and "never pooled" in rep and info["rounds"] == {"1": 6, "2": 6}
