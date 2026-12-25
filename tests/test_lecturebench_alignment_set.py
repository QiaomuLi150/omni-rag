"""The blinded alignment set: package building, no leakage of system output, annotation validation, scoring, agreement, consensus."""

import csv
import json
import re

import pytest

from bench.lecturebench import alignment_set as als
from src.lectures import ingest_cpu as ic
from tests.lectures_fixtures import make_corpus


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = make_corpus(tmp_path_factory.mktemp("als") / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    out = root / "_set"
    manifest = als.build_package(root, out, windows_per_lecture=10, overlap_items=30)
    key = json.loads((out / "_key" / "system_key.json").read_text())
    return root, out, manifest, key


def read_sheet(path):
    return list(csv.DictReader(open(path, newline="")))


def write_sheet(path, rows):
    with open(path, "w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=als.COLUMNS)
        w.writeheader()
        w.writerows(rows)


def fill(out, name, key, *, start_shift=0.0, label_override=None, uncovered=(), drop_windows=()):
    """An annotator who agrees with the system (shifted by ``start_shift`` seconds) except where told otherwise."""
    rows = read_sheet(out / "annotators" / name / f"annotator_{name}.csv")
    for r in rows:
        it = key["items"][r["item_id"]]
        if it["type"] == "anchor":
            if r["item_id"] in uncovered or not it["system_covered"]:
                r["covered"] = "no"
            else:
                r["covered"] = "yes"
                s = min(sp[0] for sp in it["system_spans"])
                r["start_s"], r["end_s"] = f"{s + start_shift:.1f}", f"{max(sp[1] for sp in it['system_spans']):.1f}"
        else:
            r["section_id"] = (label_override or {}).get(r["item_id"], it["system_label"])
    write_sheet(out / f"filled_{name}.csv", rows)
    return out / f"filled_{name}.csv"


def sections(out):
    return [r["section_id"] for r in csv.DictReader(open(out / "annotators" / "A" / "sections.csv"))]


def test_package_shape_blinding_and_overlap(built):
    root, out, manifest, key = built
    assert manifest["anchors"] == 2 and manifest["windows"] == 10 and manifest["items"] == 12
    a, b = read_sheet(out / "annotators/A/annotator_A.csv"), read_sheet(out / "annotators/B/annotator_B.csv")
    assert len(a) == 12 and {r["item_id"] for r in b} <= {r["item_id"] for r in a} and len(b) == min(12, max(30, 30))
    secret = re.compile(r"random|boundary|off_anchor|low_confidence|filler|system|stratum|confidence", re.I)
    for who in ("A", "B"):
        folder = out / "annotators" / who
        assert {p.name for p in folder.iterdir()} == {f"annotator_{who}.csv", "INSTRUCTIONS.md", "sections.csv"}, "a reviewer's folder holds the sheet, the instructions and the section list: nothing else"
        for name in (f"annotator_{who}.csv", "sections.csv"):
            assert not secret.search((folder / name).read_text().replace("annotator", "")), f"{name} mentions system output"
    assert not list((out / "annotators").rglob("system_key*")) and (out / "_key" / "system_key.json").exists(), "the key is never inside a reviewer's folder"
    for r in a + b:
        assert all(r[c] == "" for c in ("covered", "start_s", "end_s", "section_id", "also_section_id", "notes")), "the sheets arrive blank"
    confidences = {f"{it['system_confidence']:.3f}" for it in key["items"].values() if it["type"] == "window"}
    sheet_text = (out / "annotators/A/annotator_A.csv").read_text()
    assert not any(c in sheet_text for c in confidences if len(c) > 4 and c not in ("1.000",)), "no confidence value appears in the sheet"
    assert key["items"] and all("system_label" in v or "system_spans" in v for v in key["items"].values())
    assert manifest["strata"].get("random", 0) >= 1 and sum(manifest["strata"].values()) == 10
    assert json.loads((out / "alignment_set_manifest.json").read_text())["key_sha256"] == manifest["key_sha256"]


def test_building_is_deterministic_and_the_random_stratum_is_not_biased_to_the_edges(built, tmp_path):
    root, out, manifest, key = built
    again = als.build_package(root, tmp_path / "again", windows_per_lecture=10, overlap_items=30)
    assert again["item_ids_sha256"] == manifest["item_ids_sha256"] and again["key_sha256"] == manifest["key_sha256"]
    units = [json.loads(l) for l in (root / "_derived/L1/units.jsonl").read_text().splitlines()]
    align = json.loads((root / "_derived/L1/alignment.json").read_text())
    import random
    sample = als.sample_windows(units, align, 12, random.Random(1))
    ids = [u["item_id"] for u, _ in sample]
    assert len(ids) == len(set(ids)) == 12, "disjoint strata, exactly the requested number"
    assert {s for _, s in sample} <= {"random", "boundary", "off_anchor", "low_confidence", "filler"}


def test_validation_reports_problems_and_accepts_clock_times(built):
    root, out, manifest, key = built
    anchors = [i for i, v in key["items"].items() if v["type"] == "anchor"]
    windows = [i for i, v in key["items"].items() if v["type"] == "window"]
    rows = read_sheet(out / "annotators/A/annotator_A.csv")
    for r in rows:
        r["annotator"] = "A"
    by = {r["item_id"]: r for r in rows}
    by[anchors[0]].update(covered="yes", start_s="1:30", end_s="2:10")
    by[anchors[1]].update(covered="maybe")
    by[windows[0]].update(section_id="multiple")
    by[windows[1]].update(section_id="not-a-section")
    by[windows[2]].update(section_id="none")
    by[windows[3]].update(section_id=sections(out)[0], also_section_id="")
    write_sheet(out / "bad.csv", rows)
    loaded = als.load_annotations(out / "bad.csv", key, durations={"L1": 480.0}, sections=sections(out))
    assert loaded["rows"][anchors[0]]["start_s"] == 90.0 and loaded["rows"][windows[2]]["section_id"] == "none"
    text = " | ".join(loaded["problems"])
    assert "covered must be yes or no" in text and "multiple needs also_section_id" in text and "unknown section id" in text
    by[anchors[0]].update(start_s="500", end_s="")
    write_sheet(out / "bad2.csv", rows)
    assert any("after the end of the lecture" in p for p in als.load_annotations(out / "bad2.csv", key, durations={"L1": 480.0})["problems"])
    by[anchors[0]].update(start_s="100", end_s="50")
    write_sheet(out / "bad3.csv", rows)
    assert any("end_s before start_s" in p for p in als.load_annotations(out / "bad3.csv", key)["problems"])
    (out / "nocols.csv").write_text("a,b\n1,2\n")
    assert als.load_annotations(out / "nocols.csv", key)["problems"][0].startswith("missing columns")


def test_scoring_against_one_annotator_timing_false_claims_and_calibration(built):
    root, out, manifest, key = built
    agree = als.load_annotations(fill(out, "A", key), key, sections=sections(out))
    assert not agree["problems"]
    perfect = als.score_against(key, agree)
    assert perfect["anchors"]["start_error_s"]["median"] == 0.0 and perfect["windows"]["accuracy_all_strata"] == 1.0 and perfect["meets_target"]["median_le_20s"]
    anchors = [i for i, v in key["items"].items() if v["type"] == "anchor" and v["system_covered"]]
    shifted = als.score_against(key, als.load_annotations(fill(out, "A", key, start_shift=45.0), key, sections=sections(out)))
    assert shifted["anchors"]["start_error_s"]["median"] == 45.0 and shifted["anchors"]["hit_rate"] == {"within_10s": 0.0, "within_30s": 0.0, "within_60s": 1.0}
    assert shifted["meets_target"] == {"median_le_20s": False, "p90_le_60s": True, "caveat": shifted["meets_target"]["caveat"]}
    claimed = als.score_against(key, als.load_annotations(fill(out, "A", key, uncovered=anchors[:1]), key, sections=sections(out)))
    assert claimed["anchors"]["skipped_anchor_false_claims"] == 1 and claimed["anchors"]["skipped_anchor_false_claim_rate"] == pytest.approx(1 / 1)
    windows = [i for i, v in key["items"].items() if v["type"] == "window"]
    wrong = {w: "none" for w in windows[:4]}
    scored = als.score_against(key, als.load_annotations(fill(out, "A", key, label_override=wrong), key, sections=sections(out)))
    assert scored["windows"]["accuracy_all_strata"] == pytest.approx(1 - sum(1 for w in windows[:4] if key["items"][w]["system_label"] != "none") / 10)
    assert scored["windows"]["calibration_by_confidence_quarter"] and sum(b["n"] for b in scored["windows"]["calibration_by_confidence_quarter"]) == 10
    n_sys_none = sum(1 for w in windows if key["items"][w]["system_label"] == "none")
    off = scored["windows"]["off_anchor"]
    assert (off["precision"] is None) == (n_sys_none == 0), "precision exists exactly when the system labelled something off-anchor"


def test_two_annotators_agreement_consensus_and_report(built):
    root, out, manifest, key = built
    windows = [i for i, v in key["items"].items() if v["type"] == "window"]
    flip = {windows[0]: "none", windows[1]: "none"}
    a = als.load_annotations(fill(out, "A", key), key, sections=sections(out))
    b_rows_path = fill(out, "B", key, start_shift=20.0, label_override=flip)
    b = als.load_annotations(b_rows_path, key, sections=sections(out))
    ag = als.agreement(key, a, b)
    assert ag["items_in_common"] == 12 and ag["anchor_start_difference_s"]["median"] == 20.0
    assert ag["window_label_agreement"] <= 1.0 and set(ag["disagreeing_windows"]) <= set(flip)
    cons = als.consensus(key, a, b)
    assert all(abs(r["start_s"] - (min(sp[0] for sp in key["items"][i]["system_spans"]) + 10.0)) < 1e-6 for i, r in cons["rows"].items() if r["type"] == "anchor" and r["covered"])
    assert not (set(flip) & set(cons["rows"])) or all(key["items"][i]["system_label"] == "none" for i in set(flip) & set(cons["rows"]))
    report = als.score(key, [a, b])
    assert set(report) == {"per_annotator", "key_items", "annotator_agreement", "against_consensus"} and set(report["per_annotator"]) == {"A", "B"}
    adjudicated = {windows[0]: {"type": "window", "section_id": "none", "also": None, "notes": ""}}
    assert windows[0] in als.consensus(key, a, b, adjudicated)["rows"]


def test_command_line_build_and_score(built, tmp_path, capsys):
    root, out, manifest, key = built
    assert als.main(["build", "--root", str(root), "--out", str(tmp_path / "set"), "--windows-per-lecture", "6"]) == 0
    assert json.loads(capsys.readouterr().out)["windows"] == 6
    filled = fill(tmp_path / "set", "A", json.loads((tmp_path / "set" / "_key" / "system_key.json").read_text()))
    assert als.main(["score", "--out", str(tmp_path / "set"), "--annotations", str(filled)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["per_annotator"]["A"]["windows"]["accuracy_all_strata"] == 1.0


def test_rebuilding_never_overwrites_an_annotators_filled_sheet(built, tmp_path):
    root, _, _, key = built
    out = tmp_path / "set"
    als.build_package(root, out, windows_per_lecture=10, overlap_items=30)
    als.build_package(root, out, windows_per_lecture=10, overlap_items=30)           # an empty sheet may be rebuilt
    sheet = out / "annotators" / "A" / "annotator_A.csv"
    rows = read_sheet(sheet)
    rows[0]["covered"] = "yes"
    write_sheet(sheet, rows)
    before = sheet.read_text()
    with pytest.raises(ValueError, match="not overwriting"):
        als.build_package(root, out, windows_per_lecture=10, overlap_items=30)
    assert sheet.read_text() == before


def test_the_pilot_gives_both_annotators_every_item_with_the_same_blinding(built, tmp_path):
    root, _, _, _ = built
    out = tmp_path / "pilot"
    m = als.build_pilot(root, out)
    a, b = read_sheet(out / "annotators" / "A" / "annotator_A.csv"), read_sheet(out / "annotators" / "B" / "annotator_B.csv")
    assert m["items"] == len(a) == len(b) and {r["item_id"] for r in a} == {r["item_id"] for r in b}, "both annotators label everything"
    assert m["windows"] <= als.PILOT_WINDOWS_PER_LECTURE * len(m["lectures"]) and m["anchors"] > 0 and m["items"] < 100
    text = (out / "annotators" / "A" / "annotator_A.csv").read_text()
    assert "system" not in text.lower() and not (out / "annotators" / "A" / "_key").exists()
