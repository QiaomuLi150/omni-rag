"""Canonical unit schema and stable ids, provenance and licence gates, and the bundle loader."""

import copy
import json
from pathlib import Path

import pytest

from src.lectures import bundle as bd, schema as sc
from src.lectures.provenance import LICENSES, Asset, CorpusManifest, attribution_text, sha256_file
from tests.lectures_fixtures import make_corpus


def unit(kind=sc.Kind.TRANSCRIPT_WINDOW, **kw):
    base = dict(item_id="L1:tw:000012500", kind=kind, course_id="c", lecture_id="L1", source_id="L1", text="hello", start_timestamp=12.5, end_timestamp=40.0,
                asset_ids=["L1:transcript_vtt"], license_keys=["CC-BY-NC-SA-4.0"], acl_scope="course:c", transcript_source="provided_captions")
    base.update(kw)
    return sc.Unit(**base)


# --- schema ---------------------------------------------------------------

def test_ids_are_stable_and_content_independent():
    assert sc.unit_id("L1", sc.Kind.TRANSCRIPT_WINDOW, sc.time_position(12.5)) == "L1:tw:000012500"
    assert sc.unit_id("L1", sc.Kind.KEYFRAME, sc.time_position(3661.0015)) == "L1:kf:003661002"
    assert sc.unit_id("L1", sc.Kind.NOTES_SECTION, sc.notes_position(3, 2)) == "L1:ns:p003s02"
    assert sc.ms(0.0004) == 0 and sc.ms(1.2346) == 1235 and sc.ms(3600.0) == 3_600_000
    for k, code in sc.KIND_CODE.items():
        assert sc.ID_RE.match(f"L:{code}:000000001") and sc.CODE_KIND[code] == k


def test_moment_tokens_round_trip_and_reject_garbage():
    assert sc.moment_id("L1", 60.4, 90.2) == "L1@60-91"
    assert sc.parse_moment_id("[L1@60-91]") == ("L1", 60.0, 91.0) and sc.parse_moment_id("L1@5.5-9") == ("L1", 5.5, 9.0)
    for bad in ("L1@60", "@1-2", "L1@a-b", "L1:60-90"):
        assert sc.parse_moment_id(bad) is None


def test_validation_rules():
    assert unit().validate() == []
    cases = {
        "bad id": unit(item_id="oops"), "kind mismatch": unit(item_id="L1:kf:000012500"), "other lecture": unit(item_id="L2:tw:000012500"), "no acl": unit(acl_scope=""),
        "no provenance": unit(asset_ids=[], license_keys=[]), "inverted times": unit(start_timestamp=50.0, end_timestamp=10.0), "no text": unit(text="  "),
        "unknown source": unit(transcript_source="guess"), "bad span": unit(covered_spans=[(5.0, 1.0)]), "bad link kind": unit(links={"cousins": ["L1:tw:000000001"]}),
        "bad link id": unit(links={"windows": ["nope"]}), "confidence": unit(link_confidence={"L1:tw:000000001": 1.5}),
        "frame no image": unit(kind=sc.Kind.KEYFRAME, item_id="L1:kf:000012500", transcript_source=None),
        "notes no page": unit(kind=sc.Kind.NOTES_SECTION, item_id="L1:ns:p001s01", section_title="T", start_timestamp=None, end_timestamp=None),
        "slide no image": unit(kind=sc.Kind.SLIDE_PAGE, item_id="L1:sl:p001s01", page_number=1),
    }
    for name, u in cases.items():
        assert u.validate(), name


def test_payload_round_trip_and_json_schema_describe_the_same_unit():
    u = unit(links={"keyframes": ["L1:kf:000013000"]}, link_confidence={"L1:kf:000013000": 0.8}, covered_spans=[(1.0, 2.0)], speakers=["Jason Ku"])
    payload = u.to_payload()
    assert payload["modality"] == "AUDIO_TRANSCRIPT" and payload["schema_version"] == sc.SCHEMA_VERSION and payload["source_name"] == "L1"
    back = sc.Unit.from_payload(json.loads(json.dumps(payload)))
    assert back.item_id == u.item_id and back.covered_spans == [(1.0, 2.0)] and back.links == u.links and back.validate() == []
    schema = sc.json_schema()
    assert set(schema["required"]) <= set(payload) and schema["properties"]["schema_version"]["const"] == sc.SCHEMA_VERSION
    assert unit().searchable_text == "hello" and unit(ocr_text="x = 1").searchable_text == "hello\nOCR: x = 1"


# --- provenance ------------------------------------------------------------

def _asset(**kw):
    base = dict(asset_id="L1:video", lecture_id="L1", role="video", path="L1/lecture.mp4", source_url="https://x/v.mp4", source_page="https://x/", retrieved_utc="2026-01-01T00:00:00Z",
                bytes=10, sha256="a" * 64, license="CC-BY-NC-SA-4.0", attribution="MIT OCW")
    base.update(kw)
    return Asset(**base)


def test_asset_and_manifest_gates(tmp_path):
    assert _asset().validate() == []
    for bad in (_asset(role="telepathy"), _asset(license="WTFPL"), _asset(attribution=" "), _asset(sha256="x"), _asset(source_url="ftp://x"), _asset(bytes=0)):
        assert bad.validate()
    ok = CorpusManifest("c", "t", "d", "noncommercial research", [_asset()], "2026-01-01T00:00:00Z")
    assert ok.validate() == []
    commercial = CorpusManifest("c", "t", "d", "a commercial product", [_asset()], "2026-01-01T00:00:00Z")
    assert any("noncommercial" in p for p in commercial.validate()), "an NC licence cannot sit in a corpus whose purpose is commercial"
    dup = CorpusManifest("c", "t", "d", "noncommercial research", [_asset(), _asset()], "2026-01-01T00:00:00Z")
    assert any("duplicate" in p for p in dup.validate())
    assert LICENSES["CC-BY-NC-SA-4.0"]["share_alike"] and "NonCommercial-ShareAlike" in attribution_text("CC-BY-NC-SA-4.0", "T", "H", "https://x/")


def test_manifest_round_trip_and_file_verification(tmp_path):
    root = make_corpus(tmp_path / "c")
    m = CorpusManifest.read(root / "manifest.json")
    assert m.verify_files(root) == [] and m.validate() == []
    (root / "L1" / "captions.vtt").write_text("tampered")
    assert any("differs" in p for p in m.verify_files(root))
    (root / "L1" / "notes.pdf").unlink()
    assert any("missing" in p for p in m.verify_files(root))
    assert CorpusManifest.from_dict(m.to_dict()).to_dict() == m.to_dict()


# --- bundle ----------------------------------------------------------------

def test_bundle_loads_and_each_gate_refuses(tmp_path):
    root = make_corpus(tmp_path / "c")
    m = CorpusManifest.read(root / "manifest.json")
    b = bd.load_bundle(root / "bundle.json", m, [root])
    assert [l.lecture_id for l in b.lectures] == ["L1"] and b.lectures[0].presentation == "blackboard" and b.lectures[0].acl_scope == "course:fixturecourse"

    def broken(mutate):
        data = json.loads((root / "bundle.json").read_text())
        mutate(data)
        path = root / "broken.json"
        path.write_text(json.dumps(data))
        with pytest.raises(bd.BundleError) as e:
            bd.load_bundle(path, m, [root])
        return str(e.value)

    assert "file missing" in broken(lambda d: d["lectures"][0].update(video="L1/nope.mp4"))
    assert "no provenance record" in broken(lambda d: d["lectures"][0].update(assets=d["lectures"][0]["assets"] + ["L1:ghost"]))
    assert "presentation" in broken(lambda d: d["lectures"][0].update(presentation="hologram"))
    assert "acl_scope" in broken(lambda d: d["lectures"][0].update(acl_scope="everyone"))
    assert "not covered by a named provenance record" in broken(lambda d: d["lectures"][0].update(assets=[a for a in d["lectures"][0]["assets"] if not a.endswith("notes_pdf")]))
    assert "purpose" in broken(lambda d: d.update(purpose="sell it"))
    assert "outside the allowed roots" in str(pytest.raises(bd.BundleError, bd.load_bundle, root / "bundle.json", m, [tmp_path / "elsewhere"]).value)
