"""Asset-level licence audit: parsers, attribution rules, content scans, status transitions, reviewer sign-off, export policy; no network."""

import hashlib
import json
from pathlib import Path

import pymupdf
import pytest

from bench.lecturebench import acquire_ocw as ao
from src.lectures import licensecheck as lc
from src.lectures.provenance import LICENSES, Asset, CorpusManifest, attribution_text, sha256_file

NC = LICENSES["CC-BY-NC-SA-4.0"]
PAGE = "https://ocw.mit.edu/courses/6-006/resources/lecture-1/"
LD = lambda lic: f'<script type="application/ld+json">{{"license": "{lic}"}}</script>'
TERMS = ("Attribution-NonCommercial-ShareAlike 4.0 International. Attribution — You must give appropriate credit, provide a link to the license, and indicate if changes were made. "
         "Noncommercial — You may not use the material for commercial purposes. Share Alike — you must distribute your contributions under the same license as the original. "
         "Notices: You do not have to comply with the license for elements of the material in the public domain. other rights such as publicity, privacy, or moral rights may limit how you use it. "
         "MIT names are trademarks of the Massachusetts Institute of Technology. suggests a relationship with or endorsement by MIT.")


def make_pdf(path, body="Hashing and chaining.", notice=True, third_party=False, image=False):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), body, fontsize=12)
    if third_party:
        page.insert_text((72, 140), "Figure courtesy of Wikimedia Commons. Used with permission.", fontsize=10)
    if image:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
        pix.clear_with(200)
        page.insert_image(pymupdf.Rect(300, 300, 340, 340), pixmap=pix)
    if notice:
        last = doc.new_page()
        last.insert_text((72, 100), "MIT OpenCourseWare https://ocw.mit.edu 6.006 Spring 2020 For information about citing these materials or our Terms of Use, visit: https://ocw.mit.edu/terms", fontsize=8)
    doc.save(str(path))
    doc.close()


def asset(tmp, role, name, content=None, **kw):
    path = tmp / name
    if content is not None:
        path.write_bytes(content) if isinstance(content, bytes) else path.write_text(content)
    base = dict(asset_id=f"L1:{role}", lecture_id="L1", role=role, path=name, source_url="https://ocw.mit.edu/x/" + name, source_page=PAGE, retrieved_utc="2026-01-01T00:00:00Z",
                bytes=path.stat().st_size if path.exists() else 1, sha256=sha256_file(path) if path.exists() else "a" * 64, license="CC-BY-NC-SA-4.0",
                attribution=attribution_text("CC-BY-NC-SA-4.0", "Lecture 1", "MIT OpenCourseWare, Massachusetts Institute of Technology", PAGE, "Erik Demaine, Jason Ku"))
    base.update(kw)
    return Asset(**base)


def evidence(lic=NC["url"], markers=(), archive=None, terms=True):
    rec = {"L1:lecture_page": {"declared_license": lic, "third_party_markers": list(markers)}, "L1:notes_page": {"declared_license": lic, "third_party_markers": list(markers)}}
    if terms:
        rec["terms"] = {"clauses": lc.terms_clauses(TERMS)}
    if archive:
        rec["archive:X"] = {"archive_item": archive}
    return {"records": rec}


def manifest(assets):
    return CorpusManifest("c", "t", "d", "noncommercial research", list(assets), "2026-01-01T00:00:00Z")


def test_parsers_on_small_pages():
    assert lc.jsonld_license("<p/>" + LD(NC["url"])) == NC["url"] and lc.jsonld_license("<p/>") is None
    assert lc.jsonld_license('<script type="application/ld+json">not json</script>') is None
    html = "<footer>© 2001–2026 Massachusetts Institute of Technology</footer><p>Image courtesy of Jane Roe. Used with permission.</p><script>var x='copyright'</script>"
    cats = [m["category"] for m in lc.page_markers(html)]
    assert "third_party_credit" in cats and "permission" in cats and "copyright_notice" not in cats, "the site footer is not a marker"
    footer = "<footer>Accessibility Creative Commons License Terms and Conditions © 2001–2026 Massachusetts Institute of Technology</footer>"
    assert lc.page_markers(footer) == [], "the footer link 'Creative Commons License' is on every OCW page"
    assert {m["category"] for m in lc.page_markers("<p>Licensed under Creative Commons Attribution 4.0 (CC BY).</p>")} == {"other_licence"}
    clauses = lc.terms_clauses("<p>" + TERMS + "</p>")
    assert all(clauses.values()) and not lc.terms_clauses("<p>nothing</p>")["cc_by_nc_sa"]
    item = lc.archive_item({"metadata": {"identifier": "X", "licenseurl": NC["url"], "creator": "MIT OpenCourseWare"}, "files": [{"name": "a.mp4", "md5": "m", "size": "12"}]})
    assert item["files"]["a.mp4"] == {"md5": "m", "sha1": None, "size": 12}


def test_attribution_rules():
    ok = asset(Path("."), "video", "v.mp4")
    assert lc.attribution_problems(ok) == []
    bad = lambda **kw: lc.attribution_problems(Asset(**{**ok.__dict__, **kw}))
    assert any("title" in p for p in bad(attribution="MIT OCW"))
    assert any("licence link" in p for p in bad(attribution=ok.attribution.replace(NC["url"], "")))
    assert any("licence name" in p for p in bad(attribution=ok.attribution.replace(NC["name"], "CC")))
    assert any("source page" in p for p in bad(source_page="https://ocw.mit.edu/other/"))
    assert any("endorsement" in p for p in bad(attribution=ok.attribution + " Endorsed by MIT."))
    assert any("credit" in p for p in bad(attribution=f'"T", someone, {PAGE}, {NC["name"]} ({NC["url"]})'))


def test_content_scans(tmp_path):
    clean = tmp_path / "clean.pdf"
    make_pdf(clean)
    r = lc.scan_pdf(clean)
    assert r["flags"] == [] and r["embedded_raster_images"] == 0 and r["ocw_notice_pages"] == [2], "the closing OCW notice is expected, not a flag"
    dirty = tmp_path / "dirty.pdf"
    make_pdf(dirty, third_party=True, image=True)
    r = lc.scan_pdf(dirty)
    assert {f["category"] for f in r["flags"]} >= {"third_party_credit", "permission"} and r["embedded_raster_images"] == 1
    vtt = tmp_path / "c.vtt"
    vtt.write_text("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nJASON KU: hello\n\n00:00:02.000 --> 00:00:04.000\nSTUDENT: hi\n\n00:00:04.000 --> 00:00:06.000\nJOHN SMITH: I am John\n")
    v = lc.scan_vtt(vtt)
    assert v["speaker_labels"] == {"JASON KU": 1, "STUDENT": 1, "JOHN SMITH": 1} and v["unexpected_speaker_labels"] == {"JOHN SMITH": 1}


def test_status_transitions_for_pdf_assets(tmp_path):
    make_pdf(tmp_path / "n.pdf")
    n = asset(tmp_path, "notes_pdf", "n.pdf")
    ev = evidence()
    m = manifest([n])
    good = lc.audit_asset(tmp_path, n, ev, m, {})
    assert good["status"] == "cleared" and not good["reasons"]
    assert lc.audit_asset(tmp_path, n, evidence(lic="https://creativecommons.org/licenses/by-nd/4.0/"), m, {})["status"] == "blocked"
    assert lc.audit_asset(tmp_path, n, evidence(markers=[{"category": "third_party_credit", "context": "courtesy of X"}]), m, {})["status"] == "needs_review"
    assert lc.audit_asset(tmp_path, n, {"records": {}}, m, {})["status"] == "needs_review", "no evidence collected: not cleared"
    make_pdf(tmp_path / "d.pdf", third_party=True)
    d = asset(tmp_path, "notes_pdf", "d.pdf", asset_id="L1:notes_pdf_d")
    dd = lc.audit_asset(tmp_path, d, ev, m, {})
    assert dd["status"] == "needs_review" and any("third-party" in r for r in dd["reasons"])
    n_tampered = Asset(**{**n.__dict__, "sha256": "b" * 64})
    assert lc.audit_asset(tmp_path, n_tampered, ev, m, {})["status"] == "blocked"
    bad_source = Asset(**{**n.__dict__, "source_url": "http://evil.example/n.pdf"})
    assert lc.audit_asset(tmp_path, bad_source, ev, m, {})["status"] == "blocked"
    unknown = Asset(**{**n.__dict__, "license": "WTFPL"})
    assert lc.audit_asset(tmp_path, unknown, ev, m, {})["status"] == "blocked"


def video_setup(tmp_path, md5_ok=True, item_lic=NC["url"]):
    data = b"fake video bytes"
    a = asset(tmp_path, "video", "lecture.mp4", content=data, source_url="https://archive.org/download/X/lec.mp4")
    item = {"identifier": "X", "licenseurl": item_lic, "creator": "MIT OpenCourseWare", "files": {"lec.mp4": {"md5": hashlib.md5(data).hexdigest() if md5_ok else "0" * 32, "size": len(data)}}}
    return a, evidence(archive=item)


def good_review(asset_id, **kw):
    r = {"asset_id": asset_id, "reviewer": "R. Eviewer", "date": "2026-11-02", "times_viewed": [float(60 * i) for i in range(1, 13)], "audio_heard": ["a01"],
         "checked": ["imagery", "audio", "persons"], "exceptions": [], "decision": "cleared", "notes": ""}
    r.update(kw)
    return r


def test_a_video_is_never_cleared_by_the_tool_alone_and_a_complete_human_review_clears_it(tmp_path):
    a, ev = video_setup(tmp_path)
    m = manifest([a])
    r = lc.audit_asset(tmp_path, a, ev, m, {})
    assert r["status"] == "needs_review" and any("human review" in x for x in r["reasons"]) and not any(c["result"] == "fail" for c in r["checks"])
    review = good_review(a.asset_id)
    assert lc.audit_asset(tmp_path, a, ev, m, {a.asset_id: review})["status"] == "cleared"
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps([review, good_review("x", reviewer=""), good_review("y", times_viewed=[1.0, 2.0, 3.0]), good_review("z", decision="maybe"),
                                good_review("w", checked=["imagery"]), good_review("v", exceptions=None), good_review("u", reviewer="Claude"),
                                good_review("t", exceptions=[{"start_s": 5, "end_s": 1, "what": "x"}])]))
    assert list(lc.load_reviews(path)) == [a.asset_id], "a vague, partial, machine-named or malformed review counts for nothing"
    issues = lc.review_issues(path)
    assert issues[a.asset_id] == [] and "not a person" in issues["u"][0] and "scopes not checked" in issues["w"][0] and "fewer than 10" in issues["y"][0]
    assert lc.load_reviews(tmp_path / "none.json") == {}
    not_cleared = good_review(a.asset_id, decision="not_cleared", notes="a clip from a film at 12:00")
    r2 = lc.audit_asset(tmp_path, a, ev, m, {a.asset_id: not_cleared})
    assert r2["status"] == "blocked" and any("did not clear" in x for x in r2["reasons"]), "a reviewer who finds unresolved third-party material blocks the asset"
    why = lc.audit_asset(tmp_path, a, ev, m, {}, review_problems={a.asset_id: ["fewer than 10 distinct sampled times viewed (3)"]})
    assert why["status"] == "needs_review" and any("does not count yet" in x and "fewer than 10" in x for x in why["reasons"])


def test_the_review_must_cover_every_time_and_audio_interval_of_the_packet(tmp_path):
    aid = "L:video"
    packet = tmp_path / "_license_review"
    packet.mkdir()
    (packet / "packet.json").write_text(json.dumps({"assets": [{"asset_id": aid, "times_s": [5.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0], "audio_ids": ["a01", "a02"]}]}))
    path = tmp_path / "reviews.json"
    cherry = good_review(aid, times_viewed=[5.0, 100.0] + [float(x) for x in range(1100, 1900, 100)], audio_heard=["a01"])
    path.write_text(json.dumps([cherry]))
    issues = lc.review_issues(path)[aid]
    assert any("sampled times in the review packet were not viewed" in i for i in issues) and any("audio intervals" in i for i in issues)
    assert lc.load_reviews(path) == {}, "a reviewer cannot pick the easy moments"
    full = good_review(aid, times_viewed=[5.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0], audio_heard=["a01", "a02"])
    path.write_text(json.dumps([full]))
    assert list(lc.load_reviews(path)) == [aid]


def test_reviewed_exceptions_are_excluded_from_derived_frames_and_not_cleared_has_none(tmp_path):
    aid = "L:video"
    r = good_review(aid, exceptions=[{"start_s": 100.0, "end_s": 130.0, "what": "film clip"}])
    reviews = {aid: r}
    assert lc.in_exception(reviews, aid, 110.0, 120.0) == "concern: film clip" and lc.in_exception(reviews, aid, 90.0, 100.5) == "concern: film clip"
    assert lc.in_exception(reviews, aid, 130.0, 140.0) is None and lc.in_exception(reviews, aid, 0.0, 100.0) is None, "half-open: touching is not overlapping"
    assert lc.in_exception({}, aid, 110.0, 120.0) is None and lc.in_exception({aid: {**r, "decision": "not_cleared"}}, aid, 110.0, 120.0) is None


def test_credit_lines_name_each_person_once(tmp_path):
    line = '"T", Prof. A B, Dr. C D, Prof. A B, Dr. C D, MIT OpenCourseWare, Massachusetts Institute of Technology, https://x/, licensed under L'
    assert lc.dedupe_credit_names(line) == '"T", Prof. A B, Dr. C D, MIT OpenCourseWare, Massachusetts Institute of Technology, https://x/, licensed under L'


def test_publisher_hash_and_item_licence_mismatches_block_a_video(tmp_path):
    a, ev = video_setup(tmp_path, md5_ok=False)
    r = lc.audit_asset(tmp_path, a, ev, manifest([a]), {})
    assert r["status"] == "blocked" and any("md5" in x for x in r["reasons"])
    a2, ev2 = video_setup(tmp_path, item_lic="https://creativecommons.org/licenses/by-nd/4.0/")
    assert lc.audit_asset(tmp_path, a2, ev2, manifest([a2]), {})["status"] == "blocked"


def test_manifest_policy_and_gate(tmp_path):
    make_pdf(tmp_path / "n.pdf")
    n = asset(tmp_path, "notes_pdf", "n.pdf")
    a, ev = video_setup(tmp_path)
    ev["records"].update(evidence()["records"])
    m = manifest([n, a])
    audit = lc.audit_manifest(tmp_path, m, ev, {})
    assert audit["counts"] == {"cleared": 1, "needs_review": 1} and audit["manifest_problems"] == []
    p = audit["policy"]
    assert p["internal_noncommercial_research"] and not p["export_or_redistribution_allowed"] and p["exportable_assets"] == [n.asset_id] and p["needs_review"] == [a.asset_id]
    assert lc.gate(audit, [n.asset_id, a.asset_id]) == [], "needs_review does not stop internal research use"
    review = {"asset_id": a.asset_id, "reviewer": "R", "date": "2026-11-02", "times_viewed": [1], "decision": "cleared"}
    assert lc.audit_manifest(tmp_path, m, ev, {a.asset_id: review})["policy"]["export_or_redistribution_allowed"]
    (tmp_path / "n.pdf").write_bytes(b"tampered")
    blocked = lc.audit_manifest(tmp_path, m, ev, {})
    assert not blocked["policy"]["internal_noncommercial_research"] and lc.gate(blocked, [n.asset_id]) and lc.gate(blocked, ["unknown:asset"])
    notices = blocked["notices"]
    assert "share_alike" in notices and "endorsement" in notices["no_endorsement"] and "changes_made" in notices and "Jason Ku" in " ".join(notices["attribution_lines"])


def test_collect_evidence_keeps_snapshots_and_hashes_and_uses_only_the_given_fetcher(tmp_path):
    make_pdf(tmp_path / "n.pdf")
    n = asset(tmp_path, "notes_pdf", "n.pdf", lecture_id="ocw6006s20_l01", asset_id="ocw6006s20_l01:notes_pdf")
    v = Asset(**{**asset(tmp_path, "video", "v.mp4", content=b"x", source_url="https://archive.org/download/MIT6.006S20/lec.mp4").__dict__, "lecture_id": "ocw6006s20_l01", "asset_id": "ocw6006s20_l01:video"})
    m = manifest([n, v])
    pages = {"https://ocw.mit.edu/c/": "<html>" + LD(NC["url"]) + "</html>", "https://ocw.mit.edu/terms/": "<p>" + TERMS + "</p>", PAGE: "<html>" + LD(NC["url"]) + "<p>Courtesy of X.</p></html>",
             "https://ocw.mit.edu/notes/1/": "<html>" + LD(NC["url"]) + "</html>",
             "https://archive.org/metadata/MIT6.006S20": json.dumps({"metadata": {"identifier": "MIT6.006S20", "licenseurl": NC["url"], "creator": "MIT OpenCourseWare"}, "files": [{"name": "lec.mp4", "md5": "m", "size": "1"}]})}
    seen = []
    fetch = lambda url: (seen.append(url), pages[url].encode())[1]
    ev = lc.collect_evidence(tmp_path, m, fetch, "https://ocw.mit.edu/c/", "https://ocw.mit.edu/terms/", lambda n_: f"https://ocw.mit.edu/notes/{n_}/", pause=0)
    assert sorted(seen) == sorted(pages) and len(seen) == len(set(seen)), "each page is fetched exactly once"
    rec = ev["records"]
    assert rec["ocw6006s20_l01:lecture_page"]["declared_license"] == NC["url"] and rec["ocw6006s20_l01:lecture_page"]["third_party_markers"]
    assert rec["terms"]["clauses"]["no_endorsement"] and rec["archive:MIT6.006S20"]["archive_item"]["files"]["lec.mp4"]["size"] == 1
    snap = tmp_path / "license_evidence"
    assert (snap / "evidence.json").exists() and len(list(snap.glob("*.html"))) == 4 and (snap / "archive_MIT6.006S20.json").exists()
    assert rec["terms"]["sha256"] == hashlib.sha256(pages["https://ocw.mit.edu/terms/"].encode()).hexdigest()


def test_refresh_records_corrects_notes_source_page_and_credits(tmp_path):
    video = asset(tmp_path, "video", "v.mp4", content=b"x", asset_id="ocw6006s20_l01:video", lecture_id="ocw6006s20_l01", notes="youtube:abc; instructors: Erik Demaine, Jason Ku, Justin Solomon",
                  attribution=attribution_text("CC-BY-NC-SA-4.0", "Lecture 1: Algorithms", ao.HOLDER, PAGE))
    notes = asset(tmp_path, "notes_pdf", "n.pdf", content=b"y", asset_id="ocw6006s20_l01:notes_pdf", lecture_id="ocw6006s20_l01",
                  attribution=attribution_text("CC-BY-NC-SA-4.0", "Lecture 1: Algorithms", ao.HOLDER, PAGE))
    m = manifest([video, notes])
    assert ao.refresh_records(m) == 2
    n = next(a for a in m.assets if a.role == "notes_pdf")
    assert n.source_page == ao.BASE + ao.notes_page_path(1) and '(lecture notes)' in n.attribution and "Justin Solomon" in n.attribution and n.source_page in n.attribution
    assert ao.refresh_records(m) == 0, "idempotent"
    assert all(lc.attribution_problems(a) == [] for a in m.assets)


def test_concerns_carry_a_category_and_a_status_and_only_an_accepted_one_stays_in(tmp_path):
    aid = "L:video"
    path = tmp_path / "reviews.json"

    def concern(**kw):
        c = {"start_s": 100.0, "end_s": 130.0, "what": "audience shot", "category": "privacy", "status": "excluded", "rationale": ""}
        c.update(kw)
        return c

    cases = {"no category": concern(category=""), "bad category": concern(category="rude"), "no status": concern(status=""),
             "accepted without rationale": concern(status="accepted"), "ok": concern()}
    for name, c in cases.items():
        path.write_text(json.dumps([good_review(aid, exceptions=[c])]))
        issues = lc.review_issues(path)[aid]
        assert bool(issues) == (name != "ok"), (name, issues)
    path.write_text(json.dumps([good_review(aid, exceptions=[concern(), concern(start_s=200.0, end_s=210.0, category="trademark", what="OCW card", status="unresolved"),
                                                             concern(start_s=300.0, end_s=310.0, category="publicity", what="lecturer on camera", status="accepted", rationale="a lecturer who published it")])]))
    reviews = lc.load_reviews(path)
    assert aid in reviews
    assert lc.in_exception(reviews, aid, 110, 120).startswith("privacy: audience shot")
    assert "(unresolved)" in lc.in_exception(reviews, aid, 205, 206), "unresolved material leaves bulk embedding too"
    assert lc.in_exception(reviews, aid, 305, 306) is None, "an accepted concern is the reviewer's recorded decision to keep it"
    assert set(lc.CONCERN_CATEGORIES) == {"privacy", "publicity", "third_party_copyright", "trademark"}
