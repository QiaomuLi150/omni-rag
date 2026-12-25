"""bench.payload_fingerprint: equality of fingerprints means equality of the bytes sent."""

import base64

from bench import payload_fingerprint as pf


def body(text="Q? A.", images=(b"IMG-1",), max_tokens=128, **extra):
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}} for i in images]
    parts.append({"type": "text", "text": text})
    return {"model": "m", "messages": [{"role": "user", "content": parts}], "max_tokens": max_tokens, "temperature": 0.0, **extra}


def test_identical_bodies_have_identical_fingerprints_and_any_change_shows():
    a = pf.fingerprint(body())
    assert pf.fingerprint(body())["payload"] == a["payload"]
    assert pf.compare(a, pf.fingerprint(body(text="Q? B.")))["text"]
    assert pf.compare(a, pf.fingerprint(body(images=(b"IMG-2",))))["images"], "an image of the same size but other bytes is another image"
    assert pf.compare(a, pf.fingerprint(body(max_tokens=256)))["params"]
    assert pf.compare(a, pf.fingerprint(body(images=())))["parts"]


def test_same_characters_in_another_order_is_a_different_text():
    """The reason token counts are not enough: reordered pages have the same length."""
    first, second = pf.fingerprint(body(text="Page 1. Page 2.")), pf.fingerprint(body(text="Page 2. Page 1."))
    assert first["text_chars"] == second["text_chars"] and first["text"] != second["text"]


def test_image_bytes_not_names_are_hashed():
    f = pf.fingerprint(body(images=(b"abc",)))
    assert f["images"][0]["sha256"] == pf.sha(b"abc") and f["images"][0]["bytes"] == 3 and f["images"][0]["mime"] == "image/png"


def test_a_cache_salt_is_recorded_but_not_hashed():
    plain, salted = pf.fingerprint(body()), pf.fingerprint(body(cache_salt="abc"))
    assert salted["salted"] and not plain["salted"] and plain["payload"] == salted["payload"] and plain["params"] == salted["params"]


def test_the_sequence_covers_retries():
    one, two = pf.fingerprint(body()), pf.fingerprint(body(text="shorter"))
    assert pf.sequence([one]) != pf.sequence([one, two]) != pf.sequence([two, one])
    assert pf.sequence([one, two]) == pf.sequence([one, two])


def test_evidence_records_compare_pagewise(tmp_path):
    from types import SimpleNamespace as NS

    (tmp_path / "a.png").write_bytes(b"1")
    (tmp_path / "b.png").write_bytes(b"2")
    ev = lambda *items: [NS(candidate_id=i, text=t, image_path=str(tmp_path / im) if im else None) for i, t, im in items]
    base = pf.evidence_record(ev(("p1", "t1", "a.png"), ("p2", "t2", None)))
    same = pf.evidence_record(ev(("p1", "t1", "a.png"), ("p2", "t2", None)))
    rebuilt = pf.evidence_record(ev(("p1", "T1", "a.png"), ("p2", "t2", None)))
    swapped = pf.evidence_record(ev(("p2", "t2", None), ("p1", "t1", "a.png")))
    other_image = pf.evidence_record(ev(("p1", "t1", "b.png"), ("p2", "t2", None)))
    assert base["sha256"] == same["sha256"]
    assert pf.compare_evidence(base, rebuilt) == {"same_pages": True, "same_order": True, "text_changed": ["p1"], "image_changed": []}
    assert pf.compare_evidence(base, swapped)["same_order"] is False
    assert pf.compare_evidence(base, other_image)["image_changed"] == ["p1"]


def test_non_data_urls_and_undecodable_images_do_not_crash():
    assert pf.image_record("http://x/y.png")["kind"] == "url"
    assert pf.image_record("data:image/png;base64,@@@")["sha256"]
