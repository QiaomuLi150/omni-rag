"""Principals: hashed keys, mandatory scope filters, caller scopes rejected, no unit outside the scopes (property test), caches separated."""

import json
import os
import random

import pytest

from src.security import principals as pr


def registry():
    return pr.PrincipalRegistry([
        {"principal": "alice", "key_sha256": pr.hash_key("key-alice"), "scopes": ["course:a", "course:b"], "roles": ["reader"]},
        {"principal": "bob", "key_sha256": pr.hash_key("key-bob"), "scopes": ["course:b"], "roles": ["reader", "admin"]}])


def test_authentication_by_hashed_key_and_failures():
    reg = registry()
    assert reg.authenticate("key-alice").name == "alice"
    for bad in (None, "", "key-alicE", "nope"):
        with pytest.raises(pr.AuthError) as e:
            reg.authenticate(bad)
        assert e.value.status == 401 and e.value.code == pr.UNAUTHENTICATED
    with pytest.raises(ValueError):
        pr.PrincipalRegistry([{"principal": "x", "key_sha256": "plain-secret", "scopes": []}])


def test_file_must_be_private_and_open_mode_is_explicit(tmp_path):
    p = tmp_path / "principals.json"
    p.write_text(json.dumps({"principals": [{"principal": "a", "key_sha256": pr.hash_key("k"), "scopes": ["course:a"]}]}))
    os.chmod(p, 0o644)
    with pytest.raises(PermissionError):
        pr.PrincipalRegistry.from_file(p)
    os.chmod(p, 0o600)
    reg = pr.PrincipalRegistry.from_file(p)
    assert pr.resolve_principal(reg, "k", {}).name == "a"
    with pytest.raises(pr.AuthError):
        pr.resolve_principal(reg, None, {})
    dev = pr.resolve_principal(None, None, {"MMR_OMNI_OPEN": "1"})
    assert dev.allows("course:anything") and pr.payload_filter(pr.effective_scopes(dev)) == {}


def test_caller_scopes_are_rejected_and_filters_only_narrow():
    alice = registry().authenticate("key-alice")
    assert pr.effective_scopes(alice) == ["course:a", "course:b"]
    assert pr.effective_scopes(alice, {"course_id": "a"}) == ["course:a"]
    for field in pr.CALLER_SCOPE_FIELDS:
        with pytest.raises(pr.AuthError) as e:
            pr.effective_scopes(alice, {field: ["course:z"]})
        assert e.value.code == pr.FORBIDDEN_SCOPE and e.value.status == 403
    with pytest.raises(pr.AuthError):
        pr.effective_scopes(alice, {"course_id": "zzz"})
    bob = registry().authenticate("key-bob")
    with pytest.raises(pr.AuthError):
        pr.effective_scopes(bob, {"course_ids": ["b", "a"]}), "bob may not widen to course:a"
    pr.require_role(bob, "admin")
    with pytest.raises(pr.AuthError):
        pr.require_role(alice, "admin")


def _matches(flt, payload):
    if not flt:
        return True
    return all(payload.get(c["key"]) in c["match"]["any"] for c in flt["must"])


def test_property_no_path_returns_a_unit_outside_the_scopes():
    rng = random.Random(7)
    courses = [f"course:c{i}" for i in range(6)]
    for _ in range(300):
        scopes = frozenset(rng.sample(courses, rng.randint(1, 4)))
        who = pr.Principal("p", scopes)
        units = [{"item_id": str(i), "acl_scope": rng.choice(courses + ["course:ghost", ""])} for i in range(40)]
        narrowed = pr.effective_scopes(who, {"course_id": rng.choice(sorted(scopes)).split(":")[1]} if rng.random() < 0.5 else {})
        via_filter = [u for u in units if _matches(pr.payload_filter(narrowed), u)]
        via_after = pr.authorize_units(who, units)
        assert all(u["acl_scope"] in scopes for u in via_filter) and all(u["acl_scope"] in scopes for u in via_after)
        assert {u["item_id"] for u in via_filter} <= {u["item_id"] for u in via_after}, "the filter is never wider than the post-check"


def test_cache_keys_never_cross_scope_sets():
    a, b = pr.Principal("a", frozenset({"course:a"})), pr.Principal("b", frozenset({"course:b"}))
    a2 = pr.Principal("a-again", frozenset({"course:a"}))
    assert pr.cache_key(a, "q", 1) != pr.cache_key(b, "q", 1)
    assert pr.cache_key(a, "q", 1) == pr.cache_key(a2, "q", 1), "same scope set, same answer set: sharing is safe"
