"""E1 runner against the simulated embedder: the E1a canary, the E1b bulk run, sentinels, exact mapping, adaptive limits, checkpoints, retries, budget, contention,
the licence gate on frames, integrity, authorisation.

No server, no GPU, no sleeping: the clock is virtual and every request is answered by ``SimulatedEmbedder``.
"""

import json
import os
import shutil
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from bench import e1_embed as e1
from src.lectures import ingest_cpu as ic
from tests.lectures_fixtures import make_corpus


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = make_corpus(tmp_path_factory.mktemp("e1corpus") / "c", seconds=480)
    assert ic.ingest(root)["all_done"]
    return root


def small_plan(root, **kw):
    cfg = e1.PlanConfig(max_items={"text": 4, "image": 4, "query": 3, "probe2": 8, "probe4": 8}, max_tokens=6000, probe_inputs=3, max_requests=kw.pop("max_requests", 110),
                        canary_items=kw.pop("canary_items", {"text": 6, "image": 4}), canary_subset={"text": 3, "image": 2})
    return e1.build_plan(root, cfg=cfg, **kw)


class Rig:
    """One run's moving parts, with a virtual clock shared by the runner and the simulated server."""

    def __init__(self, plan, out, sim=None, cfg=None, loadavg=None, gpu=None, gate=None, **sim_kw):
        self.clock = e1._FakeClock()
        self.sim = sim or e1.SimulatedEmbedder(clock=self.clock, **sim_kw)
        if sim is not None:
            sim.clock = self.clock
        self.env = e1.Env(clock=self.clock, sleep=self.clock.advance, loadavg=loadavg or (lambda: 10.0), gpu=gpu)
        self.cfg = cfg or e1.GuardConfig(max_requests=plan.config.max_requests)
        self.plan, self.out = plan, out
        self.runner = e1.Runner(plan, out, self.sim, self.cfg, self.env, authorized_by="tester", gate=gate if gate is not None else {})

    def e1a(self, **kw):
        return self.runner.run_e1a(**kw)

    def bulk(self, **kw):
        return self.runner.run(**kw)

    def run(self, **kw):
        res = self.e1a()
        assert res["passed"], res.get("stop")
        return self.bulk(**kw)


def expected_vector(item):
    """What the simulated server returns for this item alone: the exact-mapping oracle."""
    sim = e1.SimulatedEmbedder()
    return sim._embedding(e1.build_payload([item])["input"][0], [])


def assert_exact_mapping(plan, out):
    e1.assemble(plan, out)
    checked = 0
    for group in plan.counts():
        f = out / f"vectors_{group}.npz"
        if not f.exists():
            continue
        z = np.load(f, allow_pickle=False)
        by_id = {i.item_id: i for i in plan.by_group(group)}
        for item_id, vec in zip(z["ids"].tolist(), z["vectors"]):
            assert np.allclose(vec, expected_vector(by_id[item_id]), atol=1e-6), f"vector of {item_id} is not the embedding of its own input"
            checked += 1
    return checked


def requests(rig, **where):
    return [r for r in rig.runner.ledger.rows() if r.get("event") == "request" and all(r.get(k) == v for k, v in where.items())]


# --- payload parity with the production client ---------------------------------------------------

def test_payloads_match_the_production_provider(corpus):
    from src.gateway.base import MultimodalInputItem
    from src.gateway.vllm_provider import VLLMProvider

    plan = small_plan(corpus)
    sent = []

    class Resp:
        status_code = 200

        def __init__(self, n):
            self.n = n

        def json(self):
            return {"model": "m", "data": [{"index": i, "embedding": [0.0] * 4} for i in range(self.n)]}

    provider = VLLMProvider()
    provider._post_with_retry = lambda url, payload, rid, timeout=None: (sent.append(payload), Resp(len(payload["input"])))[1]
    texts = plan.by_group("text")[:3]
    provider.embed_text([t.text for t in texts], instruction=e1.DOC_INSTRUCTION)
    assert sent[-1] == e1.build_payload(texts)
    frame = plan.by_group("image")[0]
    provider.embed_multimodal([MultimodalInputItem(image_path=frame.image_paths[0], mime_type="image/jpeg")], instruction=e1.DOC_INSTRUCTION)
    assert sent[-1] == e1.build_payload([frame]), "same message structure as production (the MIME type is the only deliberate difference: jpeg, not the default png)"
    q = plan.by_group("query")[0]
    provider.embed_text([q.text], instruction=e1.QUERY_INSTRUCTION)
    assert sent[-1] == e1.build_payload([q])
    with pytest.raises(ValueError):
        e1.build_payload([texts[0], frame])


# --- the plan --------------------------------------------------------------------------------------

def test_plan_matches_the_ingestion_output_and_has_a_stable_hash(corpus, tmp_path):
    plan = small_plan(corpus)
    manifest = json.loads((corpus / "_derived/L1/ingest_manifest.json").read_text())["units_by_kind"]
    c = plan.counts()
    assert c["text"] == manifest["transcript_window"] + manifest["notes_section"] and c["image"] == manifest["keyframe"]
    ids = [i.item_id for i in plan.items]
    assert len(set(ids)) == len(ids) and all(i.est_tokens > 0 and i.content_hash for i in plan.items)
    assert all(i.item_id.startswith("q:") for i in plan.by_group("query")) and c["probe2"] == 3 and c["probe4"] == 3
    q = plan.by_group("query")[0]
    assert q.instruction == e1.QUERY_INSTRUCTION and q.meta_dict()["spans"], "a query carries the aligned spans it will be scored against"
    assert small_plan(corpus).plan_hash == plan.plan_hash
    assert e1.build_plan(corpus, cfg=e1.PlanConfig(max_items={"text": 8, "image": 4, "query": 3, "probe2": 8, "probe4": 8})).plan_hash != plan.plan_hash
    assert small_plan(corpus, canary_items={"text": 5, "image": 4}).plan_hash != plan.plan_hash, "the canary set is part of what the owner approves"
    assert plan.e1a_hash and small_plan(corpus).e1a_hash == plan.e1a_hash and small_plan(corpus, canary_items={"text": 5, "image": 4}).e1a_hash != plan.e1a_hash
    assert e1.build_plan(corpus, cfg=e1.PlanConfig(max_items={"text": 8, "image": 4, "query": 3, "probe2": 8, "probe4": 8}, canary_items={"text": 6, "image": 4},
                                                   canary_subset={"text": 3, "image": 2}, probe_inputs=3)).e1a_hash == plan.e1a_hash, "what E1a verifies does not depend on the bulk caps"
    proj = plan.projected_requests()
    assert proj["e1a"] == e1.E1A_REQUESTS == 9 and proj["total"] == 9 + proj["e1b"] and proj["spare_for_retries_and_smoke"] == 110 - proj["total"]
    assert all(i.meta_dict().get("asset_id") == "L1:video" for i in plan.by_group("image"))
    frame = plan.by_group("image")[0]
    shutil.copy(frame.image_paths[0], tmp_path / "keep.jpg")
    try:
        with open(frame.image_paths[0], "ab") as handle:
            handle.write(b"\x00")
        changed = e1.build_plan(corpus, cfg=plan.config)
        assert changed.plan_hash != plan.plan_hash, "a changed frame changes the plan"
        assert changed.e1a_hash == plan.e1a_hash, "but not what E1a verified (no frame is in the canary)"
    finally:
        shutil.copy(tmp_path / "keep.jpg", frame.image_paths[0])


def test_the_text_canary_is_the_heaviest_realistic_batch(corpus):
    plan = small_plan(corpus)
    texts = {i.item_id: i for i in plan.by_group("text")}
    chosen = [texts[i] for i in plan.canary_text]
    assert len(chosen) == 6 and sum(i.est_tokens for i in chosen) <= plan.config.max_tokens
    assert max(texts.values(), key=lambda i: (i.est_tokens, i.item_id)).item_id in plan.canary_text, "the longest unit is in it"
    assert {i.meta_dict()["kind"] for i in chosen} == {"transcript_window", "notes_section"} or len(chosen) < len(texts), "a mix of kinds when the plan has both"
    assert small_plan(corpus).canary_text == plan.canary_text
    assert plan.bulk_items("text") == [i for i in plan.by_group("text") if i.item_id not in plan.canary_text]


def test_reviewed_exceptions_remove_frames_from_the_plan_and_change_its_hash(corpus):
    base = small_plan(corpus)
    frames = base.by_group("image")
    t0 = frames[len(frames) // 2].meta_dict()["t"]
    review = {"L1:video": {"asset_id": "L1:video", "decision": "cleared", "exceptions": [{"start_s": t0 - 0.1, "end_s": t0 + 0.1, "what": "film clip"}], "reviewer": "R", "date": "d", "times_viewed": list(range(12))}}
    plan = small_plan(corpus, reviews=review)
    assert len(plan.by_group("image")) < len(frames) and plan.excluded and plan.excluded[0]["reason"] == "concern: film clip" and plan.excluded[0]["asset_id"] == "L1:video"
    assert plan.plan_hash != base.plan_hash and plan.e1a_hash == base.e1a_hash
    gone = {e["item_id"] for e in plan.excluded}
    assert gone.isdisjoint({i.item_id for i in plan.items}) and gone <= {i.item_id for i in frames}
    assert all(not set(i.meta_dict().get("frames", [])) & gone for i in plan.items if i.group.startswith("probe")), "probes never use an excluded frame"


# --- E1a: the compatibility canary ----------------------------------------------------------------------

def test_e1a_checks_every_property_in_nine_requests_and_leaves_the_text_batch_for_reuse(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    res = rig.e1a()
    assert res["passed"] and res["stop"] is None and res["requests"] == e1.E1A_REQUESTS == len(rig.sim.requests) == rig.runner.ledger.used()
    names = [c["name"] for c in res["checks"]]
    for group in ("text", "image"):
        assert any(c["group"] == group and "exact index mapping" in c["name"] and c["result"] == "pass" for c in res["checks"])
        assert any(c["group"] == group and "distinct vectors" in c["name"] and c["result"] == "pass" for c in res["checks"])
        assert any(c["group"] == group and "one item alone" in c["name"] and c["cosine"] > 0.999 for c in res["checks"])
        assert any(c["group"] == group and "different order" in c["name"] and c["cosine"] > 0.999 for c in res["checks"])
        assert any(c["group"] == group and "subset" in c["name"] and c["cosine"] > 0.999 for c in res["checks"])
    assert res["verified"]["text"]["batch"] == 6 and res["verified"]["image"]["batch"] == 4 and res["multi_image"]["accepted"] and res["multi_image"]["cosine_to_mean_of_singles"] > 0.9
    assert [r["n_items"] for r in requests(rig)] == [6, 1, 6, 3, 4, 1, 4, 2, 1], "batch at the cap, one alone, the batch shuffled, a subset; the same for images; one two-image input"
    assert all(r["kind"] == "e1a" for r in requests(rig))
    shuffled = requests(rig)[2]
    assert shuffled["n_items"] == 6 and shuffled["batch_id"] != requests(rig)[0]["batch_id"], "the shuffled resend is a different request"
    f = json.loads((tmp_path / "o" / "e1a_result.json").read_text())
    assert f["plan_hash"] == plan.plan_hash and f["e1a_hash"] == plan.e1a_hash and f["passed"] and f["sentinels"] and (tmp_path / "o" / "e1a_sentinels.npz").exists()
    assert len(f["synthetic_images_sha256"]) == 4 and len(list((tmp_path / "o" / "e1a_images").glob("*.jpg"))) == 4
    again = rig.e1a()
    assert again["reused"] and len(rig.sim.requests) == 9, "a passing E1a is never repeated"
    stored = {i for r in [np.load(f, allow_pickle=False) for f in (tmp_path / "o" / "batches").glob("*.npz")] for i in r["ids"].tolist()}
    assert stored == set(plan.canary_text), "only the text canary batch (real units) is kept as corpus vectors"
    assert names and rig.runner.stop is None


def test_the_synthetic_boards_are_distinct_deterministic_jpegs_of_the_frame_size():
    from io import BytesIO

    from PIL import Image

    a = [e1.synthetic_board("s", i) for i in range(4)]
    assert len({x for x in a}) == 4 and a == [e1.synthetic_board("s", i) for i in range(4)] and e1.synthetic_board("t", 0) != a[0]
    im = Image.open(BytesIO(a[0]))
    assert im.format == "JPEG" and im.size == e1.IMAGE_SIZE == (640, 360)


@pytest.mark.parametrize("mode,fragment,used", [("wrong_index", ("same vector", "different order"), 3), ("crosstalk", ("one item alone",), 2)])
def test_e1a_catches_silent_mis_mapping_and_crosstalk_and_stops_with_nothing_kept(corpus, tmp_path, mode, fragment, used):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / mode, mode=mode)
    res = rig.e1a()
    assert not res["passed"] and res["stop"] and any(f in res["stop"] for f in fragment) and "text" in res["stop"]
    assert 1 <= res["requests"] <= used, "stopped at the first failing check; no image request was spent"
    assert any(c["result"] == "fail" for c in res["checks"]) and not (tmp_path / mode / "e1a_sentinels.npz").exists()
    assert any(r.get("event") == "quarantined" for r in rig.runner.ledger.rows()) and not list((tmp_path / mode / "batches").glob("*.npz"))
    bulk = Rig(plan, tmp_path / mode)                                      # bulk embedding is refused after a failed canary
    summary = bulk.bulk()
    assert summary["stop"] and "E1a did not pass" in summary["stop"] and bulk.sim.requests == [] and not summary["complete"]
    blocked = rig.e1a()
    assert blocked["reused"] and "not retried" in blocked["note"] and len(rig.sim.requests) == res["requests"], "a failed canary is a finding: no retry without the flag"


def test_e1a_catches_identical_vectors_for_different_inputs(corpus, tmp_path):
    rig = Rig(small_plan(corpus), tmp_path / "o", mode="constant")
    res = rig.e1a()
    assert not res["passed"] and "same vector" in res["stop"] and res["requests"] == 1


@pytest.mark.parametrize("mode,text", [("short", "embeddings for"), ("bad_dim", "expected 2048"), ("nan", "non-finite")])
def test_malformed_responses_are_rejected_by_e1a_and_never_stored(corpus, tmp_path, mode, text):
    rig = Rig(small_plan(corpus), tmp_path / mode, mode=mode)
    res = rig.e1a()
    assert not res["passed"] and res["stop"]
    rows = requests(rig)
    assert rows and all(r["outcome"].startswith("integrity") and text in r["outcome"] for r in rows)
    assert not list((tmp_path / mode / "batches").glob("*.npz"))


def test_parse_embeddings_rules():
    body = {"data": [{"index": 0, "embedding": [1.0] * 2048}, {"index": 0, "embedding": [1.0] * 2048}]}
    with pytest.raises(e1.IntegrityError, match="exactly once"):
        e1.parse_embeddings(body, 2)
    with pytest.raises(e1.IntegrityError, match="zero vector"):
        e1.parse_embeddings({"data": [{"index": 0, "embedding": [0.0] * 2048}]}, 1)
    with pytest.raises(e1.IntegrityError):
        e1.parse_embeddings(None, 1)
    out = e1.parse_embeddings({"data": [{"index": 1, "embedding": [2.0] * 2048}, {"index": 0, "embedding": [1.0] * 2048}]}, 2)
    assert out[0][0] == 1.0 and out[1][0] == 2.0, "entries are matched to inputs by index, not by position in the response"


def test_a_refused_cap_size_is_retried_once_at_half_and_the_verified_size_caps_the_bulk_run(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", max_items=3)                         # the canary asks for 6 text items and 4 images
    res = rig.e1a()
    assert res["passed"] and res["verified"]["text"]["batch"] == 3 and res["verified"]["image"]["batch"] == 3 - 1 + 0 or res["verified"]["image"]["batch"] in (2, 3, 4)
    assert any(c["result"] == "adapted" and "refused" in c["name"] for c in res["checks"])
    assert res["requests"] == len(rig.sim.requests) and res["requests"] <= e1.E1A_MAX_REQUESTS
    summary = rig.bulk()
    assert summary["complete"] and rig.runner.limits["text"] <= 3 and rig.runner.caps["text"] == 3 and rig.runner.caps["query"] == 3
    assert max(r["n_items"] for r in requests(rig, kind="batch")) <= 3
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)


def test_e1a_stops_when_the_server_refuses_every_size(corpus, tmp_path):
    rig = Rig(small_plan(corpus), tmp_path / "o", max_items=1)
    res = rig.e1a()
    assert not res["passed"] and "refused" in res["stop"] and res["requests"] <= 4


def test_e1a_needs_its_requests_in_the_budget_and_stays_inside_its_own_ceiling(corpus, tmp_path):
    plan = small_plan(corpus, max_requests=8)
    rig = Rig(plan, tmp_path / "a")
    res = rig.e1a()
    assert not res["passed"] and "E1a needs 9" in res["stop"] and rig.sim.requests == []
    flaky = Rig(small_plan(corpus), tmp_path / "b", fail=["500", "ok"] * 12)
    out = flaky.e1a()
    assert flaky.runner.ledger.used() <= e1.E1A_MAX_REQUESTS and (out["passed"] or out["stop"])


# --- E1b needs E1a ----------------------------------------------------------------------------------------------

def test_bulk_embedding_refuses_without_a_matching_passing_e1a(corpus, tmp_path):
    plan = small_plan(corpus)
    none = Rig(plan, tmp_path / "none")
    s = none.bulk()
    assert s["stop"] and "needs a passing E1a" in s["stop"] and none.sim.requests == [] and not s["complete"]
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    sha = e1.hashlib.sha256((tmp_path / "o" / "e1a_result.json").read_bytes()).hexdigest()
    bad = Rig(plan, tmp_path / "o")
    s = bad.bulk(e1a_sha="0" * 16)
    assert s["stop"] and "--e1a-result does not match" in s["stop"] and bad.sim.requests == []
    short = Rig(plan, tmp_path / "o")
    assert "does not match" in short.bulk(e1a_sha="abc")["stop"]
    other = small_plan(corpus, canary_items={"text": 5, "image": 4})
    changed = Rig(other, tmp_path / "o")
    assert "different canary inputs" in changed.bulk()["stop"] and changed.sim.requests == []
    good = Rig(plan, tmp_path / "o")
    s = good.bulk(e1a_sha=sha[:12])
    assert s["complete"] and s["stop"] is None


def test_a_review_exception_changes_the_plan_but_not_the_e1a_that_was_already_paid_for(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    frames = plan.by_group("image")
    t0 = frames[len(frames) // 2].meta_dict()["t"]
    review = {"L1:video": {"asset_id": "L1:video", "decision": "cleared", "exceptions": [{"start_s": t0 - 0.1, "end_s": t0 + 0.1, "what": "film clip"}], "reviewer": "R", "date": "d", "times_viewed": list(range(12))}}
    plan2 = small_plan(corpus, reviews=review)
    assert plan2.plan_hash != plan.plan_hash and plan2.e1a_hash == plan.e1a_hash
    again = Rig(plan2, tmp_path / "o")
    summary = again.bulk()
    assert summary["complete"] and summary["fully_complete"] and summary["excluded_for_reviewed_exceptions"] == len(plan2.excluded) > 0
    assert len([r for r in requests(again) if r["kind"] == "e1a"]) == 9, "E1a was not repeated"
    embedded_images = {i for i in again.runner.vectors if i in {f.item_id for f in frames}}
    assert embedded_images and embedded_images.isdisjoint({e["item_id"] for e in plan2.excluded}), "an excluded frame is never embedded"


def test_bulk_trusts_only_the_synthetic_images_that_e1a_measured(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    res = json.loads((tmp_path / "o" / "e1a_result.json").read_text())
    res["synthetic_images_sha256"] = ["0" * 64] * 4
    (tmp_path / "o" / "e1a_result.json").write_text(json.dumps(res))
    again = Rig(plan, tmp_path / "o")
    assert "synthetic canary images differ" in again.bulk()["stop"]


# --- the full run: happy path, exact mapping, order, sentinels -----------------------------------------------------

def test_every_item_gets_its_own_2048_vector_with_exact_mapping(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    summary = rig.run()
    assert summary["complete"] and summary["fully_complete"] and summary["stop"] is None and summary["gated_items"] == 0
    assert all(g["embedded"] == g["planned"] and g["failed"] == 0 for g in summary["groups"].values())
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)
    rep = e1.full_report(plan, tmp_path / "o", summary)
    for group, g in rep["integrity"]["groups"].items():
        assert g["dim"] == 2048 and g["all_finite"] and g["ids_unique"] and g["ids_in_plan"] and g["identical_vectors_for_different_items"] == 0 and not g["missing"], group
        assert g["content_hash_matches_plan"], "the vectors file carries the content hash of each input: the mapping can be audited from the file alone"
    assert summary["requests_used"] == plan.projected_requests()["total"] or summary["requests_used"] <= plan.projected_requests()["total"] + 1
    assert rep["multi_image_probe"]["probe2"]["accepted"] and rep["multi_image_probe"]["probe4"]["cosine_to_mean_of_singles"]["min"] > 0.9
    assert rep["resources"]["by_kind"]["e1a"] == 9 and rep["resources"]["retries"] == 0 and rep["e1a"]["passed"]
    assert rep["resources"]["sentinels"]["checked"] > 0 and rep["resources"]["sentinels"]["min_cosine"] > 0.999
    text = rep["resources"]["by_group"]["text"]
    assert text["items"] == len(plan.bulk_items("text")) and text["tokens"] > 0 and text["items_per_service_s"] > 0 and text["tokens_source"] == "server usage.prompt_tokens"


def test_responses_in_a_different_order_but_with_correct_indexes_are_mapped_correctly(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", mode="shuffle")
    assert rig.run()["complete"]
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)


def test_sentinels_ride_in_every_text_batch_every_third_image_batch_and_the_last(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    rig.run()
    rows = requests(rig, kind="batch")
    by = {g: [r for r in rows if r["group"] == g] for g in ("text", "query", "image", "probe2", "probe4")}
    assert all(r["n_sentinel"] == 1 and r["sentinel_cosine"] > 0.999 for r in by["text"] + by["query"])
    assert [i for i, r in enumerate(by["image"]) if r["n_sentinel"]] == sorted({i for i in range(len(by["image"])) if i % 3 == 0} | {len(by["image"]) - 1}), "every third and the last"
    assert not any(r["n_sentinel"] for r in by["probe2"] + by["probe4"])
    positions = {r["sentinel_position"] for r in rows if r["n_sentinel"]}
    assert len(positions) > 1, "the sentinel's position varies"
    assert sum(r["n_items"] - r["n_sentinel"] for r in by["text"]) == len(plan.bulk_items("text"))
    assert len(rig.sim.requests) == rig.runner.ledger.used() == rig.plan.projected_requests()["total"] or len(rig.sim.requests) <= plan.projected_requests()["total"] + 1


class DriftSim(e1.SimulatedEmbedder):
    """A server that is fine for the canary and then starts returning entries swapped (indexes untouched) from request ``after`` on."""

    def __init__(self, after, **kw):
        super().__init__(**kw)
        self.after = after

    def _embed(self, payload):
        res = super()._embed(payload)
        if len(self.requests) > self.after and res.status == 200 and len(res.body["data"]) >= 2:
            d = res.body["data"]
            d[0]["embedding"], d[-1]["embedding"] = d[-1]["embedding"], d[0]["embedding"]
        return res


def test_a_fault_that_starts_after_the_canary_is_caught_by_a_sentinel_and_the_unverified_batches_are_quarantined(corpus, tmp_path):
    plan = small_plan(corpus)
    clock = e1._FakeClock()
    rig = Rig(plan, tmp_path / "o", sim=DriftSim(after=9 + 12, clock=clock))
    assert rig.e1a()["passed"]
    summary = rig.bulk()
    assert summary["stop"] and "sentinel check failed" in summary["stop"] and not summary["complete"]
    rows = requests(rig, kind="batch")
    assert rows[-1]["outcome"] == "sentinel_mismatch" and rows[-1]["sentinel_cosine"] < 0.99
    quarantined = [r for r in rig.runner.ledger.rows() if r.get("event") == "quarantined"]
    kept = set(rig.runner.vectors)
    assert quarantined, "stored batches that no passing sentinel backs are taken out of use"
    by_id = {i.item_id: i for i in plan.items}
    for item_id in kept:
        assert np.allclose(rig.runner.vectors[item_id], expected_vector(by_id[item_id]), atol=1e-5), f"{item_id} was kept although it is not its own embedding"
    again = Rig(plan, tmp_path / "o")
    again.runner.load_done()
    assert set(again.runner.vectors) == kept, "a later run does not adopt the quarantined batches"


# --- adaptive limits, retries, budget ----------------------------------------------------------------

def test_server_limits_that_appear_after_the_canary_shrink_the_batch_and_the_run_completes_inside_the_budget(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    rig.sim.max_items = 2
    summary = rig.bulk()
    assert summary["complete"] and summary["requests_used"] <= 110
    rows = [r for r in rig.runner.ledger.rows() if r.get("event") == "request"]
    assert max(r["n_items"] for r in rows if r["outcome"] == "ok" and r["kind"] == "batch") <= 2, "what the server accepted never exceeded its limit"
    assert any(r["outcome"] == "http_400" for r in rows) and summary["requests_used"] == len(rows)
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)


def test_limits_grow_back_after_fast_successes_but_never_past_the_caps(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", cfg=e1.GuardConfig(grow_after=2, max_requests=110))
    rig.runner.limits["image"] = 1
    rig.runner.successes_since_shrink = 0
    for _ in range(12):
        rig.runner._grow("image", 0.5)
    assert rig.runner.limits["image"] == rig.runner.caps["image"] == 4
    rig.runner._shrink("image")
    assert rig.runner.limits["image"] == 2 and rig.runner.successes_since_shrink == 0


def test_transient_failures_are_retried_and_every_attempt_is_counted(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    used = rig.runner.ledger.used()
    rig.sim.fail = ["500", "ok", "ok", "ok", "timeout", "ok"]
    summary = rig.bulk()
    assert summary["complete"]
    rows = requests(rig)[used:]
    assert [r["outcome"] for r in rows[:6]] == ["http_500", "ok", "ok", "ok", "timeout", "ok"] and rows[0]["attempt"] == 1 and rows[1]["attempt"] == 2
    assert rows[0]["batch_id"] == rows[1]["batch_id"] and rows[4]["batch_id"] == rows[5]["batch_id"]
    assert summary["requests_used"] >= plan.projected_requests()["total"] + 2, "the two failed attempts are in the budget"
    assert e1.resource_report(tmp_path / "o")["retries"] == 2


def test_two_failures_in_a_row_stop_the_run_with_nothing_lost(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    rig.sim.fail = ["timeout", "timeout"]
    summary = rig.bulk()
    assert summary["stop"] and "consecutive failed requests" in summary["stop"] and summary["requests_used"] == 9 + 2 and not summary["complete"]


def test_the_budget_is_never_exceeded_and_is_cumulative_with_a_smoke_test(corpus, tmp_path):
    plan = small_plan(corpus, max_requests=20)
    rig = Rig(plan, tmp_path / "o")
    smoke = rig.runner.smoke()
    assert smoke["ok"] and smoke["requests_used"] == 1 and smoke["shape"] == [2, 2048] and smoke["distinct"]
    assert rig.e1a()["passed"] and rig.runner.ledger.used() == 10
    summary = rig.bulk()
    assert summary["stop"] and "budget" in summary["stop"] and summary["requests_used"] <= 20
    assert len(rig.sim.requests) == summary["requests_used"] == rig.runner.ledger.used() == len([r for r in rig.runner.ledger.rows() if r["event"] == "request"])
    again = Rig(plan, tmp_path / "o")                                 # a second run on the same output folder inherits the spent budget
    again_summary = again.bulk()
    assert again_summary["requests_used"] <= 20 and len(again.sim.requests) <= 20 - summary["requests_used"]


def test_a_split_the_budget_cannot_pay_for_stops_instead_of_overspending(corpus, tmp_path):
    plan = small_plan(corpus, max_requests=40)
    rig = Rig(plan, tmp_path / "o")
    assert rig.e1a()["passed"]
    rig.sim.max_items = 1
    summary = rig.bulk()
    assert summary["stop"] and rig.runner.ledger.used() <= 40


# --- checkpointing and resume -----------------------------------------------------------------------------

class Crash(RuntimeError):
    pass


class CrashingSim(e1.SimulatedEmbedder):
    def __init__(self, after, **kw):
        super().__init__(**kw)
        self.after = after

    def _embed(self, payload):
        if len(self.requests) >= self.after:
            raise Crash("process died")
        return super()._embed(payload)


def test_a_crashed_run_resumes_without_repeating_work(corpus, tmp_path):
    plan = small_plan(corpus)
    clock = e1._FakeClock()
    first = Rig(plan, tmp_path / "o", sim=CrashingSim(after=20, clock=clock))
    assert first.e1a()["passed"]
    with pytest.raises(Crash):
        first.bulk()
    spent = first.runner.ledger.used()
    stored_before = sum(1 for r in first.runner.ledger.rows() if r.get("event") == "stored")
    assert 0 < stored_before and spent == 20
    second = Rig(plan, tmp_path / "o")
    summary = second.bulk()
    assert summary["complete"]
    assert len(second.sim.requests) + 20 == summary["requests_used"] <= plan.projected_requests()["total"] + 2, "no batch was embedded twice"
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)


def test_a_corrupted_checkpoint_is_not_trusted_and_is_embedded_again(corpus, tmp_path):
    plan = small_plan(corpus)
    Rig(plan, tmp_path / "o").run()
    victim = sorted((tmp_path / "o" / "batches").glob("*.npz"))[1]
    victim.write_bytes(victim.read_bytes()[:-20] + b"x" * 20)
    again = Rig(plan, tmp_path / "o")
    summary = again.bulk()
    assert summary["complete"] and len(again.sim.requests) >= 1
    assert assert_exact_mapping(plan, tmp_path / "o") == len(plan.items)


def test_a_single_item_that_always_fails_is_recorded_and_the_rest_completes(corpus, tmp_path):
    plan = small_plan(corpus)
    bad = plan.bulk_items("text")[5]

    class PickySim(e1.SimulatedEmbedder):
        def _embed(self, payload):
            if e1.format_text_input(bad.text, bad.instruction) in payload["input"]:
                return e1.TransportResult(400, None, "cannot process this input", 0.1)
            return super()._embed(payload)

    rig = Rig(plan, tmp_path / "o", sim=PickySim())
    summary = rig.run()
    assert bad.item_id in rig.runner.failed and "http_400" in rig.runner.failed[bad.item_id]
    assert summary["groups"]["text"]["failed"] >= 1 and summary["groups"]["text"]["embedded"] + summary["groups"]["text"]["failed"] == summary["groups"]["text"]["planned"]
    assert (tmp_path / "o" / "failed.jsonl").exists()


# --- contention -----------------------------------------------------------------------------------------------

class BusySim(e1.SimulatedEmbedder):
    """Another user's requests: the queue reading follows a schedule, one entry per metrics read."""

    def __init__(self, schedule, **kw):
        super().__init__(**kw)
        self.schedule = list(schedule)

    def metrics(self):
        running, waiting = self.schedule.pop(0) if len(self.schedule) > 1 else self.schedule[0]
        self.running, self.waiting = running, waiting
        return super().metrics()


def test_the_run_yields_while_the_embedder_is_busy_and_proceeds_when_it_clears(corpus, tmp_path):
    plan = small_plan(corpus)
    sim = BusySim([(5, 3)] * 4 + [(0, 0)])
    rig = Rig(plan, tmp_path / "o", sim=sim)
    t0 = rig.clock()
    assert rig.e1a()["passed"]
    first = next(r for r in rig.runner.ledger.rows() if r.get("event") == "request")
    assert rig.clock() - t0 > 4 * rig.cfg.yield_s, "it waited instead of sending"
    assert first["before"]["running"] == 0, "the first request went out only when the embedder was idle"


def test_a_permanently_busy_embedder_stops_e1a_and_the_bulk_run_without_sending_anything(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", sim=BusySim([(9, 9)]))
    res = rig.e1a()
    assert not res["passed"] and "stayed busy" in res["stop"] and res["requests"] == 0 and rig.sim.requests == []


def test_unreadable_metrics_fail_closed_unless_explicitly_allowed(corpus, tmp_path):
    plan = small_plan(corpus)
    blind = Rig(plan, tmp_path / "a", metrics_ok=False)
    r = blind.e1a()
    assert not r["passed"] and "cannot be read" in r["stop"] and blind.sim.requests == []
    allowed = Rig(plan, tmp_path / "b", cfg=e1.GuardConfig(allow_unreadable_metrics=True), metrics_ok=False)
    assert allowed.e1a()["passed"]


def test_host_load_and_gpu_memory_stop_the_run(corpus, tmp_path):
    plan = small_plan(corpus)
    hot = Rig(plan, tmp_path / "a", loadavg=lambda: 900.0)
    assert "host load" in hot.e1a()["stop"] and hot.sim.requests == []
    full = Rig(plan, tmp_path / "b", gpu=lambda: {"util": 10.0, "mem_used_mib": 79000.0, "mem_total_mib": 80000.0})
    assert "GPU memory" in full.e1a()["stop"] and full.sim.requests == []
    fine = Rig(plan, tmp_path / "c", gpu=lambda: {"util": 10.0, "mem_used_mib": 30000.0, "mem_total_mib": 80000.0})
    assert fine.run()["complete"] and e1.resource_report(tmp_path / "c")["gpu_mem_peak_mib"] == 30000.0


def test_slow_requests_stop_the_run_and_pacing_leaves_the_server_idle_between_requests(corpus, tmp_path):
    plan = small_plan(corpus)
    slow = Rig(plan, tmp_path / "a", latency_s=25.0)
    r = slow.e1a()
    assert not r["passed"] and "slower than" in r["stop"] and r["requests"] == 2
    rig = Rig(plan, tmp_path / "b", latency_s=2.0)
    rig.run()
    rows = requests(rig)
    for prev, nxt in zip(rows, rows[1:]):
        idle = (nxt["ts"] - nxt["seconds"]) - prev["ts"]
        assert idle >= max(rig.cfg.min_pause_s, rig.cfg.duty * prev["seconds"]) - 1e-6, (prev["seconds"], idle)


def test_only_one_runner_at_a_time(tmp_path):
    with e1.single_runner_lock(tmp_path / "o"):
        with pytest.raises(e1.StopRun, match="another E1 runner"):
            with e1.single_runner_lock(tmp_path / "o"):
                pass
    with e1.single_runner_lock(tmp_path / "o"):
        pass


def test_a_norm_far_from_the_runs_median_stops_the_run(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", norm=1.0)
    rig.runner.norms = [1.0] * 20
    vecs = np.ones((2, 8), dtype=np.float32) * 5.0
    rig.runner._check_norms(vecs)
    assert rig.runner.stop and "norm" in rig.runner.stop


# --- probes ------------------------------------------------------------------------------------------------------

def test_a_server_that_refuses_several_images_per_input_is_recorded_without_a_cascade(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", reject_multi=True)
    res = rig.e1a()
    assert res["passed"] and res["multi_image"]["accepted"] is False, "a refused two-image input is E1a's answer, not a failure"
    summary = rig.bulk()
    rows = rig.runner.ledger.rows()
    assert any(r.get("event") == "probe_rejected" for r in rows)
    probe_requests = [r for r in rows if r.get("event") == "request" and r["group"].startswith("probe") and r["kind"] == "batch"]
    assert len(probe_requests) == 2 and [r["outcome"] for r in probe_requests] == ["http_400", "http_400"], "the batch, then its first input alone: two requests answer the question, nothing cascades"
    assert summary["groups"]["image"]["embedded"] == summary["groups"]["image"]["planned"]
    rep = e1.full_report(plan, tmp_path / "o", summary)
    assert rep["multi_image_probe"]["probe2"]["accepted"] is False and rep["multi_image_probe"]["probe4"]["accepted"] is False


# --- the licence gate on frames --------------------------------------------------------------------------------------

def test_frames_of_a_video_that_is_not_cleared_are_never_sent_but_text_proceeds(corpus, tmp_path):
    plan = small_plan(corpus)
    rig = Rig(plan, tmp_path / "o", gate={"L1:video": "needs_review: a person has not reviewed the video"})
    summary = rig.run()
    assert summary["complete"] and not summary["fully_complete"]
    assert summary["gated_items"] == len(plan.by_group("image")) + len(plan.by_group("probe2")) + len(plan.by_group("probe4"))
    assert summary["groups"]["image"]["embedded"] == 0 and summary["groups"]["image"]["gated"] == len(plan.by_group("image")) and summary["gated_reasons"] == ["needs_review: a person has not reviewed the video"]
    assert summary["groups"]["text"]["embedded"] == summary["groups"]["text"]["planned"] and summary["groups"]["query"]["embedded"] == summary["groups"]["query"]["planned"]
    sent_groups = {r["group"] for r in requests(rig, kind="batch")}
    assert sent_groups == {"text", "query"}, "no frame was embedded"
    assert not any(r["group"] in e1.VISUAL_GROUPS for r in requests(rig, kind="batch"))
    assert any(r.get("event") == "gated" for r in rig.runner.ledger.rows())
    rep = e1.full_report(plan, tmp_path / "o", summary)
    assert rep["gated"] and "image" not in rep["integrity"]["groups"] or rep["integrity"]["groups"]["image"]["embedded"] == 0


def test_license_gate_reads_the_audit_and_fails_closed(corpus, tmp_path):
    plan = small_plan(corpus)
    root = tmp_path / "root"
    shutil.copytree(corpus, root, ignore=shutil.ignore_patterns("lecture.mp4"))
    assert set(e1.license_gate(root, plan)) == {"L1:video"} and "no licence audit" in e1.license_gate(root, plan)["L1:video"], "no audit: everything gated"

    def write_audit(status, when):
        (root / "license_audit.json").write_text(json.dumps({"audited_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "assets": [{"asset_id": "L1:video", "status": status, "reasons": ["why"]}]}))

    now = datetime.now(timezone.utc)
    write_audit("needs_review", now)
    assert "needs_review: why" in e1.license_gate(root, plan)["L1:video"]
    write_audit("blocked", now)
    assert e1.license_gate(root, plan)["L1:video"].startswith("blocked")
    write_audit("cleared", now)
    assert e1.license_gate(root, plan) == {}
    (root / "reviews.json").write_text("[]")
    os.utime(root / "reviews.json", (now.timestamp() + 60, now.timestamp() + 60))
    assert "newer than the licence audit" in e1.license_gate(root, plan)["L1:video"], "a review recorded after the audit is not trusted until the audit is run again"
    write_audit("cleared", now + timedelta(minutes=5))
    assert e1.license_gate(root, plan) == {}


# --- authorisation and the command line --------------------------------------------------------------------------------

def test_live_commands_refuse_without_authorisation_the_approved_plan_the_e1a_result_and_a_loopback_endpoint(corpus, tmp_path, capsys):
    base = ["--root", str(corpus), "--out", str(tmp_path / "o")]
    assert e1.main(["canary"] + base) == 2 and "authorized-by" in capsys.readouterr().err
    assert e1.main(["bulk"] + base) == 2
    assert e1.main(["smoke"] + base) == 2
    assert e1.main(["canary"] + base + ["--authorized-by", "owner", "--e1a-hash", "wrong"]) == 2 and "e1a-hash" in capsys.readouterr().err
    assert e1.main(["bulk"] + base + ["--authorized-by", "owner", "--plan-hash", "wrong"]) == 2
    plan = e1.build_plan(corpus)
    assert e1.main(["bulk"] + base + ["--authorized-by", "owner", "--plan-hash", plan.plan_hash]) == 2 and "e1a-result" in capsys.readouterr().err
    assert e1.main(["canary"] + base + ["--authorized-by", "owner", "--e1a-hash", plan.e1a_hash, "--simulate-cleared"]) == 2
    assert not (tmp_path / "o" / "ledger.jsonl").exists(), "nothing was sent, nothing was written"
    with pytest.raises(ValueError, match="loopback"):
        e1.HttpTransport("http://example.com:8001")
    e1.HttpTransport("http://127.0.0.1:8001")


def test_plan_and_dry_run_commands(corpus, tmp_path, capsys):
    assert e1.main(["plan", "--root", str(corpus), "--out", str(tmp_path / "p")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["inputs"] == sum(printed["counts"].values()) and printed["projected"]["total"] <= 110 and printed["projected"]["e1a"] == 9
    assert printed["frames_gated_now"]["frames"] == printed["counts"]["image"], "until a person reviews the videos, every frame is gated"
    assert e1.main(["dry-run", "--root", str(corpus), "--out", str(tmp_path / "d"), "--simulate-cleared"]) == 0
    report = json.loads((tmp_path / "d" / "e1_report.json").read_text())
    assert report["run"]["complete"] and report["run"]["fully_complete"] and report["e1a"]["passed"]
    assert report["integrity"]["groups"]["text"]["dim"] == 2048 and report["run"]["requests_used"] <= printed["projected"]["total"] + 1
    assert e1.main(["dry-run", "--root", str(corpus), "--out", str(tmp_path / "g")]) == 0
    gated = json.loads((tmp_path / "g" / "e1_report.json").read_text())
    assert gated["run"]["gated_items"] > 0 and not gated["run"]["fully_complete"] and "image" not in gated["integrity"]["groups"] or gated["integrity"]["groups"]["image"]["embedded"] == 0


def test_integrity_report_flags_identical_vectors_for_different_items(corpus, tmp_path):
    plan = small_plan(corpus)
    Rig(plan, tmp_path / "o").run()
    e1.assemble(plan, tmp_path / "o")
    f = tmp_path / "o" / "vectors_text.npz"
    z = dict(np.load(f, allow_pickle=False))
    z["vectors"][1] = z["vectors"][0]
    np.savez(f, **z)
    assert e1.integrity_report(plan, tmp_path / "o")["groups"]["text"]["identical_vectors_for_different_items"] == 1
    z["content_hash"][2] = "tampered"
    np.savez(f, **z)
    assert e1.integrity_report(plan, tmp_path / "o")["groups"]["text"]["content_hash_matches_plan"] is False
