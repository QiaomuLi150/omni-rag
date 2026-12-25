"""The frozen-evidence replay runs the production answer path and reaches no shared service."""

from serving_context import serving_context
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import payload_fingerprint as pf
from bench import reader_replay
from bench.reader_replay import ReplayBlocked, Replayer
from src.gateway.production_controller import ProductionMultimodalController
from src.search.corpus_registry import CorpusRegistry

ROOT = Path(__file__).resolve().parents[1]
PAGES = {f"vidore_{i}": f"Page {i}. Net income was {i * 1000} million in 2024. " * 3 for i in range(1, 8)}
RANKED = ["vidore_4", "vidore_2", "vidore_7", "vidore_1", "vidore_5", "vidore_3", "vidore_6"]


class _Reasoner:
    """Cites the first token the prompt offers; optionally clips the first reply as a full context does."""

    def __init__(self, clip_first=False):
        self.clip_first, self.calls = clip_first, []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens})
        token = prompt.split("Allowed citation tokens: ", 1)[1].split(".", 1)[0].split(",")[0].strip()
        if self.clip_first and len(self.calls) == 1:
            return SimpleNamespace(text="Net inc", prompt_tokens=serving_context() - 42, completion_tokens=40, finish_reason="length")
        return SimpleNamespace(text=f"Net income was 4,000 million {token}", prompt_tokens=900, completion_tokens=12, finish_reason="stop")

    def embed_text(self, *a, **k):
        raise AssertionError("the real embedding service must not be reached")

    def rerank(self, *a, **k):
        raise AssertionError("the real reranker must not be reached")


class _NoRouter:
    def route_request(self, **kwargs):
        raise AssertionError("a scoped page corpus is routed without the router")


def _replayer(reasoner, cells=None, images=None, gold=("2",)):
    scope = {"collection_name": "c", "collection_alias": None, "request_selectable": True, "modality": "visual_document_page",
             "dense_vector_name": "dense_multimodal", "dense_dim": 2048, "dense_model": "m"}
    ctrl = ProductionMultimodalController(model_gateway=reasoner, minicpm_client=SimpleNamespace(base_url="x"))
    ctrl.corpus_registry = CorpusRegistry({"version": "t", "default_scope": "vidore_dev", "scopes": {"vidore_dev": scope}}, ROOT)
    ctrl.hierarchical_router = _NoRouter()
    pool = [{"id": cid, "candidate_id": cid, "modality": "PDF_PAGE", "content": text, "score": 1.0 / (i + 1), "metadata": {},
             **({"image_path": str(images / f"{cid}.png")} if images else {})}
            for i, (cid, text) in enumerate(PAGES.items())]
    frozen = {"c1": {"case_id": "c1", "ranked": RANKED, "pool": pool}}
    cases = {"c1": {"query": "What was net income?", "gold": list(gold), "cells": cells or []}}
    return Replayer(ctrl, frozen, cases)


def test_arm_a_delivers_the_stored_top_five_through_the_production_path(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    reasoner = _Reasoner()
    row = _replayer(reasoner).run("c1", "A")
    assert row["error"] is None and row["status"] == "ANSWERED"
    assert row["delivered"] == ["4", "2", "7", "1", "5"] and row["route"] == "QWEN_IMAGE"
    assert row["n_attempts"] == 1 and row["prompt_tokens_final"] == 900
    assert "Page 4." in reasoner.calls[0]["prompt"] and "Page 6." not in reasoner.calls[0]["prompt"]


def test_a_reply_clipped_by_a_full_context_is_retried_inside_the_replay(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    reasoner = _Reasoner(clip_first=True)
    row = _replayer(reasoner).run("c1", "A")
    assert row["status"] == "ANSWERED" and row["n_attempts"] == 2, "the production retry must run, and be recorded"
    assert [a["finish_reason"] for a in row["attempts"]] == ["length", "stop"]
    assert len(reasoner.calls[1]["prompt"]) < len(reasoner.calls[0]["prompt"])


def test_arm_d_gives_only_the_verified_cells_and_no_image(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    cells = [{"scale": "in millions of dollars"}, {"row": "Net income", "column": "2024", "printed": "(3,215)", "value": -3215.0, "unit": "USD"}]
    reasoner = _Reasoner()
    row = _replayer(reasoner, cells).run("c1", "D")
    prompt = reasoner.calls[0]["prompt"]
    assert row["status"] == "ANSWERED"
    assert "Net income | 2024 | (3,215) USD" in prompt and "Amounts are in millions of dollars." in prompt
    assert "Page 4." not in prompt and "Page 2." not in prompt
    assert reasoner.calls[0]["media"] == []
    assert prompt.count("<EVIDENCE>") == 1


def test_the_replay_cannot_reach_other_services():
    rp = _replayer(_Reasoner())
    with pytest.raises(ReplayBlocked):
        rp.services.some_new_call
    assert getattr(rp.services, "some_new_call", "default") == "default", "getattr defaults keep working"
    with pytest.raises(RuntimeError):
        rp.services.embed_text(["x"])
    with pytest.raises(ReplayBlocked):
        rp.ctrl.minicpm.generate_text("x")


def _images(tmp_path, monkeypatch):
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "0")
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    for i in range(1, 8):
        (tmp_path / f"vidore_{i}.png").write_bytes(b"\x89PNG")
    return tmp_path


def test_arm_a_attaches_the_first_delivered_pages_image(tmp_path, monkeypatch):
    reasoner = _Reasoner()
    row = _replayer(reasoner, images=_images(tmp_path, monkeypatch)).run("c1", "A")
    assert row["media_files"] == ["vidore_4.png"] and row["arm_status"] == "baseline"


def test_arm_e_swaps_only_the_image_to_the_gold_page(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    base, oracle = _Reasoner(), _Reasoner()
    a = _replayer(base, images=imgs).run("c1", "A")
    e = _replayer(oracle, images=imgs).run("c1", "E")
    assert e["media_files"] == ["vidore_2.png"] and e["arm_status"] == "exploratory"
    assert e["delivered"] == a["delivered"] == ["4", "2", "7", "1", "5"], "order and set of pages unchanged"
    assert oracle.calls[0]["prompt"] == base.calls[0]["prompt"], "the five texts reach the reader byte for byte"
    assert e["status"] == "ANSWERED" and e["n_attempts"] == 1


def test_arm_e_takes_the_highest_ranked_gold_page_and_leaves_the_rest_alone(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    row = _replayer(_Reasoner(), images=imgs, gold=("5", "1")).run("c1", "E")
    assert row["media_files"] == ["vidore_1.png"]                       # rank 4 beats rank 5
    row = _replayer(_Reasoner(), images=imgs, gold=("3",)).run("c1", "E")  # gold page 3 is not delivered
    assert row["media_files"] == ["vidore_4.png"], "no gold page delivered: served as is, and the case is reported as such"


def test_arm_e0_sends_no_image_and_the_same_text(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    base, none = _Reasoner(), _Reasoner()
    _replayer(base, images=imgs).run("c1", "A")
    row = _replayer(none, images=imgs).run("c1", "E0")
    assert row["media_files"] == [] and none.calls[0]["media"] == []
    assert none.calls[0]["prompt"] == base.calls[0]["prompt"]


def test_every_arm_has_a_status_and_exploratory_arms_are_not_confirmatory():
    assert set(reader_replay.ARMS) == set(reader_replay.ARM_STATUS)
    assert {a for a, s in reader_replay.ARM_STATUS.items() if s == "confirmatory"} == {"B", "C"}
    assert reader_replay.ARM_STATUS["E"] == reader_replay.ARM_STATUS["E0"] == "exploratory"


def test_arm_b_reaches_the_reader_through_the_production_path(monkeypatch):
    from bench import table_render

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    table = ("| Year ended December 31, (in millions) | Year ended December 31, (in millions) | 2024 | 2023 |\n"
             "|  | Credit | 1,545 $ | 1,434 |\n|  | Equity | $ 13,476 | 10,229 |")
    reasoner, base = _Reasoner(), _Reasoner()
    rp = _replayer(reasoner)
    rp.frozen["c1"]["pool"][1]["content"] = table                   # vidore_2, rank 2 in the stored order
    row = rp.run("c1", "B")
    assert row["error"] is None and row["status"] == "ANSWERED" and row["arm_status"] == "confirmatory"
    prompt = reasoner.calls[0]["prompt"]
    assert "1,545 $" not in prompt and "$ 13,476" not in prompt, "detached dollar signs are gone from the page text the reader gets"
    assert row["delivered"] == ["4", "2", "7", "1", "5"]
    served = _replayer(base)
    served.frozen["c1"]["pool"][1]["content"] = table
    served.run("c1", "A")
    assert "| Row | 2024 | 2023 |" not in base.calls[0]["prompt"], "arm A is untouched"


def test_arm_c_without_a_cached_box_keeps_the_full_page_image(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    row = _replayer(_Reasoner(), images=imgs).run("c1", "C")
    assert row["media_files"] == ["vidore_4.png"] and row["arm_status"] == "confirmatory"


def test_guard_stops_on_queue_load_errors_and_slow_requests(monkeypatch):
    g = reader_replay.RunGuard()
    assert g.before({"waiting": 0, "loadavg1": 245}, "j1")
    assert not g.before({"waiting": 9, "loadavg1": 245}, "j2") and "queue 9" in g.stop
    assert not g.before({"waiting": 0, "loadavg1": 1}, "j3"), "once stopped, nothing more is sent"

    g = reader_replay.RunGuard()
    assert not g.before({"waiting": 0, "loadavg1": 999}, "j") and "host load" in g.stop

    g = reader_replay.RunGuard()
    g.after({"error": "boom"}); assert g.stop is None
    g.after({"error": None, "reasoner_seconds": 1.0}); g.after({"error": "x"}); assert g.stop is None, "errors must be consecutive"
    g.after({"error": "y"}); assert g.stop and "2 consecutive errors" in g.stop

    g = reader_replay.RunGuard()
    g.after({"error": None, "reasoner_seconds": 25}); assert g.stop is None
    g.after({"error": None, "reasoner_seconds": 3}); g.after({"error": None, "reasoner_seconds": 25}); assert g.stop is None
    g.after({"error": None, "reasoner_seconds": 30}); assert g.stop and "slower than" in g.stop


def test_unreadable_metrics_are_reported_not_ignored(monkeypatch):
    monkeypatch.setattr(reader_replay, "REASONER_METRICS", "http://127.0.0.1:9/metrics")   # nothing listens there
    monkeypatch.setattr(reader_replay, "REASONER_GPU", "999")
    result = reader_replay.preflight()
    assert result["go"] is False and "reasoner metrics unreadable" in result["reasons"]


def test_frozen_order_is_what_the_answering_call_delivered():
    row = {"delivered": ["223", "241", "407", "387", "391"], "ranked": ["241", "223", "387", "407", "391", "51", "9"]}
    assert reader_replay.frozen_order(row) == ["223", "241", "407", "387", "391", "51", "9"]
    assert reader_replay.frozen_order({"delivered": [], "ranked": ["1", "2"]}) == ["1", "2"]


def test_order_sensitivity_arm_only_reorders_pages_two_to_five(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    base, osr = _Reasoner(), _Reasoner()
    a = _replayer(base, images=imgs).run("c1", "A")
    o = _replayer(osr, images=imgs).run("c1", "OS")
    assert a["delivered"] == ["4", "2", "7", "1", "5"] and o["delivered"] == ["4", "5", "1", "7", "2"]
    assert o["media_files"] == a["media_files"] == ["vidore_4.png"] and o["arm_status"] == "order-sensitivity"
    assert sorted(osr.calls[0]["prompt"].split("Page ")[1:]) != [], "texts still reach the reader"
    assert "P" not in reader_replay.ARMS and "placebo" not in reader_replay.ARM_STATUS.values()
    assert reader_replay.ARM_STATUS["OS"] == "order-sensitivity"
    assert "OS" not in {k for k, v in reader_replay.ARM_STATUS.items() if v == "confirmatory"}
    # the evidence record shows exactly what changed: same pages and images, a different order, no text changed
    diff = pf.compare_evidence(a["evidence"], o["evidence"])
    assert diff["same_pages"] and not diff["same_order"] and diff["text_changed"] == [] and diff["image_changed"] == []


# ---------------------------------------------------------------------------
# fingerprints, retries, metrics
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status=200):
        self.status_code = status


class _Provider:
    """Posts nowhere; records the bodies like the real provider would send them."""

    generation_model = "m"

    def __init__(self, statuses=(200,)):
        self.sent, self._statuses = [], list(statuses)

    def _post_with_retry(self, url, payload, request_id, timeout=None):
        self.sent.append(payload)
        return _Resp(self._statuses.pop(0) if self._statuses else 200)


class _HookedReasoner(_Reasoner):
    """A reasoner whose generate goes through a provider's _post_with_retry, like ModelGateway -> VLLMProvider."""

    def __init__(self, statuses=(200,), clip_first=False):
        super().__init__(clip_first)
        self.provider = _Provider(statuses)

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        from bench.payload_fingerprint import rebuild_payload

        out = super().generate(prompt, media, max_tokens, temperature)
        resp = self.provider._post_with_retry("http://x/v1/chat/completions", rebuild_payload("m", prompt, media, max_tokens, temperature), "r")
        if resp.status_code == 500 and media:                  # the provider's one re-post
            self.provider._post_with_retry("http://x/v1/chat/completions", rebuild_payload("m", prompt, media, max_tokens, temperature), "r")
        return out


def test_the_exact_body_of_every_post_is_fingerprinted_and_retries_are_in_the_sequence(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    r1, r2 = _HookedReasoner(), _HookedReasoner(statuses=(500, 200))
    a = _replayer(r1, images=imgs).run("c1", "A")
    b = _replayer(r2, images=imgs).run("c1", "A")
    assert a["attempts"][0]["posts"][0]["source"] == "captured" and len(a["attempts"][0]["posts"]) == 1
    assert len(b["attempts"][0]["posts"]) == 2, "the provider's re-post after an HTTP 500 is a second post, and is recorded"
    assert a["final_payload_sha256"] == b["final_payload_sha256"] and a["evidence"]["sha256"] == b["evidence"]["sha256"]
    assert a["request_sequence_sha256"] != b["request_sequence_sha256"], "same final body, different path to it"
    fp = a["attempts"][0]["posts"][0]["fingerprint"]
    assert fp["parts"] == ["image", "text"] and fp["images"][0]["bytes"] == 4 and fp["param_values"]["max_tokens"] == 128


def test_a_clipped_reply_and_its_retry_have_two_different_bodies_in_the_sequence(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    row = _replayer(_HookedReasoner(clip_first=True)).run("c1", "A")
    first, second = (a["posts"][-1]["fingerprint"] for a in row["attempts"])
    assert first["text"] != second["text"] and first["text_chars"] > second["text_chars"], "the retry sends shorter evidence"
    assert first["param_values"]["max_tokens"] == second["param_values"]["max_tokens"] == row["attempts"][0]["max_tokens"]
    assert row["final_payload_sha256"] == row["attempts"][-1]["payload_sha256"] != row["attempts"][0]["payload_sha256"]


def test_an_arm_is_checked_to_differ_from_the_baseline_only_where_intended(tmp_path, monkeypatch):
    imgs = _images(tmp_path, monkeypatch)
    a = _replayer(_HookedReasoner(), images=imgs).run("c1", "A")
    e0 = _replayer(_HookedReasoner(), images=imgs).run("c1", "E0")
    d = pf.compare(a["attempts"][0]["posts"][0]["fingerprint"], e0["attempts"][0]["posts"][0]["fingerprint"])
    assert d["images"] and d["parts"] and d["params"] is False and d["text"] is False, "E0 removes the image and nothing else"
    again = _replayer(_HookedReasoner(), images=imgs).run("c1", "A")
    assert again["final_payload_sha256"] == a["final_payload_sha256"] and again["request_sequence_sha256"] == a["request_sequence_sha256"]


def test_a_client_that_cannot_be_hooked_gets_a_rebuilt_body_marked_as_such(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    row = _replayer(_Reasoner()).run("c1", "A")
    post = row["attempts"][0]["posts"][0]
    assert post["source"] == "reconstructed" and len(row["final_payload_sha256"]) == 64


def test_the_rebuilt_body_is_the_one_the_real_provider_posts(tmp_path, monkeypatch):
    """Guards the reconstruction against drifting from VLLMProvider.generate."""
    from src.gateway.vllm_provider import VLLMProvider

    img = tmp_path / "p.png"
    img.write_bytes(b"\x89PNG-bytes")
    prov = VLLMProvider.__new__(VLLMProvider)
    prov.generation_url, prov.generation_model = "http://127.0.0.1:1", "M"
    prov.vision_url = ""          # one reader: the replay rebuilds the body it receives
    seen = {}

    def fake_post(url, payload, request_id, timeout=None):
        seen["payload"] = payload
        return SimpleNamespace(status_code=200, content=b"", json=lambda: {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {}}, text="")
    prov._post_with_retry = fake_post
    prov.generate("the prompt", media=[str(img)], max_tokens=64, temperature=0.0)
    assert pf.fingerprint(seen["payload"])["payload"] == pf.fingerprint(pf.rebuild_payload("M", "the prompt", [str(img)], 64, 0.0))["payload"]


def test_a_cache_salt_is_sent_per_request_but_does_not_change_the_fingerprint(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    plain, salted = _HookedReasoner(), _HookedReasoner()
    a = _replayer(plain).run("c1", "A")
    rp = _replayer(salted)
    rp.services.salt = "S"
    b = rp.run("c1", "A", repeat=0, label="x")
    rp2 = _replayer(_HookedReasoner()); rp2.services.salt = "S"
    c = rp2.run("c1", "A", repeat=1, label="x")
    assert "cache_salt" not in plain.provider.sent[0] and salted.provider.sent[0]["cache_salt"].startswith("S:x-A-0-c1")
    assert b["salted"] and not a["salted"]
    assert a["final_payload_sha256"] == b["final_payload_sha256"] == c["final_payload_sha256"]
    assert rp2.ctrl.gateway.salt == "S"


def test_metrics_are_read_around_each_attempt_and_attributed(monkeypatch):
    from bench import vllm_probe

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    state = {"n": 0}

    def page():
        state["n"] += 1
        done = state["n"] // 2                      # one request finishes between each pair of readings
        return (f'vllm:request_success_total{{finished_reason="stop"}} {10 + done}\nvllm:prompt_tokens_total {1000 * (1 + done)}\n'
                f'vllm:prompt_tokens_cached_total {400 * done}\nvllm:num_requests_running 0\nvllm:e2e_request_latency_seconds_sum {1.5 * done}\n'
                f'vllm:e2e_request_latency_seconds_count {done}')
    rp = _replayer(_HookedReasoner(), )
    rp.services._probe = vllm_probe.Probe(page)
    row = rp.run("c1", "A")
    v = row["attempts"][0]["vllm"]
    assert v["attributable"] and v["prompt_tokens"] == 1000 and v["cached_tokens"] == 400 and v["cached_share"] == 0.4


def test_unreadable_metrics_leave_the_row_intact_and_unattributed(monkeypatch):
    from bench import vllm_probe

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    rp = _replayer(_HookedReasoner())
    rp.services._probe = vllm_probe.Probe(lambda: (_ for _ in ()).throw(OSError("down")))
    row = rp.run("c1", "A")
    assert row["status"] == "ANSWERED" and row["attempts"][0]["vllm"]["attributable"] is False


def test_a_failed_attempt_is_recorded_with_its_error(monkeypatch):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)

    class Failing(_Reasoner):
        def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
            raise RuntimeError(f"Input length exceeds {serving_context()}")
    row = _replayer(Failing()).run("c1", "A")
    assert row["n_failed_attempts"] >= 1 and row["attempts"][0]["error"].startswith("RuntimeError")


def test_guard_stops_when_salted_requests_are_still_served_cached_prefixes():
    leak = lambda tokens, salted=True: {"error": None, "reasoner_seconds": 1.0, "salted": salted, "attempts": [{"vllm": {"attributable": True, "cached_tokens": tokens}}]}
    g = reader_replay.RunGuard()
    g.after(leak(5000)); assert g.stop is None
    g.after(leak(0)); g.after(leak(5000)); assert g.stop is None, "must be consecutive"
    g.after(leak(5000)); assert g.stop and "cache isolation is not working" in g.stop
    g = reader_replay.RunGuard()
    g.after(leak(5000, salted=False)); g.after(leak(5000, salted=False)); assert g.stop is None, "unsalted requests may hit the cache"
    g.after({"error": None, "reasoner_seconds": 1.0, "salted": True, "attempts": [{"vllm": {"attributable": False, "cached_tokens": 9999}}]})
    g.after({"error": None, "reasoner_seconds": 1.0, "salted": True, "attempts": [{"vllm": {"attributable": False, "cached_tokens": 9999}}]})
    assert g.stop is None, "readings that are not ours alone prove nothing"


def test_guard_expects_warm_hits_and_never_counts_image_cache_hits_as_leaks():
    def row(tokens, mm_hits=0, expect=False):
        return {"error": None, "reasoner_seconds": 1.0, "salted": True, "expect_cached": expect,
                "attempts": [{"vllm": {"attributable": True, "cached_tokens": tokens, "mm_hits": mm_hits, "mm_items": 1}}]}
    g = reader_replay.RunGuard()
    for _ in range(4):
        g.after(row(7000, expect=True))                      # same salt sent again: found its prefix, as intended
    assert g.stop is None
    for _ in range(4):
        g.after(row(0, mm_hits=1))                           # the image was found in the processor cache: the salt never claimed to hide that
    assert g.stop is None
    g.after(row(7000)); g.after(row(7000))
    assert g.stop and "cache isolation is not working" in g.stop, "a cold or different-salt request that found a prefix is a leak"


def test_the_cache_test_flags_only_the_warm_send_as_expected_to_hit(monkeypatch, tmp_path):
    from bench import cache_test
    from tests.test_cache_test import _Reasoner as CacheReasoner
    from tests.test_ab_plan_report import _setup

    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    monkeypatch.setattr(reader_replay, "RESULTS", tmp_path)
    monkeypatch.setattr(reader_replay, "reasoner_load", lambda: {"loadavg1": 1.0, "running": 0.0, "waiting": 0.0, "gpu_util": 0.0, "gpu_mem_used_mib": 0.0})
    ctrl, frozen, queries = _setup()
    ctrl.gateway = CacheReasoner()
    rp = Replayer(ctrl, frozen, {c: {"query": q, "gold": []} for c, q in queries.items()})
    cache_test.run_cache_test(rp, ["q1"], "t", "owner")
    import json
    rows = [json.loads(l) for l in (tmp_path / "t" / "replay.jsonl").read_text().splitlines()]
    assert [(r["condition"], r["expect_cached"]) for r in rows] == [("cold", False), ("warm", True), ("split", False)]
