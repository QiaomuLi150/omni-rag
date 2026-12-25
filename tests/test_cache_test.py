"""bench.cache_test: three sends per question under chosen salts, and the summary; a fake reasoner, nothing leaves the process."""

from types import SimpleNamespace

import pytest

from bench import cache_test, payload_fingerprint as pf, reader_replay, vllm_probe
from bench.reader_replay import Replayer
from tests.test_ab_plan_report import _setup  # noqa: F401  (same fixture builder)


class _Prov:
    generation_model = "m"

    def __init__(self):
        self.sent = []

    def _post_with_retry(self, url, payload, request_id, timeout=None):
        self.sent.append(payload)
        return SimpleNamespace(status_code=200)


class _Reasoner:
    def __init__(self):
        self.provider = _Prov()

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        token = prompt.split("Allowed citation tokens: ", 1)[1].split(".", 1)[0].split(",")[0].strip()
        self.provider._post_with_retry("http://x/v1/chat/completions", pf.rebuild_payload("m", prompt, media, max_tokens, temperature), "r")
        return SimpleNamespace(text=f"answer {token}", prompt_tokens=900, completion_tokens=5, finish_reason="stop")


def test_the_three_sends_use_the_salts_that_define_cold_warm_and_split(monkeypatch, tmp_path):
    monkeypatch.delenv("MMR_RELEVANCE_FLOOR", raising=False)
    monkeypatch.setattr(reader_replay, "RESULTS", tmp_path)
    monkeypatch.setattr(reader_replay, "reasoner_load", lambda: {"loadavg1": 1.0, "running": 0.0, "waiting": 0.0, "gpu_util": 0.0, "gpu_mem_used_mib": 0.0})
    ctrl, frozen, queries = _setup()
    reasoner = _Reasoner()
    ctrl.gateway = reasoner
    rp = Replayer(ctrl, frozen, {c: {"query": q, "gold": []} for c, q in queries.items()})
    m = cache_test.run_cache_test(rp, ["q1", "q2"], "t", "owner")
    assert m["sent"] == m["planned"] == 6 and m["stopped"] is None
    salts = [p["cache_salt"] for p in reasoner.provider.sent]
    assert salts[0] == salts[1] != salts[2], "cold and warm share a salt, split has its own"
    assert salts[3] == salts[4] != salts[5] and salts[0] != salts[3], "each question has its own salts"
    assert len({pf.fingerprint(p)["payload"] for p in reasoner.provider.sent[:3]}) == 1, "the three requests are the same body apart from the salt"


def _rows(n=8, cold_mm_hit=0, attributable=True, leak=0, split_s=1.9):
    def row(case, cond, secs, cached, mm_hit, answer="a"):
        return {"case_id": case, "condition": cond, "reasoner_seconds": secs, "answer": answer, "final_payload_sha256": "p",
                "attempts": [{"vllm": {"attributable": attributable, "cached_share": cached, "cached_tokens": int(cached * 1000), "prefill_s": secs / 2, "mm_hits": mm_hit, "mm_items": 1}}]}
    rows = []
    for i in range(n):
        c = f"q{i}"
        rows += [row(c, "cold", 2.0, 0.0, cold_mm_hit), row(c, "warm", 1.0, 0.97, 1), row(c, "split", split_s, leak / 1000, 1, answer="a" if i else "other")]
    return rows


def test_summary_reads_the_prefix_and_image_effects_and_says_what_it_can_conclude():
    s = cache_test.summarize(_rows())
    assert s["prefix_cache_effect_split_minus_warm"] == {"median_s": 0.9, "first_slower": 8, "of": 8}
    assert s["image_cache_effect_cold_minus_split"]["median_s"] == pytest.approx(0.1) and s["image_effect_separable_questions"] == 8
    assert s["per_condition"]["warm"]["median_cached_share"] == 0.97 and s["per_condition"]["cold"]["image_items_found_in_cache"] == [0, 8]
    assert s["per_condition"]["cold"]["attributable"] == "8/8"
    assert s["answers_identical"] == {"cold_vs_warm": 8, "cold_vs_split": 7, "warm_vs_split": 7, "of": 8} and s["same_final_payload"] == 8
    v = s["verdicts"]
    assert v["salt_isolates_requests"] == "yes" and v["prefix_cache_effect"].startswith("observed")
    assert v["image_cache_effect"] == "not clearly observed", "0.1 s is not an effect of the size this test can see"


def test_no_statement_is_made_when_readings_are_not_ours_alone():
    s = cache_test.summarize(_rows(attributable=False))
    assert s["per_condition"]["warm"]["attributable"] == "0/8" and s["per_condition"]["warm"]["median_cached_share"] is None
    assert s["verdicts"]["all"].startswith("undetermined") and s["prefix_cache_effect_split_minus_warm"] is None
    partial = _rows()
    for r in partial[:9]:                         # three questions lose their readings: 5 of 8 left, below the minimum
        r["attempts"][0]["vllm"]["attributable"] = False
    assert cache_test.summarize(partial)["verdicts"]["all"].startswith("undetermined")


def test_a_salt_that_does_not_isolate_is_reported_as_such():
    s = cache_test.summarize(_rows(leak=800))
    assert s["verdicts"]["salt_isolates_requests"].startswith("no: salted requests found cached prefixes")


def test_the_image_contrast_needs_questions_whose_first_send_missed_the_image_cache():
    s = cache_test.summarize(_rows(cold_mm_hit=1))
    assert s["image_effect_separable_questions"] == 0 and s["image_cache_effect_cold_minus_split"] is None
    assert s["verdicts"]["image_cache_effect"].startswith("undetermined")


def test_a_guard_stop_ends_the_test(monkeypatch, tmp_path):
    monkeypatch.setattr(reader_replay, "RESULTS", tmp_path)
    monkeypatch.setattr(reader_replay, "reasoner_load", lambda: {"loadavg1": 1.0, "running": 0.0, "waiting": 9.0, "gpu_util": 0.0, "gpu_mem_used_mib": 0.0})
    ctrl, frozen, queries = _setup()
    rp = Replayer(ctrl, frozen, {c: {"query": q, "gold": []} for c, q in queries.items()})
    assert cache_test.run_cache_test(rp, ["q1"], "t", "owner")["sent"] == 0
