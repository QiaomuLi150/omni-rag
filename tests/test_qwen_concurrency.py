"""The concurrency test tool, with a fake provider: no network, no GPU, no model.  Plus the Stage C grading package when its (git-ignored) data is present."""

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench import qwen_concurrency as qc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/lectures/ocw_6006_s2020/_eval_l15_v2"


def reqs(n=12):
    return [{"id": f"p{i + 1:02d}", "category": "x", "prompt": f"PROMPT {i}", "frames": [f"/f{i}.jpg"],
             "stage_c": {"prompt_tokens": 3000, "completion_tokens": 100, "latency_s": 1.0, "packed_text_tokens": 2900, "packed_image_tokens": 400, "images": 1}} for i in range(n)]


class Fake:
    def __init__(self, delay=0.02, fail=lambda n: False):
        self.http, self.status, self.prompts, self.inflight, self.peak, self.n = 0, {}, [], 0, 0, 0
        self.lock, self.delay, self.fail = threading.Lock(), delay, fail

    def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
        with self.lock:
            self.n += 1
            n = self.n
            self.http += 1
            self.prompts.append(prompt)
            self.inflight += 1
            self.peak = max(self.peak, self.inflight)
        try:
            time.sleep(self.delay)
            if self.fail(n):
                raise RuntimeError("boom")
            return SimpleNamespace(text="ok " * 5, prompt_tokens=3000, completion_tokens=50, finish_reason="stop")
        finally:
            with self.lock:
                self.inflight -= 1


def quiet(gpu):
    return {"util": 5.0, "mem_mib": 50000.0, "temp_c": 40.0, "power_w": 100.0, "others": []}


GPU = {"index": 0, "memory_total_mib": 81920.0, "uuid": "u", "server_pids": [1]}


def test_three_levels_36_requests_each_level_holds_its_concurrency(tmp_path):
    p = Fake()
    rep = qc.run_load(p, reqs(), run_id="t", out=tmp_path, gpu=GPU, probe=quiet, sample_period=0.01)
    assert [l["concurrency"] for l in rep["levels"]] == [1, 2, 4]
    assert p.http == 36 and rep["requests_sent"] == 36 and rep["completed_all_levels"]
    assert [l["peak_inflight_observed"] for l in rep["levels"]] == [1, 2, 4]
    assert all(l["ok"] == 12 and not l["errors"] for l in rep["levels"])
    for f in ("concurrency_report.json", "requests_log.jsonl", "outputs.jsonl", "CONCURRENCY_REPORT.md"):
        assert (tmp_path / f).exists()


def test_every_level_uses_the_same_twelve_inputs_in_a_different_order_with_unique_first_lines():
    p = Fake(delay=0)
    qc.run_load(p, reqs(), run_id="t")
    assert len(set(p.prompts)) == 36                                    # the prefix-cache guard: no two prompts are identical
    bodies = [x.split("\n", 1)[1] for x in p.prompts]
    assert sorted(bodies[:12]) == sorted(bodies[12:24]) == sorted(bodies[24:])
    assert bodies[:12] != bodies[12:24]
    assert all(x.startswith("[load-test t level") for x in p.prompts)


def test_no_nonce_sends_the_prompt_unchanged():
    p = Fake(delay=0)
    qc.run_load(p, reqs(), levels=(1,), run_id="t", nonce=False)
    assert sorted(p.prompts) == sorted(r["prompt"] for r in reqs())


def test_p95_is_never_reported(tmp_path):
    rep = qc.run_load(Fake(delay=0), reqs(), run_id="t", out=tmp_path)
    assert all("not reported" in l["p95"] for l in rep["levels"])
    md = (tmp_path / "CONCURRENCY_REPORT.md").read_text()
    assert "No p95" in md and "NOT production throughput" in md


def test_failures_stop_the_run_and_nothing_escalates():
    p = Fake(delay=0, fail=lambda n: n <= 2)                           # two failures in a row at the first level
    rep = qc.run_load(p, reqs(), run_id="t")
    assert not rep["completed_all_levels"] and rep["stop_reasons"]
    assert len(rep["levels"]) == 1 and p.http < 36
    assert rep["levels"][0]["errors"]


def test_an_error_at_one_level_blocks_the_next_level():
    p = Fake(delay=0, fail=lambda n: n == 5)                           # one isolated error: no stop, but no escalation
    rep = qc.run_load(p, reqs(), run_id="t")
    assert len(rep["levels"]) == 1 and any("previous level had errors" in r for r in rep["stop_reasons"])


def test_another_process_on_the_gpu_aborts():
    def busy(gpu):
        return dict(quiet(gpu), others=[4242])

    p = Fake(delay=0.05)
    rep = qc.run_load(p, reqs(), run_id="t", gpu=GPU, probe=busy, sample_period=0.01)
    assert any("another process" in r for r in rep["stop_reasons"]) and p.http < 36


def test_a_busy_server_queue_aborts_and_gets_are_capped():
    gets = []

    def metrics():
        gets.append(1)
        return {"vllm:num_requests_waiting": 20.0}

    rep = qc.run_load(Fake(delay=0.05), reqs(), run_id="t", gpu=GPU, probe=quiet, metrics_fn=metrics, max_gets=3, sample_period=0.01)
    assert rep["metrics_gets"] <= 3 and len(gets) <= 3 and any("waiting queue" in r for r in rep["stop_reasons"])


def test_stop_file_stops_before_the_next_request(tmp_path):
    (tmp_path / "STOP").write_text("")
    p = Fake(delay=0)
    rep = qc.run_load(p, reqs(), run_id="t", out=tmp_path)
    assert p.http == 0 and any("STOP" in r for r in rep["stop_reasons"])


def test_hard_cap_is_exact_and_thread_safe(monkeypatch):
    from src.gateway.vllm_provider import VLLMProvider

    class Resp:
        status_code = 200
        content = b""

        def json(self):
            return {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    monkeypatch.setattr(VLLMProvider, "_post_with_retry", lambda self, url, payload, rid, timeout=None: Resp())
    prov = qc.counted_provider(10)
    from src.gateway.base import ModelUnavailableError

    done, refused = [], []

    def go():
        try:
            prov.generate("q", None, max_tokens=5)
            done.append(1)
        except ModelUnavailableError:
            refused.append(1)

    ts = [threading.Thread(target=go) for _ in range(40)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(done) == 10 and len(refused) == 30 and prov.http == 10
    other = qc.counted_provider(10)
    with pytest.raises(ModelUnavailableError):
        other._post_with_retry("http://127.0.0.1:8001/v1/embeddings", {}, "r")          # another port is never authorized
    assert other.http == 0


def test_parse_metrics():
    text = ('vllm:num_requests_running{engine="0",model_name="m"} 3.0\nvllm:num_requests_waiting{engine="0"} 1.0\nvllm:prefix_cache_hits_total{engine="0"} 100.0\n'
            'vllm:prefix_cache_queries_total{engine="0"} 400.0\nvllm:kv_cache_usage_perc{engine="0"} 0.12\nvllm:other 5\n')
    m = qc.parse_metrics(text)
    assert m["vllm:num_requests_running"] == 3.0 and m["vllm:prefix_cache_queries_total"] == 400.0 and len(m) == 5


def test_run_needs_the_exact_authorization(tmp_path, monkeypatch, capsys):
    (tmp_path / "requests.json").write_text(json.dumps({"replay_identical_to_stage_c": True, "requests": reqs()}))
    monkeypatch.setattr(qc, "preflight", lambda *a, **k: {"ok": True, "gpu": {"index": 0, "memory_total_mib": 81920.0, "found": True}})
    ph = qc.plan_hash(tmp_path / "requests.json", qc.LEVELS, 12, True)
    p = Fake(delay=0)
    for args in ([], ["--authorized-by", "o"], ["--authorized-by", "o", "--max-requests", "36", "--plan-hash", "wrong"], ["--authorized-by", "o", "--max-requests", "12", "--plan-hash", ph]):
        assert qc.main(["run", "--out", str(tmp_path)] + args, provider=p) == 2
    assert p.http == 0
    monkeypatch.setattr(qc, "run_load", lambda *a, **k: {"completed_all_levels": True, "levels": [], "stop_reasons": [], "http_posts": 36, "http_status_counts": {}, "metrics_gets": 0, "requests_sent": 36, "wall_s": 1,
                                                          "caveats": []})
    (tmp_path / "requests_log.jsonl").write_text("")
    (tmp_path / "outputs.jsonl").write_text("")
    assert qc.main(["run", "--out", str(tmp_path), "--authorized-by", "o", "--max-requests", "36", "--plan-hash", ph], provider=p) == 0


def test_preflight_refuses_a_busy_or_shared_gpu():
    gpu = {"found": True, "index": 0, "uuid": "u", "memory_total_mib": 81920.0, "server_pids": [1], "other_processes": []}
    assert qc.preflight(gpu, probe=lambda g: {"util": 0.0, "mem_mib": 5e4}, n=1)["ok"]
    assert not qc.preflight(gpu, probe=lambda g: {"util": 80.0, "mem_mib": 5e4}, n=1)["ok"]
    assert not qc.preflight(gpu, probe=lambda g: {"util": 0.0, "mem_mib": 8e4}, n=1)["ok"]
    assert not qc.preflight(dict(gpu, other_processes=[{"pid": 9}]), probe=lambda g: {"util": 0.0, "mem_mib": 5e4}, n=1)["ok"]
    assert not qc.preflight({"found": False, "reason": "no"}, n=1)["ok"]


@pytest.mark.skipif(not (DATA / "stage_c/mit_demo_report.json").exists(), reason="the Stage C data is git-ignored and local")
def test_stage_c_replay_is_identical_and_the_package_is_blank(tmp_path):
    from research.experiments import build_l15_v2_grading_package as gp

    info = gp.build(ROOT / "bench/lecture_eval_l15_v2_candidate.json", DATA / "question_vectors.npz", DATA / "stage_c/mit_demo_report.json", tmp_path / "pkg")
    assert info["replay_identical"] and info["questions"] == 12 and info["mixed"] == ["p01", "p03", "p06"]
    t = json.loads((tmp_path / "pkg/grading_template.json").read_text())
    assert len(t["questions"]) == 12 and t["reviewer"] is None
    for q in t["questions"]:
        assert q["A_factual_correctness"] is None and q["C_overall_grounding"] is None
        assert all(v is None for v in list(q["B_citation_validity"].values()) + list(q["C_evidence_support"].values()))
    md = (tmp_path / "pkg/GRADING_PACKAGE.md").read_text()
    assert md.count("**(A) Factual correctness:** ______") == 12 and "MIXED" in md


def _image(tmp_path):
    import cv2
    import numpy as np

    p = tmp_path / "f.jpg"
    cv2.imwrite(str(p), np.full((32, 32, 3), 128, dtype=np.uint8))
    return str(p)


def test_an_http_500_on_an_image_request_is_not_resent_by_the_test_provider_but_still_is_by_the_default(monkeypatch, tmp_path):
    from src.gateway.base import ModelUnavailableError
    from src.gateway.vllm_provider import VLLMProvider

    class R500:
        status_code = 500
        text = "cache drift"
        content = b"cache drift"

    seen = []
    monkeypatch.setattr(VLLMProvider, "_post_with_retry", lambda self, url, payload, rid, timeout=None: seen.append(url) or R500())
    img = _image(tmp_path)
    prov = qc.counted_provider(36)
    with pytest.raises(ModelUnavailableError, match="HTTP 500"):
        prov.generate("q", [img], max_tokens=5)
    assert prov.http == 1 and prov.status == {500: 1} and len(seen) == 1            # exactly one POST for the logical request
    seen.clear()
    with pytest.raises(ModelUnavailableError):
        VLLMProvider().generate("q", [img], max_tokens=5)                             # unchanged default for other callers: one resend
    assert len(seen) == 2


def test_the_cap_counts_failed_posts_and_nothing_is_retried(monkeypatch):
    from src.gateway.base import ModelUnavailableError
    from src.gateway.vllm_provider import VLLMProvider

    calls = []

    def boom(self, url, payload, rid, timeout=None):
        calls.append(1)
        raise ModelUnavailableError("Connection failed")

    monkeypatch.setattr(VLLMProvider, "_post_with_retry", boom)
    prov = qc.counted_provider(3)
    for _ in range(5):
        with pytest.raises(ModelUnavailableError):
            prov.generate("q", None, max_tokens=5)
    assert prov.http == 3 and len(calls) == 3                                         # failures used the cap; the 4th and 5th never left the process; no retry


def test_the_report_states_whether_there_was_one_post_per_request():
    p = Fake(delay=0)
    assert qc.run_load(p, reqs(), run_id="t")["one_post_per_request"] is True
    q = Fake(delay=0)
    q.http = 5                                                                        # a hidden resend would show as more POSTs than requests
    assert qc.run_load(q, reqs(), levels=(1,), run_id="t")["one_post_per_request"] is False


def test_the_plan_hash_binds_the_no_resend_rule(tmp_path):
    (tmp_path / "requests.json").write_text(json.dumps({"replay_identical_to_stage_c": True, "requests": reqs()}))
    h = qc.plan_hash(tmp_path / "requests.json", qc.LEVELS, 12, True)
    src = Path(qc.__file__).read_text()
    assert '"posts_per_request": 1, "resend_on_500": False' in src and len(h) == 16


def test_metrics_are_probed_once_and_dropped_when_unsupported(tmp_path, monkeypatch):
    (tmp_path / "requests.json").write_text(json.dumps({"replay_identical_to_stage_c": True, "requests": reqs()}))
    monkeypatch.setattr(qc, "preflight", lambda *a, **k: {"ok": True, "gpu": {"index": 0, "memory_total_mib": 81920.0, "found": True}})
    monkeypatch.setattr(qc, "fetch_metrics", lambda timeout=2.0: None)
    seen = {}

    def fake_run(provider, reqs_, levels, per_level, nonce, **k):
        seen.update(k)
        return {"completed_all_levels": True, "levels": [], "stop_reasons": [], "http_posts": 36, "http_status_counts": {}, "metrics_gets": 0, "requests_sent": 36, "wall_s": 1, "caveats": []}

    monkeypatch.setattr(qc, "run_load", fake_run)
    (tmp_path / "requests_log.jsonl").write_text("")
    (tmp_path / "outputs.jsonl").write_text("")
    ph = qc.plan_hash(tmp_path / "requests.json", qc.LEVELS, 12, True)
    assert qc.main(["run", "--out", str(tmp_path), "--authorized-by", "o", "--max-requests", "36", "--max-metrics-gets", "150", "--plan-hash", ph], provider=Fake()) == 0
    rep = json.loads((tmp_path / "concurrency_report.json").read_text())
    assert seen["metrics_fn"] is None and rep["metrics_gets"] == 1 and "not supported" in rep["metrics_endpoint"]
    assert (tmp_path / "FROZEN.sha256").exists() and not (tmp_path / "concurrency_report.json").stat().st_mode & 0o222


def test_preflight_refuses_a_hot_gpu():
    gpu = {"found": True, "index": 0, "uuid": "u", "memory_total_mib": 81920.0, "server_pids": [1], "other_processes": []}
    assert not qc.preflight(gpu, probe=lambda g: {"util": 0.0, "mem_mib": 5e4, "temp_c": 90.0}, n=1)["ok"]
    assert qc.preflight(gpu, probe=lambda g: {"util": 0.0, "mem_mib": 5e4, "temp_c": 40.0}, n=1)["ok"]
