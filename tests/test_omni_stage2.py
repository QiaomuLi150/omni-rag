"""M2-B Stage 2 harness: failure classification, run order, metric known examples per dataset type, aggregation, zero-cap services, and the no-upstream rehearsal. CPU only."""

import json

import pytest

from bench import dev_bench as db
from bench import omni_pilot as pl
from bench import omni_smoke as sm
from bench import omni_stage2 as s2

pytestmark = pytest.mark.skipif(not (db.BENCH_DIR / "dev_cases.jsonl").is_file(), reason="DEV-UNIFIED-v2 not present")


def case(ds, rel, gt=None):
    return {"dataset_name": ds, "relevant_corpus_ids": rel, "ground_truth": gt if gt is not None else {r: 1 for r in rel}, "case_id": "x"}


def cand(i, fs=None, rr=None):
    return {"candidate_id": i, "first_stage_rank": fs, "rrf_rank": fs, "first_stage_ranks": {"dense": fs}, "first_stage_scores": {}, "reranker_rank": rr, "reranker_score": None}


def rec(cands, ok=True, selected=None, error=None):
    return {"ok": ok, "candidates": cands, "selected_ids": selected if selected is not None else [c["candidate_id"] for c in cands[:5]], "error": error}


EMB_OK = [{"role": "embed", "result": {"dimension": 2048, "any_zero_or_nan": False}}]


# ------------------------------------------------------------------------------------------------- failure classification
def test_each_failure_category_is_distinguished():
    c = case("NFCorpus", ["NFCorpus:MED-1"])
    hit = s2.classify(c, rec([cand("MED-9"), cand("MED-1")]), EMB_OK)
    assert hit["result"] == "hit@5" and hit["category"] is None
    assert s2.classify(c, rec([], ok=False, error={"error_code": "DEPENDENCY_UNAVAILABLE"}), [])["category"] == 6
    masked = s2.classify(c, rec([]), [{"role": "embed", "error": "ModelUnavailableError: down"}])
    assert masked["category"] == 6 and "reported as an empty retrieval" in masked["label"]
    assert s2.classify(c, rec([cand("MED-9")]), [{"role": "embed", "result": {"dimension": 2048, "any_zero_or_nan": True}}])["category"] == 2
    assert s2.classify(c, rec([cand("MED-9")]), [{"role": "embed", "result": {"dimension": 1024, "any_zero_or_nan": False}}])["category"] == 2
    assert s2.classify(c, rec([cand("MED-9"), cand("MED-8")]), EMB_OK)["category"] == 3, "namespace consistent, gold not among the candidates: first-stage miss"
    assert s2.classify(c, rec([cand("doc_abc"), cand("doc_def")]), EMB_OK)["category"] == 1, "candidate ids of a different shape: a mapping problem"
    loss = s2.classify(c, rec([cand(f"MED-{i}", fs=i + 1, rr=i + 1) for i in range(2, 8)] + [cand("MED-1", fs=1, rr=7)]), EMB_OK)
    assert loss["category"] == 4 and loss["evidence"][0]["first_stage_rank"] == 1 and loss["evidence"][0]["reranker_rank"] == 7, "gold was first-stage rank 1 and lost in reranking"
    weak = s2.classify(c, rec([cand(f"MED-{i}", fs=i + 1, rr=i + 1) for i in range(2, 8)] + [cand("MED-1", fs=13, rr=7)]), EMB_OK)
    assert weak["category"] == 3 and "first-stage retrieval weak" in weak["label"], "gold only at first-stage rank 13: the first stage, not the reranker, is at fault"
    ev_err = s2.classify(case("COCO", ["COCO:img_1.jpg"]), rec([cand("coco-img-1-jpg")]), EMB_OK)
    assert ev_err["category"] == 5 or ev_err["category"] == 1


def test_a_lenient_match_the_metric_missed_is_a_scoring_error():
    c = case("COCO", ["COCO:Img_1.jpg"])
    r = rec([cand("COCO:IMG_1.JPG"), cand("COCO:other.jpg")])
    out = s2.classify(c, r, EMB_OK)
    assert out["category"] == 5 and "lenient" in out["evidence"]


def test_run_order_is_one_per_dataset_first_then_the_rest():
    cases = s2.stage2_cases()
    order = s2.run_order(cases)
    first = [cases[i][0].id for i in order[:6]]
    assert first == list(s2.STAGE2_ROWS) and sorted(order) == list(range(32)) and len(set(order)) == 32


# ------------------------------------------------------------------------------------------------- metric checks on small known examples, one per dataset type
@pytest.mark.parametrize("ds, rel, gt, ranked, hit1, hit5, mrr, ndcg, recall", [
    # BEIR graded: 3 relevant (grades 2,1,1); ranked: grade-1 doc, an unjudged doc, the grade-2 doc
    ("NFCorpus", ["NFCorpus:A", "NFCorpus:B", "NFCorpus:C"], {"A": 2, "B": 1, "C": 1}, ["B", "X", "A"], 1.0, 1.0, 1.0, None, 2 / 3),
    # single binary relevant at rank 2
    ("SciFact", ["SciFact:7"], {"7": 1}, ["3", "7"], 0.0, 1.0, 0.5, 1 / 1.5849625007211563, 1.0),
    # two relevant, found at rank 1 and 3
    ("FiQA", ["FiQA:1", "FiQA:2"], {"1": 1, "2": 1}, ["1", "9", "2"], 1.0, 1.0, 1.0, (1 + 0.5) / (1 + 1 / 1.5849625007211563), 1.0),
    # prefixed ids and a miss
    ("COCO", ["COCO:img.jpg"], {"COCO:img.jpg": 1}, ["COCO:other.jpg", "COCO:img.jpg"], 0.0, 1.0, 0.5, None, 1.0),
    # ViDoRe: candidate ids carry a vidore_ prefix; graded 2 and 1
    ("ViDoRe", ["ViDoRe:10", "ViDoRe:346"], {"10": 2, "346": 1}, ["vidore_346", "vidore_10"], 1.0, 1.0, 1.0, None, 1.0),
    # MSR-VTT: segment ids collapse to their video; a repeated video counts once
    ("MSR-VTT", ["MSR-VTT:video7"], {"MSR-VTT:video7": 1}, ["video3_seg_0", "video7_seg_2", "video7_seg_3"], 0.0, 1.0, 0.5, 1 / 1.5849625007211563, 1.0),
])
def test_retrieval_metrics_on_known_examples(ds, rel, gt, ranked, hit1, hit5, mrr, ndcg, recall):
    m = sm.retrieval_scores(case(ds, rel, gt), ranked)
    assert (m["hit@1"], m["hit@5"], m["mrr@10"]) == (hit1, hit5, pytest.approx(mrr)) and m["recall@10"] == pytest.approx(recall)
    if ndcg is not None:
        assert m["ndcg@10_graded"] == pytest.approx(ndcg)
    assert m["hit@10"] >= m["hit@5"] >= m["hit@1"] and m["hit@20"] >= m["hit@10"]


def test_graded_ndcg_hand_computed_for_the_nfcorpus_example():
    import math

    m = sm.retrieval_scores(case("NFCorpus", ["NFCorpus:A", "NFCorpus:B", "NFCorpus:C"], {"A": 2, "B": 1, "C": 1}), ["B", "X", "A"])
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    ideal = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert m["ndcg@10_graded"] == pytest.approx(dcg / ideal)


def test_gold_trace_and_first_stage_order_scores():
    c = case("SciFact", ["SciFact:7"], {"7": 1})
    cands = [cand("3", fs=2, rr=1), cand("7", fs=1, rr=2)]
    g = s2.gold_trace(c, cands, ["3"])
    assert g == [{"candidate_id": "7", "final_position_in_ledger": 2, "first_stage_rank": 1, "rrf_rank": 1, "first_stage_ranks": {"dense": 1}, "first_stage_scores": {}, "reranker_rank": 2, "reranker_score": None, "selected": False}]
    assert s2.first_stage_scores(c, cands)["hit@1"] == 1.0 and sm.retrieval_scores(c, ["3", "7"])["hit@1"] == 0.0, "reranking moved the gold from 1 to 2"


# ------------------------------------------------------------------------------------------------- the stack
def test_preflight_passes_on_the_real_dev_files_and_the_caps_are_the_authorised_numbers():
    pre = s2.preflight()
    assert pre["ok"], [c for c in pre["checks"] if not c["ok"]][:3]
    assert s2.CAPS2 == {"embedding": 48, "reranker": 80, "qdrant": 120, "reasoner": 0, "minicpmo": 0} and pre["n_cases"] == 32
    assert any("built from corpus_manifest" in c["check"] for c in pre["checks"])


def test_zero_cap_services_have_no_upstream_and_a_contact_is_a_breach():
    px = pl.make_proxies(live=True, caps=s2.CAPS2)
    assert px["reasoner"].upstream is None and px["minicpmo"].upstream is None and px["embedding"].upstream == ("127.0.0.1", 8001) and px["qdrant"].read_only
    import requests

    p = px["reasoner"].start()
    try:
        r = requests.post(f"http://127.0.0.1:{p.port}/v1/chat/completions", json={})
        assert r.status_code == 503 and p.breach.is_set() and p.total_attempts() == 0
    finally:
        p.stop()


def test_summarize_reports_dataset_level_metrics_failures_and_latency():
    def tr(ds, hit, lat):
        c = case(ds, [f"{ds}:1"])
        return {"dataset": ds, "ok": True, "timings_ms": {"client_total": lat}, "scoring": {"retrieval": sm.retrieval_scores(c, ["1"] if hit else ["2"])}, "first_stage_order_scores": sm.retrieval_scores(c, ["2"]),
                "classification": {"result": "hit@5" if hit else "failure", "category": None if hit else 3}, "gold_judged_relevant_count": 1}

    s = s2.summarize([tr("NFCorpus", True, 100), tr("NFCorpus", False, 300), tr("COCO", True, 50)])
    assert s["NFCorpus"]["n"] == 2 and s["NFCorpus"]["metrics_mean"]["hit@5"] == 0.5 and s["NFCorpus"]["results"] == {"hit@5": 1, "failure/3": 1}
    assert s["NFCorpus"]["latency_ms"]["max"] == 300 and s["COCO"]["metrics_mean"]["mrr@10"] == 1.0


def test_rehearsal_runs_the_32_cases_with_the_recorder_and_no_upstream(tmp_path):
    rc = s2.run(tmp_path, live=False, authorized_by="rehearsal")
    t = json.loads((tmp_path / "stage2_traces.json").read_text())
    assert rc == 0 and len(t["traces"]) == 32 and all(v == 0 for v in t["totals_used"].values()) and t["caps"] == s2.CAPS2
    assert t["app_log_media_outside_roots"] == 0 and t["recorder_dir_mode"] == "0o700" and all((tmp_path / "recorder" / f.name).stat().st_mode & 0o777 == 0o600 for f in (tmp_path / "recorder").iterdir())
    assert all(x["recorder"]["found"] for x in t["traces"]) and t["run_order"][:6] != t["run_order"][6:12]
    masked = [x for x in t["traces"] if not x["ok"] and x["classification"]["category"] == 6 and (x["error"] or {}).get("error_code") == "BACKEND_REPORTED_FAILURE"]
    assert masked, "visual scopes used to answer 200 / abstained when the embedding call fails; since M2-C the omni layer reports the observed unrecovered embedding failure as a failure (502)"
    assert any("UPSTREAM_EMBEDDING_FAILED_MASKED" in json.dumps(x["error"], default=str) for x in masked)
    assert (tmp_path / "projection_after_round1.json").is_file()
