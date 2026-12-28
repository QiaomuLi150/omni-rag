"""M3-C: the ranking-policy evaluator on small hand-made traces: policies use only recorded scores, McNemar, the pre-registered decision rule."""

import json

from research.experiments import omni_m3c as m3c


def trace(case_id="vidore_1", gold=("ViDoRe:2",), p1=("vidore_1", "vidore_2", "vidore_3", "vidore_4", "vidore_5", "vidore_6"), p2=("vidore_2", "vidore_1", "vidore_3", "vidore_4", "vidore_5"), served=None):
    served = list(served or list(p2) + [i for i in p1 if i not in p2])
    return {"case_id": case_id, "ok": True, "language": "english", "gold_ids": list(gold), "query": "q", "timings_ms": {"client_total": 10.0, "backend": {"reranking_ms": 5.0}},
            "candidates": [{"candidate_id": i, "reranker_rank": k + 1} for k, i in enumerate(served)],
            "rerank_passes": [{"output_order": [{"id": i, "score": 0.9 - 0.1 * k} for k, i in enumerate(p1)]}, {"output_order": [{"id": i, "score": 0.9 - 0.1 * k} for k, i in enumerate(p2)]}]}


def test_policies_reorder_only_what_was_scored_and_never_invent_an_image_score():
    t = trace()
    assert m3c.policy_order("baseline", t) == (["vidore_2", "vidore_1", "vidore_3", "vidore_4", "vidore_5", "vidore_6"], "vidore_2")
    assert m3c.policy_order("text_first", t)[0][:3] == ["vidore_1", "vidore_2", "vidore_3"] and m3c.policy_order("text_first", t)[1] == "vidore_1"
    order, img = m3c.policy_order("fusion_leaders", t)
    assert set(order[:5]) == {"vidore_1", "vidore_2", "vidore_3", "vidore_4", "vidore_5"} and order[5] == "vidore_6", "only the five image-scored candidates are reordered; the rest keep the text order"
    assert img == order[0] and img == "vidore_1", "a tie between the two passes goes to the text pass"
    assert m3c.policy_order("text_pass_only", t) == m3c.policy_order("text_first", t)
    one_pass = {**t, "rerank_passes": t["rerank_passes"][:1]}
    assert m3c.policy_order("text_first", one_pass) == m3c.policy_order("baseline", one_pass), "without two passes every policy is the served order"


def test_metrics_and_mcnemar():
    m = m3c.metrics(["vidore_9", "vidore_2", "vidore_3"], {"2"})
    assert m == {"hit@1": 0.0, "hit@5": 1.0, "mrr@10": 0.5, "gold_in_top5": 1.0}
    assert m3c.mcnemar(0, 0) == 1.0 and m3c.mcnemar(5, 0) == 0.0625 and abs(m3c.mcnemar(10, 2) - 0.0386) < 0.001 and m3c.mcnemar(3, 3) == 1.0


def test_the_rule_adopts_the_cheaper_policy_only_when_it_is_not_worse_and_keeps_known_cases(tmp_path):
    import json

    good = [trace(f"vidore_{i}", gold=("ViDoRe:3",)) for i in range(8)] + [trace("vidore_117", gold=("ViDoRe:1",)), trace("vidore_124", gold=("ViDoRe:1",))]          # 2 wins for the text pass, 8 unchanged
    # vidore_117 and vidore_124 are the known cases: the text pass puts the judged page first in both
    run = {"traces": good, "totals_used": {}, "caps": {}, "calls_by_method": {}, "refused": {}, "stop_reasons": [], "wall_s": 0, "n_requests": len(good), "gpu_watch": {}, "app_log": {}}
    (tmp_path / "m3c_traces.json").write_text(json.dumps(run))
    r = m3c.analyze(tmp_path, [])
    d = r["decision_rule"]["per_policy"]
    assert r["structure"]["pass2_candidates_equal_pass1_top5"] == "10/10"
    assert d["text_pass_only"]["adopt"] is True and d["text_first"]["adopt"] is False, "text_first costs the same as the baseline: a non-significant gain does not adopt it"
    assert r["decision_rule"]["retain_baseline"] is False


def test_the_omni_app_can_inherit_the_live_gateways_settings_but_never_its_endpoints_or_paths(tmp_path, monkeypatch):
    for k in ("MMR_RERANK_IMAGES", "MMR_ROUTE_PROBE_REUSE"):                                  # other API tests load runtime.env into os.environ
        monkeypatch.delenv(k, raising=False)
    from bench import omni_pilot as pl

    prod = pl.production_settings()
    assert prod.get("MMR_RERANK_IMAGES") == "none" and prod.get("MMR_ROUTE_PROBE_REUSE") == "1", "the live runtime.env turns the image pass off"
    assert not [k for k in prod if "MEDIA_ROOTS" in k or k.endswith("_URL")]
    plain = pl.app_env("k", [tmp_path], tmp_path, production_parity=False)
    default = pl.app_env("k", [tmp_path], tmp_path)
    par = pl.app_env("k", [tmp_path], tmp_path, production_parity=True)
    assert default["MMR_RERANK_IMAGES"] == "none", "production parity is the default (M4)"
    assert plain.get("MMR_RERANK_IMAGES") != "none" and json.loads(plain["MMR_OMNI_CONFIG_RECORD"])["production_parity"] is False, "code defaults are an explicit, recorded choice"
    assert par["MMR_RERANK_IMAGES"] == "none" and par["MMR_MEDIA_ROOTS"] == str(tmp_path) and par["MMR_OUTBOUND_ALLOW_PORTS"] == plain["MMR_OUTBOUND_ALLOW_PORTS"], "parity never widens the media roots or the outbound guard"
