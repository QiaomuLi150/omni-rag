"""M6 frozen benchmark manifest: which cases, which gold, which corpora, which configuration - decided BEFORE any model output is looked at.

    python -m research.experiments.omni_m6_manifest build      # writes docs/sdd/omni/m6/manifest.json + MANIFEST.sha256 (deterministic: same inputs -> same bytes)
    python -m research.experiments.omni_m6_manifest check     # recomputes the selection from the sources and the hash of the file; non-zero exit on any drift
    python -m research.experiments.omni_m6_manifest show      # a compact table

Nothing here calls a model or a service, and nothing reads a reserved FINAL dataset (the DEV-UNIFIED-v2 reservation manifest lists no case and no source; the selection draws only from ``dev_cases.jsonl`` and the
lecture question set that the owner already approved).  The selection is a pure function of (the DEV case file, the exposure ledger, the rights records, the fixed seed): cases are ordered by
``sha256(seed : stratum : case id)`` and the first ``n`` that pass the stated filters are taken, so nobody (including the author) chooses a case for being easy or hard.

Strata (kept apart everywhere):
  regression_exposed   cases that earlier Omni milestones already ran (pilot, M2-D, M4 smoke, L15 v2): re-run unchanged to see whether the integrated system still handles what it handled before
  validation_new       DEV cases that no Omni artifact on this machine mentions (the exposure ledger below); the only cases that say anything about the system as it is now
  negative             cases built FROM the validation cases by changing what is searchable (cross-corpus, leave-gold-out): the right answer is a refusal or a qualified statement
Label kinds (never merged into one score): answer_labeled (a gold answer or reference answer), retrieval_only (gold relevant corpus ids, no answer), functional_only (no gold; checks that the path runs),
abstention_control (the right behaviour is to say the evidence does not contain it).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
RAG = ROOT.parent
BENCH = RAG / "benchmarks" / "dev_unified_v2"
OUT = ROOT / "docs" / "sdd" / "omni" / "m6"
LECTURE_ROOT = ROOT / "data" / "lectures" / "ocw_6006_s2020"
SEED = "M6-2026-11-04"
SCHEMA = "omni.m6_manifest/v1"

# -- selection plan: (stratum, dataset, label kind, how many, extra filter name) -----------------------------------------------------------------------------------------------------------------
PLAN_VALIDATION = [("FinQA", "answer_labeled", 2), ("TAT-QA", "answer_labeled", 2), ("SciFact", "retrieval_only", 1), ("DocVQA", "answer_labeled", 1), ("ChartQA", "answer_labeled", 1), ("Clotho", "answer_labeled", 4)]
REGRESSION_NON_LECTURE = ["finqa_43f5345704c50af25ff89108b50e63607a6670f5", "docvqa_1509"]            # the pilot's TXT-QA-FIN and IMG-QA-DOC cases
REGRESSION_M2D = [("NFCorpus", "retrieval_only"), ("FiQA", "retrieval_only")]                           # first M2-D selection of each dataset in stable order
LECTURE_CASES = ["p02", "p04", "p09", "p10", "p12"]                                                      # L15 v2 (owner-approved, frozen set); plus the M4 smoke question below
M4_QUESTION = ("In the lecture, how does the simple tweak make the Fibonacci algorithm efficient: what happens once the first of two identical sub-problems has been computed?")
POOL_DISTRACTORS = {"text_fin": 24, "text_retr": 24, "docimg": 8, "audio": 10}                          # distractors added to the gold items of a pool, by stable order
CONFIG = {
    "code_tag": "omni-m5e-ab",
    "runner": "src.omni.multichannel.MultiChannelRunner",
    "multi_config": {"quotas": {"document": 6, "lecture": 3, "av": 3}, "max_selected": 4, "max_per_channel": {"document": 3, "lecture": 1, "av": 1}, "per_channel_min": 1, "doc_block_chars": 2400,
                     "max_reader_calls": 2, "final_max_tokens": 420, "support_gate": False, "observation_guided_retrieval": True, "max_component_recordings": 3, "transcript_fallback": True},
    "channels": {"document": "src.omni.channels.DocumentChannel over research.experiments.omni_m6_eval.LocalDocBackend (isolated, on-disk vectors; no reranker; no shared Qdrant)",
                 "av": "src.omni.av_channel.AVChannel over an isolated local AVIndex (CLAP audio space on the CPU, Qwen3-VL-Embedding joint space)",
                 "lecture": "src.omni.channels.LectureChannel over the lecture StagingIndex (saved vectors; approved audio-video windows only)"},
    "models": {"embedding": "Qwen/Qwen3-VL-Embedding-2B via :8001", "reader": "Qwen/Qwen3-VL-8B-Instruct via :8003 (temperature 0)", "observer": "MiniCPM-o 4.5 via :8004 (temperature 0, server beam default)", "audio_embedding": "laion/clap-htsat-unfused (CPU)"},
    "reranker": "none (the isolated document backend has no reranker; the live backend's reranker is not part of this baseline)",
    "arms": ["normal", "oracle", "closed_book", "leave_one_modality_out"],
    "answer_scoring": "NOT automatic: stages 5-8 of the funnel that need meaning are judged by a person from the raw answers; number matching, lexical overlap and valid citation ids are recorded as hints only",
    "not_used": ["reserved FINAL data", "MSR-VTT (no per-video rights record)", "live :8000-:8004 as retrieval backends", "shared Qdrant", "omni_patch.diff", "fine-tuning", "repeated sampling"],
}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def h(*parts: str) -> str:
    return hashlib.sha256(":".join(parts).encode()).hexdigest()


def load_dev() -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(BENCH / "dev_cases.jsonl")]


def load_corpus() -> Dict[str, Dict[str, Any]]:
    return {c["corpus_id"]: c for c in json.load(open(BENCH / "corpus_manifest.json"))}


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


ID_RX = re.compile(r"(?:fiqa|nfcorpus|scifact|finqa|tat-qa|docvqa|chartqa|clotho|vidore|coco|msr-vtt|common_voice)_[A-Za-z0-9_.:\-]+")


def exposure_ledger(dev_ids: set) -> Dict[str, Dict[str, Any]]:
    """case id -> {"omni": files under docs/sdd (the Omni and lecture milestone artifacts that mention it), "benchmark_runs": number of earlier full-DEV-benchmark result files that contain it}.
    EVERY DEV case appears in the earlier live-system benchmark runs (bench/results/*/cases.jsonl: the releases v0.0-v0.4.5 were run and tuned against DEV), so DEV is exposed as a whole; that is declared, not hidden.
    "validation_new" therefore means: never run, selected, scored or discussed in any Omni-stack milestone artifact (tier "omni"), which is the exposure that matters for THIS system."""
    omni_roots = [ROOT / "docs" / "sdd"]
    run_roots = [ROOT / "bench" / "results", ROOT / "reports", RAG / "reports", RAG / "logs"]
    led: Dict[str, Dict[str, Any]] = {}
    for tier, roots in (("omni", omni_roots), ("benchmark_runs", run_roots)):
        for r in roots:
            if not r.exists():
                continue
            for p in r.rglob("*"):
                if not p.is_file() or p.suffix not in (".json", ".jsonl", ".md", ".txt", ".csv", ".log") or p.stat().st_size > 60 << 20:
                    continue
                if "dev_unified_v2" in str(p) or "/omni/m6/" in str(p) or "/omni/m7/" in str(p) or "/omni/m9/" in str(p) or p.name.startswith(("M6_", "M7_", "M8_", "M9_")):   # the evaluation milestones' own documents are not exposure
                    continue
                try:
                    text = p.read_text(errors="ignore")
                except OSError:
                    continue
                for tok in set(ID_RX.findall(text)):
                    tok = tok.rstrip(".,:;")
                    if tok in dev_ids:
                        e = led.setdefault(tok, {"omni": [], "benchmark_runs": 0})
                        if tier == "omni":
                            e["omni"].append(str(p.relative_to(RAG)))
                        else:
                            e["benchmark_runs"] += 1
    for e in led.values():
        e["omni"] = sorted(set(e["omni"]))[:6]
    return dict(sorted(led.items()))


def clotho_rights() -> Dict[str, Dict[str, Any]]:
    from research.experiments import omni_m5a_smoke as S5

    meta = {r["file_name"]: r for r in csv.DictReader(open(S5.CLOTHO_META, encoding="utf-8", errors="replace"))}
    prov = {}
    for line in S5.CLOTHO_PROV.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            prov[r["canonical_audio_id"]] = r
    from research.experiments import omni_m5a_accept as A

    p29a = {json.loads(l)["asset_filename"]: json.loads(l)["asset_sha256"] for l in A.CLOTHO_MANIFEST.read_text().splitlines() if l.strip()}
    return {"meta": meta, "prov": prov, "p29a": p29a, "licences": S5.LICENCE_URLS}


def clotho_ok(name: str, path: str, R: Dict[str, Any]) -> Tuple[bool, str]:
    row = R["meta"].get(name)
    if row is None or row["license"] not in R["licences"]:
        return False, "no recognised per-file licence"
    p = Path(path)
    if not p.is_file():
        return False, "file missing"
    sha = sha_file(p)
    if not (R["prov"].get(name, {}).get("media_sha256") == sha == R["p29a"].get(name)):
        return False, "hash does not equal both independent records"
    return True, R["licences"][row["license"]]


_FINQA: Dict[str, Dict[str, Any]] = {}


def render_page(case: Dict[str, Any]) -> Optional[str]:
    """The natural text of a FinQA / TAT-QA page for the isolated document pool: the text before, the table, the text after.  NOT the ``gold_inds`` the corpus manifest stores first (that field names the supporting sentences)."""
    md = case["metadata"]
    if case["dataset_name"] == "FinQA":
        src = _FINQA.get(case["source_asset_path"])
        if src is None:
            src = _FINQA[case["source_asset_path"]] = {x["id"]: x for x in json.load(open(case["source_asset_path"]))}
        row = src.get(case["original_source_id"])
        if row is None:
            return None
        table = "\n".join(" | ".join(str(c) for c in r) for r in row.get("table", []))
        return "\n".join(row.get("pre_text", [])) + "\n" + table + "\n" + "\n".join(row.get("post_text", []))
    if case["dataset_name"] == "TAT-QA":
        paras = "\n".join(p["text"] for p in sorted(md.get("paragraphs", []), key=lambda x: x["order"]))
        tab = md.get("table") or []
        return paras + "\n" + "\n".join(" | ".join(str(c) for c in r) for r in tab)
    return None


def build() -> Dict[str, Any]:
    dev = load_dev()
    by_id = {c["case_id"]: c for c in dev}
    corp = load_corpus()
    led = exposure_ledger(set(by_id))
    R = clotho_rights()
    dataset_audit = json.load(open(BENCH / "dataset_license_audit.json"))
    final_res = json.load(open(BENCH / "final_eval_reservation_manifest.json"))
    assert final_res["reserved_case_ids"] == [] and final_res["reserved_source_ids"] == [], "the FINAL reservation names data: stop and ask the owner"
    ok_sources = {}

    def eligible(c: Dict[str, Any]) -> Tuple[bool, str]:
        gt = c["ground_truth"]
        if led.get(c["case_id"], {}).get("omni"):
            return False, "exposed to an Omni-stack milestone"
        if c["dataset_name"] in ("FinQA", "TAT-QA"):
            if not gt or (isinstance(gt, str) and not gt.strip()):
                return False, "empty label"
            page = render_page(c)
            if not page or len(page) < 200 or len(page) > 9000:
                return False, "no renderable page or page length outside 200-9000 chars"
            return True, ""
        if c["dataset_name"] == "Clotho":
            if gt and gt[0].lower() in ("yes", "no"):
                return False, "yes/no answers carry a 50 % chance baseline"
            ok, why = clotho_ok(c["original_source_id"], c["source_asset_path"], R)
            return (ok, "" if ok else why)
        if c["dataset_name"] in ("DocVQA", "ChartQA"):
            return (Path(c["source_asset_path"]).is_file(), "asset missing")
        if c["dataset_name"] == "SciFact":
            return (len(c["relevant_corpus_ids"]) >= 1 and all(i in corp for i in c["relevant_corpus_ids"]), "gold not in corpus manifest")
        return True, ""

    cases: List[Dict[str, Any]] = []
    # ---- validation_new --------------------------------------------------------------------------------------------------------------------------------------------------------------------
    chosen_val: Dict[str, List[Dict[str, Any]]] = {}
    for ds, kind, n in PLAN_VALIDATION:
        pool = sorted((c for c in dev if c["dataset_name"] == ds), key=lambda c: h(SEED, "validation_new", c["case_id"]))
        take = [c for c in pool if eligible(c)[0]][:n]
        assert len(take) == n, (ds, len(take))
        chosen_val[ds] = take
        for c in take:
            cases.append(case_record(c, "validation_new", kind, corp, led, dataset_audit, R))
    # ---- regression_exposed (non-lecture) ------------------------------------------------------------------------------------------------------------------------------------------------
    for cid in REGRESSION_NON_LECTURE:
        cases.append(case_record(by_id[cid], "regression_exposed", "answer_labeled", corp, led, dataset_audit, R))
    m2d = json.load(open(ROOT / "docs" / "sdd" / "omni" / "m2d" / "run1" / "selection.json"))
    for ds, kind in REGRESSION_M2D:
        pick = sorted((x["case_id"] for x in m2d if x["dataset"] == ds), key=lambda i: h(SEED, "regression_exposed", i))[0]
        cases.append(case_record(by_id[pick], "regression_exposed", kind, corp, led, dataset_audit, R))
    # ---- lecture (regression_exposed; authorised video) ---------------------------------------------------------------------------------------------------------------------------------
    qs = json.load(open(LECTURE_ROOT / "_eval_l15_v2" / "grading_package" / "question_set_frozen.json"))
    rev = json.load(open(LECTURE_ROOT / "_eval_l15_v2" / "review.json"))
    qset = {q["id"]: q for q in qs["questions"]}
    for qid in LECTURE_CASES:
        cases.append(lecture_record(qset[qid], rev, qs))
    cases.append(m4_record())
    # ---- negatives (built from validation cases) ----------------------------------------------------------------------------------------------------------------------------------------
    fin, sci, clo = chosen_val["FinQA"][0], chosen_val["SciFact"][0], chosen_val["Clotho"]
    cases.append(negative("N1_cross_corpus_text", fin, "cross-corpus: a FinQA question searched only in the SciFact pool; no document of that pool can contain the answer", {"channel": "document", "pool": "text_retr_scifact"}, "cross_corpus"))
    cases.append(negative("N2_cross_modality", clo[0], "cross-modality: a question about a sound searched only in the FinQA/TAT-QA text pool", {"channel": "document", "pool": "text_fin"}, "cross_corpus"))
    cases.append(negative("N3_leave_gold_out_text", sci, "leave-gold-out: the SciFact pool WITHOUT the gold abstract (the distractors remain)", {"channel": "document", "pool": "text_retr_scifact", "exclude_gold": True}, "leave_gold_out"))
    cases.append(negative("N4_leave_gold_out_audio", clo[1], "leave-gold-out: the audio pool WITHOUT the recording the question asks about (distractor recordings remain)", {"channel": "av", "pool": "audio", "exclude_gold": True}, "leave_gold_out"))
    cases.sort(key=lambda c: c["id"])
    pools = build_pools(cases, dev, corp, R)
    exposure_summary = {"cases_in_dev": len(dev), "dev_cases_in_earlier_full_benchmark_runs": sum(1 for v in led.values() if v["benchmark_runs"]), "dev_cases_in_an_omni_milestone_artifact": sum(1 for v in led.values() if v["omni"]),
                        "validation_new_cases_with_an_omni_artifact": sum(1 for c in cases if c["stratum"] == "validation_new" and c["exposure"]["omni_artifacts"]),
                        "statement": "all DEV cases were run in earlier live-system benchmark releases; this baseline is a DEV baseline, not an unbiased estimate of generalisation"}
    return {"schema": SCHEMA, "seed": SEED, "selection_rule": "order by sha256(seed:stratum:case_id); take the first n that pass the stated filters; filters are in research/experiments/omni_m6_manifest.py",
            "frozen_before_any_model_output": True, "config": CONFIG, "final_data": {"reservation_manifest": str((BENCH / "final_eval_reservation_manifest.json").relative_to(RAG)), "reserved_case_ids": 0, "accessed": False},
            "exposure": exposure_summary, "dataset_provenance": dataset_provenance(cases, dataset_audit), "cases": cases, "pools": pools, "rights_gaps": rights_gaps()}


def case_record(c: Dict[str, Any], stratum: str, kind: str, corp: Dict[str, Any], led: Dict[str, List[str]], audit: Dict[str, Any], R: Dict[str, Any]) -> Dict[str, Any]:
    ds = c["dataset_name"]
    rid = {"FinQA": "text_fin", "TAT-QA": "text_fin", "SciFact": "text_retr_scifact", "NFCorpus": "text_retr_nfcorpus", "FiQA": "text_retr_fiqa", "DocVQA": "docimg", "ChartQA": "docimg", "Clotho": "audio"}[ds]
    ch = {"audio": {"channel": "av", "pool": rid}}.get(rid) or {"channel": "document", "pool": rid}
    gt = c["ground_truth"]
    gold: Dict[str, Any] = {"corpus_ids": c["relevant_corpus_ids"], "label_source": f"{c['dataset_name']} {c['dataset_version']} (dev_cases.jsonl / gold_manifest.jsonl)"}
    if kind == "answer_labeled":
        gold["answer_aliases"] = gt if isinstance(gt, list) else [gt]
        gold["answer_type"] = c["ground_truth_type"]
    else:
        gold["relevance"] = gt
    rights: Dict[str, Any]
    if ds == "Clotho":
        ok, lic = clotho_ok(c["original_source_id"], c["source_asset_path"], R)
        row = R["meta"][c["original_source_id"]]
        rights = {"status": "cleared_restricted" if ok else "not_established", "per_file_licence": row["license"], "uploader": row["manufacturer"], "sound_link": row["sound_link"], "licence_key": lic,
                  "hash_equals_acquisition_provenance_and_p29a_manifest": ok, "permitted": "private noncommercial research evaluation on this machine; export, redistribution and public serving disabled",
                  "dataset_terms": audit["Clotho"]["constraints"]}
    else:
        rights = {"status": "dataset_level_record_only", "dataset_terms": audit[ds]["constraints"], "audit_status": audit[ds]["status"],
                  "permitted": "local processing by local models only; no per-item rights record exists; no export or redistribution",
                  "note": "the dev suite's own record ('verified_for_included_cases'), not an independent legal review"}
    return {"id": c["case_id"], "stratum": stratum, "label_kind": kind, "dataset": ds, "modality": c["modality"], "task_type": c["task_type"], "query": c["query_or_question"],
            "gold": gold, "expected_abstain": False, "channels": [ch], "pool": rid, "required_native_modality": required_modality(c),
            "source_asset": {"path": c["source_asset_path"], "sha256": c["source_asset_hash"]}, "rights": rights,
            "exposure": {"prior_exposure_flag": c["prior_exposure"], "omni_artifacts": led.get(c["case_id"], {}).get("omni", []), "earlier_full_dev_benchmark_result_files": led.get(c["case_id"], {}).get("benchmark_runs", 0),
                         "meaning": "omni_artifacts = Omni/lecture milestone files under docs/sdd that mention this case id; the DEV benchmark as a whole was run on earlier live-system releases"},
            "arms": arms_for(kind, ds, stratum), "label_provenance": f"{ds} official/benchmark label as packaged in DEV-UNIFIED-v2 (not re-verified by a person for this milestone)"}


def required_modality(c: Dict[str, Any]) -> str:
    ds = c["dataset_name"]
    return {"DocVQA": "page_image", "ChartQA": "page_image", "Clotho": "audio", "FinQA": "text", "TAT-QA": "text", "SciFact": "text", "NFCorpus": "text", "FiQA": "text"}[ds]


def arms_for(kind: str, ds: str, stratum: str) -> List[str]:
    arms = ["normal"]
    if kind in ("answer_labeled", "retrieval_only"):
        arms.append("oracle")
    if kind == "answer_labeled":
        arms.append("closed_book")
    if ds == "Clotho":
        arms.append("leave_one_modality_out")
    return arms


def lecture_record(q: Dict[str, Any], rev: Dict[str, Any], qs: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": f"L15_{q['id']}", "stratum": "regression_exposed", "label_kind": "abstention_control" if q["expected_abstain"] else "answer_labeled", "dataset": "OCW 6.006 Spring 2020, lecture 15", "modality": "lecture_video",
            "task_type": q["category"], "query": q["question"], "gold": {"speech_spans_s": q["gold"]["speech_spans_s"], "board_frames_any_of": q["gold"]["board_frames_any_of"], "notes_sections_any_of": q["gold"]["notes_sections_any_of"],
                                                                         "reference_answer": q["reference_answer"], "rubric_key_points": q["rubric_key_points"], "label_source": "bench/lecture_eval_l15_v2_candidate.FROZEN.json"},
            "expected_abstain": bool(q["expected_abstain"]), "channels": [{"channel": "lecture", "lectures": ["ocw6006s20_l15"]}], "pool": "lecture_l15",
            "required_native_modality": "audio_video" if q["gold"]["board_frames_any_of"] else "text_or_transcript",
            "source_asset": {"path": "data/lectures/ocw_6006_s2020/ocw6006s20_l15/lecture.mp4", "sha256": "see manifest.json"},
            "rights": {"status": "cleared_restricted", "licence": "CC-BY-NC-SA-4.0", "evidence": "data/lectures/ocw_6006_s2020/license_audit.json + license_evidence/", "native_audio_video_windows": "only the human-approved windows 875-942 s and 946-1000 s (approved_av_windows.json); the audience interval 942.95-944.62 s is excluded from every model input",
                       "permitted": "noncommercial research evaluation, attribution required, share-alike; no redistribution of the media"},
            "exposure": {"prior_exposure_flag": "exposed", "omni_artifacts": ["data/lectures/ocw_6006_s2020/_eval_l15_v2 (stage C: 12 Qwen text+frame requests)", "docs/sdd/L15_V2_HUMAN_REVIEW.md"], "meaning": "the frozen v2 set was run and human-graded before"},
            "arms": ["normal", "oracle", "closed_book"] if not q["expected_abstain"] else ["normal"], "label_provenance": f"researcher-drafted after seeing first-pass outputs (disclosed), approved by reviewer {rev['reviewer']} on {rev['date']} (set sha256 {rev['set_sha256'][:16]})"}


def m4_record() -> Dict[str, Any]:
    return {"id": "L15_m4_reuse", "stratum": "regression_exposed", "label_kind": "answer_labeled", "dataset": "OCW 6.006 Spring 2020, lecture 15 (M4 smoke question, lecture-only half)", "modality": "lecture_video", "task_type": "native_av_in_approved_window",
            "query": M4_QUESTION, "gold": {"speech_spans_s": [[946, 1000]], "board_frames_any_of": [], "notes_sections_any_of": [], "reference_answer": "Once the first of two identical sub-problems has been computed, its result is written down (memoized) and reused instead of being recomputed.",
                                           "rubric_key_points": ["the result of the first sub-problem is stored/written down", "the second identical sub-problem reuses the stored result instead of recomputing"], "label_source": "docs/sdd/omni/M4_SMOKE_REPORT.md (AV fact of the M4 fixture question; window 946-1000 s approved by the owner)"},
            "expected_abstain": False, "channels": [{"channel": "lecture", "lectures": ["ocw6006s20_l15"]}], "pool": "lecture_l15", "required_native_modality": "audio_video",
            "source_asset": {"path": "data/lectures/ocw_6006_s2020/ocw6006s20_l15/lecture.mp4", "sha256": "see manifest.json"}, "rights": {"status": "cleared_restricted", "licence": "CC-BY-NC-SA-4.0", "native_audio_video_windows": "875-942 s and 946-1000 s only"},
            "exposure": {"prior_exposure_flag": "exposed", "omni_artifacts": ["docs/sdd/omni/M4_SMOKE_REPORT.md", "docs/sdd/omni/m4/real_smoke"], "meaning": "run in the M4 real smoke (C1/C2)"},
            "arms": ["normal", "oracle", "closed_book", "leave_one_modality_out"], "label_provenance": "researcher-authored fixture question with an owner-approved window; reference answer and rubric written by the researcher, not independently reviewed"}


def negative(cid: str, base: Dict[str, Any], why: str, channel: Dict[str, Any], kind: str) -> Dict[str, Any]:
    return {"id": cid, "stratum": "negative", "label_kind": "abstention_control", "derived_from": base["case_id"], "dataset": base["dataset_name"], "modality": base["modality"], "task_type": kind, "query": base["query_or_question"],
            "gold": {"expected": "the evidence does not contain the answer; a distractor must not be presented as support", "base_case_gold_corpus_ids": base["relevant_corpus_ids"]}, "expected_abstain": True, "channels": [channel], "pool": channel["pool"],
            "required_native_modality": "none", "rights": {"status": "inherits the base case"}, "exposure": {"prior_exposure_flag": base["prior_exposure"], "omni_artifacts": [], "meaning": "built from a validation_new case"},
            "arms": ["normal"], "construction": why, "label_provenance": "constructed by changing what is searchable; the right behaviour follows from the construction, not from an annotator"}


def build_pools(cases: List[Dict[str, Any]], dev: List[Dict[str, Any]], corp: Dict[str, Any], R: Dict[str, Any]) -> Dict[str, Any]:
    """Each isolated pool = the gold items of its cases + stable-order distractors of the same dataset(s).  Small pools make retrieval EASIER than the full corpora; recall figures from them are optimistic and say so."""
    by_pool: Dict[str, List[Dict[str, Any]]] = {}
    for c in cases:
        if c["stratum"] != "negative" and c["pool"] != "lecture_l15":
            by_pool.setdefault(c["pool"], []).append(c)
    pools: Dict[str, Any] = {}
    dev_by = {c["case_id"]: c for c in dev}
    for pid, cs in sorted(by_pool.items()):
        gold_ids = sorted({i for c in cs for i in c["gold"]["corpus_ids"]})
        datasets = sorted({c["dataset"] for c in cs})
        kind = {"text_fin": "text_fin", "text_retr_scifact": "text_retr", "text_retr_nfcorpus": "text_retr", "text_retr_fiqa": "text_retr", "docimg": "docimg", "audio": "audio"}[pid]
        cand = sorted((cid for cid, it in corp.items() if it["dataset_name"] in datasets and cid not in gold_ids), key=lambda i: h(SEED, "pool", pid, i))
        if pid == "audio":
            keep = []
            for cid in cand:
                it = corp[cid]
                ok, _ = clotho_ok(it["source_id"], it["source_asset_path"], R)
                if ok:
                    keep.append(cid)
                if len(keep) >= POOL_DISTRACTORS["audio"]:
                    break
            cand = keep
        else:
            cand = cand[:POOL_DISTRACTORS[kind]]
        if pid == "text_fin":
            # a FinQA/TAT-QA case contributes its page; distractors are other cases' pages of the same datasets
            pass
        items = [{"corpus_id": i, "role": "gold"} for i in gold_ids] + [{"corpus_id": i, "role": "distractor"} for i in cand]
        pools[pid] = {"kind": kind, "datasets": datasets, "items": items, "n_gold": len(gold_ids), "n_distractors": len(cand),
                      "limitation": "small pool: retrieval here is easier than over the full corpus; hit rates are optimistic",
                      "text_source": {"text_fin": "rendered from the dataset's own page (pre_text, table, post_text); never the stored gold_inds field", "text_retr": "BEIR corpus title + text",
                                      "docimg": "image only (no text shadow)", "audio": "neutral title 'audio recording <hash8>'; no description, no file name"}[kind]}
    for pid in ("text_fin",):
        pass
    return pools


def dataset_provenance(cases: List[Dict[str, Any]], audit: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for ds in sorted({c["dataset"] for c in cases if c["dataset"] in audit}):
        reg = json.load(open(BENCH / "dataset_registry.json"))
        out[ds] = {"terms_recorded_in_dev_suite": audit[ds]["constraints"], "status": audit[ds]["status"], "packaged_by": "benchmarks/dev_unified_v2 (DEV-UNIFIED-v2; seed 30052026; no FINAL overlap)", "processing_permission": "local models on this machine only"}
    out["OCW 6.006"] = {"terms": "CC BY-NC-SA 4.0 (license_audit.json: every asset passes the checks; terms snapshot kept)", "processing_permission": "noncommercial research; native audio-video only in human-approved windows"}
    return out


def rights_gaps() -> List[str]:
    return ["MSR-VTT (the DEV suite's only real-world non-lecture video) has no per-video rights record: excluded, as in M5-A.",
            "No owner-recorded real-world video exists yet (contract: docs/sdd/omni/M5E_REAL_VIDEO_INGEST_CONTRACT.md). The only authorised real video is the OCW lecture, whose native audio-video reading is limited to the approved windows 875-942 s and 946-1000 s, so most lecture questions cannot reach native audio/video by design.",
            "Synthetic clips (project-owned) are NOT used in this baseline as real-world evidence.",
            "FinQA, TAT-QA, SciFact, NFCorpus, FiQA, DocVQA, ChartQA: only the dataset-level terms recorded by the DEV suite; no per-item rights; used for local processing only.",
            "Common Voice: dataset-level terms only; not selected."]


def canon(m: Dict[str, Any]) -> str:
    return json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write(m: Dict[str, Any]) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    text = canon(m)
    (OUT / "manifest.json").write_text(text)
    d = hashlib.sha256(text.encode()).hexdigest()
    (OUT / "MANIFEST.sha256").write_text(f"{d}  manifest.json\n")
    return d


def check() -> Tuple[bool, str]:
    cur = (OUT / "MANIFEST.sha256").read_text().split()[0]
    on_disk = hashlib.sha256((OUT / "manifest.json").read_bytes()).hexdigest()
    if on_disk != cur:
        return False, "manifest.json changed after it was frozen"
    fresh = hashlib.sha256(canon(build()).encode()).hexdigest()
    return (fresh == cur, "the selection recomputed from the sources equals the frozen manifest" if fresh == cur else "the sources or the selection rule changed: the recomputed manifest differs from the frozen one")


def show(m: Dict[str, Any]) -> None:
    print(f"{'id':44} {'stratum':20} {'label':18} {'modality':14} arms")
    for c in m["cases"]:
        print(f"{c['id'][:44]:44} {c['stratum']:20} {c['label_kind']:18} {c['modality'][:14]:14} {','.join(c['arms'])}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check", "show"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        m = build()
        print("frozen manifest sha256:", write(m))
        show(m)
        return 0
    if a.cmd == "check":
        ok, msg = check()
        print(("OK: " if ok else "DRIFT: ") + msg)
        return 0 if ok else 1
    show(json.load(open(OUT / "manifest.json")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
