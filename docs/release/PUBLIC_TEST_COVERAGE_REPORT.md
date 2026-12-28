# Public Test Coverage Report

**Branch:** `release/publication-prep` (from `26fb5e0`)  
**Scope:** CPU-only portable test coverage restored for the publication-safe export without modifying any application code or weakening any assertion.

---

## 1. Coverage Restored Using Synthetic Public Fixtures

In the baseline `integration/final` export (`26fb5e0`), `docs/release/evidence/export_public.py` left out `tests/test_omni_claims.py` and `tests/test_omni_grounding.py` because parts of both modules read excluded third-party lecture regression traces (`tests/data/m41_grounding_regression.jsonl`, `tests/data/m42_visual_regression.jsonl`, `tests/data/m5a_real_regression.jsonl`). As a result, the public export lost automated coverage of `src/omni/claims.py` and `src/omni/grounding.py`.

To preserve the original trace-pinned tests in the integrated repository **and** restore full behavioral coverage in the public export, this branch adds two self-contained synthetic test modules registered in `tests/release_suite.txt`:

| New Module | Tests Added | Restored Coverage (`src/omni/`) | Fixture Provenance |
|---|---:|---|---|
| [tests/test_omni_claims_public.py](../../tests/test_omni_claims_public.py) | **20** | Claim-status contract (`text_attributed`, `model_observation`, `visual_unverified`, `conflicting_observations`, `contradicted`, `insufficient_evidence`), wording-rule neutral withhold, bidirectional conflict detection, swapped-figure contradiction, model-reading conflict preservation, annotation formatting, description attribution vs screen modality mismatch, uncited-other-year non-conflict, synthetic frame visual claims, truncated trailing citation handling, uncited-overlap vs invented-leak separation, `media_read=False` metadata-level downgrade. | 100% project-owned synthetic strings |
| [tests/test_omni_grounding_public.py](../../tests/test_omni_grounding_public.py) | **10** | Citation range expansion (`expand_citation_ranges`), synthetic C3/C6 leak withholding, every withhold reason (`supported_lexical`, `source_mismatch`, `figure_not_in_cited`, `uncited`, `invalid_citation`), abstention survival & `UNAVAILABLE` fallback, trailing citation joining, non-semantic verification marker, seen/heard modality mismatch in both directions, weak lexical support flagging, temporal binding (in-window vs out-of-window vs untimed observation). | 100% project-owned synthetic strings |

**Verification (clean CPU venv, Python 3.12.3, pytest 9.1.1):**

- `tests/test_omni_claims_public.py` + `tests/test_omni_grounding_public.py` + `tests/test_release_suite_manifest.py`: **32 passed in 0.48s**.
- Full forward/reverse clean-room export suite counts are recorded in [CLEAN_ROOM_VERIFICATION.md](CLEAN_ROOM_VERIFICATION.md) (baseline export was `2,408 passed, 69 skipped, 122 deselected`; with these +30 synthetic tests, expected exported count is **2,438 passed**).

---

**Final integration (`c27ccff`).** The hand-off work adds `tests/test_reader_handoff.py` (36 cases) and the
publication branch also adds `tests/test_portable_paths.py`; both are in the exported suite. The exported
tree passed 2,482 tests, with 69 skipped, 122 deselected and 0 failed in both orders, from a two-level
path. The integrated tree passed 2,769 with 52 skipped; one more skip than `5d3d1ca` is the
deployed-tokenizer check in `test_b2_audit.py`, which now needs `OMNIRAG_QWEN3VL_TOKENIZER` when `HOME`
is isolated.

---

## 2. Exported Test Suite Exclusions (Complete Inventory)

### 2.1 Modules Left Out of the Export (`export_public.py` `LEFT_OUT` — 10 modules)

| Module | Reason Left Out | Disposition |
|---|---|---|
| `tests/test_answer_prompts.py` | Quotes third-party benchmark questions/answers (terms not cleared for redistribution) | Excluded; requires owner decision or full synthetic rewrite |
| `tests/test_answer_regression.py` | Imports `tests/data/answer_regression.jsonl` quoting third-party benchmark items | Excluded |
| `tests/test_omni_answer_norm.py` | Quotes third-party benchmark items (DocVQA/ChartQA/FinQA/TAT-QA) | Excluded |
| `tests/test_omni_scoring_rules.py` | Quotes third-party benchmark items | Excluded |
| `tests/test_omni_smoke.py` | Quotes third-party benchmark items | Excluded |
| `tests/test_query_language.py` | Quotes third-party benchmark items | Excluded |
| `tests/test_omni_claims.py` | Reads `tests/data/m42_visual_regression.jsonl` & `m5a_real_regression.jsonl` (third-party lecture outputs) | **Behavior restored** via `tests/test_omni_claims_public.py` (+20 tests) |
| `tests/test_omni_grounding.py` | Reads `tests/data/m41_grounding_regression.jsonl` (third-party lecture outputs) | **Behavior restored** via `tests/test_omni_grounding_public.py` (+10 tests) |
| `tests/test_lecture_eval_l15.py` | Reads `bench/lecture_eval_l15_v1.json` & `bench/mit_questions_draft.json` (excluded evaluation sets) | Excluded (evaluation-harness test, not core application) |
| `tests/test_package_human_eval.py` | Imports `tools/package_human_eval.py` (excluded research tooling outside the application) | Excluded (internal human-eval packaging tool) |

### 2.2 Individual Export-Only Deselects (`docs/release/evidence/export_excluded_tests.tsv` — 63 tests)

All 63 pass in the integrated repository; they are deselected solely in the exported tree:

- **60 tests (`data`):** assert against unpublished research records (`docs/sdd/**`), excluded benchmark sets (`bench/*.json`), or excluded media metadata (`clotho_aqa_metadata.csv`, `clotho_audio_candidates.jsonl`, `clotho_captions_development.csv`, `tools/p2_narration_mac`).
- **3 tests (`history`):** verify Git commit/tag snapshots (`6fd802a`, `omni-candidate-2-qwen35`, `omni-candidate-3-m9`) that do not exist in the fresh public Git history.

### 2.3 Integrated Portable-Suite Exclusions (`tests/release_suite_excluded.tsv` — 59 deselected in integrated; subset carried into export)

- **GPU / live service modules (5):** `test_multimodal_collection.py`, `test_p5_serving_integration.py`, `test_p6_agent_integration.py`, `test_qdrant_integration.py`, `test_qwen_multimodal_integration.py`.
- **Always-skip in clean checkout (10):** `test_e2e_rehearsal.py`, `test_hnsw_verification.py`, `test_omni_m2c.py`, `test_omni_m2d.py`, `test_omni_m42_visual.py`, `test_omni_m5a_smoke.py`, `test_omni_m5b_smoke.py`, `test_omni_pilot.py`, `test_omni_smoke.py`, `test_omni_stage2.py`, `test_pool_offline.py` *(11 files listed)*.
- **Unpublished data tests:** `dev_cases.jsonl`, `clotho_*`, `approved_av_windows.json`, `corpus_manifest.json`, `license_audit.json`, `private_evaluator_records.json`.
- **Research-harness tests (5):** `test_omni_m7.py` (2) and `test_omni_m8.py` (3) stay excluded. Their cause was found on 2026-12-25: the harness rebuilds its inputs from a page-pool index that was never committed and that points at benchmark images outside the repository; without it, it raises `KeyError` on a ChartQA case ID. With the index supplied in a scratch copy all five passed, and with it removed all five failed again. No code or expected value was changed.
