# M54-B — Static-Analysis Triage and Final Portfolio Closure Review

**Date:** 2026-12-28 · **Base:** `main` (`7751feb`, after M54-A PR #7 and M54-C PR #8 merged) · **Scope:** Documentation-only review (zero runtime edits, zero GPU calls, zero historical-evidence edits).

---

## 1. Triage of the Seven M54-C Ruff `F821` Findings

All seven findings come from the three files explicitly isolated in `pyproject.toml` `[tool.ruff.lint.per-file-ignores]`. **None affects the supported default workflow** (`api.main:app` `/v1/search`, `api.prototype_main`, `ui/prototype.py`): `api/routes/search.py:322` routes every production `SearchAgent` instance straight to `ProductionMultimodalController.execute(...)`, bypassing `SearchAgent.run(...)`.

| # | File & Line | Undefined Symbol | Kind | Affected Workflow | Severity | Minimal Proposed Correction |
|---:|---|---|---|---|---|---|
| 1 | `api/omni_app.py:89` | `asyncio` | Runtime (`await asyncio.to_thread`) | **Optional** `/v1/omni/*` app when `MMR_LECTURE_ENABLED=1` (wrapped in `try/except`; degrades to `503 LECTURE_UNAVAILABLE`) | **Medium** | Add `import asyncio` |
| 2 | `api/omni_app.py:96` | `asyncio` | Runtime (`await asyncio.to_thread`) | **Optional** `/v1/omni/*` app when `MMR_OMNI_MULTI_ENABLED=1` + `MMR_OMNI_MULTI_FIXTURE_LECTURE_ROOT` (wrapped in `try/except`) | **Medium** | Same `import asyncio` |
| 3 | `api/omni_app.py:101` | `asyncio` | Runtime (`await asyncio.to_thread`) | **Optional** `/v1/omni/*` app when `MMR_OMNI_MULTI_ENABLED=1` (**unwrapped**; raises `NameError` at lifespan startup) | **High (optional app)** | Same `import asyncio` |
| 4 | `src/agent/service.py:200` | `Tuple` | Deferred annotation (`from __future__ import annotations`) | **Inactive** legacy `SearchAgent` loop | **Low** | Import `Tuple` from `typing` |
| 5 | `src/agent/service.py:418` | `SubqueryBranch` | Runtime constructor call inside `_perform_requirement_coverage_search` | **Inactive** legacy `SearchAgent` loop (only reachable if called with `>=2` uncovered non-multi-hop reqs and `parallel_subqueries_enabled=True`) | **Low (inactive path)** | Import `SubqueryBranch` from `.schemas` |
| 6 | `src/agent/service.py:467` | `SufficiencyAssessment` | Deferred annotation (`from __future__ import annotations`) | **Inactive** legacy `SearchAgent` loop | **Low** | Import `SufficiencyAssessment` from `.schemas` |
| 7 | `src/agent/signals.py:667` | `Path` | Deferred annotation (`from __future__ import annotations`) | **Inactive** helper `export_feature_stage_registry` (no callers in `api/`, `src/`, or `tests/`) | **Low** | Import `Path` from `pathlib` |

*Recommendation:* Fix `api/omni_app.py` (`import asyncio`) in a tiny standalone PR if the optional `/v1/omni/*` app is kept active; clean up `src/agent/` imports only if that legacy path is revived.

---

## 2. Final Portfolio Consistency Review

| Surface | Status | Verified Detail |
|---|---|---|
| **`README.md` & relative links** | **PASS** | `0` broken relative links; clear top-level positioning (`research prototype, not production-ready`); `QUALIFICATION_FAIL` (`13/18`) and AI-assisted judging disclosed on first screen; concise link to [SYSTEM_DESIGN_BRIEF.md](../SYSTEM_DESIGN_BRIEF.md) added in this PR |
| **Genuine demonstration GIF** | **PASS** | [demo.gif](../demo/demo.gif) (`945 KB`) + 7 PNG stills verified with SHA-256 provenance in [demo/README.md](../demo/README.md); built from real `be92964` Streamlit screenshots; explicitly marks the **video wrong-window citation failure** (`16–26 s` green sign vs `80–100 s` red sign), hum→`"And"` ASR error, `visitors.wav` `"north desk"` error, AI inspection, and cropped local address |
| **Architecture & articles** | **PASS** | `PROJECT_OVERVIEW.md`, `ARCHITECTURE_AND_TRADEOFFS.md`, `ARTICLE.md`, `PERFORMANCE_AND_CACHING.md`, and `EVALUATING_BEYOND_ACCURACY.md` align on build IDs, trade-offs, and negative results; new [SYSTEM_DESIGN_BRIEF.md](../SYSTEM_DESIGN_BRIEF.md) provides a 5–10 min executive synthesis without duplicating full docs |
| **Evaluation numbers & claims ledger** | **PASS** | All headline numbers match closed audits and `PUBLIC_CLAIMS_LEDGER.md` (`22→38/60`, `38→49/84`, `46→49/85 p=0.55`, `3/25` mixed, Clotho `#w00` `59.7%` retraction, `49→0` rerank cache / `72→32` `-4.0%` P50 replay, `7.0 s` busy / `2.9 s` free GPU 6, `c=1→4` `+24%`/`3×` P50, `0.4 GiB` floor / `10` restarts) |
| **Docker Compose scope** | **PASS** | `compose.yaml` + `docs/DOCKER_COMPOSE.md` accurately limit Compose to `qdrant/qdrant:v1.19.1` + non-root CPU gateway (`2.66 GB`); Mode 1 and Mode 2 rehearsed; external GPU serving explicitly marked *not validated in Compose* |
| **CI status & links** | **PASS** | Latest `main` (`7751feb`, PR #8 merge): GitHub Actions run [`52347180126`](https://github.com/QiaomuLi150/omni-rag/actions/runs/52347180126) **`completed / success`** (includes `static-checks` + forward/reverse `portable-cpu`); PR #7 (`030add9`) runs `52344356910` and `52344349338` also `success` |
| **Stale / exaggerated claims scan** | **PASS** | `grep` across `README.md` and core docs found **zero** live claims for `51.9%`, `51.89%`, `52.8%`, `85/92→31/92`, SOTA, production-ready, `98.8%`, or `8` concurrent requests (only explicit disclaimers, retractions, and disallowed-claim rows) |

### Minor note (non-blocking)

`README.md` states `2,842, M53 release` (accurately scoped to `e7d19d0`), while current `main` (`7751feb`) runs `2,849` passing tests after PR #5 added 7 figure-freshness tests. Left unchanged as it is already accurately build-labeled.

### Remaining owner decisions (outside documentation review)

- Select a project `LICENSE` and resolve `PyMuPDF` (`AGPL-3.0` / Artifex commercial) in [DATA_RIGHTS_INVENTORY.md](DATA_RIGHTS_INVENTORY.md).
- Decide whether to fix `api/omni_app.py` (`import asyncio`) in a future code PR.
