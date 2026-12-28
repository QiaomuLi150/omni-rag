# Licence and Data-Rights Inventory

**Updated on:** 2026-12-28  
**Status:** **Engineering inventory only — NOT legal advice or legal clearance.**  
**Project licence decision:** the project's own code is under Apache-2.0 ([LICENSE](../../LICENSE), decided 2026-12-28). `PyMuPDF` is kept as a dependency under its own AGPL-3.0 or Artifex commercial terms; anyone who distributes or hosts the system with it must meet those terms.

---

## 1. Four-Tier Redistribution Distinction

Every external software package, model, and dataset must be categorized by **what the public repository actually does**:

| Tier | Meaning | Examples in Omni-RAG Export |
|---|---|---|
| **T1 — Referenced by identity only** | Name, paper/model ID, or historical commit/revision cited in docs or comments; nothing downloaded or shipped | `Qwen3.5-9B`, HotpotQA, MMQA, DocVQA, ChartQA, FinQA, TAT-QA, Common Voice, NExT-GQA, MIT OCW 6.006 |
| **T2 — Download instructions / pinned config** | CLI snippet or Hugging Face ID/revision (`local_snapshot_path: ""`) or Docker image tag so users pull directly from upstream under upstream terms | `Qwen3.8-27B`, `Qwen3-VL-Embedding-2B`, `Qwen3-VL-Reranker-2B`, `MiniCPM-o-4_5`, `laion/clap-htsat-unfused`, `faster-whisper-small`, `qdrant/qdrant:v1.19.1` |
| **T3 — Direct dependency declaration** | Pinned in `requirements*.txt` / `requirements-cpu.lock`; installed by users from PyPI/NVIDIA (not bundled as wheels in the repo) | `pymupdf==1.28.2` (**AGPL-3.0/Commercial**), 104 other CPU packages, `docling`/`rapidocr`/`onnxruntime`, `vllm==0.28.0` + NVIDIA CUDA wheels |
| **T4 — Distributed inside export** | Actual bytes included in the fresh public Git tree | Omni-RAG application/test source, project-owned synthetic fixtures (`acceptance/fixtures.py`, `sample_data/meeting_transcript.txt`, synthetic unit test strings), and one template copied from a model repository (see below) |

**Zero model weights, zero third-party dataset archives, zero copyrighted media files, and zero container images are distributed in T4.**

One file is copied from another project, `config/qwen3_vl_reranker_template.jinja` (Apache-2.0): see
[third-party notices](THIRD_PARTY_NOTICES.md).

---

## 2. Software Dependencies & Serving Images

### 2.1 Core CPU Environment (`requirements-cpu.lock` — 104 packages, plus `torch` from the PyTorch index; T3)

Full declared licence metadata: [docs/release/evidence/dependency_licences.tsv](evidence/dependency_licences.tsv).
Checked on 2026-12-25 against the installed packages' own metadata; three rows the table had missed
(`faster-whisper`, `sentence-transformers`, `streamlit`) were added. The table also lists `pip`, not counted here.
- **102 permissive** (MIT, BSD-3-Clause/BSD, Apache-2.0, PSF, ISC, `MIT-CMU`, permissive composites including `torch`, `numpy`, `packaging`, `regex`, `sniffio`).
- **2 weak copyleft:** `certifi` (`MPL-2.0`), `tqdm` (`MPL-2.0 AND MIT`).
- **1 strong network copyleft (PUBLICATION HOLD):** **`pymupdf==1.28.2`** — dual **GNU AGPL-3.0 or Artifex Commercial Licence**. Network/SaaS use triggers AGPL-3.0 source-disclosure obligations unless a commercial licence is obtained.

**PyMuPDF import locations (10 files; corrected 2026-12-25, the two `bench/` files were missing):** `src/pdf_page_processor.py:6`, `src/prototype/ingestion.py:193`, `src/lectures/notes.py:19,21`, `src/lectures/licensecheck.py:42,44`, `src/lectures/synth_course.py:157`, `src/lectures/synth_speech_course.py:112`, `scripts/ingest_corpus.py:305,325,379,523`, `scripts/build_multimodal_index.py:126`, `bench/p2_media.py:375,543`, `bench/table_extraction.py:70`. Some test modules import it too, to make PDF fixtures.

**Options for owner decision (none implemented):** (A) Release Omni-RAG under AGPL-3.0; (B) Purchase Artifex Commercial Licence (custom pricing); (C) Refactor PDF rasterization to `pypdfium2` (`Apache-2.0 / BSD-3-Clause`); (D) `pypdf` (`BSD-3-Clause`, already installed) + `pdfplumber` (`MIT`) + separate rasterizer.

### 2.2 Optional Document-Parsing Profile (`requirements-docparse.txt`; T3)

- `docling==2.143.0` (**MIT** codebase; separately downloaded layout/VLM weights carry their own model licences).
- `rapidocr==3.10.0` (**Apache-2.0** codebase; wraps converted PaddleOCR weights — **qualified review needed** if redistributing model weights).
- `onnxruntime==1.31.1` / `1.32.0` (**MIT**).

### 2.3 GPU Serving Profile (`requirements-serving.txt` — 197 packages; T3) & Container Image (T2)

- Key serving packages verified permissive: `vllm==0.28.0` (`Apache-2.0`), `xgrammar` (`Apache-2.0`), `llguidance` (`MIT`), `outlines-core` (`Apache-2.0`), `lm-format-enforcer` (`MIT`), `z3-solver` (`MIT`), `flashinfer-python` (`Apache-2.0`), `compressed-tensors` (`Apache-2.0`), `triton` (`MIT`), `apache-tvm-ffi` (`Apache-2.0`).
- **Checked on 2026-12-25** against the installed metadata of an environment holding all 197 pins at their versions: 166 permissive (five of them by their licence file only), 3 weak copyleft (`certifi` and `tqdm`: MPL-2.0; `pycountry`: LGPL-2.1-only), 27 under NVIDIA proprietary terms, and `cuda-toolkit` with no licence stated.
- **Proprietary redistribution constraint:** the 25 `nvidia-*` wheels, `cuda-bindings` and `cuda-python` carry **NVIDIA redistribution conditions**. `nccl4py`, `pynvvideocodec`, `cuda-core`, `cuda-pathfinder` and `cuda-tile` declare permissive licences; whether any of them bundles NVIDIA binaries under other terms was not checked. Do **not** redistribute container images or wheelhouses bundling any of these without legal review.
- **Qdrant Docker image:** `qdrant/qdrant:v1.19.1` (`Apache-2.0`, T2 — pulled separately by users; not bundled).
- **Optional OS tools:** `ffmpeg` (`LGPL-2.1+` or `GPL-2.0+` depending on build flags), `tesseract-ocr` (`Apache-2.0`).

---

## 3. Model Checkpoints (All T2 — Download Only, Zero Weights Distributed)

| Role | Model ID | Pinned Revision | Upstream Licence |
|---|---|---|---|
| Text reader | `Qwen/Qwen3.8-27B` | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | **Apache-2.0** |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | **Apache-2.0** |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` | `4bd860ac4f15ad1897a214615cccc700f8f71818` | **Apache-2.0** |
| Vision / audio / video / router | `openbmb/MiniCPM-o-4_5` | `503e754207c94da6bb26850b4469f367c9ea3582` | **Apache-2.0** |
| Audio-sound retrieval | `laion/clap-htsat-unfused` | `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a` | **Apache-2.0** |
| Fallback ASR (optional) | `Systran/faster-whisper-small` | unpinned | **MIT** |
| Legacy helpers (optional) | `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L4-v2` | unpinned | **Apache-2.0** |
| Historical reader (T1 only) | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | **Apache-2.0** |

Read on 2026-12-25, except for the historical reader: the local model card or licence file for the text reader,
`MiniCPM-o`, the reranker (all three at the pinned revision) and `all-MiniLM-L6-v2`; the public model card for the
embedding model and CLAP (at the pinned revision), `faster-whisper-small` and `ms-marco-MiniLM-L4-v2` (current card).
A declared licence says nothing about rights in the training data.

*Check upstream Hugging Face model cards at download time for custom notices, especially for `--trust-remote-code` models.*

---

## 4. Benchmark Datasets & Third-Party Media (All T1 / Excluded — Zero Media/Q&A Shipped)

| Dataset | Upstream Terms | Export Status | Legal Review Flag |
|---|---|---|---|
| **HotpotQA** | CC BY-SA 4.0 | T1 / Excluded | Attribution if citing dataset |
| **MultimodalQA (MMQA)** | Apache-2.0 (card; underlying Wikipedia/image items carry upstream rights) | T1 / Excluded | Underlying media rights separate |
| **ViDoRe** | MIT (codebase); sub-datasets carry separate terms | T1 / Excluded | Tests quoting items excluded |
| **COCO** | Annotations CC BY 4.0 (consortium); images under Flickr terms and per-image licences | T1 / Excluded (retrieval scores only) | Image rights belong to the uploaders |
| **ChartQA** | **GPL-3.0** (copyleft) | T1 / Excluded | Tests quoting items excluded |
| **DocVQA** | Custom academic/research terms (UCSF Industry Documents Library) | T1 / Excluded | Tests quoting items excluded |
| **FinQA** / **TAT-QA** | CC BY 4.0 | T1 / Excluded | Tests quoting items excluded |
| **Clotho** | Mixed: Freesound audio licences + **Tampere Univ. non-commercial** caption/metadata licence | T1 / Excluded (filenames only in `bench/omni_m5a_{smoke,accept}.py`) | Non-commercial terms — keep zero captions/audio |
| **Clotho-AQA** | Mixed: Freesound audio licences + **CC BY-NC-SA 4.0** Q&A | T1 / Excluded | Non-commercial ShareAlike |
| **Common Voice** | CC0 1.0 Universal | T1 / Excluded | Public domain dedication |
| **MSR-VTT** | **Unresolved per-video web rights** | T1 / Excluded (filenames listed as excluded in `omni_m5a_*`) | Do not distribute clips |
| **NExT-GQA / NExT-QA** | **MIT** (codebase); **non-commercial academic/research terms** for dataset/annotations; external VidOR videos | T1 / Excluded | New entry added in this audit |
| **MIT OpenCourseWare 6.006** | Typically **CC BY-NC-SA 4.0** | T1 / Excluded (`tests/data/m4{1,2}_*.jsonl`, `m5a_real_regression.jsonl` excluded) | Non-commercial ShareAlike |

The terms in this table are recorded from earlier project work and were not re-checked, except that the COCO row was
added on 2026-12-27 from public dataset cards, not from the consortium's own terms page.

**Scores are published.** The evaluation summary reports aggregate scores on DocVQA, ViDoRe, NExT-GQA, COCO,
Clotho-AQA, MultiModalQA and MIT OCW material: counts and rates only, with no item, image, clip, question or answer.
Whether each dataset's terms allow that, several being non-commercial, is the owner's decision and has had no legal review.

None of these datasets is included. Historical research figures that used them also depend on run records that are
not published, so they cannot be reproduced from this repository. Obtain a dataset from its official publisher,
under its own terms (MultimodalQA, used by the historical oracle comparison: <https://github.com/allenai/multimodalqa>).

---

## 5. What the Public Copy Leaves Out

| Left out | Why |
|---|---|
| Development records (`docs/sdd/`), experiment results, evaluation sets | Hold benchmark records, model outputs and host details |
| Internal hand-offs, merge and branch records, development log, audit working reports | Internal process records over unpublished data |
| Test modules quoting third-party benchmark items or lecture material | Dataset and media terms not cleared |
| Third-party media, sample reports, dataset captions | Unclear or restrictive rights |
| Model weights, dataset archives, container images, wheels | Never included |

In the exported files, host path prefixes and account names are replaced by placeholders, and an internal server name
by an alias ([how the published copy differs](PUBLISHED_COPY_NOTES.md)).

**Still in the public copy, by choice:** scripts for earlier experiments (`scripts/m16*`, `m17*`, `post_m16*`, parts of
`bench/`). They import and their tests run, but running the experiments needs data that is not published.

## 6. Open Decisions (Owner)

1. Decided 2026-12-28: Apache-2.0 for the project's own code, `PyMuPDF` kept under its own terms (section 2.1). Replacing it remains an option for a fully permissive stack.
2. Qualified legal review of: AGPL obligations for a network service, redistribution of NVIDIA wheels in any image,
   and the provenance of the OCR weights inside `rapidocr`.
