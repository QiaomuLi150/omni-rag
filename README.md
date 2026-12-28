# Omni-RAG

**Self-hosted multimodal RAG that tracks evidence from retrieval to the model, and cites it.**

Omni-RAG answers questions over **text, documents and images, audio, and video**. It addresses a practical failure
mode in multimodal AI systems: retrieving the right source does not guarantee that the right evidence reaches the
model, or that the answer is supported by it.

[Quickstart](QUICKSTART.md) · [System design brief](docs/SYSTEM_DESIGN_BRIEF.md) · [Architecture](docs/ARCHITECTURE_AND_TRADEOFFS.md) ·
[Evaluation](docs/EVALUATION_SUMMARY.md) · [Demonstration](docs/DEMONSTRATION_GUIDE.md) ·
[Engineering articles](#read) · [Project overview](docs/PROJECT_OVERVIEW.md)

[![CPU release suite](https://github.com/QiaomuLi150/omni-rag/actions/workflows/cpu-regression.yml/badge.svg?branch=main)](https://github.com/QiaomuLi150/omni-rag/actions/workflows/cpu-regression.yml)

![Demonstration in seven steps: cited answers from stored text, a page image, an attached image with stored text, speech, sound and video, then a refusal when nothing relevant is stored. The video step is marked as a failure because it cites the wrong time range.](docs/demo/demo.gif)

*The Streamlit page answering with real models: screenshots, waiting time cut, captions added. The video answer cites
the wrong time range and is marked as a failure. [How this was made](docs/demo/README.md).*

**Stack:** Python · FastAPI · Streamlit · Qdrant · vLLM · Qwen3-VL embedding and reranking · Qwen3.8-27B · MiniCPM-o 4.5 · CLAP

| Right image, audio or video reached the model | Answer correct and backed by what was sent | Repeat reranker calls removed by the cache |
| :---: | :---: | :---: |
| **22 → 38** of 60 | **38 → 49** of 84 | **49 of 49** |

Earlier build against final build on 90 held-back cases, with answers judged by an AI, not by people. Eighteen pass/fail
thresholds were set before the run; the final build met 13, and the five it missed are in the
[evaluation](docs/EVALUATION_SUMMARY.md#q17-does-the-final-build-pass-on-cases-it-had-not-seen).
[Builds and limits of each number](#selected-results).

> **Status:** research prototype, not hardened for production. Mixed-source answers, video time citations and GPU
> memory are the main open problems. See the [evaluation verdict](docs/EVALUATION_SUMMARY.md#verdict-first).

## The problem

A RAG pipeline can retrieve the right item, rank it and select it, yet send an empty block, omit its image or play
the wrong part of a recording. Every service can report success while the reader lacks the evidence it needs.

In our experiments, images arrived at a reranker as blank documents; selected scans reached a text reader as
empty, citable blocks; and 8 of 9 correct answers on a mixed-modality dataset lacked the supporting picture.
Omni-RAG separates **retrieval, selection, physical delivery and generation** so these failures can be diagnosed
rather than hidden behind an answer-quality score.

## The system

![System overview: sources are segmented and embedded into Qdrant; a question is routed and retrieved, then authorized, reranked and selected, given an evidence delivery plan, read by a text or a multimodal reader, and checked for citations before a cited answer or refusal is returned.](docs/article/figures/system_overview.svg)

*Representative corpus-retrieval path, read from top to bottom. Blue boxes are the evidence path this project adds.* Some routes skip retrieval or the reader. The
[full architecture](docs/ARCHITECTURE_AND_TRADEOFFS.md#3-the-request-path) details those paths and the authorization
boundaries.

| Layer | Stack |
|---|---|
| API and interface | FastAPI, Streamlit |
| Search | Qdrant, dense retrieval, BM25 and rank fusion where applicable |
| Embedding and ranking | Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B, CLAP for sound |
| Generation and serving | Qwen3.8-27B via vLLM; MiniCPM-o 4.5 for images, audio, video and speech |
| Operations | Versioned corpus ingestion, health checks, request limits and telemetry |

## What was built

The contribution is in the engineering of the evidence path, not a new foundation model or ranking algorithm.
Each mechanism has a documented failure case, implementation, alternatives and measured trade-offs.

| Engineering contribution | Why it matters |
|---|---|
| [Modality-aware retrieval and delivery](docs/ARCHITECTURE_AND_TRADEOFFS.md#c1-modality-aware-retrieval-and-physical-delivery-of-evidence) | Give relevant images and speech a bounded place in the selected evidence; record what is delivered, partial or withheld. |
| [Temporal media alignment](docs/ARCHITECTURE_AND_TRADEOFFS.md#c2-temporal-alignment-of-audio-and-video) | Align a played audio window with retrieved speech, and track the video stretches sent to the reader; exact event localization remains unresolved. |
| [Request-local citation labels](docs/ARCHITECTURE_AND_TRADEOFFS.md#c3-request-local-citation-labels-with-strict-verification) | Let a reader cite short labels, map them to canonical IDs, and verify citations against authorized, delivered evidence. This is not a semantic grounding check. |
| [Task-aware model orchestration](docs/ARCHITECTURE_AND_TRADEOFFS.md#c4-task-aware-model-orchestration) | Route between text and multimodal readers and avoid some reader calls when the required representation is absent. |
| [Resource-aware profiling and caching](docs/ARCHITECTURE_AND_TRADEOFFS.md#c5-resource-aware-profiling-and-cache-design) | Measure stage-level costs; skip redundant embedding and reranking work without claiming that fewer calls guarantee faster answers. |

## Selected results

The project evaluated the evidence path, answer quality, failure handling and system performance separately.

![Paired qualification results: correct media delivery and supported correctness improved, but ordinary correctness did not clearly change; qualification failed.](docs/article/figures/held_back_run.svg)

*Each row compares the earlier build (blue) with the final build (vermilion) on one measure; lines are 95% Wilson intervals. The delivery measures move apart, while plain correctness overlaps.*

*90 paired cases, benchmark build `37bf532` vs final build `0ade356`; one reply per arm per case.
The implementer had seen the wording of 13 questions. Answer judgments were blinded to the arm and made by an AI.
Plain correctness moved from 46/85 to 49/85 (p = 0.55); mixed-source correct-and-supported answers remained weak
(3/25). [Full qualification results](docs/EVALUATION_SUMMARY.md#q17-does-the-final-build-pass-on-cases-it-had-not-seen).*

**Which build each headline number describes.** Media delivery and supported answers: `37bf532` against `0ade356`, as
above. Cache: `0ade356`, repeats within one process, off by default. CPU tests (under Reproduce): release commit `e7d19d0`, in each of two file orders
([CI run](https://github.com/QiaomuLi150/omni-rag/actions/runs/52203335081)). `main` has changed since, and the live
measurements have not been repeated on it.

| Evaluation area | What the evidence shows |
|---|---|
| Retrieval and authorization | On an earlier build, all 7 reproduced unauthorized media paths were blocked and all 11 approved deliveries retained in offline fault-injection tests. |
| Public-dataset QA | Earlier benchmark build: HotpotQA 47/50, DocVQA 15/25, ViDoRe 12/25, adapted MIT OCW speech 28/40, NExT-GQA 19/35, MultiModalQA 9/30. These are small, AI-judged samples, not scores for the final build. |
| Acoustic retrieval | On 124 locally unused Clotho caption queries over 661 recordings, source-deduplicated window retrieval achieved Hit@10 = 58.9%; first-10-second and recording-mean alternatives were not worse on this sample. Earlier build, CPU only. |
| Caching | On repeated questions, the final build's opt-in reranker cache eliminated 49/49 reranker calls, retaining the same evidence in 69/69 pairs. A separate replay saved 55.6% of calls but only 4.0% of median latency. |
| Performance | Generation dominated latency in the measured shared-GPU deployment. Four concurrent requests raised throughput by 24% but tripled median latency; eight-request capacity was not established. |

[Full evaluation, including failed experiments and denominators](docs/EVALUATION_SUMMARY.md) ·
[Public claims ledger](docs/release/PUBLIC_CLAIMS_LEDGER.md) · [Known limitations](docs/release/KNOWN_LIMITATIONS.md)

## Demonstration

The [real-model demonstration](docs/DEMONSTRATION_GUIDE.md) uses generated files and short spoken recordings:
**8/9 script cases and 7/8 Streamlit cases** had the expected reply shape. Answers were inspected by an AI assistant.

Most cases are **corpus RAG**: files are ingested first and the question is answered from what is retrieved. In
**supplied-media QA** the file comes with the question; the demonstration covers this together with a stored text corpus.

| Workflow | Evidence | Demonstrated behaviour |
|---|---|---|
| Text and page images | Stored corpus | Answer with document or page citation |
| Audio | Stored corpus | Sound retrieval and spoken-content retrieval with time ranges |
| Video | Stored corpus | Correct sign text, **incorrect cited time window** in both runs |
| Image + text | Supplied image and stored corpus | Combined context with a cited answer |
| Unanswerable or invalid requests | Stored corpus; supplied file | Decline missing evidence; reject an invalid attachment before a model call |

The demonstration is not an accuracy benchmark. Joint audio-and-video attachments are unsupported.
[Run the demonstration](docs/DEMONSTRATION_GUIDE.md#run-it) or [open the Streamlit instructions](docs/DEMONSTRATION_GUIDE.md#in-the-page).

## Read

| Start here | What you will find |
|---|---|
| [Project overview](docs/PROJECT_OVERVIEW.md) | Paper-style motivation, problem formulation, architecture, results and limitations |
| [Architecture & trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md) | Component choices, data representations, request paths, eleven design decisions and five engineering contributions |
| [Evaluation summary](docs/EVALUATION_SUMMARY.md) | Twenty-three engineering questions, experiment designs, results, confounds and reproduction scope |

**Engineering articles**

1. [Why Retrieval Success Is Not Enough](docs/article/ARTICLE.md) — debugging the gap between retrieved and delivered evidence.
2. [Speed, Caching and GPU Memory](docs/article/PERFORMANCE_AND_CACHING.md) — profiling reveals the real bottlenecks and why caching saved little latency.
3. [Evaluating Multimodal RAG Beyond Answer Accuracy](docs/article/EVALUATING_BEYOND_ACCURACY.md) — separating correctness, evidence support, refusals and evaluator defects.

## Repository layout

| Folder | What is in it |
|---|---|
| [`api/`](api/) | FastAPI gateway (`api.main`), the loopback prototype API, access control and admission |
| [`src/`](src/) | The system: `gateway/` (request path and controller), `search/` (Qdrant, BM25, corpus registry), `omni/` and `lectures/` (the multi-channel and lecture pipelines), `serving/`, `security/`, `documents/`, `prototype/` |
| [`ui/`](ui/) | Streamlit pages: search, and upload and ask |
| [`scripts/`](scripts/) | Ingestion, index building, the demonstration, service management and the test runner |
| [`config/`](config/) | Runtime settings, model services and the corpus registry |
| [`deploy/`](deploy/) | The MiniCPM-o 4.5 server |
| [`tests/`](tests/), [`acceptance/`](acceptance/) | The CPU test suite; the live acceptance protocols and their tooling |
| [`bench/`](bench/) | Evaluation harness: stand-in models, page and lecture benchmarks, scoring and replay |
| [`research/`](research/) | The numbered development studies, kept for the records that cite them |
| [`docs/`](docs/) | Overview, architecture, evaluation, articles, and release and acceptance records ([index](docs/README.md)) |

## Reproduce the CPU results

Python 3.12; no GPU, model weights or services needed.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
```

Release commit `e7d19d0` recorded 71 boundary tests and 2,842 release-suite passes (69 skipped, 122 deselected);
current `main` runs 2,849.
GitHub Actions runs the suite in both file orders. See [CI](https://github.com/QiaomuLi150/omni-rag/actions) and
[clean-room verification](docs/release/CLEAN_ROOM_VERIFICATION.md).

The CPU suite reproduces tested delivery, authorization, citation and refusal behaviour. The dataset and performance
numbers need data and hardware not included in the repository; GPU serving has not been reproduced on a clean machine.

## Run it

**On a laptop, without a GPU:** `docker compose --profile demo up --build`, then open <http://127.0.0.1:8501>. Stand-in
models replace the real ones, so the page shows the request path, citations and refusals, not model quality
([details](docs/DOCKER_COMPOSE.md#try-it-on-a-laptop-demo-profile)).

Serving needs GPU-backed model services and Qdrant. Model weights are not distributed; the quickstart gives the
pinned revisions.

- [Quickstart](QUICKSTART.md) — configuration, serving, ingestion, APIs and examples
- [Prototype API and Streamlit](docs/PROTOTYPE_QUICKSTART.md)
- [Operations guide](docs/release/PILOT_OPERATIONS.md) — profiles, measured GPU memory, health and limits
- [Configured vs tested deployment](docs/ARCHITECTURE_AND_TRADEOFFS.md#7-configured-reference-and-tested-deployment)

## Other records

[Deployment profile](docs/release/DEPLOYMENT_PROFILE.md) · [Reference reader](docs/release/REFERENCE_READER.md) ·
[Published copy notes](docs/release/PUBLISHED_COPY_NOTES.md) · [Test coverage](docs/release/PUBLIC_TEST_COVERAGE_REPORT.md) ·
[Third-party notices](docs/release/THIRD_PARTY_NOTICES.md) · [Live run records](docs/acceptance/) · [All documents](docs/README.md)

There is no formal independent human review, security audit or certification. This project does not establish
production security, injection resistance, availability, representative final-build accuracy or that the model
actually used delivered evidence.

## Licence

The code in this repository is licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).

One dependency, PyMuPDF, is licensed under AGPL-3.0 or an Artifex commercial licence, so anyone who distributes or
hosts the system with it must meet those terms. Model weights are downloaded from their publishers under their own
licences. See [DATA_RIGHTS_INVENTORY.md](docs/release/DATA_RIGHTS_INVENTORY.md), an engineering inventory and not
legal advice.
