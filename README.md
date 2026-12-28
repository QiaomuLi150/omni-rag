# Omni-RAG

**Self-hosted multimodal RAG with evidence-aware retrieval, delivery and citations.**

Omni-RAG brings **text, documents and images, audio, and video** into an end-to-end retrieval-augmented generation
pipeline. It addresses a practical failure mode in multimodal AI systems: retrieving the right source does not
guarantee that the right evidence reaches the model, or that the answer is supported by it.

[Project overview](docs/PROJECT_OVERVIEW.md) · [Architecture & trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md) ·
[Evaluation](docs/EVALUATION_SUMMARY.md) · [Live demonstration](docs/DEMONSTRATION_GUIDE.md) · [Engineering article](docs/article/ARTICLE.md)

| Correct media delivered | Correct with required support delivered | CPU release suite |
| :---: | :---: | :---: |
| **22/60 → 38/60** | **38/84 → 49/84** | **2,842 passed** |

The first two results compare the benchmark and final builds on a 90-case qualification cohort; answer judgments
are AI-assisted, not human-reviewed. The final build passed **13/18 qualification thresholds and did not qualify**.
The CPU count is from the [published release CI run](https://github.com/QiaomuLi150/omni-rag/actions/runs/52203335081)
in each of two file orders.

> **Release status:** research prototype, not production-ready. Mixed-source answering, temporal citations and
> GPU memory remain important limitations. See the [evaluation verdict](docs/EVALUATION_SUMMARY.md#verdict-first).

## The problem

A RAG pipeline can retrieve the right item, rank it and select it, yet send an empty block, omit its image or play
the wrong part of a recording. Every service can report success while the reader lacks the evidence it needs.

In our experiments, images arrived at a reranker as blank documents; selected scans reached a text reader as
empty, citable blocks; and 8 of 9 correct answers on a mixed-modality dataset lacked the supporting picture.
Omni-RAG separates **retrieval, selection, physical delivery and generation** so these failures can be diagnosed
rather than hidden behind an answer-quality score.

## The system

![System overview: ingestion segments and embeds text, pages, images, audio and video into Qdrant; a request is routed and retrieved, then authorized and reranked, given a delivery plan, read by a text or a media reader, and checked for citations.](docs/article/figures/system_overview.svg)

*The corpus-retrieval path, numbered as in the architecture document. Blue stages carry the evidence-path
mechanisms listed under [What was built](#what-was-built) (C1–C5); green locks mark the stages that check every media
reference against the approved folders; orange exits return without calling a reader. The model services run as
separate processes.* Some routes skip retrieval or the reader. The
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

| Workflow | Demonstrated behaviour |
|---|---|
| Stored text and page images | Answer with document or page citation |
| Stored audio | Sound retrieval and spoken-content retrieval with time ranges |
| Stored video | Correct sign text, **incorrect cited time window** in both runs |
| Attached image + stored text | Combined context with a cited answer |
| Unanswerable or invalid requests | Decline missing evidence; reject an invalid attachment before a model call |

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

The published release recorded 71 boundary tests and 2,842 release-suite passes (69 skipped, 122 deselected).
GitHub Actions runs the suite in both file orders. See [CI](https://github.com/QiaomuLi150/omni-rag/actions) and
[clean-room verification](docs/release/CLEAN_ROOM_VERIFICATION.md).

The CPU suite reproduces tested delivery, authorization, citation and refusal behaviour. The dataset and performance
numbers need data and hardware not included in the repository; GPU serving has not been reproduced on a clean machine.

## Run it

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

No project licence has been selected, so no permission to reuse the code is granted. One dependency, PyMuPDF, is
dual-licensed (AGPL-3.0 or Artifex commercial); see [DATA_RIGHTS_INVENTORY.md](docs/release/DATA_RIGHTS_INVENTORY.md), an
engineering inventory and not legal advice. Model weights are downloaded from their publishers under their own
licences.
