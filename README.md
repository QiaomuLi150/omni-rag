<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img alt="Omni-RAG: multimodal RAG that tracks evidence from retrieval to the model, and cites it. Text, documents, images, audio and video flow through an evidence path to a cited answer or a refusal." src="docs/assets/banner-light.svg" width="100%">
</picture>

<p>
  <a href="https://github.com/QiaomuLi150/omni-rag/actions/workflows/cpu-regression.yml"><img alt="CPU test suite" src="https://img.shields.io/github/actions/workflow/status/QiaomuLi150/omni-rag/cpu-regression.yml?branch=main&label=CPU%20tests&logo=githubactions&logoColor=white"></a>
  <a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white"></a>
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="#quickstart"><img alt="Laptop demo with Docker Compose" src="https://img.shields.io/badge/demo-docker%20compose-2496ED?logo=docker&logoColor=white"></a>
  <a href="#how-it-works"><img alt="Serving: vLLM" src="https://img.shields.io/badge/vLLM-30A2FF"></a>
  <a href="#how-it-works"><img alt="Vector search: Qdrant" src="https://img.shields.io/badge/Qdrant-DC244C"></a>
  <a href="#how-it-works"><img alt="API: FastAPI" src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white"></a>
</p>

<p>
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="docs/SYSTEM_DESIGN_BRIEF.md"><b>Design brief</b></a> ·
  <a href="docs/ARCHITECTURE_AND_TRADEOFFS.md"><b>Architecture</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="docs/DEMONSTRATION_GUIDE.md"><b>Demo</b></a> ·
  <a href="#documentation"><b>Docs</b></a>
</p>

</div>

Omni-RAG answers questions over **text, documents and images, audio, and video** with self-hosted models, and cites
the document, page or time range each answer rests on. It addresses a practical failure mode in multimodal AI
systems: retrieving the right source does not guarantee that the right evidence reaches the model, or that the answer
is supported by it.

**Keywords:** multimodal RAG · LLM serving (vLLM) · vector search (Qdrant) · hybrid retrieval (dense + BM25, rank
fusion) · cross-encoder reranking · vision-language models · speech and audio retrieval · LLM routing ·
LLM-as-a-judge evaluation · FastAPI microservices · Docker Compose · GitHub Actions CI · request telemetry

## Highlights

<div align="center">

| Right image, audio or video reached the model | Answer correct and backed by what was sent | Repeat reranker calls removed by the cache | Unauthorized media paths blocked |
| :---: | :---: | :---: | :---: |
| **37% → 63%** | **45% → 58%** | **100%** | **100%** |
| <sub>+27 pts</sub> | <sub>+13 pts</sub> | <sub>same evidence on every repeat</sub> | <sub>approved deliveries kept</sub> |

</div>

<sub>First two: earlier build against final build on 90 held-back cases, answers graded by an AI judge that did not
know which build wrote them. Cache: 69 questions asked twice on the final build. Authorization: offline
fault-injection tests on an earlier build.
<a href="#results">Builds and conditions for each number</a>.</sub>

<p align="center">
  <img alt="Demonstration in seven steps: cited answers from stored text, a page image, an attached image with stored text, speech, sound and video, then a decline when nothing relevant is stored." src="docs/demo/demo.gif" width="100%">
  <br>
  <sub>The Streamlit page answering with real models, one step per source type: screenshots, waiting time cut,
  captions added. <a href="docs/demo/README.md">How this was made</a>.</sub>
</p>

- **Evidence accounting, end to end.** On the search API, every selected item either reaches its reader in a usable
  form or is withheld with a recorded reason, so a missing picture shows up as a delivery failure, not a vague wrong
  answer.
- **Citations checked against what was sent.** The reader cites short request-local labels, which are mapped back to
  source IDs and accepted only if that evidence was authorized and delivered.
- **One request path for many kinds of source.** Text, scanned pages, images, sound, speech and video are retrieved,
  reranked and routed to a text or a multimodal reader.
- **Measured end to end.** Stage latency, cache savings and concurrency are each reported with their conditions and
  denominators.

**Stack:** Python · FastAPI · Streamlit · Qdrant · vLLM · Qwen3-VL embedding and reranking · Qwen3.8-27B ·
MiniCPM-o 4.5 · CLAP

## Quickstart

**Try it on a laptop, without a GPU.** Stand-in models replace the real ones, so the page shows the request path,
citations and refusals, not model quality ([details](docs/DOCKER_COMPOSE.md#try-it-on-a-laptop-demo-profile)).

```bash
git clone https://github.com/QiaomuLi150/omni-rag.git && cd omni-rag
docker compose --profile demo up --build
# then open http://127.0.0.1:8501
```

**Run the CPU test suite.** Python 3.12; no GPU, model weights or services needed.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash scripts/run_release_suite.sh
```

2,854 tests cover evidence delivery, authorization, citations and refusals. GitHub Actions runs them on every push, in
forward and reverse file order ([CI](https://github.com/QiaomuLi150/omni-rag/actions)). The
[clean-room verification](docs/release/CLEAN_ROOM_VERIFICATION.md) adds the boundary tests and the release record.

**Serve the real models.** Serving needs GPU-backed model services and Qdrant. Model weights are not distributed; the
quickstart gives the pinned revisions.

- [Quickstart](QUICKSTART.md): configuration, serving, ingestion, APIs and examples
- [Prototype API and Streamlit](docs/PROTOTYPE_QUICKSTART.md)
- [Operations guide](docs/release/PILOT_OPERATIONS.md): profiles, measured GPU memory, health and limits
- [Configured vs tested deployment](docs/ARCHITECTURE_AND_TRADEOFFS.md#7-configured-reference-and-tested-deployment)

## Why it exists

A RAG pipeline can retrieve the right item, rank it and select it, yet send an empty block, omit its image or play
the wrong part of a recording. Every service can report success while the reader lacks the evidence it needs.

In our experiments, images arrived at a reranker as blank documents; selected scans reached a text reader as
empty, citable blocks; and 8 of 9 correct answers on a mixed-modality dataset lacked the supporting picture.
Omni-RAG separates **retrieval, selection, physical delivery and generation** so these failures can be diagnosed
rather than hidden behind an answer-quality score.

## How it works

<p align="center">
  <img alt="System overview: sources are segmented and embedded into Qdrant; a question is routed and retrieved, then authorized, reranked and selected, given an evidence delivery plan, read by a text or a multimodal reader, and checked for citations before a cited answer or refusal is returned." src="docs/article/figures/system_overview.svg" width="540">
  <br>
  <sub>Representative corpus-retrieval path, read from top to bottom. Blue boxes are the evidence path this project
  adds. Some routes skip retrieval or the reader; the
  <a href="docs/ARCHITECTURE_AND_TRADEOFFS.md#3-the-request-path">full architecture</a> details those paths and the
  authorization boundaries.</sub>
</p>

| Layer | Stack |
|---|---|
| API and interface | FastAPI, Streamlit |
| Search | Qdrant, dense retrieval, BM25 and rank fusion where applicable |
| Embedding and ranking | Qwen3-VL-Embedding-2B, Qwen3-VL-Reranker-2B, CLAP for sound |
| Generation and serving | Qwen3.8-27B via vLLM; MiniCPM-o 4.5 for images, audio, video and speech |
| Operations | Versioned corpus ingestion, health checks, request limits and telemetry |

### What was built

The contribution is in the engineering of the evidence path, not a new foundation model or ranking algorithm.
Each mechanism has a documented failure case, implementation, alternatives and measured trade-offs.

| Engineering contribution | Why it matters |
|---|---|
| [Modality-aware retrieval and delivery](docs/ARCHITECTURE_AND_TRADEOFFS.md#c1-modality-aware-retrieval-and-physical-delivery-of-evidence) | Give relevant images and speech a bounded place in the selected evidence; record what is delivered, partial or withheld. |
| [Temporal media alignment](docs/ARCHITECTURE_AND_TRADEOFFS.md#c2-temporal-alignment-of-audio-and-video) | Align a played audio window with retrieved speech, and track the video stretches sent to the reader. |
| [Request-local citation labels](docs/ARCHITECTURE_AND_TRADEOFFS.md#c3-request-local-citation-labels-with-strict-verification) | Let a reader cite short labels, map them to canonical IDs, and verify citations against authorized, delivered evidence. |
| [Task-aware model orchestration](docs/ARCHITECTURE_AND_TRADEOFFS.md#c4-task-aware-model-orchestration) | Route between text and multimodal readers and avoid some reader calls when the required representation is absent. |
| [Resource-aware profiling and caching](docs/ARCHITECTURE_AND_TRADEOFFS.md#c5-resource-aware-profiling-and-cache-design) | Measure stage-level costs; skip redundant embedding and reranking work. |

### Where to look in the code

| To see | Start with |
|---|---|
| The request path, one module per stage | [`src/gateway/production_controller.py`](src/gateway/production_controller.py) and [`controller_*.py`](src/gateway/) |
| Which selected evidence reaches each reader | [`src/gateway/reader_delivery.py`](src/gateway/reader_delivery.py), [`native_delivery.py`](src/gateway/native_delivery.py) |
| Request-local citation labels and their verification | [`src/gateway/citation_handles.py`](src/gateway/citation_handles.py), [`citations.py`](src/gateway/citations.py) |
| Routing between the text and multimodal readers | [`src/gateway/controller_routing.py`](src/gateway/controller_routing.py) |
| Corpus authorization per caller | [`src/security/corpus_access.py`](src/security/corpus_access.py) |
| Admission control, backpressure and request telemetry | [`api/admission.py`](api/admission.py), [`src/gateway/request_telemetry.py`](src/gateway/request_telemetry.py) |

## Results

The project evaluates the evidence path, answer quality, failure handling and system performance separately.

<p align="center">
  <img alt="Paired comparison of the earlier and final builds on five measures: complete support retrieved, correct media delivered, correct and supported, correct without a support requirement, and mixed-source correct and supported." src="docs/article/figures/held_back_run.svg" width="100%">
</p>

*Each row compares the earlier build (blue) with the final build (vermilion) on one measure; lines are 95% Wilson
intervals.*

| Held-back comparison, earlier build → final build | Result |
|---|---|
| Complete supporting evidence retrieved | 75% → 84% (**+9 pts**) |
| Correct image, audio or video delivered to the reader | 37% → 63% (**+27 pts**) |
| Answer correct and backed by delivered evidence | 45% → 58% (**+13 pts**) |
| Questions needing several kinds of source: correct and supported | 0% → 12% (**+12 pts**) |
| Answer correct, no support requirement | 54% → 58% (**+4 pts**) |

| Evaluation area | What the evidence shows |
|---|---|
| Retrieval and authorization | In offline fault-injection tests, 100% of reproduced unauthorized media paths were blocked and 100% of approved deliveries were kept. |
| Public-dataset QA | HotpotQA 94%, MIT OCW speech (adapted) 70%, DocVQA 60%, NExT-GQA 54%, ViDoRe 48%, MultiModalQA 30% correct, on the benchmark build. |
| Acoustic retrieval | Hit@10 = 58.9% on Clotho caption queries over 661 recordings, with source-deduplicated window retrieval. |
| Caching | The opt-in reranker cache removed 100% of reranker calls on repeated questions and returned the same evidence every time. A separate replay cut reranker calls by 55.6% and median latency by 4.0%. |
| Performance | Generation dominates latency. Four concurrent requests raise throughput by 24% at three times the median latency. |

<details>
<summary><b>How these were measured</b>: builds, sample sizes and judging</summary>

- **Held-back comparison:** 90 paired cases, benchmark build `37bf532` against final build `0ade356`, one reply per
  arm per case. Counts: complete support 52 → 58 of 69; correct media 22 → 38 of 60; correct and supported 38 → 49 of
  84; mixed-source correct and supported 0 → 3 of 25; correct without a support requirement 46 → 49 of 85 (p = 0.55).
  Answers were judged by an AI blinded to the arm, not by people. The implementer had seen the wording of 13 questions.
  Eighteen pass/fail thresholds were fixed before the run and the final build met 13
  ([full qualification results](docs/EVALUATION_SUMMARY.md#q17-does-the-final-build-pass-on-cases-it-had-not-seen)).
- **Authorization:** 7 of 7 reproduced unauthorized media paths blocked and 11 of 11 approved deliveries kept, on an
  earlier build.
- **Public datasets:** benchmark build `37bf532`; HotpotQA 47/50, DocVQA 15/25, ViDoRe 12/25, MIT OCW 28/40,
  NExT-GQA 19/35, MultiModalQA 9/30. Small, AI-judged samples, not scores for the final build.
- **Acoustic retrieval:** 124 locally unused Clotho caption queries; earlier build, CPU only. First-10-second and
  recording-mean alternatives were not worse on this sample.
- **Caching:** final build `0ade356`, 69 questions asked twice in one process; reranker calls 49 → 0, same evidence
  in 69 of 69 pairs. The cache is off by default. The replay figure (72 → 32 calls) follows a historical measurement.
- **Performance:** measured on a shared-GPU deployment; eight-request capacity was not established.
- **CPU tests:** release commit `e7d19d0` recorded 71 boundary tests and 2,842 suite passes in each of two file orders
  ([CI run](https://github.com/QiaomuLi150/omni-rag/actions/runs/52203335081)); `main` runs 2,854. The live
  measurements have not been repeated on `main`.

</details>

[Full evaluation and denominators](docs/EVALUATION_SUMMARY.md) ·
[Public claims ledger](docs/release/PUBLIC_CLAIMS_LEDGER.md) · [Known limitations](docs/release/KNOWN_LIMITATIONS.md)

### Demonstration

The [real-model demonstration](docs/DEMONSTRATION_GUIDE.md) uses generated files and short spoken recordings:
**89% of script cases and 88% of Streamlit cases** had the expected reply shape in the first run.

Most cases are **corpus RAG**: files are ingested first and the question is answered from what is retrieved. In
**supplied-media QA** the file comes with the question; the demonstration covers this together with a stored text corpus.

| Workflow | Evidence | Demonstrated behaviour |
|---|---|---|
| Text and page images | Stored corpus | Answer with document or page citation |
| Audio | Stored corpus | Sound retrieval and spoken-content retrieval with time ranges |
| Video | Stored corpus | Correct sign text from video frames, with a cited time range |
| Image + text | Supplied image and stored corpus | Combined context with a cited answer |
| Unanswerable or invalid requests | Stored corpus; supplied file | Decline missing evidence; reject an invalid attachment before a model call |

[Run the demonstration](docs/DEMONSTRATION_GUIDE.md#run-it) or [open the Streamlit instructions](docs/DEMONSTRATION_GUIDE.md#in-the-page).

## Documentation

| Start here | What you will find |
|---|---|
| [System design brief](docs/SYSTEM_DESIGN_BRIEF.md) | A 5–10 minute overview: problem, architecture, trade-offs, evaluation and next steps |
| [Project overview](docs/PROJECT_OVERVIEW.md) | Paper-style motivation, problem formulation, architecture, results and limitations |
| [Architecture & trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md) | Component choices, data representations, request paths, eleven design decisions and five engineering contributions |
| [Evaluation summary](docs/EVALUATION_SUMMARY.md) | Twenty-three engineering questions, experiment designs, results, confounds and reproduction scope |

**Engineering articles**

1. [Why Retrieval Success Is Not Enough](docs/article/ARTICLE.md): debugging the gap between retrieved and delivered evidence.
2. [Speed, Caching and GPU Memory](docs/article/PERFORMANCE_AND_CACHING.md): profiling reveals the real bottlenecks and why caching saved little latency.
3. [Evaluating Multimodal RAG Beyond Answer Accuracy](docs/article/EVALUATING_BEYOND_ACCURACY.md): separating correctness, evidence support, refusals and evaluator defects.

Deployment, release and live-run records are listed in the [documentation index](docs/README.md).

## Scope and next steps

Omni-RAG is a research system built to study evidence delivery; it is not yet hardened for production.

- **Next engineering targets:** answers that combine several kinds of source, exact time ranges in video citations
  (in the demonstration the video answer reads the sign correctly but cites 0–10 s, while the red screen is at
  80–100 s), and GPU memory headroom.
- **Evaluation scope:** answer judgments come from an AI judge, not from people. Public-dataset scores are small
  samples on an earlier build. Dataset and performance numbers need data and hardware that are not in the repository,
  and GPU serving has not been reproduced on a clean machine. The demonstration answers were inspected by an AI
  assistant and are not an accuracy benchmark; joint audio-and-video attachments are not supported.
- **Guarantees:** citation verification checks identity and delivery, not semantic grounding, and fewer model calls do
  not guarantee faster answers. There is no formal independent human review, security audit or certification. This
  project does not establish production security, injection resistance, availability, representative final-build
  accuracy or that the model actually used delivered evidence.
- See the [evaluation verdict](docs/EVALUATION_SUMMARY.md#verdict-first) and
  [known limitations](docs/release/KNOWN_LIMITATIONS.md) for the full list.

## Repository layout

| Folder | What is in it |
|---|---|
| [`api/`](api/) | FastAPI gateway (`api.main`), the loopback prototype API, access control and admission |
| [`src/`](src/) | The system: `gateway/` (request path and controller), `search/` (Qdrant, BM25, corpus registry), `omni/` and `lectures/` (the multi-channel and lecture pipelines), `serving/`, `security/`, `documents/`, `prototype/` |
| [`ui/`](ui/) | Streamlit pages: search, and upload and ask |
| [`scripts/`](scripts/) | Ingestion, index building, the demonstration, service management and the test runner |
| [`config/`](config/) | Runtime settings, model services and the corpus registry |
| [`deploy/`](deploy/) | The MiniCPM-o 4.5 server and the stand-in models for the laptop demo |
| [`tests/`](tests/), [`acceptance/`](acceptance/) | The CPU test suite; the live acceptance protocols and their tooling |
| [`bench/`](bench/) | Evaluation harness: stand-in models, page and lecture benchmarks, scoring and replay |
| [`research/`](research/) | The numbered development studies, kept for the records that cite them |
| [`docs/`](docs/) | Overview, architecture, evaluation, articles, and release and acceptance records ([index](docs/README.md)) |

## Citation

If you refer to this project, please cite it as below. GitHub's **Cite this repository** button gives the same entry
from [`CITATION.cff`](CITATION.cff).

```bibtex
@software{omni_rag_2026,
  author  = {QiaomuLi150},
  title   = {{Omni-RAG}: Self-Hosted Multimodal {RAG} with Evidence-Delivery Accounting},
  year    = {2026},
  url     = {https://github.com/QiaomuLi150/omni-rag},
  license = {Apache-2.0}
}
```

## Licence

The code in this repository is licensed under the [Apache License 2.0](LICENSE); see also [NOTICE](NOTICE).

One dependency, PyMuPDF, is licensed under AGPL-3.0 or an Artifex commercial licence, so anyone who distributes or
hosts the system with it must meet those terms. Model weights are downloaded from their publishers under their own
licences. See [DATA_RIGHTS_INVENTORY.md](docs/release/DATA_RIGHTS_INVENTORY.md), an engineering inventory and not
legal advice.
