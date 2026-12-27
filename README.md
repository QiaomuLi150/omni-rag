# Omni-RAG

**A research prototype for multimodal question answering with citations on self-hosted models, built around one
question: does the evidence that was retrieved actually reach the model?**

Omni-RAG answers questions over text, tables, scanned pages, images, audio and video. It returns an answer that cites
its sources, or says that the evidence is not enough. Retrieval and serving use standard parts (Qdrant, rank fusion, a
reranker, vLLM, FastAPI, Streamlit). The engineering here is about what happens to evidence between retrieval and the
model, and about measuring it.

> **Status: research prototype, not a qualified production system.** The final build failed its qualification on
> held-back cases (13 of 18 preset thresholds passed). Questions that need several kinds of source are weak, GPU
> memory is a real operating limit, and no security or availability claim is made.
> [What that means](docs/EVALUATION_SUMMARY.md#verdict-first).

## The problem

Evidence can be found, ranked and selected, and still never reach a model in a usable form, while every service
reports success. Cases that turned up in this project:

- a reranker scored **blank documents** in place of images while its status said `APPLIED`;
- a folder allow-list **silently removed** legitimate images, and let unapproved files in by other routes;
- a scanned page reached the text reader as an **empty block that could be cited**;
- the audio that was played usually **did not contain the sentence** shown beside it (3 of 25 replies did);
- **8 of 9 correct answers** on a public mixed-modality set came without the supporting picture.

[*Why Retrieval Success Is Not Enough*](docs/article/ARTICLE.md) tells how each was found and what changed.

## The system

```mermaid
flowchart LR
    I["Ingest: passages, pages,<br/>sound and video windows,<br/>speech passages"] --> V[("Qdrant")]
    Q["Question,<br/>attachments"] --> R["Route and<br/>hybrid retrieval"]
    V --> R
    R --> K["Authorize, rerank,<br/>bounded place per modality"]
    K --> P["Delivery plan: whole, in part,<br/>or withheld with a reason"]
    P --> T["Qwen3.8-27B<br/>text"]
    P --> O["MiniCPM-o 4.5<br/>images, audio, video"]
    T --> C["Strict citation check<br/>or abstention"]
    O --> C
```

Embedding and reranking use `Qwen3-VL` 2B models; sound is searched with CLAP. Some requests skip retrieval or never
reach a reader; all paths are in [architecture and trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md).

## What was built

Each links to its problem, earlier failure, alternatives, measurements, costs and reproduction steps.

1. [Modality-aware retrieval and physical delivery](docs/ARCHITECTURE_AND_TRADEOFFS.md#c1-modality-aware-retrieval-and-physical-delivery-of-evidence):
   nothing is citable that was not sent.
2. [Temporal alignment of audio and video](docs/ARCHITECTURE_AND_TRADEOFFS.md#c2-temporal-alignment-of-audio-and-video):
   play the window that holds the words; cite the stretches of video shown.
3. [Citation labels with strict verification](docs/ARCHITECTURE_AND_TRADEOFFS.md#c3-request-local-citation-labels-with-strict-verification):
   short labels for the model, exact IDs for the check.
4. [Task-aware model orchestration](docs/ARCHITECTURE_AND_TRADEOFFS.md#c4-task-aware-model-orchestration): two readers,
   and no call to a model that could only invent.
5. [Resource-aware profiling and caching](docs/ARCHITECTURE_AND_TRADEOFFS.md#c5-resource-aware-profiling-and-cache-design):
   where time and memory go, and what a cache does not buy.

## Selected results

Three different builds and several kinds of evidence; do not combine rows.

| Question | Result | Build and evidence |
|---|---|---|
| Can unapproved files reach a model? | 7 of 7 reproduced leaks closed; 11 of 11 approved deliveries kept | earlier build, offline fault injection |
| Did the fixes change delivery on unseen cases? | complete support 52 → 58 of 69; correct media sent 22 → 38 of 60; plain correctness 46 → 49 of 85 (no clear change) | final build, 90 held-back cases, AI-judged |
| Did the final build qualify? | **No**, 13 of 18 thresholds | the same run |
| How often are public-data questions answered? | text 47/50, page images 15/25, lectures 28/40, video 19/35, mixed 9/30 | earlier build, AI-judged, not human review |
| Where does the time go? | generation; median 7.0 s on a busy shared GPU, 2.9 s on 34 questions with it free | final build, one evening |
| What does the reranker cache buy? | 55.6% fewer calls in a replay, 4.0% lower median | final build |

**Not established:** accuracy judged by people, accuracy of this build on public datasets, an availability or
concurrency level, resistance to prompt injection, production security, or whether a model used what it was sent.
There has been no formal independent review, security audit or certification.

## Read

1. [Project overview](docs/PROJECT_OVERVIEW.md): motivation, system, results, trade-offs and limits
2. [Article](docs/article/ARTICLE.md): why retrieval success is not enough
3. [Architecture and trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md): request paths, design decisions, contributions
4. [Evaluation summary](docs/EVALUATION_SUMMARY.md): each engineering question with its build, denominator and caveats
5. Shorter pieces: [speed, caching and GPU memory](docs/article/PERFORMANCE_AND_CACHING.md) and
   [evaluating beyond answer accuracy](docs/article/EVALUATING_BEYOND_ACCURACY.md)
6. [Claims ledger](PUBLIC_CLAIMS_LEDGER.md) and [known limitations](docs/release/KNOWN_LIMITATIONS.md)

## Reproduce the CPU results

Python 3.12; no GPU, model weights or services.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary  # 71 boundary tests
PYTHON_BIN=python scripts/run_release_suite.sh                     # 2,842 passed, 69 skipped, 122 deselected
```

GitHub Actions runs the suite in both file orders. Environment and counts:
[clean-room verification](CLEAN_ROOM_VERIFICATION.md).

This reproduces delivery, authorization, citation and refusal behaviour. The dataset and performance numbers need data
and hardware that are not in this repository.

## Run it

Serving needs GPUs for the model services, and Qdrant. Model weights are not distributed; the quickstart gives the
pinned revisions.

- [Quickstart](QUICKSTART.md): configuration, model serving, ingestion, APIs, example requests, tests
- [Prototype API and Streamlit page](docs/PROTOTYPE_QUICKSTART.md)
- [Demonstration guide](DEMONSTRATION_GUIDE.md): nine requests over text, pages, sound, speech and video, including
  three that must be refused
- [Operations](docs/release/PILOT_OPERATIONS.md): profiles, measured GPU memory, health, limits
- [What the live runs used](docs/ARCHITECTURE_AND_TRADEOFFS.md#7-configured-reference-and-tested-deployment), where it
  differs from the reference configuration

## Other records

[Deployment profile](docs/release/DEPLOYMENT_PROFILE.md) · [Reference reader](docs/release/REFERENCE_READER.md) ·
[Published copy notes](docs/release/PUBLISHED_COPY_NOTES.md) · [Test coverage](PUBLIC_TEST_COVERAGE_REPORT.md) ·
[Third-party notices](docs/release/THIRD_PARTY_NOTICES.md) · [Live run records](docs/acceptance/)

## Licence

No project licence has been selected, so no permission to reuse the code is granted. One dependency, PyMuPDF, is
dual-licensed (AGPL-3.0 or Artifex commercial); see [DATA_RIGHTS_INVENTORY.md](DATA_RIGHTS_INVENTORY.md), an
engineering inventory and not legal advice. Model weights are downloaded from their publishers under their own
licences.
