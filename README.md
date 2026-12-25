# Omni-RAG

**Multimodal question answering with citations on self-hosted models, built so that retrieved evidence is not silently
lost, degraded or wrongly authorized before a model receives it.**

Omni-RAG answers questions over text, tables, scanned pages, images, audio and video. It returns an answer that cites
its sources, or says that the evidence is not enough. Retrieval and serving use standard parts (Qdrant, rank fusion, a
reranker, vLLM, FastAPI, Streamlit). The engineering described here is about what happens to evidence between
retrieval and the model.

## The problem

Evidence can be found, ranked and selected, and still never reach a model in a usable form, while every service
reports success. Three cases turned up in this project:

- a reranker scored **blank documents** in place of images while its status said `APPLIED`;
- a folder allow-list **silently removed** legitimate images, and let unapproved files in by other routes;
- a scanned page reached the text reader as an **empty block that could be cited**.

Two more silent losses were corrected later, by reporting them: a scan whose text layer held only its page number
reached the text reader as that number, and text was cut to fit the context budget, both without a word to the caller.

[*When Retrieved Images Never Reach the Model*](docs/article/ARTICLE.md) tells how each was found and what changed.

## The system

```mermaid
flowchart LR
    Q["Question,<br/>attachments"] --> R["Route and<br/>retrieve"]
    R --> K["Authorize,<br/>rerank, select"]
    K --> P["Delivery plan: whole, in part,<br/>or withheld with a reason"]
    P --> T["Qwen3.8-27B<br/>text"]
    P --> O["MiniCPM-o 4.5<br/>images, audio, video"]
    K -. "audio and video:<br/>no delivery record" .-> O
    T --> C["Citation check<br/>or abstention"]
    O --> C
```

Embedding and reranking use `Qwen3-VL` 2B models. Some requests skip retrieval or never reach a reader; all paths are
in [architecture and trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md).

## What was built

- **Evidence-boundary integrity.** A file is authorized wherever it is about to be ranked or read. On the text, image
  and transcript routes, an item the reader cannot take is withheld with a reason and loses its citation token. One
  it gets only in part (text without its page image, or shortened text) is recorded and counted.
- **Seeing where evidence is lost.** Stage counts, per-item delivery records, generation calls counted by role, and a
  recording proxy that hashes what leaves the gateway.
- **Decisions by rule.** Changes were judged by rules fixed before the run. One that answered more questions but also
  answered questions it should have declined was rejected.

## Selected results

| Question | Result | Kind of evidence |
|---|---|---|
| Can unapproved files reach a model? | 7 of 7 reproduced leaks closed; 11 of 11 approved deliveries kept | offline fault injection |
| Did the reranker see the images? (earlier code) | No: 1,845 of 4,000 candidates were tied; 31 with images sent | historical diagnostic |
| Can the text reader be given an image-only page? | 8 of 10 image questions answered (0 without), but correct refusals fell from 5 of 5 to 1 of 5: rejected | synthetic experiment |
| Does the released code work end to end? | 17 of 17 synthetic cases and 7 of 7 page workflows | synthetic acceptance |

**Not established:** answer accuracy of the released readers, latency, behaviour under load, production security, or
whether a model used what it was sent. The live checks are small made-up cases, not a benchmark. It has had no formal
independent review, security audit or certification.

## Read

1. [Project overview](docs/PROJECT_OVERVIEW.md): problem, system, contributions, results and limits
2. [Article](docs/article/ARTICLE.md): how the losses were found
3. [Architecture and trade-offs](docs/ARCHITECTURE_AND_TRADEOFFS.md): request paths, boundaries, design decisions
4. [Evaluation summary](docs/EVALUATION_SUMMARY.md): each experiment with its baseline, denominator and caveats
5. [Claims ledger](PUBLIC_CLAIMS_LEDGER.md) and [known limitations](docs/release/KNOWN_LIMITATIONS.md)

## Reproduce the CPU results

Python 3.12; no GPU, model weights or services.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary  # 71 boundary tests
PYTHON_BIN=python scripts/run_release_suite.sh                     # 2,517 passed, 69 skipped, 122 deselected
```

GitHub Actions runs the suite in both file orders. Environment and counts for the released code:
[clean-room verification](CLEAN_ROOM_VERIFICATION.md).

## Run it

Serving needs GPUs for the model services, and Qdrant. Model weights are not distributed; the quickstart gives the
pinned revisions.

- [Quickstart](QUICKSTART.md): configuration, model serving, ingestion, APIs, example requests, tests
- [Prototype API and Streamlit page](docs/PROTOTYPE_QUICKSTART.md)
- [Demonstration guide](DEMONSTRATION_GUIDE.md): eight walkthrough requests
- [What the live runs used](docs/ARCHITECTURE_AND_TRADEOFFS.md#7-configured-reference-and-tested-deployment), where it
  differs from the reference configuration

## Other records

[Deployment profile](docs/release/DEPLOYMENT_PROFILE.md) · [Reference reader](docs/release/REFERENCE_READER.md) ·
[Published copy notes](docs/release/PUBLISHED_COPY_NOTES.md) · [Test coverage](PUBLIC_TEST_COVERAGE_REPORT.md) ·
[Third-party notices](docs/release/THIRD_PARTY_NOTICES.md) · [Live run records](docs/acceptance/)

## Licence

No project licence has been selected. One dependency, PyMuPDF, is dual-licensed (AGPL-3.0 or Artifex commercial); see
[DATA_RIGHTS_INVENTORY.md](DATA_RIGHTS_INVENTORY.md), an engineering inventory and not legal advice. Model weights are
downloaded from their publishers under their own licences.
