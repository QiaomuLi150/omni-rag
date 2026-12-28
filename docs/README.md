# Documentation

Start with the [project overview](PROJECT_OVERVIEW.md), then the [architecture](ARCHITECTURE_AND_TRADEOFFS.md) and
the [evaluation summary](EVALUATION_SUMMARY.md). Everything else is a record that those three link to.

## Read

| Document | What it covers |
|---|---|
| [System design brief](SYSTEM_DESIGN_BRIEF.md) | 5–10 minute overview: problem, architecture, trade-offs, evaluation and next steps |
| [Project overview](PROJECT_OVERVIEW.md) | Motivation, the system, results, trade-offs and limits |
| [Architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md) | Components, ingestion, the request path, authorization, design decisions, contributions C1–C5 |
| [Evaluation summary](EVALUATION_SUMMARY.md) | Each engineering question with its build, denominator and caveats |
| [Why Retrieval Success Is Not Enough](article/ARTICLE.md) | How each evidence loss was found and fixed |
| [Evaluating Multimodal RAG Beyond Answer Accuracy](article/EVALUATING_BEYOND_ACCURACY.md) | Scoring support delivered, not only correct answers |
| [Speed, Caching and GPU Memory](article/PERFORMANCE_AND_CACHING.md) | Where time and memory go, and what a cache does not buy |
| [Figures](article/figures/) | The figures and the script that draws them from the repository's data |

## Run

| Document | What it covers |
|---|---|
| [Quickstart](../QUICKSTART.md) | Configuration, model serving, ingestion, APIs and tests |
| [Prototype API and Streamlit page](PROTOTYPE_QUICKSTART.md) | Uploading a corpus and asking through the page |
| [Demonstration guide](DEMONSTRATION_GUIDE.md) | Nine requests over text, pages, sound, speech and video |
| [Demonstration recording](demo/README.md) | The animation and screenshots of the page, and where they come from |
| [Operator runbook](RUNBOOK.md) | How a request is handled, services, settings, the API, health and metrics, exposing the API |
| [Pilot operations](release/PILOT_OPERATIONS.md) | Profiles, measured GPU memory, health and limits |
| [Deployment profile](release/DEPLOYMENT_PROFILE.md) and [reference reader](release/REFERENCE_READER.md) | The configured reference and what the live runs used |
| [Environment](release/ENVIRONMENT.md) | Python runtime, dependencies and GPU placement |

## Check the claims

| Document | What it covers |
|---|---|
| [Public claims ledger](release/PUBLIC_CLAIMS_LEDGER.md) | Every published number with its denominator, artifact and classification |
| [Known limitations](release/KNOWN_LIMITATIONS.md) | What the release does not do or establish |
| [Clean-room verification](release/CLEAN_ROOM_VERIFICATION.md) | How a release tree is checked, with the counts of each run |
| [Test suites](release/TEST_SUITES.md) and [test coverage](release/PUBLIC_TEST_COVERAGE_REPORT.md) | What the CPU suite covers and what it leaves out |
| [Publication evidence](release/PUBLICATION_EVIDENCE.md) | The boundary fault injection and request-safety corrections |
| [Published copy notes](release/PUBLISHED_COPY_NOTES.md) | How this copy differs from the development records |
| [Live acceptance records](acceptance/) | Protocols, results and model-call traces of the live runs |

## Rights

[Data-rights inventory](release/DATA_RIGHTS_INVENTORY.md) · [Third-party notices](release/THIRD_PARTY_NOTICES.md) ·
[Audio encoder provenance](release/AUDIO_ENCODER_PROVENANCE.md)
