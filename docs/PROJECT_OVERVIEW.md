# Omni-RAG: keeping retrieved evidence intact up to the model

A project overview: the problem, the system, what was done, what the evidence shows, and what it does not. This is
an engineering project report on a research prototype. It has not been peer reviewed, it is not a qualified
production system, and no new retrieval or ranking algorithm is claimed.

[Repository home](../README.md) · [Architecture & trade-offs](ARCHITECTURE_AND_TRADEOFFS.md) ·
[Evaluation](EVALUATION_SUMMARY.md) · [Live demonstration](DEMONSTRATION_GUIDE.md) · [Engineering articles](../README.md#documentation)

## Summary

Omni-RAG answers questions over text, tables, scanned pages, images, audio and video, with citations, on
self-hosted models. Building it showed that evidence can be retrieved, ranked and selected and then be lost,
degraded or wrongly authorized before a model receives it, while every service reports success. Much of the work
makes those boundaries explicit and then improves what crosses them: files are authorized wherever they are about to
be ranked or read; whatever a reader cannot take is withheld with a reason and cannot be cited; pictures, spoken
passages and video moments are given a bounded place and checked from the bytes actually sent.

The measured picture is mixed. On held-back cases the final build delivered much more of the needed evidence
(correct media 22 → 38 of 60) but showed no clear change in plain answer correctness (46 → 49 of 85), stayed weak on
questions needing several kinds of source (3 of 25), and **did not pass its qualification** (13 of 18 thresholds).
On public datasets, judged by an AI on an earlier build, results range from 47 of 50 (text) to 9 of 30 (mixed
text, table and image), and 8 of those 9 came without the supporting picture. Latency is set by answer generation on
shared GPUs, and GPU memory is the operating limit.

## 1. Motivation and challenges

Much of what people ask about is not only text: tables, scanned pages, figures, images, recordings. The aim was an
answer that names its source, or a statement that the evidence is not enough, from models run in-house over private
corpora of text, images, audio and video. That raises problems a text-only pipeline does not have:

| Challenge | Question the system has to answer |
|---|---|
| Heterogeneous retrieval | Can one question find a passage, a picture, a sound and a spoken sentence? |
| Evidence selection | Which few items take the reader's limited places? |
| Physical delivery | Did the reader receive the picture or recording, or only a stub of it? |
| Temporal localization | Is the moment that was played the moment the evidence came from? |
| Model routing | Which model can actually answer this, and is it worth calling? |
| Citation verification | Does every cited item correspond to something delivered? |
| Reliability | Are refusals, failures and partial delivery reported as what they are? |
| Resource constraints | What fits on shared GPUs, and what is worth optimising? |

The focus on these boundaries was not the starting point. The project began as a multimodal question-answering
system, and three findings during development turned it this way:

1. a reranking comparison that would not repeat, because images without text had arrived as blank documents;
2. a media allow-list that had silently removed legitimate images, and also let through files that arrived later or
   under another name;
3. a scanned page that was retrieved, ranked and selected, and then reached the reader as an empty block that
   could be cited.

## 2. Problem formulation

"The answer was wrong" covers four different faults.

| Fault | The needed evidence… | How it showed here | If it is mistaken for another |
|---|---|---|---|
| **Retrieval failure** | never becomes a candidate | supporting images retrieved 0 and 3 times of 45 on a mixed set | changing the reader or its budget cannot help |
| **Selection loss** | is a candidate and is cut by a rank limit or budget | losses at fusion; a second page over the one-image limit | retrieving more adds candidates that are cut too |
| **Physical delivery failure** | is ranked or selected, and its content never leaves in a usable form | blank reranker inputs; an empty, citable block; the wrong audio window | the model gets blamed for what it never received |
| **Reader failure** | arrives, and the answer is still wrong or should have been a refusal | invented answers once an image was attached; a time "heard" in a tone | sending more does not help, and can make it worse |

Conflating them distorts diagnosis (the fix differs by fault), evaluation (an arm whose inputs are silently blank
means nothing), authorization (a check at one entry point can remove legitimate files and admit others), and
resource allocation (money should go where the loss is).

The rule the code is held to:

> Every selected evidence item must reach its intended processing boundary in an authorized representation, or have
> an explicit and attributable reason for omission or degradation.

It holds on the routes of `/v1/search`, with the gaps listed in section 8. It is not a property of the whole system.

## 3. System

```mermaid
flowchart TD
    subgraph Ingestion
      I["Text, tables, pages, images,<br/>audio, video"] --> S["Segment: passages, pages,<br/>8 s sound and 10 s video windows,<br/>speech passages with times"]
      S --> E["Embed: Qwen3-VL (text, pixels, frames),<br/>CLAP (sound)"]
      E --> V[("Qdrant: dense,<br/>keyword, media")]
    end
    Q["Question, attachments"] --> CK["Check attachments,<br/>route"]
    CK --> R["Hybrid retrieval<br/>and rank fusion"]
    V --> R
    R --> K["Authorize, rerank,<br/>give each modality a bounded place"]
    K --> P["Delivery plan: send,<br/>send in part, or withhold with a reason"]
    P --> M["Qwen3.8-27B for text<br/>MiniCPM-o 4.5 for images,<br/>audio and video"]
    M --> C["Citation labels back to IDs,<br/>strict check, abstention"]
    C --> O["Cited answer or typed refusal,<br/>delivery record, call counts"]
```

- **One pass per question:** retrieve, rank, select, package, read. No planner and no conversation memory.
- **Representations per modality:** text passages and table row groups; page images with their text layer; images;
  audio windows searched by sound, video windows by their frames, and passages of recognised speech from both,
  searched as text. Attached files are read directly and not indexed.
- **Bounded places:** a picture or spoken passage the reranker judges relevant can take an evidence place even when
  other passages score higher, and never more than its bounded share.
- **Resources:** a query-embedding cache, an opt-in reranker cache, a fixed limit on calls per request, and a
  `/metrics` endpoint and per-request telemetry.
- **Served** by a FastAPI gateway with Streamlit pages, on vLLM and a small MiniCPM-o server.

The full request path, the paths that skip retrieval or the reader, and where delivery cannot be observed are in
[Architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md).

## 4. Contributions

Each is set out with its problem, the earlier failure, alternatives, mechanism, method, measurements, costs and
reproduction steps in [architecture, section 9](ARCHITECTURE_AND_TRADEOFFS.md#9-engineering-contributions).

1. **Modality-aware retrieval and physical delivery of evidence.** A bounded place for pictures and speech, a delivery
   plan per reader, and no citation for what was not sent.
2. **Temporal alignment of audio and video.** The window holding the spoken passage is fetched and played; video is
   sent as sampled frames of the retrieved stretches and cited by what was shown.
3. **Request-local citation labels with strict verification.** Short labels in the prompt, canonical IDs outside it,
   and no loosening of the check.
4. **Task-aware model orchestration.** Two readers, routing by attachment and corpus, and deterministic guards that
   avoid calling a model that can only invent.
5. **Resource-aware profiling and cache design.** Measured where time and memory go, and what caching does and does
   not buy.

Dense and keyword retrieval, rank fusion, a reranker, model serving, FastAPI and Streamlit are infrastructure, not
contributions.

## 5. Kinds of evidence

| Kind | What it is | What it cannot show |
|---|---|---|
| Historical diagnostic | Earlier experiments on public QA benchmarks, earlier code and readers | how this release performs |
| Fault injection and tests | Offline scenarios with stand-in model clients that record what they receive | behaviour of real models; security in general |
| Synthetic experiment or acceptance | Small made-up cases through real readers | accuracy on real questions, load |
| Public-dataset evaluation | 350 cases on an earlier build, judged by an AI | human-judged accuracy; this build |
| Regression run | Cases that had already exposed defects | anything about unseen cases |
| Held-back run | 90 cases kept from the implementation work, two builds | more than these cases; they are now spent |
| Performance run | 880 requests on the final build, one evening, shared GPUs | capacity, scaling, an availability level |

Never read numbers from different rows as describing one system
([builds and conditions](EVALUATION_SUMMARY.md#builds-models-and-conditions)).

## 6. Results by engineering question

| Question | Finding | Detail |
|---|---|---|
| Where does needed evidence disappear? | Complete support fell at fusion: 120 → 85 of 200 and 27 → 18 of 39 (historical) | [Q1](EVALUATION_SUMMARY.md#q1-where-is-required-evidence-lost-between-retrieval-and-the-reader) |
| Can unapproved files reach a model? | 7 of 7 reproduced leaks closed, 11 of 11 approved deliveries kept | [Q5](EVALUATION_SUMMARY.md#q5-can-a-file-outside-the-approved-folders-reach-a-model) |
| How often is a public-data question answered correctly? | Text 47 of 50; page images 15 of 25; lectures 28 of 40; video 19 of 35; mixed 9 of 30 (earlier build) | [Q12](EVALUATION_SUMMARY.md#q12-how-often-is-a-question-on-public-data-answered-correctly) |
| Was the correct answer supported? | Not always: 8 of 9 correct mixed answers lacked the supporting picture | [Q13](EVALUATION_SUMMARY.md#q13-is-a-correct-answer-backed-by-the-evidence-that-was-delivered) |
| Can a frozen scorer be wrong? | Yes: it reported 9 of 205 where the answers held 102 | [Q14](EVALUATION_SUMMARY.md#q14-how-should-an-answer-be-scored) |
| Did the fixes hold on the defect cases? | Delivery yes; four frozen gates failed, median time +57% | [Q16](EVALUATION_SUMMARY.md#q16-did-the-fixes-hold-on-the-cases-that-exposed-the-defects) |
| Does the final build pass on unseen cases? | **No**: 13 of 18 thresholds; delivery up, plain correctness unclear | [Q17](EVALUATION_SUMMARY.md#q17-does-the-final-build-pass-on-cases-it-had-not-seen) |
| How to index short sound clips? | One vector per recording matches windows, with 2.6× fewer vectors | [Q18](EVALUATION_SUMMARY.md#q18-how-should-short-recordings-be-indexed-for-search-by-sound) |
| Where does the time go? | Generation; median 7.0 s on a busy shared GPU, 2.9 s free on 34 questions | [Q19](EVALUATION_SUMMARY.md#q19-where-does-the-time-go) |
| What do caches save? | All repeated embedding and reranker calls; about 4% of median latency | [Q20](EVALUATION_SUMMARY.md#q20-what-do-the-caches-save) |
| What happens under load? | 4 at once: +24% throughput, 3× median latency; 8 not measured | [Q21](EVALUATION_SUMMARY.md#q21-what-happens-with-several-requests-at-once) |

## 7. Trade-offs and negative results

| Trade-off | What was found |
|---|---|
| Better grounding against ordinary answer accuracy | Correct-and-supported rose 38 → 49 of 84 while plain correctness moved 46 → 49 of 85 (p = 0.55) |
| Media-aware retrieval against irrelevant evidence and latency | More pictures reached the reader, sometimes only irrelevant ones (5 of 15 image questions); median time +57% on the regression run |
| Windows against one vector per recording | Windows give timestamps; for short clips they gave no retrieval gain at 2.6× the vectors |
| Generation against retrieval optimisation | Embedding about 24 ms and reranking at most 0.6 s, against seconds of generation |
| Cache call savings against end-to-end latency | 55.6% fewer reranker calls in a replay, 4.0% lower median |
| Running every model on the same GPUs against memory pressure | Free memory fell to 0.4 GiB; one server was restarted 10 times in the performance run |
| Refusal precision against availability | Treating whole-reply refusals as abstentions removes cited refusals and also a true negative finding such as "the document does not mention X" |
| Omit against hand off | Attaching an image to the text reader answered 8 of 10 missed questions and invented 4 of 5 unanswerable ones, so it is left out |
| One pass against an agent loop | Bounded, countable calls; the alternative was not built or compared |
| Two readers against one | A consequence of how the text reader was served, not of a quality comparison |

Alternatives, costs and open questions: [design decisions](ARCHITECTURE_AND_TRADEOFFS.md#8-design-decisions).

## 8. Limitations

- **Not established:** accuracy of this build on representative questions; accuracy judged by people; a latency or
  availability level; more than four requests at once; production security.
- **Weak:** questions needing several kinds of source; following a file named in the question; covering long spoken
  passages; refusing unanswerable questions reliably.
- **Semantic use is unobservable.** The system records what it puts into a request, not what a model used. A citation
  check shows that the cited item was delivered, not that it supports the sentence.
- **Audio and video.** A question reads one audio window, or the retrieved time spans of one video as sampled frames
  without sound.
- **No per-caller permissions unless configured**, and then only per whole corpus.
- **No resistance to prompt injection is claimed.**

Full list: [known limitations](release/KNOWN_LIMITATIONS.md). Permitted wording for every number:
[claims ledger](release/PUBLIC_CLAIMS_LEDGER.md).

## 9. Reproducing and reading on

CPU only, no model weights (Python 3.12; install steps in [QUICKSTART.md](../QUICKSTART.md)):

```bash
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
python -m pytest -q acceptance/tests
```

This reproduces the delivery, authorization, citation and refusal behaviour. With your own model servers,
[the demonstration](DEMONSTRATION_GUIDE.md) runs the four modalities end to end. The dataset and performance
numbers cannot be recomputed from this repository.

Next: the [article](article/ARTICLE.md); [architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md); the
[evaluation summary](EVALUATION_SUMMARY.md).
