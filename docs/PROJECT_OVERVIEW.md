# Omni-RAG: keeping retrieved evidence intact up to the model

A project overview: the problem, the system, what was done, what the evidence shows, and what it does not. This is
an engineering project report. It has not been peer reviewed, and no new retrieval or ranking algorithm is claimed.

## Summary

Omni-RAG answers questions over text, tables, scanned pages, images, audio and video, with citations, on
self-hosted models. Building it showed that evidence can be retrieved, ranked and selected and then be lost,
degraded or wrongly authorized before a model receives it, while every service reports success. The work described
here makes those boundaries explicit: files are authorized wherever they are about to be ranked or read; an item a
reader cannot take is withheld with a reason and cannot be cited, and one it takes only in part is recorded; and what leaves the gateway is recorded and
checked. In offline fault injection this closed 7 of 7 reproduced leaks while keeping 11 of 11 approved deliveries.
Two ways of making a reader see an image-only page were rejected: one gained nothing, and one answered 8 of 10
questions that had gone unanswered but also answered 4 of 5 that it should have declined. The released system
passes small synthetic functional checks. Its answer accuracy, speed, behaviour under load and production security
have not been established.

## 1. Motivation

Much of what people ask about is not only text: tables, scanned pages, figures, images, recordings. The aim was an
answer that names its source, or a statement that the evidence is not enough, from models run in-house. The
project's working priorities were reliability, answer quality across modalities, scalability and GPU efficiency,
reusing existing infrastructure and adding no agent, model or database without need. Of these, the release has
evidence only for parts of the first; the others were not measured for the released configuration.

Retrieval alone does not deliver that. A retriever's job ends when the right item is among the candidates. The
answer depends on what happens next: the item must survive ranking cuts and the reader's budget, be allowed to
reach a model, be turned into something that reader can take (text, pixels, or nothing), be put into the request,
and then be used.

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
| **Retrieval failure** | never becomes a candidate | supporting items missing from every retrieval channel | changing the reader or its budget cannot help |
| **Selection loss** | is a candidate and is cut by a rank limit or budget | losses at fusion; a second page over the one-image limit | retrieving more adds candidates that are cut too |
| **Physical delivery failure** | is ranked or selected, and its content never leaves in a usable form | blank reranker inputs; an empty, citable block | the model gets blamed for what it never received |
| **Reader failure** | arrives, and the answer is still wrong or should have been a refusal | invented answers once an image was attached | sending more does not help, and can make it worse |

Conflating them distorts four things:

- **Diagnosis.** The fix differs by fault. A running system cannot even detect a retrieval failure without knowing
  the right answer.
- **Evaluation.** A comparison means nothing if one arm's inputs are silently blank. An experimental evidence
  selector looked far better than plain top-K partly because the baseline it beat was ranking blanks.
- **Authorization.** A check at one entry point can remove legitimate files without saying so and still admit
  others through another door.
- **Resource allocation.** Money should go where the loss is. Images in reranking bought better selection at 4.4×
  P95 latency; a five-image budget raised complete support from 4 to 10 of 38 without a significant gain in
  correct answers (8 to 11, p = 0.25).

The rule the code is held to:

> Every selected evidence item must reach its intended processing boundary in an authorized representation, or have
> an explicit and attributable reason for omission or degradation.

It holds on the text, image and transcript routes, with the gaps listed in section 8. It is not a property of the
whole system.

## 3. System

```mermaid
flowchart TD
    I["Documents, pages, images,<br/>audio, video"] --> V["Representations per modality<br/>in Qdrant"]
    Q["Question, attachments,<br/>supplied context"] --> R["Route and retrieve"]
    V --> R
    R --> K["Authorize, rerank,<br/>select"]
    K --> P["Delivery plan:<br/>deliver, or withhold with a reason"]
    P --> M["Qwen3.8-27B for text,<br/>MiniCPM-o 4.5 for images,<br/>audio and video"]
    M --> C["Citation check, abstention,<br/>call count"]
```

- **One pass per question:** retrieve, rank, select, package, read. No planner and no conversation memory.
- **Representations per modality:** text passages and table row groups; page images with their text layer; images;
  audio and video windows with transcripts. Attached files are read directly and are not indexed.
- **Media authorization** by folder, applied after retrieval, at the reranker, at selection and at the reader.
- **A delivery plan** that offers the reader only what it can take, keeps citations to that, and records what was
  sent only in part or shortened.
- **Served** by a FastAPI gateway with Streamlit pages, on vLLM and a small MiniCPM-o server.

The full diagram, the paths that skip retrieval or the reader, and where delivery cannot be observed are in
[Architecture and trade-offs](ARCHITECTURE_AND_TRADEOFFS.md).

## 4. Contributions

1. **Evidence-boundary integrity for multimodal input.** Fail-closed media authorization applied at the point of
   use, and withholding with a reason, including removal of the citation token, for items a reader cannot take.
2. **Stage-level diagnosis and observability of evidence loss.** Stage counts that separate the four faults; a
   reranker input diagnostic that exposed blank documents; delivery records on three routes; generation calls
   counted by role; a recording proxy that hashes every media part leaving the gateway.
3. **Reliability-aware evaluation and release decisions.** Rules fixed before runs, unanswerable and negative
   controls, and rejection of changes that gained answers but lost abstention or missed their gate.

Dense and keyword retrieval, rank fusion, a reranker, model serving, FastAPI and Streamlit are infrastructure, not
contributions.

## 5. Methods and kinds of evidence

| Kind | What it is | What it cannot show |
|---|---|---|
| Historical diagnostic | Earlier experiments on public QA benchmarks, earlier code and readers (`Qwen3.5-9B` or older) | how the released system performs |
| Fault injection | Offline scenarios with stand-in model clients that record what they receive | security in general |
| Microbenchmark | CPU timing of one function | request latency |
| Synthetic experiment | Small made-up cases answered by real readers, often the same cases in two arms | accuracy on real questions |
| Synthetic acceptance | Small made-up cases through the whole system and its real readers | accuracy, load or reliability |
| Tests and CI | The CPU test suite on the published code | behaviour of real models |

## 6. Results

| Question | Finding | Kind | Decision |
|---|---|---|---|
| Where does needed evidence disappear? | Complete support fell at fusion: 120 → 85 of 200 and 27 → 18 of 39 questions | historical | count stages separately |
| Did the reranker see the images? | No: 1,845 of 4,000 candidates were tied; with images sent, 31 | historical | never rank an item blank |
| Can unapproved files reach a model? | 7 of 7 reproduced leaks closed; 11 of 11 approved deliveries kept | fault injection | authorize at every boundary |
| What does that check cost? | About 4 µs per text item, 146–170 µs per image | microbenchmark | keep it |
| Can a reader be made to see an image-only page? | Hand-off: 0 gains, 1 regression. Image to the text reader: 0 → 8 of 10 image questions, but correct refusals 5 → 1 of 5 | synthetic experiment | withhold and say so |
| Does the released system work end to end? | 17 of 17 delivery gates and model checks, then 7 of 7 page workflows | synthetic acceptance | released as functionally checked |
| Is partial or shortened delivery reported? | Yes, on the text, image and transcript routes (added after the released live runs) | offline tests, one live run | functional only |
| Can the CPU results be reproduced? | GitHub Actions: 2,495 passed, 69 skipped, 122 deselected, in both file orders | tests and CI | published |

The last acceptance result is for the released code. A pair of runs on an earlier commit passed all
delivery gates and 16 of 17, then 17 of 17, model checks; the cause of the one failure is unknown. Baselines,
denominators, confounds and artifacts for every row are in the [evaluation summary](EVALUATION_SUMMARY.md).

## 7. Trade-offs that shaped the release

- **Omit rather than hand off.** A cited wrong answer was judged worse than a missing one, because a citation
  invites the reader to stop checking. Image-only pages therefore stay unread on text questions.
- **One pass rather than an agent loop.** Bounded, countable calls and a loss that can be placed at a stage. The
  alternative was not built or compared.
- **Check at every boundary.** A small cost per item; a window between check and read remains.
- **Pixels only where text is missing.** Reranking judges text-bearing pages on their text.
- **Two readers.** A consequence of how the text reader was served, not of a quality comparison.

Alternatives, costs and open questions: [design decisions](ARCHITECTURE_AND_TRADEOFFS.md#8-design-decisions).

## 8. Limitations

- **Not established:** answer accuracy of the released readers on representative questions; end-to-end latency and
  throughput; behaviour under concurrent load; production security.
- **Semantic use is unobservable.** The system records what it puts into a request, not what a model used. A
  citation check shows that the cited item was delivered, not that it supports the sentence.
- **Audio and video routes keep no delivery record.**
- **Not every omission reaches the caller:** a file refused before ranking is reported to operators only, and a
  declined answer gives only a count.
- **No per-caller permissions** on `/v1/search`.
- **The gateway cannot make a model decline.**
- No formal independent review, security audit or certification.

Full list: [known limitations](release/KNOWN_LIMITATIONS.md). Permitted wording for every number:
[claims ledger](../PUBLIC_CLAIMS_LEDGER.md).

## 9. Reproducing and reading on

CPU only, no model weights (Python 3.12; install steps in [QUICKSTART.md](../QUICKSTART.md)):

```bash
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
python -m pytest -q acceptance/tests
```

Next: the [article](article/ARTICLE.md) tells how the losses were found; [architecture and
trade-offs](ARCHITECTURE_AND_TRADEOFFS.md) explains the design; the [evaluation summary](EVALUATION_SUMMARY.md)
gives each experiment in full.
