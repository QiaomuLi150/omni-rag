# When Retrieved Images Never Reach the Model: Silent Evidence Loss in Multimodal RAG

A retrieval system can find the right picture, rank it, select it, report success at every step, and still never
show it to a model. Nothing fails. The only symptom is a number that does not quite make sense.

This is an account of finding that in Omni-RAG, a question-answering system over text, document pages, images,
audio and video, and of what we changed. The rule we ended up with:

> **Every selected evidence item must reach its intended processing boundary in an authorized representation,
> or have an explicit and attributable reason for omission or degradation.**

It is a rule we hold the code to, not yet a property of the whole system. The project introduces explicit
evidence-delivery accounting and withholding explanations for supported reader routes, with documented limitations
where delivery cannot be reliably established. The supported routes are the text, image and transcript routes: the
audio and video routes keep no delivery record, and sections 8 and 12 give other gaps. The project did not start out
to study this. It started as a general multimodal QA system; evidence integrity is what the debugging turned into.

*Commit IDs belong to the development history, which is not published: see
[how the published copy differs](../release/PUBLISHED_COPY_NOTES.md).*

Five kinds of evidence appear below. They answer different questions, and each result says which kind it is.

| Kind | What it is | What it does not show |
|---|---|---|
| **Historical benchmark** | Earlier experiments on public QA benchmarks, with earlier code and readers | How the released system performs |
| **Fault injection** | Offline scenarios with stand-in model clients that record what they are given | Security in general |
| **Microbenchmark** | CPU timing of one function | Request latency |
| **Synthetic experiment** | Small made-up cases answered by real readers, often the same cases in two arms | Accuracy on real questions |
| **Synthetic acceptance** | Small made-up cases through the whole system and its real readers | Accuracy, load or reliability |

## 1. What the system is for, and why it answers in one pass

The aim was to ask questions of material that is not only text, such as tables, scanned pages, figures, images and
recordings, and to get back either an answer that names its source or a statement that the evidence is not enough,
using models we host ourselves.

It answers one question at a time, in one pass: retrieve, rank, select, package, read. There is no planner, no second
retrieval and no conversation memory. The repository contains an agent loop (`src/agent/`: planning, a sufficiency
check, recovery actions), and the request path does not use it. We kept to one pass for two reasons.

- **A cost that can be counted.** One request makes a small, bounded set of model calls, which can be capped and
  reconciled afterwards. Calls made outside the caller's budget, by fallbacks, retries and router probes, were one of
  the problems to solve; a loop whose length a model decides would have made that harder.
- **A loss that can be placed.** With one pass, an item that goes missing went missing at one identifiable stage. The
  findings below depend on that.

The choice has a price that we have not measured for the released reader. A question that needs a second look, such
as one whose first page says "see the next sheet", gets only what a single pass and optional neighbouring-page
expansion bring in. We ran no comparison with an agentic design, so nothing here says one pass answers better.

## 2. What each kind of material becomes

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve<br/>dense and sparse] --> F[Fuse] --> K[Rerank] --> X[Expand<br/>neighbouring pages]
    X --> A{Media<br/>authorized?} --> S[Select within<br/>budget] --> P[Package for<br/>the chosen reader] --> M[Model]
    A -. refused: recorded .-> D[(Request record)]
    S -. left out: recorded .-> D
    P -. withheld: recorded .-> D
```

Every arrow can drop evidence, and text and pictures do not travel the same way.

| Material | Stored as | The reranker sees | The reader is given | Reader |
|---|---|---|---|---|
| Text and Markdown | passages, with dense and keyword indexes | the text | the text | `Qwen3.8-27B` |
| Tables | row groups that repeat the header row | the text | the text | `Qwen3.8-27B` |
| Scanned and PDF pages | a page image, and the text layer where there is one | the image and any text | the image on an image question; only the text on a text question | `MiniCPM-o 4.5` for images |
| Image files | the image, and an optional caption | the image | the image | `MiniCPM-o 4.5` |
| Attached image, audio or video | nothing: sent with the question | not ranked | the image, the audio, or sampled video frames | `MiniCPM-o 4.5` |

Embedding and reranking use `Qwen3-VL-Embedding-2B` and `Qwen3-VL-Reranker-2B`. The documented profile gives
`Qwen3.8-27B` text only. The reader is chosen from the kind of question, before the evidence is known. That one
decision is behind one of the losses below.

## 3. Four places an answer can be lost

"The answer was wrong" covers at least four different faults with different fixes.

| Fault | What happened | Seen here as | What the running system can tell you |
|---|---|---|---|
| **Retrieval failure** | The needed item never became a candidate | Supporting items missing from the union of the retrieval channels | Nothing by itself: without the right answer it cannot know what is missing |
| **Selection loss** | A candidate was dropped by a rank cut or a budget | Losses at fusion; a second page left out by the one-image limit | A limit leaves a reason code. Falling below a cut is ordinary and is not reported |
| **Physical delivery failure** | An item was ranked or selected, and its content never left the gateway in a usable form | Blank documents sent to the reranker (section 4); an empty, citable block sent to the reader (section 8) | Then, nothing, which is why it was silent. Now, on the supported routes, a withheld item carries a reason |
| **Reader failure** | The content arrived and the answer is still wrong, or the model answers when it should decline | Invented answers once an image was attached (section 9) | A citation check shows that the cited item was given to the reader, not that it supports the sentence |

One gap is open. When the reader itself declines, the response gives the reason `RETRIEVAL_INSUFFICIENT` with a
candidate count of zero, so those fields cannot separate the first fault from the fourth. The difference is there in
less obvious places: the call counters show that a reader was asked, and a verifier status ending in
`_MODEL_DECLINED` shows that it declined. The prototype page now uses them to say so. The reason code is unchanged.

The first two faults show up when the stages are counted. Questions whose full supporting set survived
(*historical benchmark*):

| Stage | 200 image-and-table questions | 39 image-and-table or text questions |
|---|---:|---:|
| Union of retrieval channels | 120 | 27 |
| After fusion and truncation | 85 | 18 |

*Pre-release code. In the 39-question set, all nine losses at fusion were required images. Counts after reranking
exist but were measured with blank image inputs, so we do not interpret them.*

A separate diagnostic (*historical benchmark*, `Qwen3.5-9B`) gave the reader the correct evidence directly: 104 of
200 answers were exactly right (104 or 105; one reply was lost in logging), against 60 of 200 through the pipeline
and 8 of 200 with no evidence. Even with the right evidence, almost half were not exact. The figure is a ceiling for
diagnosis, not a result anyone can deploy: besides completing the evidence, it removes distractors, changes how much
table text the reader sees and adds image titles.

## 4. The comparison that would not repeat

We wanted to know whether sending page images to the reranker (the model that
reorders retrieved candidates) was worth its cost. The test was simple: 200 questions that need both an image and a
table, a fixed pool of 20 candidates per question, 10 of them images. Arm A sent no images. Arm B sent them. Each
arm ran twice.

The two runs of arm A did not agree with each other. In 36 of 200 questions, identical requests ended in a
different selected top five.

| 200 questions, each arm run twice | A: images not sent | B: images sent |
|---|---:|---:|
| Candidates sharing a score with another (of 4,000 per run) | 1,845 / 1,846 | 31 / 31 |
| Same selected top-5 set in both runs | 82.0% | 96.5% |
| Top 5 holds all supporting items | 17 / 14 | 66 / 66 |
| Same, with an experimental selector | 44 / 42 | 73 / 73 |
| Reranker P95, ms | 122 / 116 | 508 / 430 |

*Historical benchmark, `Qwen3-VL-Reranker-2B`, 2026-11. No answers were generated or scored.*

The tie count is the clue. Arm A did not send "the candidate without its picture". An image candidate had no text,
so what arrived was an empty document:

```text
A  {"documents": ["<end-of-turn>…", "<end-of-turn>…", "Table: …", …]}          mean request     6,720 bytes
B  {"documents": [[image_url(data:…), "<end-of-turn>…"], …, "Table: …", …]}    mean request   573,391 bytes
```

*Schematic of the two request shapes; the sizes are measured. Mean prompt tokens per request: 3,466 and 6,010.*

Ten blank documents are indistinguishable, so their order was close to arbitrary.

Arm A was not an artificial control. It reproduced what our earlier experiments had been doing without knowing it:
the gateway only serves files from an allow-list of media folders, the evaluation's image folder was not on it,
the paths were removed, and the reranker received blanks. Its status field said `APPLIED`. In that earlier run,
92.8% of image candidates were tied.

So several earlier conclusions were wrong in their premise. An experimental selector had looked far better than
plain top-K, partly because the baseline it beat was ranking blanks.

Arm B was not shipped. The rule fixed before the run asked for at least 95% repeat agreement in **both** arms and
at most 1.5× the latency. Arm A gave 82% and arm B cost 4.4× at P95. The study does not show that ties alone
caused the disagreement (responses were not bit-identical in either arm), and it shows nothing about answer
quality.

## 5. Was the model actually broken?

When an image does not help, it is tempting to blame the model. We checked the inputs first.

- **Reranker.** Given real images, ties fell from 1,845 to 31. The model had been doing what it could with nothing.
- **Readers** (*synthetic experiment*). Both multimodal models (`Qwen3.8-27B` and `MiniCPM-o 4.5`) were sent a single card with one fact
  drawn on it and nowhere in the text. Each read 4 of 4. These are large-print synthetic cards, so this shows that
  the path carries an image and the model can use it, not how well it reads documents.
- **A case that looked like a broken model.** In section 9, `MiniCPM-o` receives the exact bytes of a page and
  uses none of it. The same model reads the same kind of page when asked differently.

What we could not do is look inside the server. Past the HTTP boundary, preprocessing and use are not observable:

```mermaid
flowchart LR
    G[Gateway<br/>builds request] -->|1| X[Recording proxy:<br/>hashes each media part] -->|2| S[Server<br/>accepts] --> D[Decodes] --> E[Preprocesses] --> U[Model uses it]
    subgraph verified [Verified]
      G
      X
    end
    subgraph indirect [Indirect signals only]
      S
      D
    end
    subgraph hidden [Not observable]
      E
      U
    end
```

A matching hash proves what was **sent**. Nothing else on this list proves use: not an HTTP 200, not a token count,
and not a correct answer to a question that could be guessed. Our test facts are invented so that a right answer is
evidence, though still not proof. We ran no probe that swaps an image under an otherwise identical question.

## 6. The evidence-boundary rule in code

Turning the rule into code meant deciding five things for every item.

1. **Authorization.** Is this file allowed to reach a model? On the request paths the APIs serve, checked where
   candidates are about to be ranked or read, however they were obtained: index, page expansion, audio search,
   fallback, cache or replay.
2. **Source identity.** Which document and page is this, so that a citation can be tied back to it.
3. **Representation.** What was actually serialised: `SERIALIZED`, `TEXT_ONLY`, or `REFERENCE_NOT_SERIALIZED`
   (there was a media reference and no media went).
4. **Explicit degradation.** If it cannot be used, say so with a reason code: refused path, missing file, over the
   context budget, image limit reached, no reader able to take it.
5. **Observation.** Record it where the request can be inspected, and verify outbound bytes in tests.

Authorization applies on every served route. The record of what the reader was given exists only on the text, image and
transcript routes: the audio and video routes choose their own representation and keep none.

The piece that decides what the reader gets is deliberately small and has no side effects:

```python
for item in evidence:
    if has_text(item) or (item.image_path and str(item.image_path) in media):
        delivery.evidence.append(item)          # goes into the prompt, may be cited
    else:
        delivery.withheld.append({              # not in the prompt, not citable
            "candidate_id": str(item.candidate_id), "page": item.page_number, ...
            "reason": _reason(item, sends_images, handoff_blocked),
        })
```

Most of the pipeline is standard: dense and keyword retrieval, rank fusion, a reranker model, vLLM and FastAPI. What
this project added is a per-item record of representation and delivery on the supported routes, the second
authorization check at the boundary, the fault-injection scenarios and a recording proxy that hashes what leaves.

There is still no alarm for a high rate of tied scores, which is what would have caught the original bug earliest.

## 7. The opposite failure: unauthorized evidence arriving

The allow-list that had silently removed legitimate images also failed in the other direction. It was applied where
candidates first came in. A file that arrived later, or whose path travelled under another name, was never asked
about. We reproduced each such route with stand-in model clients that record what they receive, then fixed them and
ran the same scenarios again (*fault injection*).

| Scenario | Entry | File reached a model: before | after | Approved file still delivered |
|---|---|---|---|---|
| Neighbouring page added by expansion | public request | **yes** | no | yes |
| Audio search hit, default collection | public request | **yes** | no | yes |
| Media folders unset, file outside the project | public request | **yes** | no | — |
| Cached or replayed `image_path` | internal | **yes** | no | yes |
| Cached or replayed `media_path` | internal | **yes** | no | yes |
| Cached or replayed `frame_paths` | internal | **yes** | no | yes |
| Video path under another key at reader entry | internal | **yes** | no | yes |
| Six scenarios already guarded (controls) | mixed | no | no | yes (5 of 5 with an approved side) |

All seven leaks closed, the six controls unchanged, all eleven approved deliveries kept. The causes were of five
kinds: a path kept under an alias, a candidate that arrived from a cache, a page added after the check, a default
audio route that skipped it, and an unset folder list that was treated as permitting everything. The 71 tests written
for this pass now; against the earlier code 52 of them fail, 51 on behaviour and one only on the reason code it
expected. The fix for paths is one function applied at the boundary:

```python
metadata = dict(candidate.get("metadata") or {})
aliases = {key: metadata.pop(key) for key in _MEDIA_PATH_METADATA_KEYS if key in metadata}
...
path, state = self._choose_checked_media_reference(references)
sealed[key] = path                     # a checked, resolved path, or nothing
if path is None:
    problems[kind] = state             # and the reason, on the candidate
```

A candidate left with neither media nor text is dropped with `UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD`, not ranked
as a blank.

The cost of the check, measured by itself (*microbenchmark*):

| `_authorize_candidate_media`, one candidate | Median |
|---|---:|
| Text candidate | 3.6–3.7 µs |
| One image, local ext4 | 146–151 µs |
| One image, NFS | 151–170 µs |

*2,000 samples of 50 calls each, warm page cache, shared AMD EPYC 7742, Python 3.12.3. Not cold caches,
contention, large files or end-to-end latency.*

This is media authorization on tested paths. It is not a security review of the application. Files can still change
between the check and the model server's read, and `MiniCPM-o`'s server opens paths directly.

## 8. The right page that the reader could not see

Live acceptance then turned up a loss that was not about authorization at all. We call it C5, after the case
(*synthetic acceptance*). The question asked for a berth number. Sheet 1 said the number was on the next sheet.
Sheet 2 was a scanned page: an image with no stored text.

| Step | What happened to sheet 2 |
|---|---|
| Retrieved | Added by page expansion |
| Authorized | Yes, inside the allowed folders |
| Reranked | Sent as an image; the bytes matched the file |
| Selected | Yes |
| Packaged for the reader | An **empty** block, with a citation token the reader was allowed to use. No image |
| Answer | Abstained |

Every ranking measure would call this a success. The acceptance case passed too, because its protocol expected the
reader to abstain. That "pass" records a limit, not a capability.

Two faults combined: the reader was chosen from the route before the evidence was known, and prompt blocks and
citation tokens did not depend on whether the content could be delivered. The fix that was accepted is modest.
Such a page is left out of the prompt, its citation token is removed, a citation of it is refused, and the omission
is counted in the response. If the reader answers from other evidence, the returned evidence also marks the page
`WITHHELD`. If the reader declines, as it did here, the response returns no evidence and only the count, so a caller
cannot tell which page was left out. The question still is not answered.

## 9. Two corrections we tried and did not ship

The obvious next step is to show the page to a model that can read it. We tried it twice (both *synthetic
experiments*, each run once).

**Hand the request to the vision reader.** Delivery checks passed in all 11 cases, before and after. Answers did
not:

| 11 synthetic cases, 72 model calls | |
|---|---:|
| Correct in both | 6 |
| Wrong in both | 4 |
| Gains | **0** |
| Regressions | **1** |

The page arrived byte for byte and none of the four pictured facts appeared. Worse, the vision model's way of
declining ("… is shown on the next sheet", with a citation) was not recognised as an abstention, so one correct
refusal became an ordinary-looking answer. By the rule fixed before the run that was a regression, and the hand-off
stayed an option that is off. It would not have become the default even with a clean result: the comparison changed
two things at once, the image and the reader, and had no control with an irrelevant image. Its prompt also never
asked the model to look at the picture.

**Give the image to the text reader itself.** The same model, the same prompt template, the page image added.
This meant enabling image input on the model server, which cut its key-value cache from 12.14 to 7.67 GiB.

| 20 paired synthetic cases | Image withheld | Image attached |
|---|---:|---:|
| Answered only by the image | 0 of 10 | **8 of 10** |
| Answered by text, image shows something else | 5 of 5 | 5 of 5 |
| Neither page answers (abstaining is right) | 5 of 5 | **1 of 5** |

The reader reads the page. It also stopped saying "I don't know". Asked for a locker number, with a lunch menu as
page 2, it answered "The locker number for Project Pine is LUNCH: MUSHROOM PIE". Asked for a departure time, with a
blank form, it answered "14:30", which appears nowhere. All four wrong answers **passed citation checks**, which
verify that the cited page was given to the reader, not that it supports the sentence.

*About the score.* The figures are the official ones, by rules frozen before the run, and nothing was rescored. Two
rules are sensitive. The answer pattern counts "LOCKER58" as wrong for "LOCKER 58"; counted right, 9 of the 10
image-only cases are right. And one refusal in the withheld arm was worded so that the gateway did not recognise it,
so the misreading of that case with the image attached was not counted as new. Read either way, or both, the image
still produced between 4 and 6 new unsupported answers where the official score has 5
([table](../acceptance/M44_SAME_READER_IMAGE.md)).

The rule fixed before the run required no new unsupported answer, so the change was rejected. A prompt that says
what to do when the image does not help might keep both properties. We did not test it, and we did not tune until
something passed.

## 10. Why the release omits instead of handing off

Neither hand-off met its bar, so the release does the smaller thing that the gateway can enforce. It leaves the
unreadable page out of the prompt, refuses citations of it, counts it, and, when it returns evidence, marks it. Those
are properties of the gateway, and tests can check them. What a reader does with an image it is given is model
behaviour, and in the one measurement we have it turned refusals into confident, cited answers. We judged a cited wrong
answer worse than a missing one, because a citation invites the person reading to stop checking.

The price is real. On a text question, a page that is only an image is not read: 0 of 10 in the arm that withheld it.
And an omission is only as visible as the client makes it, as the next section shows.

## 11. The release through its own page

On 2026-12-24 we ran the publication commit `a39d043` once through its Streamlit page in a headless browser
(*synthetic acceptance*): two small made-up corpora uploaded in the ingest tab and seven questions asked in the
question tab, with the settings of the quickstart. The application code was identical to the code that passed live
acceptance. The model servers differed from the documented profile, mainly in that the text reader was a shared
`Qwen3.8-27B` server with image input enabled; the record lists the other differences.

| Done in the page | Expected | Result |
|---|---|---|
| Upload a text handbook and a PDF of scanned notices | both indexed | 5 items and 2 items indexed |
| Ask for the visitor code word | HERONGATE, cited | as expected |
| Ask for the dock code on the scanned notice | 7319 from page 1, and page 2 reported as not read | answer and citation as expected; **the page does not show that page 2 was not read** |
| Ask how many filter papers are in stock | 85, shelf C1, cited | as expected |
| Ask for a telephone number the files do not contain | decline | declined, no citation |
| Attach a picture, a sound and a clip and ask about each | MARIGOLD; three beeps; red, then blue | as expected |

It took 17 model calls, the ceiling set beforehand, with none retried. Every answer was the expected one. The one
thing missing was on screen. The reader takes one image per request, so page 2 of the notices was withheld; the API
reply says so (`telemetry.reader_withheld_count`, `evidence[].metadata.reader_delivery`), and the page lists page 2
under retrieved evidence exactly like page 1. Only the operator trace, which the quickstart does not configure,
showed that something had been withheld, as a count. Record:
[DEMONSTRATION_UI_RESULT.md](../acceptance/DEMONSTRATION_UI_RESULT.md).

We have since changed the page. It names a withheld item beside the answer and lists it apart with its reason, and it
says when a refusal came from the reader. Replies to attached-file requests also no longer carry temporary server
paths, a second defect on that record.

On 2026-12-25 we ran the changed commit once (*synthetic acceptance*). The 17-case protocol passed every delivery and
model check, and the same seven page workflows gave the expected answers, with page 2 named as withheld, the refusal
shown as the reader's and no temporary path in a reply. The table above is of the earlier page. These are the cases
run before the change, so the run shows the corrections working, not better answers.

## 12. What this establishes and does not

**Established, within the stated scope:**

- Blank representations can corrupt an evaluation while every status reads success.
- On the paths reproduced, seven ways for an unapproved file to reach a model are closed, and approved files
  still arrive.
- Unreadable evidence on the text route is now omitted and counted instead of offered as an empty, citable block.
- The latest live protocol, 17 synthetic cases with stored pages, attached media, authorization and limit refusals,
  passed every delivery check all three times it ran: twice before the page corrections and once with them. Its model
  checks passed 16 of 17 the first time and 17 of 17 the other two. Seven workflows through the page gave the expected
  answers once before the corrections and once after. These are functional checks, not accuracy.

**Not established:**

- That models use what they are sent. We verify what leaves the gateway.
- That image reranking improves answers. It improved which items were selected, at 4.4× the latency.
- That image-only pages are now read. On text questions they are not.
- That a person using the prototype page notices what was withheld. The page in the first live run did not say. The
  corrected page does, as one later live run showed; whether its users notice has not been tested.
- That a declined answer's reason code says why, or that the response says which page was left out. See sections 3
  and 8.
- That the reader declines when it should. In one of the two 17-case runs it answered half of a question whose other
  half the request had filtered out. That page never reached it, but the gateway does not enforce a refusal, and the
  cause of the different behaviour is unknown. (The filter is the caller's own; the search API has no per-user
  permissions.)
- Anything about general security, production readiness, load, or customer scale.
- That historical figures apply to the current readers: those used `Qwen3.5-9B`, the release reads with
  `Qwen3.8-27B` and `MiniCPM-o 4.5`.

One more silent drop turned up while we checked our own examples, and it is not fixed: the request schema ignores
fields it does not define. Our demonstration guide sent an image as `image_url`; the field is `image`. The gateway
dropped it without a word and went on to answer from a document corpus. The rule above applies at the front door
too.

Preparing the demonstration turned up another. The prototype stores the pages of an uploaded PDF in a folder it
does not add to the approved media folders. With nothing more configured, a scanned page was dropped before
ranking and the answer said that no relevant documents were found. The reason was in the server log and the
operator trace, not in the response. Naming the folder in `MMR_MEDIA_ROOTS` brings the page back; the response
would still not say when a page is dropped. We saw this with stand-in models, which is enough for a path that
never reaches a model.

## 13. Reproducing it

No GPU, model weights or services are needed for the fault injection, the tests and the microbenchmark
(Python 3.12):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
python docs/release/evidence/overhead_microbench.py /tmp/omnirag-bench
python acceptance/run_acceptance.py rehearsal --source . --out /tmp/omnirag-rehearsal   # needs Docker
```

Expect 71 boundary tests to pass with no unapproved delivery, and 2,495 tests to pass with 69 skipped and 122
deselected. [The exclusion list](../../tests/release_suite_excluded.tsv) gives the reason for each test and module
left out, mostly data that is not published. On a machine with many other network services one guard test can fail
now and then; [the test notes](../release/TEST_SUITES.md) say why. The rehearsal uses stand-in models.

The live runs need the four model services on GPUs and a vector database; see the
[prototype quickstart](../PROTOTYPE_QUICKSTART.md) and the [demonstration guide](../../DEMONSTRATION_GUIDE.md). The
historical benchmark numbers cannot be recomputed from this repository.

The lesson we would pass on is small. Log what was **serialised**, not what was selected. Count ties. Treat
"applied" as a claim to be checked. And when a fix makes a model answer more, test the questions it should not
answer.

---

*Sources for every table of results: [exhibits.json](data/exhibits.json). Claim wording and scope:
[PUBLIC_CLAIMS_LEDGER.md](../../PUBLIC_CLAIMS_LEDGER.md). Live records:
[acceptance v3](../acceptance/ACCEPTANCE_V3_RESULT.md), [v4](../acceptance/ACCEPTANCE_V4_RESULT.md),
[hand-off](../acceptance/HANDOFF_LIVE_RESULT.md), [same reader](../acceptance/M44_SAME_READER_IMAGE.md),
[UI demonstration](../acceptance/DEMONSTRATION_UI_RESULT.md). Historical development records are not published.*
