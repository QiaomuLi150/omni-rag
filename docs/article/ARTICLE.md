# When Retrieved Images Never Reach the Model: Silent Evidence Loss in Multimodal RAG

A retrieval system can find the right picture, rank it, select it, report success at every step, and still never
show it to a model. Nothing fails. This is an account of finding that in Omni-RAG, a question-answering system over
text, document pages, images, audio and video, and of what we changed.

*Commit IDs belong to the development history, which is not published: see
[how the published copy differs](../release/PUBLISHED_COPY_NOTES.md).*

## Executive summary

- **Problem.** Between retrieval and the model lie authorization, rank cuts, budgets, representation and the request
  itself. Evidence can be lost at any of them while every service returns success.
- **Found.** A reranker was scoring blank documents while its status said `APPLIED`. A folder allow-list removed
  legitimate images in one place and let unapproved files through in others. A scanned page that had been retrieved,
  ranked and selected reached the reader as an empty block with a citation token.
- **Changed.** Files are authorized wherever they are about to be ranked or read. On the text, image and transcript
  routes, an item the reader cannot take is withheld with a reason and cannot be cited, and what the reader was given
  is recorded. A later correction also records items sent only in part or shortened (section 5).
- **Rejected.** Two ways of making a reader see an image-only page. One gained nothing. The other answered 8 of 10
  image-only questions, and also answered 4 of 5 questions it should have declined.
- **Validated, narrowly.** 7 of 7 reproduced leaks closed with 11 of 11 approved deliveries kept; on the released
  code, 17 of 17 synthetic end-to-end cases and 7 of 7 page workflows passed.
- **Not established.** Answer accuracy of the released readers, latency, load, production security, and whether a
  model used what it was sent.

Five kinds of evidence appear below. They answer different questions, and each result says which kind it is.

| Kind | What it is | What it does not show |
|---|---|---|
| **Historical benchmark** | Earlier experiments on public QA benchmarks, with earlier code and readers | How the released system performs |
| **Fault injection** | Offline scenarios with stand-in model clients that record what they are given | Security in general |
| **Microbenchmark** | CPU timing of one function | Request latency |
| **Synthetic experiment** | Small made-up cases answered by real readers, often the same cases in two arms | Accuracy on real questions |
| **Synthetic acceptance** | Small made-up cases through the whole system and its real readers | Accuracy, load or reliability |

## 1. The page that was found and never read

A live acceptance case (*synthetic acceptance*) asked for a berth number. Sheet 1 said the number was on the next
sheet. Sheet 2 was a scanned page: an image with no stored text. We call the case C5.

Sheet 2 was added by page expansion, passed the media check, went to the reranker as an image with exactly the
file's bytes, and was selected. Then it reached the text reader as an **empty** block, with a citation token the
reader was allowed to use, and no image. The reader declined.

```mermaid
sequenceDiagram
    participant X as Retrieval and expansion
    participant K as Reranker
    participant G as Gateway
    participant L as Text reader
    X->>K: sheet 2, as an image
    K->>G: ranked
    Note over G: sheet 2 is selected
    alt before the fix
        G->>L: sheet 1 text, sheet 2 empty but citable
        L->>G: declines
    else after the fix
        G->>L: sheet 1 text only
        Note over G: sheet 2 counted as withheld, not citable
        L->>G: declines
    end
```

Every ranking measure would call this a success. The acceptance case passed too, because its protocol expected the
reader to decline. That "pass" recorded a limit, not a capability.

Two faults combined. The reader was chosen from the route before the evidence was known, and prompt blocks and
citation tokens did not depend on whether the content could be delivered. The accepted fix is modest: such a page is
left out of the prompt, a citation of it is refused, and the omission is counted. If the reader declines, as it did
here, the reply returns no evidence, only the count, so the caller cannot tell which page was left out. The question
still is not answered.

## 2. Why it matters: four faults that look alike

"The answer was wrong" covers at least four faults with different fixes.

```mermaid
flowchart LR
    C["Item in the<br/>corpus"] --> D["Candidate"] --> S["Selected"] --> B["In the reader's<br/>request"] --> A["Answer"]
    C -. "retrieval failure" .-> x1((lost))
    D -. "selection loss" .-> x2((lost))
    S -. "physical delivery failure" .-> x3((lost))
    B -. "reader failure" .-> x4((wrong))
```

| Fault | What happened | Seen here as | What the running system can tell you |
|---|---|---|---|
| **Retrieval failure** | The needed item never became a candidate | Supporting items missing from the union of the retrieval channels | Nothing by itself: without the right answer it cannot know what is missing |
| **Selection loss** | A candidate was dropped by a rank cut or a budget | Losses at fusion; a second page left out by the one-image limit | A limit leaves a reason code. Falling below a cut is ordinary and is not reported |
| **Physical delivery failure** | An item was ranked or selected, and its content never left the gateway in a usable form | Blank documents sent to the reranker; the empty block of section 1 | Then, nothing, which is why it was silent. Now, on the supported routes, a withheld item carries a reason |
| **Reader failure** | The content arrived and the answer is still wrong, or the model answers when it should decline | Invented answers once an image was attached (section 7) | A citation check shows that the cited item was delivered, not that it supports the sentence |

Treating one as another is expensive. A second retrieval hop cannot repair a packaging error. An experiment whose
baseline silently feeds the model nothing reports gains that are not there. An access check at one entry point can
delete good evidence and still admit bad evidence elsewhere. And money spent on a larger image budget or on a better
reader goes to the wrong stage.

One gap is open. When the reader itself declines, the response gives the reason `RETRIEVAL_INSUFFICIENT` with a
candidate count of zero, so those fields cannot separate the first fault from the fourth. The call counters show
that a reader was asked, and a verifier status ending in `_MODEL_DECLINED` shows that it declined; the prototype
page uses them to say so. The reason code is unchanged.

The rule we ended up with:

> **Every selected evidence item must reach its intended processing boundary in an authorized representation,
> or have an explicit and attributable reason for omission or degradation.**

It is a rule we hold the code to, not yet a property of the whole system. It covers the text, image and transcript
routes; the audio and video routes keep no delivery record, and sections 9 and 10 give other gaps. The project did
not start out to study this. It started as a general multimodal QA system, and evidence integrity is what the
debugging turned into.

## 3. The system and its constraints

The aim was to ask questions of material that is not only text, such as tables, scanned pages, figures, images and
recordings, and to get back either an answer that names its source or a statement that the evidence is not enough,
using models we host ourselves.

Each question is answered in one pass. There is no planner, no second retrieval and no conversation memory.
The repository contains an agent loop (`src/agent/`), and the request path does not use it. One pass keeps model
calls few and countable, which mattered because calls made outside the caller's budget, by fallbacks, retries and
router probes, were one of the problems to solve. It also means that an item that goes missing went missing at one
identifiable stage, and everything below depends on that. We ran no comparison with an agentic design, so nothing
here says one pass answers better.

```mermaid
flowchart LR
    R["Retrieve, fuse,<br/>expand"] --> K["Authorize,<br/>rerank"] --> S["Authorize,<br/>select"] --> P["Authorize,<br/>plan delivery"] --> M["Reader"]
    K -. "refused, no text" .-> D[("Trace and<br/>request record")]
    P -. "withheld, with reason" .-> D
```

| Material | Stored as | The reranker sees (default) | The reader can be given | Reader |
|---|---|---|---|---|
| Text and Markdown | passages, with dense and keyword indexes | the text | the text | `Qwen3.8-27B` |
| Tables | row groups that repeat the header rows | the text | the text | `Qwen3.8-27B` |
| Scanned and PDF pages | a page image, and the text layer where there is one | the text if the page has 200 characters or more, otherwise the image | on the image route, one page image and the other pages' text; on the text route, stored text only | `MiniCPM-o 4.5` on the image route |
| Image files | the image, and an optional caption | the image (a long caption's text instead) | the image | `MiniCPM-o 4.5` |
| Audio and video files | short overlapping windows, with a transcript where speech is recognised | frames or transcript | the chosen clip or frames, or the transcript | `MiniCPM-o 4.5`; transcripts to `Qwen3.8-27B` |
| Files attached to a question | nothing: sent with the question | not ranked when all are delivered | the image, the audio or sampled frames | `MiniCPM-o 4.5` |

Embedding and reranking use `Qwen3-VL-Embedding-2B` and `Qwen3-VL-Reranker-2B`. The route, and so the reader, is
chosen before the evidence is known: a page corpus goes to the image route, while a corpus that mixes text and pages
is routed by the question. The hardware is shared. The gateway sends the text reader text only, `MiniCPM-o` answers
one request at a time, and files are read only from approved folders. The full design, with the paths that skip
retrieval or the reader, is in [Architecture and trade-offs](../ARCHITECTURE_AND_TRADEOFFS.md).

## 4. Finding the losses

### 4.1 Count the stages

Questions whose full supporting set survived each stage (*historical benchmark*):

| Stage | 200 image-and-table questions | 39 image-and-table or text questions |
|---|---:|---:|
| Union of retrieval channels | 120 | 27 |
| After fusion and truncation | 85 | 18 |

*Pre-release code. In the 39-question set, all nine losses at fusion were required images. Counts after reranking
exist but were measured with blank image inputs, so we do not interpret them.*

A separate diagnostic (*historical benchmark*, `Qwen3.5-9B`) handed the reader the correct evidence: 104 of 200 answers were exactly right
(104 or 105; one reply was lost in logging), against 60 of 200 through the pipeline and 8 of 200 with no evidence.
Even with the right evidence almost half were not exact. That is a ceiling for diagnosis, not a result anyone can
deploy: besides completing the evidence, it removes distractors, changes how much table text the reader sees and
adds image titles.

### 4.2 The comparison that would not repeat

We wanted to know whether sending page images to the reranker (the model that reorders retrieved candidates) was
worth its cost. The test was simple: 200 questions that need both an image and a table, a fixed pool of 20
candidates per question, 10 of them images. Arm A sent no images. Arm B sent them. Each arm ran twice.

The two runs of arm A did not agree with each other. In 36 of 200 questions, identical requests ended in a
different selected top five.

![Without images: 1,845 and 1,846 tied candidates, the same top five in 164 of 200 questions, P95 about 120 ms. With images: 31 tied, 193 the same, P95 430 to 510 ms.](figures/reranking_representation.svg)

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
the gateway only serves files from approved media folders, the evaluation's image folder was not one of them, the
paths were removed, and the reranker received blanks. Its status field said `APPLIED`. In that earlier run, 92.8% of
image candidates were tied. So several earlier conclusions were wrong in their premise. An experimental selector had
looked far better than plain top-K (complete support in 44 and 42 questions against 17 and 14), partly because the
baseline it beat was ranking blanks. With images sent, both did far better and the gap narrowed to 73 against 66, of a
possible 85, the number of pools that held every supporting item.

Arm B was not shipped. The rule fixed before the run asked for at least 95% repeat agreement in **both** arms and at
most 1.5× the latency. Arm A gave 82%, and arm B cost 4.4× at P95. The study does not show that ties alone caused
the disagreement (responses were not bit-identical in either arm), and it shows nothing about answer quality. What
the release does is narrower: a candidate with no text is judged by its image, a candidate with plenty of text is
judged on its text, and one with neither approved media nor text is dropped instead of ranked blank.

### 4.3 Was the model broken?

When an image does not help, it is tempting to blame the model. We checked the inputs first.

- **Reranker.** Given real images, ties fell from 1,845 to 31. It had been doing what it could with nothing.
- **Readers** (*synthetic experiment*). `Qwen3.8-27B` and `MiniCPM-o 4.5` were each sent four cards, each with one
  fact drawn on it and nowhere in the text. Each read all four. These are large-print synthetic cards, so this shows
  that the path carries an image and the model can read it, not how well it reads documents.

What we could not do is look inside the server. Past the HTTP boundary, preprocessing and use are not observable:

```mermaid
flowchart LR
    G[Gateway<br/>builds request] --> X[Recording proxy:<br/>hashes each media part] --> S[Server<br/>accepts] --> D[Decodes] --> E[Preprocesses] --> U[Model uses it]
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

## 5. Making the boundary explicit

Turning the rule into code meant deciding five things for every item.

1. **Authorization.** May this file reach a model? On the paths the APIs serve, it is checked wherever candidates
   are about to be ranked or read, however they were obtained: index, page expansion, audio search, fallback, cache
   or replay.
2. **Source identity.** Which document and page is this, so that a citation can be tied back to it.
3. **Representation.** What was actually serialised: `SERIALIZED`, `TEXT_ONLY`, or `REFERENCE_NOT_SERIALIZED`
   (there was a media reference and no media went).
4. **Explicit degradation.** If it cannot be used, or only in part, say so: refused path, missing file, image limit
   reached, no reader able to take it, text cut to fit.
5. **Observation.** Record it where the request can be inspected, and verify outbound bytes in tests.

```mermaid
flowchart LR
    C["Candidate"] -->|"authorized"| S["Ranked and<br/>selected"]
    C -.->|"refused, no text"| W1["Dropped: operator<br/>log and trace"]
    S -->|"reader can take it"| D["Delivered as text<br/>or image: citable"]
    S -.->|"reader cannot"| W2["Withheld with a reason:<br/>not citable"]
    D -.->|"not observable"| U["Used by the model?"]
```

Authorization applies on every served route. The record of what the reader was given exists only on the text, image
and transcript routes: the audio and video routes choose their own representation and keep none.

**Two losses the first version missed.** Both were found after the released live runs. Both are corrected, tested
offline and then run live once on the synthetic protocol. The delivery plan asked whether an item had any text. A scanned page whose text layer held only
its page number passed that test, so the text reader received `Page 2` and the response reported nothing left out.
And text cut to fit the 12,000-character budget was noted in an internal record that no caller saw. Such items now
stay citable, but are recorded as *delivered in part*, with what was not sent or how many characters were, and the
response counts them. The record is deliberately weak: it says what left the gateway, not that a two-character
fragment supports anything.

A related change, running OCR on pages with nearly empty text layers, was tried and not adopted. The vision reader
answered all ten scanned questions with or without it, and the paired run failed its own rule on unanswerable
questions in both arms: several replies said the information was not provided and were still returned as answered,
with citations marked verified. A status field is not grounding.

The piece that decides what the reader gets is deliberately small and has no side effects:

```python
for item in evidence:
    if has_text(item) or (item.image_path and str(item.image_path) in media):
        delivery.evidence.append(item)          # goes into the prompt, may be cited
        delivery.partial.extend(_unsent_media(item, sends_images, media))   # what it left behind
    else:
        delivery.withheld.append({              # not in the prompt, not citable
            "candidate_id": str(item.candidate_id), "page": item.page_number, ...
            "reason": _reason(item, sends_images, handoff_blocked),
        })
```

Most of the pipeline is standard: dense and keyword retrieval, rank fusion, a reranker model, vLLM and FastAPI. What
this project added is authorization at each boundary, a per-item record of representation and delivery on the
supported routes, a per-request count of generation calls by role, and, for live checks, a recording proxy that
hashes what leaves. There is still no alarm for a high rate of tied scores, which is what would have caught the
reranker problem earliest.

## 6. The opposite failure: unauthorized evidence arriving

The allow-list that had silently removed legitimate images also failed in the other direction. It was applied where
candidates first came in. A file that arrived later, or whose path travelled under another name, was never asked
about. We reproduced each such route with stand-in model clients that record what they receive, fixed them, and ran
the same scenarios again (*fault injection*).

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
audio route that skipped it, and an unset folder list that was treated as permitting everything. The 71 boundary and
request-safety tests written for this pass now; against the earlier code 52 of them fail, 51 on behaviour and one only
on the reason code it expected. The fix for paths is one function applied at the boundary:

```python
metadata = dict(candidate.get("metadata") or {})
aliases = {key: metadata.pop(key) for key in _MEDIA_PATH_METADATA_KEYS if key in metadata}
...
path, state = self._choose_checked_media_reference(references)
sealed[key] = path                     # a checked, resolved path, or nothing
if path is None:
    problems[kind] = state             # and the reason, on the candidate
```

A candidate left with neither approved media nor text is dropped with `UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD`, not
ranked as a blank.

The cost of the check, measured by itself (*microbenchmark*):

| `_authorize_candidate_media`, one candidate | Median |
|---|---:|
| Text candidate | 3.6–3.7 µs |
| One image, local ext4 | 146–151 µs |
| One image, NFS | 151–170 µs |

*2,000 samples of 50 calls each, warm page cache, shared AMD EPYC 7742, Python 3.12.3. Not cold caches, contention,
large files or end-to-end latency.*

This is media authorization on tested paths. It decides which files may reach a model, not who may ask, and it is
not a security review of the application. Files can still change between the check and the model server's read, and
`MiniCPM-o`'s server opens paths directly.

## 7. Two corrections we tried and did not ship

The obvious next step after C5 is to show the page to a model that can read it. We tried it twice (*synthetic
experiments*, each run once, rules fixed first).

**Hand the request to the vision reader.** Delivery checks passed in all 11 cases, in both arms. Answers did
not: 6 right in both arms, 4 wrong in both, **no gain and one regression**, over 72 model calls. The page arrived
byte for byte, and none of the four pictured facts appeared in an answer; whether the model looked at the image we
cannot observe. Its way of declining ("… is shown on the next sheet", with a citation) was also not recognised as an
abstention, so one correct refusal became an ordinary-looking answer. That was the regression. The hand-off would
not have become the default even with a clean result: the comparison changed two things at once, the image and the
reader, had no control with an irrelevant image, and its prompt never asked the model to look at the picture. It
remains an option that is off.

**Give the image to the text reader itself.** The same model and prompt template, with the page image added. This
meant enabling image input on the model server, which cut its key-value cache from 12.14 to 7.67 GiB.

![Image-only answers gained and correct refusals lost when the image was attached](figures/same_reader_tradeoff.svg)

The reader reads the page. It also mostly stopped declining: of five questions it should have refused, it answered
four. Asked for a locker number, with a lunch menu as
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

## 8. The choices, and what they cost

So the release does the smaller thing that the gateway can enforce. It leaves an unreadable page out of the prompt,
refuses citations of it, counts it, and, when it returns evidence, marks it. Those are properties of the gateway,
and tests can check them. What a reader does with an image it is given is model behaviour, and in the one
measurement we have it turned refusals into confident, cited answers. We judged a cited wrong answer worse than a
missing one, because a citation invites the person reading to stop checking. The price is real: on a text question,
a page that is only an image is not read (0 of 10 in the arm that withheld it).

| Choice | What it buys | What it costs | Compared with the alternative? |
|---|---|---|---|
| Omit an unreadable page | Enforceable and testable | Those questions go unanswered | Yes (section 7) |
| One pass, no agent | Few, countable calls; a loss has one stage | No second look | No |
| Authorize at every boundary | No path depends on how a file arrived | Under 0.2 ms per image, warm; a check-to-read window | Yes (section 6) |
| Pixels in reranking only where text is missing | Nothing ranked blank; no pixel cost for text pages | A picture beside long text is not looked at | Partly (section 4.2 and development data) |
| One image per request | Bounded tokens and latency | A second pictured page is withheld | Yes, with an earlier reader |
| Separate text and multimodal readers | A strong text reader; native audio and video | A queue, and the gap of section 1 | No: it followed from how the reader was first served |

The full matrix, with alternatives and open questions, is in
[Architecture and trade-offs](../ARCHITECTURE_AND_TRADEOFFS.md#8-design-decisions).

## 9. The behaviour that was validated

The release was also checked through its own page, not only its API. On 2026-12-24 we ran commit `a39d043` once
through the Streamlit page in a headless browser (*synthetic acceptance*), with the text reader a shared server with
image input enabled. Two small made-up corpora were uploaded in the ingest tab, and seven questions covered text, a
scanned page, a table, an unanswerable question and attached image, audio and video. Every answer or refusal was the
expected one. One thing was missing on screen: page 2 of a scanned
notice had been withheld, the API reply said so, and the page listed it under retrieved evidence exactly like
page 1. We changed the page to name a withheld item and give its reason, to say when a refusal came from the reader,
and to stop attached-file replies from carrying temporary server paths.

On the released code, `a9b586b` (2026-12-25, *synthetic acceptance*):

| Check | Result |
|---|---|
| 17 protocol cases: stored pages, attached media, authorization and limit refusals | 17 of 17 delivery gates, 17 of 17 model checks, 25 model calls |
| 7 page workflows | 7 of 7, 17 calls, the withheld page named with its reason |
| CPU test suite on GitHub Actions, published copy of the same code | 2,495 passed, 69 skipped, 122 deselected, in both file orders |

The cases and files had been run before the page changes, so this shows that the corrected system still works, not
that it answers better. On an earlier commit, `54f133e`, the same protocol passed every delivery gate twice and its
model checks 16 of 17, then 17 of 17: in the first run the reader answered half of a question whose other half the
request had filtered out, instead of declining. The excluded value never reached it. The cause is unknown, and that
failed check stands.

## 10. What this establishes, and what it does not

**Established, within the stated scope:**

- Blank representations can corrupt an evaluation while every status reads success.
- On the paths reproduced, seven ways for an unapproved file to reach a model are closed, and approved files still
  arrive.
- Unreadable evidence on the text route is now omitted and counted instead of offered as an empty, citable block.
- The released code passed its synthetic protocol and page workflows. These are functional checks, not accuracy.
- Partial and shortened delivery are now counted in the response; one live run of the synthetic protocol reported the
  counts fixed for it beforehand.

**Not established:**

- That models use what they are sent. We verify what leaves the gateway.
- That image reranking improves answers. It put every supporting item in the top five for 66 of 200 questions
  instead of 17 and 14, at 4.4× the P95 latency.
- That image-only pages are now read. On text questions they are not, unless OCR gave them text at ingestion.
- That a person using the prototype page notices what was withheld. The corrected page names it; whether its users
  notice has not been tested.
- That a declined answer says why. Its reason code does not separate causes, and it gives only the number of
  withheld items.
- That the reader declines when it should: the gateway does not enforce a refusal.
- Anything about general security, production readiness, load, or customer scale. The search API has no per-user
  permissions.
- That historical figures apply to the current readers.

Two further silent drops turned up while we checked our own examples, and neither is fixed. The request schema
ignores fields it does not define: an earlier version of our demonstration guide sent an image as `image_url` where
the field is `image`, and the gateway dropped it without a word and answered from a document corpus. And the prototype stores the pages
of an uploaded PDF in a folder it does not add to the approved media folders, so with nothing more configured a
scanned page was dropped before ranking and the answer said that no relevant documents were found. The reason was
in the server log and the operator trace, not in the response. Naming the folder in `MMR_MEDIA_ROOTS` brings the
page back; a dropped page still would not be reported. We saw this with stand-in models, which is enough for a path
that never reaches a model. The rule above applies at the front door too.

## 11. Reproducing it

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
python docs/article/figures/make_figures.py                                             # redraws the two charts
```

Expect 71 boundary tests to pass with no unapproved delivery, and 2,517 tests to pass with 69 skipped and 122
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

*Sources for every table and chart: [exhibits.json](data/exhibits.json). Claim wording and scope:
[PUBLIC_CLAIMS_LEDGER.md](../../PUBLIC_CLAIMS_LEDGER.md). By engineering question:
[evaluation summary](../EVALUATION_SUMMARY.md). Live records:
[acceptance v4](../acceptance/ACCEPTANCE_V4_RESULT.md), [hand-off](../acceptance/HANDOFF_LIVE_RESULT.md),
[same reader](../acceptance/M44_SAME_READER_IMAGE.md), [page demonstration](../acceptance/DEMONSTRATION_UI_RESULT.md).
Historical development records are not published.*
