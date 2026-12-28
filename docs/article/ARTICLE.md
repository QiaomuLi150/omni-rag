# Why Retrieval Success Is Not Enough: Engineering Evidence Delivery in a Multimodal RAG System

A retrieval system can find the right picture, rank it, select it, report success at every step, and still never show
it to a model. It can play a model a recording that does not contain the sentence printed beside it. It can give a
correct answer that no delivered evidence supports. None of these raises an error.

This is an engineering account of Omni-RAG, a research prototype that answers questions over text, document pages,
images, sound, speech and video with self-hosted models: what broke between retrieval and the model, what we changed,
what the changes bought, and what they did not.

*Commit IDs belong to the development history, which is not published:
[how the published copy differs](../release/PUBLISHED_COPY_NOTES.md). Numbers come from three different builds; each
section says which. Answers on public datasets and held-back cases were judged by an AI, not by people.*

[Repository home](../../README.md) · [Architecture](../ARCHITECTURE_AND_TRADEOFFS.md) · [Evaluation](../EVALUATION_SUMMARY.md)

**Engineering series:** Evidence delivery (this article) · [Performance and caching](PERFORMANCE_AND_CACHING.md) ·
[Evaluation beyond accuracy](EVALUATING_BEYOND_ACCURACY.md)

**In this article:** [Failure cases](#1-four-failures-that-look-like-success) · [System](#3-the-system-and-its-constraints) ·
[Mechanisms](#5-engineering-evidence-delivery) · [Results](#7-measuring-it) · [Trade-offs](#8-the-trade-offs-in-one-table) ·
[Reproduce](#11-reproducing-it)

## The short version

- **The problem is delivery, not only retrieval.** Between a candidate and an answer lie authorization, rank cuts,
  budgets, representation, time alignment and the request itself. Evidence is lost at each while every service returns
  success.
- **What we built:** a delivery plan in which nothing is citable that was not sent; bounded places for pictures and
  speech; playing the window that holds the words; short citation labels with an unchanged strict check; guards that
  do not call a model which could only invent.
- **What it bought, on held-back cases:** correct media delivered in 38 of 60 cases, up from 22; correct *and*
  supported answers 49 of 84, up from 38.
- **What it did not buy:** plain correctness moved only 46 → 49 of 85. Questions needing several kinds of source stayed
  weak (3 of 25). **The final build failed its qualification**, 13 of 18 thresholds.
- **What it costs to run:** answer generation dominates latency, and GPU memory, not retrieval, is the operating
  limit.

## 1. Four failures that look like success

**The page that was found and never read.** A test asked for a berth number. Sheet 1 said it was on the next sheet.
Sheet 2 was a scan: an image with no stored text. It was added by page expansion, passed the media check, went to the
reranker as an image with exactly the file's bytes, and was selected. It then reached the text reader as an **empty
block with a citation token the reader was allowed to use**. The reader declined. The test passed, because it expected
that.

**The reranker that ranked blanks.** Two identical runs of a reranking experiment disagreed on the top five in 36 of
200 questions. The "images off" arm was not sending candidates without their pictures; an image candidate has no
text, so it was sending **empty documents**. Ten blank documents are indistinguishable. The status field said
`APPLIED`.

**The audio that did not hold the sentence.** For spoken questions, the reply showed the matching transcript passage
and the model was given a recording. Checking the bytes sent against the source: of 25 replies whose leading passage
the system itself scored relevant, the played window covered it in **3**. It was another recording in 14, and another
time in 8. Windows had been chosen by how they *sound*, which says little about the words in them.

**The correct answer without the picture.** On a public text-table-image set, 9 of 30 questions were answered
correctly. In **8 of those 9** the supporting picture had not reached the model. Answer-only scoring calls that
success. Every released answer on every dataset had also passed the citation check, including one that stated a
cafeteria's opening time from a steady tone.

## 2. Four faults that need different fixes

"The answer was wrong" covers at least four faults.

![An item can be lost at four places: never retrieved, cut at selection, chosen but never delivered to the reader in a usable form, or delivered and still misread.](figures/evidence_loss_chain.svg)

| Fault | Seen here as | What a running system can tell you |
|---|---|---|
| **Retrieval failure**: never a candidate | supporting images retrieved 0 of 45 times, and 3 with reranking | nothing, without knowing the answer |
| **Selection loss**: cut by a rank limit or budget | complete support 120 → 85 of 200 at rank fusion | a limit can leave a reason code |
| **Delivery failure**: chosen, never sent in usable form | blank reranker inputs; the empty block; the wrong window | nothing, unless it records what it sends |
| **Reader failure**: arrived, and still wrong | a time "heard" in a tone; invention once an image was attached | citation identity, not support |

Treating one as another is expensive. A second retrieval hop cannot repair a packaging error. An experiment whose
baseline silently feeds a model nothing reports gains that are not there. A larger image budget or a better reader
spends money at the wrong stage.

The rule we hold the code to:

> Every selected evidence item must reach its intended processing boundary in an authorized representation, or have an
> explicit and attributable reason for omission or degradation.

## 3. The system and its constraints

The constraints shaped the design more than any preference did: self-hosted models only, GPUs shared with other
users, one reader that was served text-only, and one multimodal model server that answers one request at a time.

```mermaid
flowchart TD
    subgraph Ingestion
      direction LR
      M["Documents, pages,<br/>images, audio, video"] --> SG["Segment"] --> EM["Embed"] --> V[("Qdrant")]
    end
    Q["Question + attachments"] --> G["Gateway: admit,<br/>check attachments, route"]
    G --> RT["Retrieve: dense, keyword,<br/>sound, frames, speech"]
    V --> RT
    RT --> A1["Authorize, rerank"]
    A1 --> SEL["Select 5, with bounded<br/>places per modality"]
    SEL --> DP["Delivery plan"]
    DP -->|"text, tables, transcripts"| TXT["Qwen3.8-27B"]
    DP -->|"images, audio, video"| MM["MiniCPM-o 4.5"]
    TXT --> VF["Labels to IDs,<br/>strict citation check"]
    MM --> VF
    VF --> OUT["Cited answer or typed refusal<br/>+ what was delivered"]
    DP -.->|"withheld, with a reason"| OUT
```

| Material | Stored and searched as | The reader can receive |
|---|---|---|
| Text and tables | passages and row groups, dense and keyword | the text |
| Document pages | page image and text layer, one summed vector | one page image plus other pages' text |
| Images | image and caption | the image |
| Sound and speech | 8 s windows searched by sound (CLAP); speech passages with times, searched as text | one window, plus passages as text |
| Video | 10 s windows searched by frames; speech passages | the retrieved stretches as sampled frames, without sound |

Each question takes **one pass**: no planner, no second retrieval, no memory. That keeps model calls few and countable
and lets a missing item be traced to one stage. We did not build an agentic alternative, so nothing here says one pass
answers better.

## 4. Finding where evidence goes

### Count the stages

On earlier code, with evaluator labels, the number of questions whose full supporting set survived:

| Stage | 200 image-and-table questions | 39 image-and-table or text questions |
|---|---:|---:|
| Union of retrieval channels | 120 | 27 |
| After rank fusion and truncation | 85 | 18 |

In the second set, all nine losses at fusion were required images. Handing the reader the gold evidence gave 104 of
200 exact answers against 60 through the pipeline, and 8 with none: a large gap, and still a warning that half the
errors were not about evidence.

### The comparison that would not repeat

![Without images: 1,845 and 1,846 tied candidates, the same top five in 164 of 200 questions, P95 about 120 ms. With images: 31 tied, 193 the same, P95 430 to 510 ms.](figures/reranking_representation.svg)

*Sending the page images collapses score ties (a) and raises repeat agreement (b); complete support in the top five (c) rises toward the ceiling of 85 that the candidate pools allow; the price is about four times the P95 latency (d).*

*200 questions, frozen pools of 20 candidates, each arm run twice, no answers generated.*

The tie count was the clue. The request bodies differed by two orders of magnitude: 6,720 bytes without images,
573,391 with them. The cause was a safety feature: files are served only from approved folders, the evaluation's image
folder was not one, the paths were removed, and the reranker received blanks. An experimental evidence selector had
looked far better than plain top-K, partly because the baseline it beat was ranking nothing.

Sending every candidate's pixels was **not** adopted: repeat agreement had to reach 95% in both arms at no more than
1.5× latency, and it cost 4.4× at P95. What the system does now is narrower: an item with no text is judged by its
image; one with neither approved media nor text is dropped, not ranked blank.

### Verify what was sent, not what was used

A recording proxy between the gateway and each model server hashes every media part. A matching hash proves what was
**sent**. Nothing proves use: not an HTTP 200, not a token count, not a correct answer to a guessable question. We
checked the obvious alternative explanation too: given one card each, both readers read a fact drawn only in the
pixels, 4 of 4.

## 5. Engineering evidence delivery

### 5.1 A bounded place for each modality

In one vector space, a short passage matches a written question better than a picture does, so passages can fill the
whole candidate pool. When a corpus that mixes text and images returns passages and fewer than three images, one
image-only search adds up to three, and the reranker judges them. If no image is among the five selected and one was
judged relevant, it takes the last place; the first place never changes. Speech passages are handled similarly:
irrelevant ones move behind all sound and picture candidates.

**Alternative:** a fixed quota per modality on every request. Simpler, but it forces irrelevant media into the prompt
and spends the reader's one image slot on it.

**Cost:** pictures displace the lowest passages, and more requests go to the slower vision model. On the defect cases
the median request time rose 57%.

### 5.2 A delivery plan instead of a hopeful prompt

The reader used to be chosen from the route before the evidence was known, and prompt blocks did not depend on
whether content could be delivered. Now one small function with no side effects decides what each reader gets:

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

A withheld item loses its citation token and is counted, with a reason. An item sent only in part is recorded too,
because a scanned page whose text layer held only `Page 2` used to reach a text reader as `Page 2` with nothing
reported. The record is deliberately weak: it says what left the gateway, not that the fragment supports anything.

### 5.3 Time: play the window that holds the words

Speech is indexed as passages with times; sound as windows. When no retrieved window holds the leading relevant
passage, the gateway now makes **one filtered read by file and time** (no vector search, no model call) and fetches
the window holding most of it.

```mermaid
flowchart LR
    Qs["Spoken question"] --> P["Passage found:<br/>file X, 132 to 138 s"]
    Qs --> W["Windows found by sound:<br/>file Y, or file X at 0 to 8 s"]
    P --> CHK{"Does a window<br/>hold the passage?"}
    W --> CHK
    CHK -->|"no"| RD["Filtered read:<br/>file X around 132 s"]
    CHK -->|"yes"| PLAY["Play it"]
    RD --> PLAY
```

Video works the same way: the retrieved stretches of one video are cut out (at most four spans, 60 s), sent as sampled
frames, and **cited by what was shown**, not by a segment the model may never have seen.

On the cases that exposed the defect, at least half of the leading passage was then played in 20 of 20 (0 of 22
before). On held-back cases the limits showed: the one 8 s window covered a median third of the longer spoken spans,
and a file *named in the question* is ignored, so the named recording was played in 3 of 10.

**The last demonstration found the next gap.** A synthetic video shows a green sign, then a red one reading *GATE
CLOSED*. Retrieval returned two stretches, 0–10 s and 72–106 s, offered as `[E1]` and `[E2]`, and both went out as one
16-frame clip. The model answered *GATE CLOSED*, correctly, and cited `[E1]`, the stretch that shows only the green
sign. Every check passed: the label exists, and its stretch was delivered. Nothing in the clip tells the model where
one stretch ends and the next begins. Asked again through the page, it failed the same way, citing a different green
stretch. Delivering the right frames is not the same as letting the reader say which ones
it used; a marker per stretch, or one clip per label, would be the next thing to try.

**Alternatives:** send whole files (cost and reader limits), or cut exact excerpts from the source (better coverage, a
new media pipeline we did not build).

### 5.4 Citations a model can copy, checked as strictly as before

An answer is released only if it cites delivered items. Canonical IDs such as `av:<hash>#speech12000-20000` are
precise and hard to copy; readers mistyped them, and correct answers were withheld.

```mermaid
flowchart LR
    ID["canonical IDs"] --> L["prompt labels<br/>E1, E2, …"] --> R["reader reply<br/>cites E2"] --> B["labels back to IDs"] --> C{"every cited ID<br/>delivered?"}
    C -->|"yes"| OK["release"]
    C -->|"no or none"| NO["withhold"]
```

If the question or the evidence already brackets `E1`, another prefix is used, so quoting a source cannot be read as
citing it. In a 30-request comparison, three previously withheld answers were released 6 of 6 times and miswritten IDs
went from 7 requests to 0.

**Alternatives:** accept near matches (which weakens the one guarantee the check gives) or retry (which pays again and
may fail again). **Limit:** the check proves identity, never support.

### 5.5 Do not call a model that can only invent

A question about a silent clip retrieved a steady tone, and the audio model "heard" an opening time. Voice activity
detection finds no speech in that tone, so the absence is observable: a question worded as asking for spoken words,
with no transcript in evidence and no detected speech, now abstains without a model call. Likewise, every attachment
is opened by a restricted decoder first, after a text file sent "as an image" was once accepted and answered.

This is deliberately narrow. A differently worded question, or a recording with speech that does not hold the answer,
still reaches the model. We make no claim to have removed invented answers.

### 5.6 The boundary in the other direction

The folder allow-list that had removed legitimate images also let files through: it was applied where candidates first
came in, so a file arriving later, from a cache, or under another metadata key was never checked. In offline fault
injection seven such routes reached a model; after moving one authorization function to every boundary, none did,
with all 11 approved deliveries kept. Warm, it costs about 4 µs per text candidate and about 150 µs per image. It
authorizes files, not people, and a file can still change between the check and the model server's read.

## 6. Two obvious fixes we did not ship

For the page that was never read, the obvious step is to show it to a model that can read it. Both ways were tried,
with rules fixed first.

**Hand the request to the vision reader.** The page arrived byte for byte. Over 11 cases: **no gain and one
regression**, and none of the four pictured facts appeared in an answer. The comparison changed image and reader
together and had no irrelevant-image control, so even a good result would not have been enough.

**Attach the image to the text reader.**

![Image-only answers gained and correct refusals lost when the image was attached](figures/same_reader_tradeoff.svg)

*Attaching the page image gains 8 of 10 image-only answers (top) but loses 4 of 5 correct refusals (bottom); text answers do not change. Whiskers are 95% Wilson intervals.*

It read the page. It also mostly stopped declining. Asked for a locker number, with a lunch menu as page 2, it answered
"The locker number for Project Pine is LUNCH: MUSHROOM PIE". Asked for a departure time, with a blank form, it
answered "14:30", which appears nowhere. All four wrong answers passed citation checks. The frozen rule required no
new unsupported answer, so it was rejected, and the image-only page is left out and reported.

## 7. Measuring it

### The scorer that reported 5%

The evaluator frozen before the public-dataset run reported 9 and 10 correct of 205. The replies held more than ten
times that many. It expected a bare answer span where the system writes a cited sentence; its audio grader rejected the dataset's
task type, so all 50 sound answers were ungradable; and stripping citations deleted a citation used as a noun. We kept
the frozen scorer and its outputs, added a second one with formatting rules fixed before reading errors, and sent what
it could not decide to a blinded AI judge. **Run your evaluator on known-good replies in your system's real output
format before freezing it.**

### Answers against support

![Correct answers and correct answers with all support delivered, by dataset](figures/answers_vs_support.svg)

*Vermilion marks answers that were correct although the supporting evidence never reached the model. It is largest on MultiModalQA, where 8 of 9 correct answers lacked their picture.*

*Earlier build `37bf532`, reranked configuration, 2026-12-26. Samples are small, tasks and exposure differ (two sets
were development-exposed, one was adapted), and the sets must not be averaged.*

Where support is mostly text, correct and supported coincide. Where it is a picture, they part.

### Held-back cases

Ninety cases kept from the implementation work, run once on the earlier and the final build, thresholds fixed first:

![Held-back run: earlier build against final build](figures/held_back_run.svg)

*Each row compares the earlier build (blue) with the final build (vermilion) on one measure; lines are 95% Wilson intervals. The delivery measures move apart, while plain correctness overlaps.*

Delivery improved by a wide margin and correctness *with support* followed. Plain correctness did not move clearly
(+7, −4, p = 0.55), and the run **failed**: the named-file case, coverage of long passages, the choice of video, a
same-evidence control and two speech losses. The cases are now spent; a further change needs new ones.

### What it costs to run

![The same questions with the shared GPU busy and free](figures/latency_gpu_load.svg)

*Each row is the same questions timed twice: the gap is the cost of sharing the GPU with another job (2.4 times overall, and none for text, whose reader ran on another card). Log scale.*

The largest effect on latency in our measurement was not a code change: the same 34 questions took 2.4 times longer
while another job kept the shared GPU busy (not a planned comparison). Generation dominates either way. A reranker cache removed every repeated
reranker call and barely moved latency. And a 3 GiB free-memory floor did not protect a page that needed 6.5 GiB.
Details: [speed, caching and GPU memory](PERFORMANCE_AND_CACHING.md).

## 8. The trade-offs, in one table

| Choice | What it buys | What it costs |
|---|---|---|
| Omit what a reader cannot take, and say so | enforceable, testable, no citation for the unseen | those questions go unanswered |
| Bounded place per modality | pictures and speech are not crowded out | displaced passages; slower vision calls; sometimes an irrelevant picture |
| Read the window that holds the passage | the words are in what was played | one more read; still only one window |
| Pixels in reranking only where text is missing | nothing ranked blank | a picture beside long text is not looked at |
| Short labels, strict check | fewer correct answers withheld | says nothing about support |
| Refusals in words become abstentions | no cited "I don't know" | a true "the document does not mention X" loses its citation |
| One pass | countable calls, traceable loss | no second look |
| Two readers | a strong text reader, native audio and video | a queue, and the image-only page gap |
| Reranker cache off by default | no frozen first ranking | pays for repeats |

## 9. What this does not establish

- That models use what they are sent. We verify what leaves the gateway.
- Accuracy judged by people, or accuracy of the final build on public datasets.
- That the system reasons across modalities: text with one of images, sound or video is the only mixed input, and
  such questions are weak.
- That it refuses when it should. Some refusals are still missed, and invented answers remain possible.
- Resistance to prompt injection. Documents carrying instructions were not obeyed in 20 runs here; an earlier check
  saw the reader obey one.
- A latency or availability level, more than four requests at once, or production security.

## 10. What we would tell someone building one

1. **Log what was serialised, not what was selected.** Every failure above was invisible in selection logs.
2. **Make "not sent" a first-class outcome**, with a reason, and take the citation away with it.
3. **Count ties** in ranking scores. A spike means a ranker is looking at nothing.
4. **Treat a status of "applied" as a claim** to be checked against bytes.
5. **Score support next to correctness.** On mixed-modality questions they can differ by a factor of nine.
6. **When a change makes a model answer more, test what it should not answer.**
7. **Align time explicitly.** Retrieval by sound or picture does not put the right seconds in front of the model.
8. **Test the evaluator before you freeze it.**
9. **Record the load on shared hardware** with every latency, and size memory floors to the largest single
   allocation.
10. **Write down the failed qualification.** It tells the next engineer more than the passes do.

## 11. Reproducing it

The delivery, authorization, citation and refusal behaviour needs no GPU, weights or services (Python 3.12):

```bash
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
python -m pip install -r requirements-cpu.lock
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
python docs/release/evidence/overhead_microbench.py /tmp/omnirag-bench
python docs/article/figures/make_figures.py
```

With your own model servers, the [demonstration guide](../DEMONSTRATION_GUIDE.md) runs nine requests over text,
pages, sound, speech and video, including three that must be refused. The dataset, held-back and performance numbers
**cannot** be recomputed from this repository: they need data with mixed or unstated licences and private run records.

---

*Figure data: [exhibits.json](data/exhibits.json). Claim wording and scope:
[claims ledger](../release/PUBLIC_CLAIMS_LEDGER.md). Every experiment with its denominator:
[evaluation summary](../EVALUATION_SUMMARY.md). Design:
[architecture and trade-offs](../ARCHITECTURE_AND_TRADEOFFS.md). Companion:
[evaluating beyond answer accuracy](EVALUATING_BEYOND_ACCURACY.md).*
