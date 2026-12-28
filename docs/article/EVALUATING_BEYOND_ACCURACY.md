# Evaluating multimodal RAG beyond answer accuracy

A single accuracy number told us almost nothing about a system that answers over text, pictures, sound and video. It
hid answers with no support, refusals counted as answers, a scorer that was wrong by a factor of ten, and gates that
failed for reasons that had nothing to do with the change under test.

*Companion to [Why Retrieval Success Is Not Enough](ARTICLE.md). The examples come from Omni-RAG, a research prototype.
Correctness in them was judged by an AI that did not know which build or configuration produced an answer; no person
reviewed them, which is itself one of the limits below. Commit IDs belong to the unpublished development history.*

[Repository home](../../README.md) · [Evidence delivery](ARTICLE.md) ·
[Performance and caching](PERFORMANCE_AND_CACHING.md) · [Full evaluation](../EVALUATION_SUMMARY.md)

**In this article:** [Support](#1-score-support-beside-correctness) · [Citation checks](#2-a-citation-check-is-not-a-grounding-check) ·
[Scorer defects](#4-the-scorer-is-software-test-it) · [Exposure](#7-name-the-exposure-of-every-number) · [Checklist](#a-checklist)

## 1. Score support beside correctness

For each case, keep two bits: was the answer right, and did everything the dataset marks as needed reach the model.

![Correct answers and correct answers with all support delivered, by dataset](figures/answers_vs_support.svg)

*Vermilion marks answers that were correct although the supporting evidence never reached the model. It is largest on MultiModalQA, where 8 of 9 correct answers lacked their picture.*

On text the two agree. On a mixed text-table-image set, 9 of 30 answers were correct and **1** was correct with its
support delivered. The other eight came from text, tables or what the model already knew. An improvement in picture
retrieval could leave accuracy flat and change everything about how much to trust it.

Delivery has to be measured from what was sent, not from what was retrieved or selected: in our own logs those three
differed.

## 2. A citation check is not a grounding check

Every released answer on every dataset passed structural citation validation: the cited ID existed and had been
delivered. That included an opening time invented from a steady tone, cited to the tone. Keep the check, because it
stops fabricated sources, and never report it as support.

## 3. Treat refusals as their own outcome, in words and in status

A reply that says "the document does not mention this" can be released as `answered`, with citations. We counted 12 of
40 non-answerable cases doing exactly that under one configuration. Three things follow:

- classify outcomes from the reply as well as from the status field;
- keep unanswerable and distractor cases in every run, because a change that answers more will look better without
  them; one of ours answered 8 of 10 previously missed questions and invented answers to 4 of 5 unanswerable ones;
- decide what a true negative finding is. Treating whole-reply refusals as abstentions removed cited "I don't know"
  answers, and also the legitimate "the document does not mention X".

## 4. The scorer is software; test it

The scorer we froze before the run reported 9 and 10 correct answers of 205. The replies held more than ten times that.

| Defect | Why it happened |
|---|---|
| Exact match against a bare span | the system writes a cited sentence |
| All 50 audio answers ungradable | the grader accepted four task types; the data used a fifth |
| 40 of 40 mixed controls wrong | several facts matched as one phrase; stripping citations deleted a citation used as a noun |
| Correct refusals counted as failures | the runner classified an unsupported-media refusal as an error |

None was visible from the summary table. What would have caught all four: **run the scorer on a few hand-written
correct replies in the system's real output format, per dataset, before freezing it.**

When it happens anyway, do not edit the frozen scorer. Keep it and its numbers, write a second one with rules fixed
before anyone reads model errors, and publish both.

## 5. Gates that demand identical behaviour need a repeatable system

Several of our gates required that text, image and sound cases receive the same evidence before and after a change.
They failed. In 6 of 9 differing cases the **old** build did not reproduce its own evidence on a repeat: the reranker
returns slightly different scores for identical requests (up to 0.017), enough to swap the last item.

Before writing such a gate, run the baseline twice. Compare against its own variation, or cache the ranking during the
comparison.

## 6. A threshold the design cannot reach is a design finding

One gate required that the audio played cover at least half of the reference span, in the median. Measured: 0.33. The
system plays one 8-second window; the scoring side estimated the best achievable median on those cases at 0.46. The
gate was right to fail, and it failed because of an architectural choice, not a bug. Estimate the ceiling of your
design before fixing a threshold, and if the ceiling is below it, either change the design or say so.

## 7. Name the exposure of every number

| Label | What it can support |
|---|---|
| Development-exposed | regressions fixed or not; nothing about new cases |
| First use in the project | a fair first look; pretraining overlap still possible |
| Adapted dataset | your pipeline on your conversion; not comparable with published scores |
| Held back | one decision, once |

Never pool these. Never put one build's accuracy beside another build's latency. And a held-back set is **spent** the
moment you read its per-case results: our qualification failed, the failures are informative, and the next change
needs new cases.

## 8. What AI judging does and does not give

A blinded AI judge let us score hundreds of open answers consistently and without knowing which side produced them.
It does not give human-validated accuracy, and its errors may correlate with the model under test. We report its
numbers with that label each time and claim nothing a person would have had to check.

## A checklist

- [ ] Correct, and correct-with-support, per dataset
- [ ] Unanswerable and distractor cases, with refusal-in-words counted
- [ ] Delivery measured from bytes sent
- [ ] Scorer tested on known-correct replies before freezing
- [ ] Baseline run twice before any "same evidence" gate
- [ ] Design ceiling estimated before each threshold
- [ ] Exposure and build printed beside every number
- [ ] Failed gates published as failed

*Figures and denominators: [evaluation summary, Q12 to Q17](../EVALUATION_SUMMARY.md#q12-how-often-is-a-question-on-public-data-answered-correctly).
The datasets have mixed or unstated licences and replies contain their content, so these runs cannot be reproduced
from this repository.*
