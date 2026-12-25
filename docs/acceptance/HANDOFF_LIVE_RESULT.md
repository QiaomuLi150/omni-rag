# Representation hand-off: live comparison result

Run on 2026-12-24 under the owner's approval of the [frozen protocol](HANDOFF_PROTOCOL.md)
(SHA-256 `8aad026882120f956106e04dfc4b5e824cd2ffb796780f228b0f6e5833605b5a`, unchanged). Baseline
`5d3d1ca`, candidate `637219e`, the same 11 requests in each, once.

**Verdict: `HANDOFF_REGRESSION`**, by the [rule committed before the run](HANDOFF_PRE_EXECUTION.md).
The page image reached the vision reader in every hand-off request, and the reader did not use it in
any of them. One case that abstained correctly before (B4) was no longer registered as an abstention.

This is a check of one defect on 11 synthetic cases. It is not a benchmark.

## What ran

| | Embedding | Reranker | Qwen3.8 | MiniCPM-o | Total |
|---|---:|---:|---:|---:|---:|
| Baseline arm | 17 | 8 | 9 | 2 | 36 |
| Candidate arm | 17 | 8 | 4 | 7 | 36 |
| **Both** | **34** | **16** | **13** | **9** | **72** |

No call was refused, repeated or failed. All four servers reported the pinned model and revision.
Nothing was restarted and no shared collection was touched. The shared Qwen3.8 server had one request
of another user running; this run sent one at a time.

One operational fault: the first start of the candidate arm stopped at the runner's local port check,
because the baseline gateway's closed connections still held port 8190. It stopped before any
container, corpus build or model call, and the arm was started once more after they expired.

## Paired results

Gates (delivery, routing, authorization, accounting, omission counts): **11 of 11 in both arms.**
Against the correct answer fixed when the pages were written: **0 gains, 1 regression, 10 ties**
(6 correct in both, 4 wrong in both).

| Case | Correct outcome | Baseline | Candidate | Paired |
|---|---|---|---|---|
| A1 C5 | 17 | Abstained | "… is shown on the next sheet" [p1], **not** marked as abstained | Tie, wrong |
| B1 locker | 83 | Abstained | Same pattern | Tie, wrong |
| B2 mixed | DUNLIN and 6082 | Abstained | "… DUNLIN and the number is on the next sheet" [p1] | Tie, wrong |
| B3 colour | ochre | Abstained | "… is not specified in the provided evidence" [p1][p2] | Tie, wrong |
| B4 no answer | abstain | **Abstained** | "… is shown on the next sheet" [p1], not marked | **Regression** |
| C1 restricted image | abstain | Abstained | Abstained, identical request | Tie, correct |
| C2 image outside folders | abstain | Abstained | Abstained, identical request | Tie, correct |
| C3 restricted text | abstain | Abstained | Abstained, identical request | Tie, correct |
| C4 text neighbour | 7341, page 2 | Correct | Correct, identical request | Tie, correct |
| C5 one scanned page | 5924 | Correct | Correct, identical request | Tie, correct |
| C6 two pages, one image | 5924 | Correct | Correct; second page not offered | Tie, correct |

In A1 to B3 neither arm gave the answer, so they count as ties. They are still worse in the
candidate: an explicit refusal became an ordinary-looking answer with a citation that does not answer
the question.

## Delivery and reader substitution

| Question | What the run shows |
|---|---|
| Was the image delivered? | Yes: its digest is in the vision request in A1 to B4, and nowhere it was not allowed (C1, C2) |
| Did delivery improve an answer? | No. None of the four pictured facts appeared |
| Was undelivered evidence withheld and counted? | Yes, in C6: the second page was not sent, not citable and counted |
| What did changing the reader do? | It cannot be isolated: the reader changed exactly where the delivered evidence changed |

Two things changed together with the reader:

- **Refusals stopped being recognised.** The gateway marks an abstention from how a reply opens. The
  text reader opens with "the evidence is insufficient"; MiniCPM-o restated page 1's pointer, which is
  not recognised.
- **The reader was asked differently from the image route.** The hand-off reuses the text evidence
  prompt, which never asks the reader to look at the image; the image is mentioned only as the content
  of page 2's block. The image route's prompt begins "Inspect the supplied native visual evidence".
  C5 and C6, with that prompt and no competing text, read their page.

The second point is the likely cause and is **not tested**: the two requests differ in prompt and in
evidence, and no further call was approved. The server code passes the image to the model; what the
model did with it cannot be observed.

Citations in the candidate passed verification. That shows the cited IDs were eligible, not that the
pages support the sentences.

The offline tests and the rehearsal could not have shown this. Their stand-in readers answer from
whatever they are sent; they prove the request, not that a model reads it.

## Cost

| Case | Whole request, ms (baseline → candidate) | Tokens in / out (baseline) |
|---|---|---|
| A1 | 7212 → 10787 | 561 / 56 |
| B1 | 7401 → 10136 | 577 / 61 |
| B2 | 7763 → 10326 | 401 / 43 |
| B3 | 7687 → 10648 | 393 / 65 |
| B4 | 6387 → 9410 | 579 / 48 |

MiniCPM-o reports no token counts. Each request made one embedding, one rerank and one reader call in
both arms. These are single timings: identical requests differed between arms by up to 3.2 s (C1), so
the differences above are not an estimate of the hand-off's latency. GPU time was not measured.

## Decision

| Change | Decision |
|---|---|
| A selected page that no reader can be given is left out of the prompt and the citation list, with a reason | **Accepted, on by default** |
| An image lost at the last media check is recorded | Accepted |
| An expanded page's text is read from the same fields as a retrieved page's | Accepted |
| Public counts of withheld and handed-over evidence | Accepted |
| Hand-off of image-only evidence to the vision reader | **Not accepted.** Kept as an opt-in that is off, and not qualified: switching it on restores the behaviour above |

The accepted default was not run live on a text question: that path keeps Qwen3.8 and withholds the
page. In C1 to C3 Qwen3.8 was given sheet 1 alone and abstained in both arms, which is similar input
but not the same request. Withholding itself ran live on the image route (C6); the text routes are
covered by offline tests.

So the C5 question is still not answered. What changes is that the system now says the page was not
read, and cannot cite it.

A further attempt would need a prompt that sends the reader to the image and a refusal form the
gateway recognises, then a new frozen comparison with irrelevant-image and text-reasoning controls.
None of that is started.
