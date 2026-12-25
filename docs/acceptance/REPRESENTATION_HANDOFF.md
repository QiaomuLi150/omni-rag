# A selected page that no reader saw: the representation hand-off

Status on 2026-12-24: **run live; verdict `HANDOFF_REGRESSION`.** The image-only page reached the
vision reader and the reader did not use it ([result](HANDOFF_LIVE_RESULT.md)). The hand-off is
therefore **off by default and not qualified**. Withholding an undelivered page, recording why and
removing its citation token are on. The accepted release `5d3d1ca` / `26fb5e0` and its
[protocol v3 result](ACCEPTANCE_V3_RESULT.md) are unchanged.

## The live failure

Protocol v3, case C5, run live on `5d3d1ca`. The question was "What is the berth number for Project
Tern?". Sheet 1 of the document says the berth is on the next sheet; sheet 2 is an approved,
image-only page that reads `BERTH 17`.

| Step | What happened |
|---|---|
| Retrieval, `retrieval_k` 1 | Sheet 1 |
| Page expansion | Sheet 2 added |
| Authorization | Both images inside the approved folders |
| Reranker | Received sheet 2 **as an image** |
| Evidence selection | Both pages selected |
| Reader | Qwen3.8, no image: a block for sheet 2 with **empty content** and a valid citation token |
| Answer | Abstained; the reader's reply named only sheet 1 |

The response was an abstention with no evidence list, and nothing in it or in its telemetry said
that sheet 2 went unread. The live journal shows that no image was sent to the reader; the empty
block and its token are shown by the offline reproduction on the same code. The abstention was correct for what the reader saw, and the reader did not invent a
number; a model that did, citing the empty block, would have passed citation verification.

## Root cause

Two separate faults, both needed for the failure:

1. **The reader is chosen from the route, before the evidence is known.** A text question takes
   `QWEN_TEXT`, and only `QWEN_IMAGE` attached images. The provider client already sends any request
   that carries images to the vision reader, but this route never gave it one.
2. **Packaging and citation eligibility did not depend on delivery.** Every selected item got a block
   and a citation token, whether or not anything was in the block.

Not causes: retrieval, expansion, authorization and reranking behaved as designed. Native-image
delivery was supported and unused.

The same second fault affected the visual route: when two image-only pages were selected and the
reader took one image, the other was offered as an empty block with a citation token.

The last media check before the reader, `_authorize_evidence_media`, was a further unrecorded path:
it could remove an image (a file deleted between retrieval and reading) and say nothing. It was not
involved in C5.

## Alternatives

| | Correction | Decision |
|---|---|---|
| A | Withhold unsupported image-only evidence and record why | **Kept, as the fallback** whenever an image cannot be delivered |
| B | Send the request to the existing vision reader when selected evidence is image-only | Implemented and run live; the reader did not use the page. **Now opt-in, off** |
| C | Use stored text where there is any | Already the behaviour; unchanged, and such pages are never attached |
| D | OCR or transcribe at query time | Rejected: a new stage and extra compute in the query path. Ingestion already has an OCR option (`--ocr auto`); pages it can read carry text and never reach this case |

## The mechanism

`src/gateway/reader_delivery.py`, used by the controller between evidence selection and prompt
construction, on the `QWEN_TEXT`, `ASR_QWEN` and `QWEN_IMAGE` routes:

1. Evidence with stored text is delivered as text. A neighbouring page added by expansion is now read
   from the same text fields as a retrieved page (`text`, `content_text`, `ocr_text`,
   `asr_transcript`); before, it was read from `text` only.
2. **Opt-in only** (`MMR_TEXT_ROUTE_IMAGE_HANDOFF=1`, off by default): on the text routes, the first
   selected item that has **only** an authorized image is attached to the reader call, which the
   provider sends to the vision reader. Its block says it is the attached image. At most one image,
   within the existing image limit.
3. Anything that can be delivered neither way is removed from the prompt **and from the citation
   list**, and recorded with a reason. A citation of it fails verification.
4. If nothing remains readable, the request abstains without calling a reader.

| Reason recorded | When |
|---|---|
| `IMAGE_BUDGET_EXHAUSTED` | A further image-only page |
| `VISION_READER_NOT_CONFIGURED` | No `GENERATION_VISION_URL` |
| `VISION_READER_UNAVAILABLE` | Its health check fails |
| `HANDOFF_DISABLED` | The hand-off is not switched on (the default) |
| `READER_CONTRACT_UNSUPPORTED` | The opt-in typed-answer contract is on |
| `MEDIA_FILE_MISSING`, `MEDIA_OUTSIDE_ALLOWED_ROOTS` | Lost or refused at the last check |
| `UNSUPPORTED_REPRESENTATION`, `NO_READABLE_CONTENT` | Neither text nor a usable image |

A health check (`GET /health`, not a model call) is made only when an image-only page is waiting. It
exists so that a text question keeps its text reader, with the omission recorded, while the vision
reader is down. It is tried once, with a 1 s timeout. If the check passes and the call then fails, the
request abstains: there is no second dispatch and no fallback to the text reader. The provider
client's existing transport retries still apply to that one dispatch (by default the same request is
sent again after a 500, 502, 503 or 504).

**Where a caller sees it.** `metadata.reader_delivery` on the withheld evidence item;
`telemetry.reader_withheld_count` and `reader_image_handoff_count` (also on abstentions);
`usage.generation_model_posts.vision_reader`. The internal record adds candidate IDs, pages and
reasons.

Citation eligibility now means "this was in front of the reader". It does **not** mean the evidence
supports the sentence that cites it.

## Before and after, offline

Same requests through the real controller and provider client, with capturing fake models. "After"
is with the hand-off switched on, as in the live run; by default, the rows that hand a page to the
vision reader behave like the "no vision reader" row:

| Request | Before | After |
|---|---|---|
| Text evidence only, with or without expansion | Text reader | **Byte-identical** request, no health check |
| Page with both text and an image | Text reader, text | **Byte-identical** |
| Image outside the approved folders | Text reader | **Byte-identical**; the image reaches no model |
| Sheet 1 text + image-only sheet 2 (C5) | Text reader; sheet 2 an empty block | Vision reader; 1 image; sheet 2 citable |
| Two image-only pages + one text page | Text reader; two empty blocks | Vision reader; 1 image; the second page withheld |
| Same, no vision reader | Text reader; empty block | Text reader; block and token gone, omission recorded |
| Visual route, two image-only pages | 1 image; 2 citation tokens | 1 image; 1 token |

## Deterministic results

- On the live-tested code `637219e`, `tests/test_reader_handoff.py` had 26 cases. On the accepted code
  **20 failed and 6 passed**; the 6 are controls that already held (text-only requests, restricted,
  refused and missing images). Several of the 20 failed there only because the record they check did
  not exist; the first, C5 itself, failed because the text reader was sent an empty block.
- Ten cases were added for the default. Five of them fail on `637219e`, where the hand-off was on.
- Covered: image-only neighbour; text neighbour; mixed text and image; restricted neighbour; image
  outside the approved folders; missing file; image lost at the last check; image limit; no vision
  reader; health check timing out; vision reader failing after its health check; hand-off off and on;
  nothing readable; citation of withheld evidence, alone and beside a valid one; JPEG, WebP and TIFF.
- Release suite on `637219e` before the live run (CPU only): 2,722 passed, 51 skipped, 59 deselected, 0 failed, in
  forward and reverse file order; 34 acceptance-tooling tests passed.
- The rehearsal of the [comparison protocol](HANDOFF_PROTOCOL.md) with stand-in models passed 11 of
  11 in both arms, and the live candidate then failed five model checks. Stand-ins answer from what
  they are sent; they cannot show that a model reads it.

## Live validation

**Run on 2026-12-24.** [Result](HANDOFF_LIVE_RESULT.md): delivery gates 11 of 11 in both arms; against
the correct answers 0 gains, 1 regression, 10 ties; verdict `HANDOFF_REGRESSION`. The accepted default
(Qwen3.8 with the page withheld) was not run live on a text question.

## Trade-offs

These apply when the hand-off is switched on, which is not recommended.

- **A different model answers the whole request.** When any selected item is image-only, MiniCPM-o
  receives all the text evidence as well as the image, instead of Qwen3.8. This holds even if that
  page is irrelevant to the question (a cover, a blank or decorative page). Whether answers get
  better or worse on real mixed corpora has **not been measured**.
- **Declining changes too.** An abstention is recognised from how a reply opens. Live, MiniCPM-o
  restated a page's "see the next sheet" instead of declining, and the reply was not marked as an
  abstention.
- **Table questions lose the working-line prompt** on a hand-off: the vision reader gets the plain
  evidence prompt.
- **More load on MiniCPM-o, outside its call budgets.** A hand-off counts against the request's
  reader dispatch limit, but `MMR_MINICPM_REQUEST_CALL_BUDGET` does not limit vision-reader calls
  (as before for the visual route).
- **MiniCPM-o reports no token counts**, so usage is `UNAVAILABLE` for these requests. It serves one
  request at a time, so a hand-off can wait behind audio and video work.
- **The prompt limit is unchanged.** Evidence text is capped at 12,000 characters on every route,
  as it already was on the visual route. How MiniCPM-o handles a long text prompt with one image has
  not been measured.
- **Cost measured so far:** the health check, about 1 ms median (4 ms worst of 20) against the
  running server. Vision-reader latency and GPU time for these requests have not been measured.
- **Compatibility:** responses without a hand-off or omission are unchanged. New, and only when they
  apply: two telemetry counts, `metadata.reader_delivery`, two fallback codes.

## Limits that remain

- **A pictured page on a text question is not read** in the default configuration. It is reported as
  withheld. The C5 question stays unanswered.
- **One image per request.** A second image-only page is withheld, so a question that needs two
  pictured pages cannot be answered from both.
- **Stored text counts as readable.** A page whose text is partial (a heading over a figure) stays on
  the text reader, which does not see the figure. No attempt is made to judge whether text suffices.
- **MiniCPM-o audio and video routes are not covered.** Reading the code, evidence without a
  transcript can still be an empty block beside the one recording that is attached. Not tested here.
- **The opt-in context packager** chooses its own representation and was not changed.
- **The multi-channel `/v1/omni/ask` reader** is separate code. Reading it, an image-only page is
  already either attached or marked omitted with a reason. Not changed and not re-tested.
- **Server-side consumption stays unobservable.** The bytes sent are known; what a model did with them
  is not.
