# Evidence package: silent multimodal evidence loss

Four kinds of material. The article must not mix them.

| Kind | Code | Models | Says something about |
|---|---|---|---|
| Historical findings | earlier development code | Qwen3.5-9B and earlier readers | where evidence was lost in those experiments |
| Offline release measurements | `b497cad`, repeated on `5d3d1ca` | none (stand-in clients) | what can reach a model |
| Live functional acceptance | `5d3d1ca` (earlier `f70aba3`) | Qwen3.8 and MiniCPM-o | that 17 synthetic cases, stored pages included, worked end to end |
| Rehearsal and negative control | `5d3d1ca` | stand-ins, real vector store | that the checks can fail |

No result here compares systems or measures answer quality.

## Historical findings (development data, not re-measured)

| Finding | Source |
|---|---|
| Complete support over 39 image-and-table questions: union 27, fusion 18. The later counts (rerank 18, selected 11) were measured with blank image inputs and say nothing about reranking real images | final audit ledger, M36-R |
| Image and table answers 30% to 52% when given the gold evidence, 4% closed-book. Confounded: the gold-only input also has fewer distractors, different table-text length and image titles | final audit, A4 |
| Native images in the reranker raised complete top-5 support from 17/14 to 66/66 of 200 (44/42 to 73/73 with an experimental selector). Not shipped: the pre-set gate failed on repeat agreement (82% without images) and on latency (4.4× at P95) | final audit, C5 |

These describe loss in ranking and packaging. They are not effects of the release corrections, which
address what may reach a model and whether that is recorded. **They are not measurements of
Qwen3.8**, which was not the reader when any of them was taken.

## Where the boundary of observation lies

```mermaid
flowchart LR
    Q[Request] --> R[Retrieve] --> K[Rerank] --> S[Select] --> P[Package] --> Z[Serialise]
    Z ==>|1 application boundary| X[Recording proxy] ==>|2 transport| M[Model server]
    M --> D[Decode] --> E[Preprocess] --> U[Model uses it]
    subgraph seen[Verifiable]
      R
      K
      S
      P
      Z
      X
    end
    subgraph partial[Partly or not observable]
      D
      E
      U
    end
```

At boundary 1 the media bytes can be hashed. Past boundary 2 only the signals in
`SERVER_SIDE_MEDIA_VERIFICATION.md` exist.

## Media authorization: fault injection before and after (offline)

"Delivered" means a model client received the file. Before is `7ceb957`, after is `b497cad`. The
same run on the integrated commit `5d3d1ca` gives an identical after-trace, and the 71 boundary and
request-safety tests pass (52 of them fail before).

| Path | Class | Unapproved delivered before | after | Approved delivered after |
|---|---|---|---|---|
| Expanded neighbouring page | public request | yes | no | yes |
| Native audio hit, default collection | public request | yes | no | yes |
| Media roots unset, file outside the project | public request | yes | no | — |
| Cached or replayed `image_path` at reranker | internal | yes | no | yes |
| Cached or replayed `media_path` at reranker | internal | yes | no | yes |
| Cached or replayed `frame_paths` at reranker | internal | yes | no | yes |
| Video alias at reader entry | internal | yes | no | yes |
| Native audio hit, selected scope | control | no | no | yes |
| Index `image_path` | control | no | no | yes |
| Index nested metadata alias | control | no | no | yes |
| Index `media_path` alias | control | no | no | yes |
| Symlink to outside | control | no | no | — |
| Local fallback chunk | control | no | no | yes |

7 leaking paths closed, 6 controls unchanged, 11 approved deliveries kept.

## Live functional acceptance: 17 of 17 (2026-12-24)

Owner-approved run of `acceptance/protocol_v3.json` (SHA-256 `15722d3a…`) on a clean checkout of the
integrated code `5d3d1ca`, with corpora built during the run from synthetic fixtures into a private
Qdrant. Record: `ACCEPTANCE_V3_RESULT.md`.

| Role | Model and revision |
|---|---|
| Text reader | Qwen3.8-27B `37561816…`, BF16, served to other work as well |
| Vision, audio, video | `openbmb/MiniCPM-o-4_5` `503e7542…` |
| Embedding, reranker | Qwen3-VL-2B `9f2f7e71…`, `4bd860ac…` |

| What was checked | Result |
|---|---|
| Provider payload identity | attached media and stored page images left the gateway with the fixtures' exact SHA-256 |
| Media authorization | video, audio and image outside the media folders refused; nothing sent |
| Authentication and limits | missing key, wrong key and over-limit request refused; no model call |
| Answers | correct on the invented content; abstained where the reader lacked the answer |
| Model requests | 25, equal to the ceilings: embedding 10, reranker 4, reader 7, vision 2, MiniCPM-o audio and video 2 |

Two earlier runs covered less: 12 of 12 on `f70aba3` (`ACCEPTANCE_V2_RESULT.md`) and 8 of 8 on
`b497cad` (`PHASE_A_RESULT.md`).

**This is synthetic functional acceptance, not benchmark performance.** Each case ran once.

## Stored document pages (verified live)

| Checked | Result |
|---|---|
| An image-only page is reranked as an image and the selected one read as an image | hashes as expected; correct answer, page cited |
| A neighbouring page reaches reranker and reader by page expansion | watched text seen in both requests; answer used it |
| A restricted neighbour | its text and image in no model request; value withheld |
| A neighbour whose image is outside the media folders | its image in no model request; value withheld |

A negative control with stand-in models, with the restriction and the outside path removed, failed the
two cases on exactly the "never sent" checks, so those checks can fail.

## A drop that is not recorded: expanded image-only pages

Page expansion runs on the text route, and that route hands no image to the reader. A neighbouring
page that is only an image:

1. is added and **ranked using its image**,
2. appears in the returned evidence,
3. reaches the reader as an evidence block with **empty content** and a citation token it is allowed
   to use,
4. is never read, and no reason code says so.

Observed live in case C5 (step 1 and the absence of its image at the reader) and in the code that
packs evidence (step 3). The approved page held the answer, and the reader abstained without citing
it. That is one case: how often a real model cites such a page has not been measured. Not fixed in
this release.

**Since that run** (not part of the v3 result): see the next section. The table and limits further
down describe the accepted release `5d3d1ca`.

## The correction, and what the live run showed

**The failure.** C5 asked for a berth number. The approved second sheet held it as an image. It was
retrieved, expanded to, authorized, ranked as an image and selected, then reached the text reader as
an empty block that could be cited. The reader abstained.

**Root cause.** Two faults together: the reader was chosen from the route before the evidence was
known, and prompt blocks and citation tokens did not depend on whether the content could be delivered.

**Alternatives.** Withhold the page and say why; hand the request to the vision reader; use stored
text where there is any (already done); run OCR at query time (rejected: a new stage). Details:
[REPRESENTATION_HANDOFF.md](REPRESENTATION_HANDOFF.md).

**What reaches the reader for C5**

| | Reader | Images | Blocks and citation tokens | The missing page is |
|---|---|---:|---|---|
| Accepted release `5d3d1ca` | Qwen3.8 | 0 | Sheet 1, and sheet 2 **empty** | not mentioned |
| Candidate `637219e`, hand-off on | MiniCPM-o | 1 | Sheet 1, and sheet 2 naming the image | delivered, **not used** |
| Final default | Qwen3.8 | 0 | Sheet 1 only | recorded as withheld, not citable |

**Paired live outcomes** ([full record](HANDOFF_LIVE_RESULT.md), 11 cases, 72 model calls): delivery
gates passed 11 of 11 in both arms. Against the correct answers: 0 gains, 1 regression, 10 ties. The
vision reader answered none of the four questions whose answer was only on a pictured page, and its
way of declining was not recognised as an abstention. So the hand-off is **off by default and not
qualified**; withholding, the recorded reason and the removed citation token are on.

**What this is evidence of.** Sending the right bytes to a model is not the same as the model using
them, and tests with stand-in models cannot tell the two apart. This was a targeted check of one
defect, not a measurement of answer quality.

**Trade-offs and cost.** Changing the reader changes everything the reader does, including how it
declines, and could not be separated from delivering the image. On the five hand-off cases the whole
request took 2.6 to 3.6 s longer, single timings, against up to 3.2 s of variation on identical
requests. MiniCPM-o reports no token counts. Withholding adds no model call.

**Still limited.** A pictured page on a text question is not read in the default configuration. The
image route reads one image per request. A page with partial text counts as readable. The MiniCPM-o
audio and video routes were not examined live.

## Where evidence can be dropped, and what records it

| Stage | Record | Meaning |
|---|---|---|
| Media authorization, per candidate | `metadata.media_integrity`: authorization, availability, counts | a path was refused or missing, per media kind |
| Reranker serialisation | `REFERENCE_NOT_SERIALIZED` | a media reference existed but no media was sent |
| Reranker serialisation | `SERIALIZED`, `TEXT_ONLY` | what each candidate carried |
| Reader entry | `UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD` | media evidence that could not be used was withheld |
| Context budget | `EVIDENCE_OMITTED`: `NO_REMAINING_TEXT_BUDGET`, `IDENTITY_OVER_BUDGET` | dropped to fit the model |
| Context budget | `EVIDENCE_SHORTENED_TO_FIT_CONTEXT` | shortened |
| Native route | `NATIVE_ROUTE_TEXT_ONLY_FALLBACK` | a media route answered from text |

Not every drop has a reason code. Besides the one above, the last media check before the reader
(`_authorize_evidence_media`) removes a refused path from an item without adding a record of its
own.

## Sanitized traces

- `traces/live_v3_model_calls.jsonl`: intent and outcome for the 25 model calls of the live run.
- `traces/refused_dispatch.jsonl` (stand-ins): a real refusal found in rehearsal. The gateway passed
  audio to MiniCPM-o as a temporary file outside the approved folders; the proxy refused it before
  transport and halted. The proxy's approved folders were corrected to include the run's private
  temporary folder.
- `traces/rehearsal_model_calls.jsonl` (stand-ins): intent and outcome for all 8 calls of a passing
  rehearsal.

They hold hashes, sizes and identifiers only.

## Limits that remain

- **Server-side preprocessing is not observable** for audio and images on MiniCPM-o, which returns
  no receipt. For video it reports frames sampled and seconds.
- **Semantic consumption cannot be shown.** Token counts, payload hashes, HTTP success and a correct
  answer are not proof that a model used what it received.
- Stored pages were run live once, on small synthetic corpora ingested without PDF parsing or OCR.
- A file can change between the check and its use.
- Lecture, multi-channel, ingestion and attachment-transcription paths are not covered.

## Overhead

Authorization check: about 4 µs per text candidate and 146 to 170 µs per image candidate. Method
and ranges: `docs/release/PUBLICATION_EVIDENCE.md`. The recording proxy is acceptance tooling and
its overhead was not measured.

## Reproduce

```bash
docs/release/evidence/before_after.sh --current-only NEW_DIR  # self-contained check (no historical Git commits needed)
# Full before/after replay (needs private dev Git history): docs/release/evidence/before_after.sh NEW_DIR
python -m pytest acceptance/tests                          # proxy fault injection
python acceptance/run_acceptance.py rehearsal --source CHECKOUT --out NEW_DIR   # needs docker
```
