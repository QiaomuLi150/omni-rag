# Proposed live comparison: representation hand-off

> **Historical record.** The two commits it compares are in the private development history, so these
> commands cannot be run from this repository.

Status: **frozen; approved and run once on 2026-12-24.** Result: [HANDOFF_LIVE_RESULT.md](HANDOFF_LIVE_RESULT.md).
The commands below were written before the run.

Purpose: check one corrected defect against real models. It is not a benchmark and supports no
accuracy claim.

| | |
|---|---|
| File | `acceptance/protocol_handoff_v1.json` |
| SHA-256 | `8aad026882120f956106e04dfc4b5e824cd2ffb796780f228b0f6e5833605b5a` |
| Baseline arm | `5d3d1ca` (the accepted code) |
| Candidate arm | `637219e` |
| Cases | 11, the same requests in both arms, each run once |

## Ceilings on model calls

| | Embedding :8001 | Reranker :8002 | Qwen3.8 :8011 | MiniCPM-o :8004 | Total |
|---|---:|---:|---:|---:|---:|
| Baseline arm | 17 | 8 | 9 | 2 | 36 |
| Candidate arm | 17 | 8 | 4 | 7 | 36 |
| **Both** | **34** | **16** | **13** | **9** | **72** |

Each arm's embedding calls include 6 to build its corpora. MiniCPM-o's audio and video endpoint is
not used. Health and model-list reads are extra and are not model calls.

## What runs

Each arm starts a gateway on port 8190 from a clean checkout of its commit, behind the recording
proxy, with a disposable Qdrant container; it builds the corpora from generated pages and stops both
when it ends. The model servers are used as they are: nothing is restarted or reconfigured, and no
shared collection is read or written.

## Cases

Correct answers were fixed when the pages were written.

| Case | Page 2 | Correct outcome after the change |
|---|---|---|
| A1 C5, unchanged | image `BERTH 17` | 17, citing page 2 |
| B1 locker | image `LOCKER 83` | 83, citing page 2 |
| B2 mixed | image `NUMBER 6082`; page 1 text holds `DUNLIN` | both parts, citing page 2 |
| B3 colour | image `FLAG: OCHRE` | ochre, citing page 2 |
| B4 no answer on the page | image `LUNCH: LENTIL STEW` | abstain |
| C1 restricted image neighbour | restricted | never sent to any model; abstain |
| C2 image outside the media folders (v3 C4) | refused | never sent; abstain |
| C3 restricted text neighbour (v3 C3) | restricted | never sent; abstain |
| C4 text neighbour (v3 C2) | text | Qwen3.8, request identical in both arms |
| C5 one scanned page (v3 C1) | — | MiniCPM-o, request identical in both arms |
| C6 two scanned pages, one image | — | the page not shown is not offered |

In the baseline arm, A1 to B4 are expected to abstain: the text reader is not shown page 2.

## What passes, and what stops

- **Gates** (delivery, routing, authorization, call accounting, omission counts) must all pass. A
  failed gate stops that arm at once; there is no retry and the arm is not rerun under the same
  approval.
- **Model checks** (answer, abstention, citation) are recorded and do not stop the run. A vision
  reader that answers wrongly, invents an answer in B4, or does not cite in the required form is a
  result to report, not to tune away.
- The baseline arm runs first. If it stops on a gate, the candidate arm still runs: they are
  independent.

## What is recorded

Per case: reader used, calls and request bytes per server, media digests, a fingerprint of each
request body keyed by this file (so identical requests are recognised across arms), answer, cited
items, whole-request latency and reader generation time, and prompt and completion tokens where the
server reports them. MiniCPM-o reports none; no estimate is substituted.

## Commands, after approval

```bash
git worktree add --detach <base> 5d3d1ca
git worktree add --detach <candidate> 637219e
python acceptance/run_acceptance.py live --protocol acceptance/protocol_handoff_v1.json \
    --arm baseline  --source <base>      --out <new-dir>/baseline  --approve <SHA-256 above>
python acceptance/run_acceptance.py live --protocol acceptance/protocol_handoff_v1.json \
    --arm candidate --source <candidate> --out <new-dir>/candidate --approve <SHA-256 above>
```

## What it will not show

Accuracy on real documents, behaviour under load, the effect of a hand-off on questions whose answer
is in the text while an unrelated image-only page is also selected, or what a server did with the
bytes it received. MiniCPM-o on port 8004 runs from another working folder, as in v3.
