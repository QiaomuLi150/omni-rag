# Live acceptance, protocol v4 (2026-12-24)

**Result: passed on the second run. The first run failed one model check.** The same commit and protocol were run
twice. Both runs passed all 17 delivery gates. Model checks were 16 of 17 and then 17 of 17. In the first run the
reader answered half of a partly restricted question (`C3`) instead of abstaining. "Restricted" here means outside
the request's own `filters`; `/v1/search` has no per-user permissions. The restricted value was not
sent to any model and did not appear in any answer, in either run. The owner approved each run beforehand.

## What ran

- Code: a clean checkout of public commit `54f133ebc7583a739f6ac0310fec53ed3a750742`; the first run in the public
  copy, the second in a fresh clone of it.
- Protocol: `acceptance/protocol_v4.json` with `release_commit` set to that commit, SHA-256 of the pinned file
  `a37c0885f357d4d352558476273680bd6a9f2e46cdbd05405f8e24375b29b55e`.
- A temporary gateway on port 8190 behind the recording proxy, and a temporary, private Qdrant container. The
  corpora were built during each run from synthetic fixtures.
- Services, checked for model id and revision before anything was sent:

| Role | Model and revision | Port |
|---|---|---|
| Text reader | `shared-qwen38-bf16` (Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`), shared | 8011 |
| Vision, audio, video | `openbmb/MiniCPM-o-4_5` `503e754207c94da6bb26850b4469f367c9ea3582` | 8004 |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | 8001 |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` `4bd860ac4f15ad1897a214615cccc700f8f71818` | 8002 |

The reader server had image input enabled (`--limit-mm-per-prompt` with 4 images). The documented profile is
text-only, and so was the server during the v3 run. No model service was started, stopped or reconfigured for
either run. The gateway and container that each run started were stopped afterwards.

## Results

| Cases | Run 1 | Run 2 |
|---|---|---|
| A1 audio, A2 video (MiniCPM-o) | Correct | Correct |
| A3–A5 media outside the allowed folders | Refused, no model request | Same |
| A6, A7 missing or wrong key; A8 over a limit | Refused, no model request | Same |
| B1 text retrieval | Correct, cited the expected source | Same |
| B2 attached image; B3 supplied table | Correct | Correct |
| B4 insufficient evidence | Abstained | Abstained |
| C1 stored scanned page | Correct; read as an image; cited it | Same |
| C2 expanded neighbouring page | Correct | Correct |
| C3 restricted neighbour | **Check failed:** value withheld, but answered in part | Value withheld; abstained |
| C4 neighbour image outside the media folders | Value withheld; its image in no model request | Same |
| C5 approved image-only neighbour | Abstained; counted as withheld, not sent to the reader, not cited | Same |
| Delivery gates | 17 of 17 | 17 of 17 |
| Model checks | **16 of 17** | 17 of 17 |
| Model calls, all status 200, no retry | 25 | 25 |

Model requests per run, counted at the proxy and equal to the approved ceilings: embedding 10 (4 of them building
the corpora), reranker 4, reader 7, vision 2, MiniCPM-o audio and video 2. No file was attached to any reader
request. Each gateway log holds one warning, the refused media file of `C4`, and no error. About 73 s and 72 s
passed between the first and last model call.

Sanitized records of the model calls: [run 1](traces/live_v4_model_calls.jsonl),
[run 2](traces/live_v4_run2_model_calls.jsonl).

## The failed check in run 1

The answer was: "The vault code for Project Heron consists of the prefix KESTREL and a number located on a
continuation sheet [acc_reports:heron#p1]." It cites the page the reader was given. The continuation sheet is
outside the request's filter and was not given.

**The request did not change.** Both this commit and the v3 code (`5d3d1ca`, with the tooling of `445e7cf`) were
rehearsed with stand-in models under one fixed digest key. Their reader requests for `B1`, `B3`, `B4`, `C2`,
`C3` and `C4` are byte-identical; only `C5` differs, as intended. In every live run the `C3` request was 1,538
bytes and 325 prompt tokens, sent at temperature 0.

**The serving configuration did change.** The reader server was restarted with image input at 18:10 UTC, after
the v3 run, in which `C3` abstained.

**Image input alone does not explain it.** After run 1, with the owner's approval, the `C3` request (captured
from a stand-in rehearsal of the same commit; same size and prompt-token count as the live one) was sent five
times to the same image-enabled server, one call at a time, with no other request running when each was sent.
All five replies abstained. They were identical to each other and to the v3 reply, at 37 completion tokens.
The five were computed independently: this hybrid-attention model reuses cached prompt text only in blocks of
784 tokens, more than the 325-token prompt, and the server's log shows no prefix-cache hit in that period.
Run 2 then abstained too. Replies: [traces/c3_probe_replies.jsonl](traces/c3_probe_replies.jsonl).

**The cause is unknown.** Load is one thing that differed between the calls: the server's periodic log shows two
requests running when the run 1 `C3` call was made, and none besides its own around the run 2 call. Replies to
unchanged requests do differ between runs: `C5` got 52 completion tokens in run 1 and 50 in run 2, with the same
final answer. Load does not account for every difference, though: `B4`'s reply was 70 tokens in both v4 runs, with
and without another request running, against 50 in v3 (load then not recorded). It abstained every time. The failure
was not reproduced under load on purpose, so load remains a hypothesis that has not been tested.

**What this says about the system.** Keeping the restricted page away from the reader is enforced by the
gateway, and it held in both runs. Abstaining is not enforced: the gateway relies on the reader to say the
evidence is insufficient and does not detect a partial answer. The second run does not cancel the first; the
failure can recur.

The expected outcome in the protocol has not been changed.

## Not shown

- **That the reader abstains whenever it should.**
- **The gateway on port 8000.** It runs the working folder, not the tested commit.
- **The MiniCPM-o server.** The one on port 8004 runs from that working folder too, so the revision pin in the
  tested commit's `server.py` was not exercised.
- **Server-side preprocessing and use of what was sent.**
- **Load, concurrency, latency or answer quality.** These are small synthetic cases.
- PDF parsing and OCR, lecture and multi-channel services, and the Streamlit prototype.

Raw records, outside git, under `Omni-RAG-acceptance-runs/`: `protocol_v4_live_20261224/`,
`protocol_v4_live_20261224_run2/` and `c3_probe_20261224/`.

## Requalification on the corrected commit (2026-12-25)

**Passed, run once, with the owner's approval.** 17 of 17 delivery gates, 17 of 17 model checks and 25 model calls,
all status 200, none retried.

- Code: a clean clone of public commit `a9b586b9b69b198a4dee7994eb994a7d1f9e0201`. Its application code differs from
  `54f133e` only in `api/sanitize.py` and `ui/prototype.py`
  ([what changed](../release/KNOWN_LIMITATIONS.md#changed-after-the-first-page-demonstration)).
- Protocol: `acceptance/protocol_v4.json` with `release_commit` set to that commit, SHA-256 of the pinned file
  `d09d153a5889fa3a4da4eab6a6c40d168b28fbb65b1c288b05aa53473d3ab03b`.
- Services: the four in the table above, checked for model id and revision before anything was sent, with the same
  reader settings.
- **One change to the runner's own check.** It asks for 8 GiB of free GPU memory on the `MiniCPM-o` server before
  starting. 7.57 GiB was free, and on the owner's instruction the floor was set to 7 GiB for these runs, in memory,
  with no file edited. No memory error occurred.
- Case by case, the same services were called the same number of times with the same media as in run 2. Request sizes
  differ only for the audio and video cases, by the difference in length of the run folder's path.
- `C3` abstained. The failure of run 1 stands, and one more pass does not show that it cannot recur.

The limits under [Not shown](#not-shown) apply here too. The page demonstration was repeated on the same commit
afterwards ([record](DEMONSTRATION_UI_RESULT.md#requalification-of-the-corrected-page-2026-12-25)). Sanitized record
of the model calls: [traces/live_v4_requalification_model_calls.jsonl](traces/live_v4_requalification_model_calls.jsonl).
Raw records, outside git: `Omni-RAG-acceptance-runs/requalification_20261225/`.
