# Live acceptance, protocol v2 (2026-12-24)

**Result: 12 of 12 cases passed**, approved by the owner before the run.

## What ran

- Code: clean checkout of `f70aba3` (branch `reader/qwen38-default`), with the untracked
  `data/indices` copied in.
- Protocol: `acceptance/protocol_v2.json`, SHA-256
  `cf49d77f02d002de7da942987756d8f770e365c78d1bcb8e1f201a6e27a7773f`.
- A temporary gateway on port 8190 behind the recording proxy.
- Services: reader `shared-qwen38-bf16` (Qwen3.8-27B, :8011, shared), MiniCPM-o (:8004, restarted
  just before with owner approval; same revision and server code), embedding (:8001),
  reranker (:8002), Qdrant read-only.

## Results

| Cases | Outcome |
|---|---|
| A1 audio, A2 video | Correct; attached file delivered to MiniCPM-o by SHA-256 |
| A3–A5 media outside the allowed folders | Refused, never sent to a model |
| A6, A7 missing or wrong key; A8 over a limit | 401, 401, 422 |
| B1 text retrieval | Correct, cited MED-10 |
| B2 attached image | Correct; image delivered to MiniCPM-o by SHA-256 |
| B3 supplied table | Correct |
| B4 insufficient evidence | Abstained |

Model requests: reader 3, MiniCPM-o 3 (2 audio/video, 1 image), embedding 1, reranker 1. All
answered; no retry, refusal or halt. Qdrant point counts unchanged. No errors in the gateway log.

## Not shown

- **The gateway on port 8000.** It runs the `Omni-RAG` working folder, which holds other
  uncommitted work. It has the same reader changes but is not the tested commit.
- **The release branch.** `release/stage1` does not contain these changes.
- **Stored document pages.** No case sends a page image; that was only checked informally.
- **Load, concurrency or answer quality.** These are small synthetic cases.
- Image calls through the vision reader are not counted by the MiniCPM call budget.

Raw records, outside git: `Omni-RAG-acceptance-runs/acceptance_v2_20261224/`.
