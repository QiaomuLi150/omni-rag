# Live acceptance, protocol v3 (2026-12-24)

**Result: 17 of 17 cases passed, both delivery gates and model checks**, approved by the owner before the run.

## What ran

- Code: a fresh, clean checkout of `5d3d1ca`.
- Protocol: `acceptance/protocol_v3.json`, SHA-256
  `15722d3a79bc6d0393cb671683b987cd23da1786eaba9667ddb0d9703bea6565`.
- A temporary gateway on port 8190 behind the recording proxy.
- A temporary, private Qdrant container. The indexed corpora were built during the run from synthetic fixtures by
  the ingestion tool, with the live embedding model. No untracked or private index was used.
- Services, checked for model id and revision before anything was sent:

| Role | Model and revision | Port |
|---|---|---|
| Text reader | `shared-qwen38-bf16` (Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`), shared | 8011 |
| Vision, audio, video | `openbmb/MiniCPM-o-4_5` `503e754207c94da6bb26850b4469f367c9ea3582` | 8004 |
| Embedding | `Qwen/Qwen3-VL-Embedding-2B` `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | 8001 |
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` `4bd860ac4f15ad1897a214615cccc700f8f71818` | 8002 |

No model service was started, stopped or reconfigured. The gateway and container that the run started were
stopped afterwards.

## Results

| Cases | Outcome |
|---|---|
| A1 audio, A2 video | Correct; MiniCPM-o |
| A3–A5 media outside the allowed folders | Refused, no model request |
| A6, A7 missing or wrong key; A8 over a limit | Refused, no model request |
| B1 text retrieval | Correct, cited the expected source |
| B2 attached image; B3 supplied table | Correct |
| B4 insufficient evidence | Abstained |
| C1 stored scanned page | Correct; the page was reranked and read as an image; cited it |
| C2 expanded neighbouring page | Correct; answer used both pages |
| C3 restricted neighbour | Value withheld; its text and image in no model request |
| C4 neighbour image outside the media folders | Value withheld; its image in no model request |
| C5 approved image-only neighbour | Abstained: the reader is not given that page's image (known limitation) |

Model requests, counted at the proxy: embedding 10 (4 of them building the corpora), reranker 4, reader 7,
vision 2, MiniCPM-o audio and video 2: 25 in all, equal to the approved ceilings. All answered with status 200; no
retry, refusal or halt. The gateway log holds one warning, the refused media file of C4, and no error.

Sanitized record of the 25 model calls: [traces/live_v3_model_calls.jsonl](traces/live_v3_model_calls.jsonl).

## Not shown

- **The gateway on port 8000.** It runs the `Omni-RAG` working folder, not the tested commit.
- **The MiniCPM-o server.** The one on port 8004 runs from that working folder too, so the revision pin in
  `5d3d1ca`'s `server.py` was not exercised.
- **Server-side preprocessing and use of what was sent.** A recorded request and a correct answer are not proof
  of how a model used its input.
- **Load, concurrency, latency or answer quality.** These are small synthetic cases, run once.
- PDF parsing and OCR, lecture and multi-channel services, and the Streamlit prototype.
- Image calls through the vision reader are counted in usage but not limited by the MiniCPM call budget.

Raw records, outside git: `Omni-RAG-acceptance-runs/protocol_v3_live_20261224/`.
