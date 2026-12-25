# Reader trial: shared Qwen3.8-27B server (2026-12-24)

A text-only trial of a different reader. **It is not acceptance of the release**, which names
Qwen3.5-9B. The frozen `acceptance/protocol.json` is unchanged.

## Setup

- Code: `b5027ed` (release code plus one line: the gateway reads `GENERATION_MODEL_ID`;
  default `Qwen/Qwen3.5-9B`).
- Protocol: `acceptance/protocol_reader_trial.json`, SHA-256
  `8c43e2f0f622917e565d80006990ba3b13288ceeb3347be3d4c58a2c2347ed74`.
- Reader: the running shared server on port 8011, `shared-qwen38-bf16`
  (Qwen/Qwen3.8-27B, revision `37561816`). Not started, stopped or reconfigured. It was serving
  other requests during the trial.
- Embedding (:8001), reranker (:8002); Qdrant read-only.

## Result

3 of 3 cases passed. Model requests: reader 3, embedding 1, reranker 1. No refusal or halt.
Qdrant point counts unchanged.

| Case | Outcome |
|---|---|
| B1 text retrieval | Answered "statins", citing MED-10 |
| B3 supplied table | Answered 3175, citing the request context |
| B4 insufficient evidence | Abstained |

Portable release suite on `b5027ed`: 2,650 passed, 51 skipped, 93 deselected, 0 failed.

## Not shown

- **Images and video frames.** The server runs with `--language-model-only`. Attached images route
  to the reader, so case B2 was left out.
- **Quality against Qwen3.5-9B.** Three small cases and no side-by-side run.
- **Structured output.** The server lacks the release reader's
  `--structured-outputs-config` setting; these cases do not show whether that matters.
- **Behaviour under load.** The server takes 4 requests at once (`--max-num-seqs 4`), shared with
  another project.

## Now the deployment default (branch `reader/qwen38-default`)

`config/runtime.env` names this server, so the gateway needs no reader settings. Code defaults are
unchanged. The reader client reads `GENERATION_MODEL_ID` itself, and reported names follow it.
Omni-RAG's launcher does not start or stop model servers.

Checked live with no reader settings in the environment and only port 8011 reachable:

- A question about a supplied table was answered (3175).
- A question about an attached image was rejected by the server (HTTP 400, "At most 0 image(s)")
  and the gateway abstained: "The selected reasoner was unavailable or returned an invalid
  response". The failure is visible; the message does not say that images are unsupported.

Portable release suite: 2,652 passed and 1 failed. The failure was the test that fixes which
settings `runtime.env` may set; it was updated and its module passes. The full suite was not run
again after that test-only edit.

`bench/` and dated research scripts still name port 8003.

## Image questions (added later the same day)

Requests that carry images now go to MiniCPM-o on port 8004 (`GENERATION_VISION_URL`,
`GENERATION_VISION_MODEL_ID` in `config/runtime.env`). Text requests stay on the shared server,
which was not changed. This replaces the "image question was rejected" result above.

| Case (trial gateway, working-folder code) | Reader | Result | Time |
|---|---|---|---|
| Attached image with a code word | MiniCPM-o | Correct | 3.2 s |
| Attached image of a table | MiniCPM-o | Correct | 2.3 s |
| Attached image of shapes | MiniCPM-o | Correct | 2.3 s |
| Attached image, question it cannot answer | MiniCPM-o | Said the image does not show it; not flagged as abstained | 2.7 s |
| Stored document page (`vidore_dev`, one image) | MiniCPM-o | Correct, cited the page | 34.7 s |
| Text question with a supplied table | Qwen3.8-27B | Correct | 6.0 s |

Portable release suite on `2a918b7`: 2,655 passed, 51 skipped, 93 deselected, 0 failed.

Limits:

- A stored-page question spent 31 s in generation. The gateway's request limit is 60 s and
  MiniCPM-o serves one request at a time, so two such questions together can exceed it.
- MiniCPM-o's GPU memory grew from 21.0 to 27.1 GiB over these requests. GPU 6 is shared and had
  about 7 GiB free afterwards.
- MiniCPM-o ignores `response_format`; image questions with the typed answer contract on are
  untested.
- Image calls made this way are not counted by the MiniCPM call budget.
- The route is still reported as `QWEN_IMAGE`.
- Video frames sent to the reader and questions with several page images were not tested.

Raw records, outside git: `Omni-RAG-acceptance-runs/reader_trial_20261224/`.
