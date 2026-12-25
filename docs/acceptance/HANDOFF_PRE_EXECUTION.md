# Representation hand-off: what was fixed before the live run

Written on 2026-12-24, after the owner approved the [frozen comparison](HANDOFF_PROTOCOL.md) and
**before any model call of it**. The protocol file is unchanged
(SHA-256 `8aad026882120f956106e04dfc4b5e824cd2ffb796780f228b0f6e5833605b5a`).

## What the protocol covers

| Situation | Covered | Cases, and what is missing |
|---|---|---|
| Essential image-only evidence | **Yes** | A1, B1, B3: the answer is only on a pictured page. C5: one scanned page |
| Irrelevant image-only evidence | **No, in the sense that matters** | B4 has a pictured page without the answer, but nothing else holds the answer either, so it tests abstention. No case has the answer in text **and** an unrelated pictured page that moves the request to MiniCPM-o |
| Ordinary text-only requests | **Partly** | C4: one lookup, Qwen3.8, same request in both arms. C1 and C3 are abstentions. No reasoning over text |
| Mixed text and image evidence | **Partly** | B2 only: one word from text joined to one number from an image |
| Authorization denial | **Yes** | C1 restricted image, C3 restricted text, C2 image outside the media folders |
| Unavailable image evidence | **Partly** | C2 (outside the folders), C6 (image limit reached). Missing file, vision reader down and hand-off switched off are tested offline only |

Also not covered: any comparison of MiniCPM-o with Qwen3.8 on the same evidence. Wherever the reader
changes between arms, the delivered evidence changes too, so the two effects cannot be separated.

## Decision rule

Irrelevant-image and text-reasoning controls are absent. Under the owner's instruction the hand-off
**will not become the default on this comparison, whatever the results**.
`HANDOFF_LIVE_VERIFIED_DEFAULT_JUSTIFIED` is ruled out in advance.

| Outcome | Verdict |
|---|---|
| All candidate gates and model checks pass, and nothing right in the baseline is wrong in the candidate | `HANDOFF_LIVE_VERIFIED_OPT_IN_ONLY` |
| Delivery gates pass, but MiniCPM-o misses, invents or fails to cite an answer | `DELIVERY_FIX_VERIFIED_QUALITY_TRADEOFF_UNRESOLVED` |
| A candidate gate fails, or a case right in the baseline is wrong in the candidate | `HANDOFF_REGRESSION` |
| Preflight, resources or policy stop the run | `LIVE_ACCEPTANCE_BLOCKED` |

Withholding undelivered evidence, recording why, and removing its citation token are judged apart
from the hand-off. They do not depend on a change of reader.

## State before dispatch

- Embedding, reranker, Qwen3.8 and MiniCPM-o report the model and revision the protocol names.
- MiniCPM-o was idle with 11.6 GiB free on its GPU (the preflight requires 8).
- The shared Qwen3.8 server had one request of another user running and none waiting. This run sends
  one request at a time.
