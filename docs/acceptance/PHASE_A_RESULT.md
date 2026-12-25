# Phase A live result (2026-12-24)

Approved by the owner. Release `b497cad`, protocol `febe2237…`, real MiniCPM-o
(`openbmb/MiniCPM-o-4_5`, revision `503e7542…`). **8 of 8 cases passed, 2 model calls, no halt.**

| Case | Result | Observed |
|---|---|---|
| A1 native audio | pass | 96,044-byte recording sent, hash equal to the fixture; answered "three separate beeps", cited the attachment; 6.6 s |
| A2 video frames | pass | file hash equal to the fixture; server reported 16 frames of 8.0 s; answered red then blue, cited the attachment; 7.9 s |
| A3, A4, A5 denied video, audio, image | pass | refused as outside the approved folders; no model call; no hash of those files in the journal |
| A6, A7 no key, wrong key | pass | HTTP 401, no model call |
| A8 oversize request | pass | HTTP 422, no model call |

MiniCPM-o's served-request count went from 1 to 3 with the same process ID. Qdrant point counts
were the same before and after. The gateway and proxy started by the run were stopped and the API
key file deleted.

## What this shows, and does not

- Shows: the release gateway delivered the exact fixture to a real MiniCPM-o server for one audio
  and one video case, and refused the denied and unauthenticated requests before any model call.
- The correct answers use invented content, which is good evidence the media was used in these two
  cases. It is not proof, and two cases say nothing about quality in general.
- MiniCPM-o returned no usage figures and no receipt. The video was opened by path on the server.
- Not tested: text, image, table and insufficient-evidence answers (Phase B, needs the reader),
  audio retrieval, load, and the other limits listed in the evidence package.
