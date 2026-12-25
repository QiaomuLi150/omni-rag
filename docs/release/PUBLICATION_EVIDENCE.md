# Publication evidence: evidence-boundary and request-safety corrections

Scope: offline, CPU, fake model clients. Real model servers were not run. This does not show that
the application is secure in general or ready for production.

## Source states

| State | Commit |
|---|---|
| Before: consolidated release candidate | `7ceb957` |
| After: release code commit | `b497cad` |
| Original repository base of both | `42da899` |

## Reproduce

```bash
# In a fresh-history public export (no historical Git commits required):
PYTHON_BIN=/path/to/python docs/release/evidence/before_after.sh --current-only /path/to/new/directory

# Full historical replay (requires the private development Git history containing 7ceb957 and b497cad):
PYTHON_BIN=/path/to/python docs/release/evidence/before_after.sh /path/to/new/directory
```

`--current-only` runs the fault injection and the 71 targeted tests on the checked-out tree and writes
`fault_injection_current.json`, which can be compared directly against the preserved reference traces
`evidence/fault_injection_before.json` and `evidence/fault_injection_after.json`. The full mode builds both
trees from git, runs the fault injection and the new tests in each, and writes the traces. The before tree also gets the two new test files and `src/gateway/request_limits.py`,
which they import. Recorded traces: `evidence/fault_injection_before.json` and `..._after.json`.
They hold path names, classes and yes or no results, with no local paths or content.

## Results

Each scenario puts an unapproved file on one path by which media reaches a model and records
whether any model client receives it.

| Path class | Paths | Unapproved delivered before | after | Approved delivered before | after |
|---|---|---|---|---|---|
| Reachable from a public request | 3 | 3 | 0 | 2 of 2 | 2 of 2 |
| Internal entry points (cache, replay, alias) | 4 | 4 | 0 | 4 of 4 | 4 of 4 |
| Already guarded (controls) | 6 | 0 | 0 | 5 of 5 | 5 of 5 |

So: 7 leaking paths blocked, 6 controls unchanged, 11 approved deliveries kept.

| Tests | Before | After |
|---|---|---|
| 71 new boundary and request-limit tests | 52 fail, 19 pass | 71 pass |
| Stage-1 release-focused suite (23 files) | 378 pass | 378 pass |

The 19 that pass before check behaviour that had to be preserved. The 378 was measured in stage 1,
on the candidate and on the candidate plus the corrections.

## Authorization-check overhead

`evidence/overhead_microbench.py DIR`, run from the release tree, with test images in `DIR`.

**What is timed:** one call of the controller's `_authorize_candidate_media` for one candidate
record, in process. A sample is the time for 50 candidates divided by 50; 2,000 samples; median and
95th percentile of the samples (so the percentile is of 50-call averages, not single calls). Text
candidates have 400 characters and no media. Image candidates point to one small PNG in one
approved folder.

| Candidate | Median | p95 |
|---|---|---|
| Text | 3.6 to 3.7 µs | about 4 µs |
| One image, local ext4 | 146 to 151 µs | 157 to 173 µs |
| One image, NFS | 151 to 170 µs | 160 to 200 µs |

Ranges cover the stage-1 and release-commit runs on a shared 256-thread AMD EPYC 7742 host under
load, Python 3.12.3. File-system caches were warm.

**Not measured:** cold cache, network file system under contention, large files, several approved
folders, concurrent requests, and end-to-end request latency. The check runs about three times per
request; at 30 image candidates that is roughly 15 ms by multiplication, not by measurement.

## Remaining limitations

- No verification against real model servers.
- Lecture and multi-channel routes were not exercised.
- Ingestion and attachment processing (transcription, embedding) were not covered.
- A file can change between the check and its use. MiniCPM-o opens paths itself.
- No per-caller admission or rate limit: one caller can queue many valid expensive requests.
- Nothing shows whether a model used the evidence it was sent.
- Audio limitations are listed in `AUDIO_ENCODER_PROVENANCE.md`.
