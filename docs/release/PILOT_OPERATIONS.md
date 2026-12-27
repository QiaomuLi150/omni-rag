# Pilot operations

For a research prototype: nothing here makes it a qualified production deployment
([verdict](../EVALUATION_SUMMARY.md#verdict-first)).

How to start the released gateway (`api.main`) for a small, trusted group, check it, load content and stop it.
The launch and smoke steps here were rehearsed with stand-in model services and a temporary Qdrant. That shows the
wiring, not model quality, capacity or timing.

## Pinned versions

| What | Pinned by |
|---|---|
| Gateway, ingestion, pages (CPU) | `requirements-cpu.lock` (Python 3.12) |
| vLLM services | `requirements-serving.txt` (vLLM 0.28.0; the machine used for the live runs has `av` 18.1.0 where the file says 18.1.1) |
| MiniCPM-o service | `deploy/minicpmo45/requirements.lock` (its own environment) |
| Model revisions | `config/model_services.yaml` |
| Qdrant | image `qdrant/qdrant:v1.19.1` |

A vLLM server does not report the revision it loaded. Start it from the pinned snapshot, and check the path on its
command line. Ingestion of audio and video records the encoder's identity and refuses to resume under another one.

## Profiles

| Profile | Processes | GPU | What works |
|---|---|---|---|
| CPU only | gateway, Qdrant | none | health, request checks, the test suite; no corpus search and no answers |
| Text and pages | + embedding, reranker, reader | 12 GB free for each of embedding and reranker, 62 GB for the pinned reader, as configured | text, table and page questions |
| Four modalities | + MiniCPM-o | 28 GiB free to start it (`MINICPMO_MIN_FREE_MIB`) | adds pictures, sound, video and speech recognition |

The memory figures in the table are start-up thresholds in the configuration. **They are not what the servers used
under load** (next section). Several services can share a card only if the measured peaks fit. CLAP runs on the CPU. The reader profile in `config/model_services.yaml` has not been launched as
written; the live runs used an already running server through `GENERATION_SERVICE_URL` and `GENERATION_MODEL_ID`.

## Memory under load

Measured on 2026-12-27 on 80 GB A100 cards, sampled every second during 956 sends
([method](../EVALUATION_SUMMARY.md#q22-what-limits-the-deployment)):

| Server | At the first sample | Peak | Behaviour |
|---|---:|---:|---|
| Text reader, as configured | 60.7 GiB | 60.7 GiB | flat |
| Embedder | 11.8 GiB | 11.8 GiB | flat |
| Reranker | 30.5 GiB | 34.1 GiB | grew under concurrent requests and kept it |
| `MiniCPM-o` | 24.4 GiB | 35.1 GiB | grows with picture and video work; one page asked for about 6.5 GiB |

- **Budget at least 81 GiB** for embedder, reranker and media model together at their peaks, which is more than one
  80 GB card holds. They shared one card in the run; free memory fell to 0.4 GiB and the media server was restarted 10
  times. Put the media model on its own card, or expect restarts.
- **A free-memory floor must exceed the largest single allocation** the workload can ask for. A 3 GiB floor did not
  protect a page that needed about 6.5 GiB. Check free memory before each request, and stop when it is short; the
  demonstration script does this with `--gpu <id> --min-free-gib 8`.
- **The check protects nothing by itself on a shared card:** another process can take the memory between the check and
  the call.
- Restart only your own server, after its requests have finished.

## Start

1. **Configuration.** `cp config/runtime.env.example config/runtime.env`, then set service addresses,
   `MMR_MEDIA_ROOTS` and a key file (`MMR_API_KEYS_FILE`, or a principals file, below).
2. **Registry.** `cp config/corpus_registry.json /srv/omnirag/registry.json` and set `MMR_CORPUS_REGISTRY` to the copy.
   Ingestion adds to it. The file must keep its `default` entry: without a registered default, every search fails
   with HTTP 500. That entry names development collections you do not have, so requests name their `corpus_scope`.
3. **Qdrant.** Your own instance, or a throwaway one for a trial: `scripts/temp_qdrant.sh start 6343` prints the
   `QDRANT_URL` to use. `scripts/temp_qdrant.sh stop 6343` removes it with its data, unless a storage folder was given.
4. **Model services** (see [QUICKSTART](../../QUICKSTART.md#5-model-weights--services-requires-gpu--live-acceptance)).
5. **Gateway.** `python scripts/service_manager.py start` (port `MMR_GATEWAY_PORT`, default 8000, loopback), then
   `python scripts/service_manager.py status`. `stop` stops only the gateway started from this folder.
6. **Page.** `SEARCH_API_BASE_URL=http://127.0.0.1:8000 SEARCH_API_KEY=... streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8502`.
   The upload page `ui/prototype.py` belongs to the prototype API, which has its own registry and does not support
   corpus permissions.

## Health and smoke

`/health/live` says the process runs. `/health/ready` probes the dependencies: 503 `NOT_READY` without Qdrant, the
embedding service or the reader; 200 `DEGRADED` when only others are down.

```bash
python scripts/smoke_e2e.py                                                   # no model request
python scripts/smoke_e2e.py --corpus handbook --query "..."                    # embedding and reranker
python scripts/smoke_e2e.py --corpus handbook --query "..." --answer           # and one reader request
```

The answer step expects `ANSWERED` with a citation, so ask something the corpus answers. It exits 1 otherwise.
It checks the reply's shape, not whether the answer is right. Repeat it with one question for each kind of corpus
you serve.

## Load, resume, roll back

```bash
python scripts/ingest_corpus.py add --name handbook --kind text --input /data/handbook
python scripts/ingest_corpus.py add --name talks --kind audio --input /data/talks \
    --licence-key OWNED --rights-status cleared --rights-basis "recorded by us" --plan-only
```

`--plan-only` prints the estimate for an audio or video build without any model request. Remove it to build.

| Situation | Command |
|---|---|
| An audio or video build stopped | the same `add` command with `--resume` |
| Give up an unfinished build | the same `add` command with `--discard` |
| Rebuild a corpus | `add ... --replace`; the old version stays in service until the new one is complete |
| Go back one version | `rollback --name handbook` |
| Remove a corpus | `remove --name handbook` |

Limits of one build are the `--max-*` options; transcription is the slow part (one request per span of speech,
`--max-transcription-calls`). Ingestion shares the model services with queries, so load large collections when the
pilot is idle.

## Bounds and failure behaviour

| Bound | Setting (default) | When exceeded |
|---|---|---|
| Requests at once / waiting | `MAX_ACTIVE_REQUESTS` (8) / `MAX_QUEUED_REQUESTS` (16) | HTTP 429 |
| Time for one request | `REQUEST_DEADLINE_SECONDS` (60) | the request fails as timed out; a model call already sent is not cancelled |
| Retries of a failed model call | `MMR_PROVIDER_MAX_RETRIES` (2) | — |
| Speech recognition request | `MMR_ASR_MINICPM_TIMEOUT` (60 s) | the span is missing and the file is recorded as not fully transcribed |
| Body, image, audio, video size and length | `MMR_MAX_*` in `config/runtime.env.example` | request refused |

One GPU model call cannot be interrupted from the gateway. MiniCPM-o serves requests in turn, so audio and video
questions queue behind each other and behind ingestion.

Read `outcome_class` and `degradations` in every reply:

| `outcome_class` | Meaning |
|---|---|
| `ANSWERED` | answered with citations of delivered items (not a proof that it is right) |
| `INSUFFICIENT_EVIDENCE` | nothing usable was found |
| `MODEL_ABSTAINED` | the reader declined |
| `ANSWER_WITHHELD` | the reader's answer cited nothing it was given |
| `DEPENDENCY_FAILURE` | a required service failed; retry after checking it |
| `REQUEST_FAILED` | the request could not be processed |

`degradations`: `RERANKER_UNAVAILABLE`, `RETRIEVAL_CHANNEL_FAILED`, `ASR_UNAVAILABLE`, `RETRIEVAL_FALLBACK`,
`MEDIA_NOT_SENT`, and:

| Code | Meaning |
|---|---|
| `ANSWER_INCOMPLETE` | the reader's reply reached its length limit; an answer released despite it may be cut short |
| `MODALITY_NOT_DELIVERED` | a mixed request was answered without one of the requested kinds reaching the reader |
| `UNSUPPORTED_MODALITY_COMBINATION` | no reader takes this combination (outcome `REQUEST_FAILED`); audio with video is one |

Attachments are opened before any model is called; content that is not media of the declared kind is refused.
A question about words spoken in an attached or retrieved recording, with no transcript in evidence and no speech
detected, is answered with an abstention instead of being sent to the audio model. The check reads the wording of the
question and uses voice-activity detection. It does not catch every phrasing, and it does not check answers about
recordings that do contain speech.

If the audio and video server's memory keeps growing, `/health` on it shows `allocator` (allocated, reserved and
cached GiB). `MINICPMO_MAX_CACHED_GIB` (default 0, off) releases the cache after a call that leaves more than that
much reserved and unused. Its effect on a loaded model has not been measured.

## Corpus permissions

Off by default. `MMR_PRINCIPALS_FILE` names a JSON file, mode 600:

```json
{"principals": [{"principal": "alice", "key_sha256": "<sha256 of the key>",
                 "scopes": ["corpus:handbook", "corpus:talks"], "roles": ["reader"]}]}
```

Then only those keys are accepted and each reads only its corpora. The caller cannot send scope fields, evidence of
their own or server file paths, and must name the corpus of every search (uploads are accepted). The start-up fails on
an unusable file, and with `MMR_LECTURE_ENABLED=1`. A change to the file applies without a restart. The prototype
API refuses to start with it, and the Omni application does not use it.

## Flags to leave alone

`MMR_ALLOW_UNAUTHENTICATED_NETWORK=0`, and `MMR_LECTURE_ENABLED`, `MMR_TEXT_ROUTE_IMAGE_HANDOFF`,
`MMR_PROTOTYPE_TYPED_READER_CONTRACT` unset: these are experimental or not covered by live acceptance. For a locked
deployment also set `MMR_ALLOW_ROUTE_HINTS=0` and `MMR_ALLOW_SOURCE_CONTEXT=0`.

## Upgrading from the previous release: what callers notice

- New reply fields `outcome_class`, `degraded`, `degradations`.
- `abstained` is now `false` for a dependency failure (`outcome` is still `FAILED`). Callers that treated every
  non-answer as `abstained: true` should read `outcome_class`.
- An empty reply from a reader is now a failure, not an abstention.
- Text and image evidence carries `metadata.delivered_as`.
- The answer prompts gained one line about instructions inside evidence, so reader output can differ from earlier runs.
- Existing collections and registries are used as they are.
