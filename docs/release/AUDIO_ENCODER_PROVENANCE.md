# Audio encoder provenance: `p29a_native_audio`

**Decision: verified.** The collection `p29a_native_audio_v1` was built with
`laion/clap-htsat-unfused` at revision `8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a`, the model and
revision the release code uses for queries. The registry now records this, and a selected audio
scope is refused unless its model and revision both match.

Checked on 2026-12-23, on CPU, with read-only Qdrant requests. Nothing was rebuilt.

## Identity

| Property | Value | Source |
|---|---|---|
| Model, revision | as above, one revision only | Per-asset build records, 1,174 rows |
| Checkpoint SHA-256 | `1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb` | Build records; equals the cached `pytorch_model.bin` |
| Vector | named `audio_native`, 512 dimensions, cosine | Live collection |
| Points | 1,174, IDs equal to the build records | Live collection |
| Stored vectors | hash equal to the recorded hash for 1,174 of 1,174 | Live collection against records |
| Source files | payload hash equal to the records for 1,174 of 1,174; 62 sampled files unchanged | Payload and disk |
| Build date | 2026-10-05 | Build records |

Matching dimensions were not used as evidence.

## Preprocessing

| Step | Index build | Query serving |
|---|---|---|
| Sample rate | 48 kHz | 48 kHz |
| Resampling | polyphase (`scipy.signal.resample_poly`) | linear interpolation |
| Longer than 10 s | random 10 s window (`truncation: rand_trunc`) | the same processor setting |

## Query and index compatibility

Re-embedding 62 sampled files and comparing with the stored vector (cosine):

| Preprocessing | Minimum | Median | Own clip ranked first | Own clip in top 10 |
|---|---|---|---|---|
| As the index was built | 0.752 | 0.968 | — | — |
| As queries are served | 0.763 | 0.961 | 43 of 62 | 62 of 62 |

The low values come from the random window, not from a different model: repeating the embedding of
one file gives cosines as low as 0.894, and searching the window start recovers six stored vectors
at 0.996 to 0.9995.

The collection is safe to use under the encoder check.

## What this does not fix

1. Only one random 10 s window of each longer recording is indexed. The rest of the recording
   cannot be found, and rebuilding will not reproduce the same vectors.
2. An audio query longer than 10 s can return different results on each request.
3. Query resampling differs from the index build. The measured effect is small.
4. The query WAV reader does not accept 24-bit files.
5. The default audio path without a selected scope, including the
   `MMR_NATIVE_AUDIO_COLLECTION` override, has no registry encoder check.

Items 1 and 2 need a chosen windowing rule and then an index rebuild. Neither was done here.

**Changed later:** a recording longer than 10 s is now embedded as the mean of consecutive 10 s pieces, which
removes item 2. The collection was not rebuilt, so item 1 stands.

## Correction to the stage-1 reports

The stage-1 manifest and owner decision said that adding this check would refuse the shipped
`p29a_native_audio` scope. That was wrong. The entry has `request_selectable: false`, so a request
naming it is refused before any audio check runs, and the check never sees it.
