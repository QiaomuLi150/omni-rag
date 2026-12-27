# Audio windowing limitation (CLAP random crop)

**Changed later.** Indexing and search now read a recording longer than 10 s as consecutive 10 s pieces (a last
piece under one second is left out) and use the mean of the pieces' unit vectors, so one file always gives one
vector. A recording of at most 10 s is embedded exactly as before, so collections built from shorter windows,
including prototype uploads, need no rebuild. The P29A collection was not rebuilt: its stored vectors still come
from one random window each, and a long query now averages the whole query instead of reading a random part of it.
Retrieval quality with either was not measured. The rest of this page records the behaviour before the change.

The CLAP processor is configured with `truncation: rand_trunc` and a 10 s maximum. Audio longer
than 10 s is cut to a **random** 10 s window each time it is embedded.

## Affected paths

| Path | Code | Affected |
|---|---|---|
| P29A collection, built from whole clips | build script outside this repository | **Yes**: all 1,174 recordings are 15 to 30 s (median 22.6 s) |
| Attached audio used as a search query | `native_audio.search_audio` | **Yes**, when the attachment exceeds 10 s |
| Prototype ingestion | `prototype/av_ingestion.py`, 8 s windows, 2 s overlap | No |
| Query planning and omni ingestion | 10 s chunks | No: at most 10 s |
| Text queries over audio | `search_text` | The query is not affected; results still depend on how the collection was built |
| Attached audio read by MiniCPM-o | gateway to `/generate_audio` | No: CLAP is not involved |

This narrows the earlier statement that "only that part of each recording is indexed": it is true
of the P29A collection, not of recordings ingested through the prototype.

## What it means

- **Completeness:** the P29A index covers one window per clip: 11,740 s of 26,478 s, about 44%.
  Content outside the window cannot be retrieved.
- **Query nondeterminism:** the same long recording can return different results on each request.
  Repeated embeddings of one file differed, with cosine as low as 0.894.
- **Reproducibility:** rebuilding the collection gives different vectors. Stored vectors could be
  matched only by searching for the window start.
- **Evaluation:** earlier results over this collection include this randomness.

## Alternatives (not implemented)

| Option | Points | Vector data | Coverage | Index embedding calls | Long query |
|---|---|---|---|---|---|
| Keep | 1,174 | 2.4 MB | 44%, random | 1x | random |
| Fixed window (first or centre) | 1,174 | 2.4 MB | 44%, repeatable | 1x | repeatable, partial |
| 10 s windows, no overlap | 3,120 | 6.4 MB | 100% | 2.7x | one search per window, merged by best score |
| 10 s windows, 5 s step | 4,699 | 9.6 MB | 100%, boundaries covered | 4x | about twice the searches |

Vector data counts 512 four-byte floats per point, without index overhead. Latency was not
measured. Any windowed option needs a rule for merging several hits from one recording and a full
rebuild into a new collection.

## Supported scope for acceptance

Audio fixtures are 3 s attached recordings read by MiniCPM-o. No case uses CLAP or the P29A
collection. Acceptance therefore says nothing about audio retrieval.
