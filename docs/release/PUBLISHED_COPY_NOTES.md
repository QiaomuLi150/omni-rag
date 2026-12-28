# How the published copy differs from the development records

Written 2026-12-25; the directory comparison was corrected on 2026-12-28.

## A fresh history

The published repository starts from a new history. The development history is not published, so commit IDs quoted
in the documents (for example `a9b586b` for the qualified application code and `4373dc3` for the qualified release)
do not resolve in it, and a step in a historical protocol that checks out such a commit cannot be run from it.

**This table describes the first published commit, `223126a`, not the current code.** In that commit these directories
were, file for file, the ones at `a9b586b`. The code has changed since, so only `config` and `bench` still match.
`git rev-parse 223126a:<directory>` prints the tree ID:

| Directory | Tree ID |
|---|---|
| `src` | `47a2d0933143cbd57e3d627081d89739cc8f354b` |
| `api` | `8c3534a36b24ecce038690cb15cfb4140fec98f3` |
| `ui` | `c9aca6ba7265b44c64b614d5b1948889556af0bc` |
| `config` | `be06c867d535ecc50d75bd2876e7c1525de166af` |
| `tests` | `34f4be551769f68afb727fcc7b5704cc46e8569f` |
| `scripts` | `9d704bde58668febc7c8529811c1f78acef040f8` |
| `deploy` | `98dbd237b2dc2cb748d559baafbf43bf633297a1` |
| `bench` | `c4d4d47dd531a2cc3aa1a53947f98184026e2981` |

In that commit `acceptance/` differed from `a9b586b` only in the server name inside its protocol files (next section).
What changed afterwards is in the commit history and in the [clean-room record](../../CLEAN_ROOM_VERIFICATION.md). Live
results obtained on `a9b586b` describe that code, not the current code.

## Names and paths replaced

The export changes the following, in the published copies only:

- host path prefixes, the account name and the group name become placeholders such as `/mnt/example`;
- the served name of the shared `Qwen3.8-27B` server becomes `shared-qwen38-bf16`, and mentions of the other project
  that shares it become neutral wording.

The model is unchanged: `Qwen/Qwen3.8-27B`, revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, served in BF16. The
alias has as many characters as the name it replaces, so recorded request sizes still agree.

## Recorded hashes

The originals are kept privately. SHA-256 values of protocol files quoted in these documents, and the request hashes
and keyed fingerprints in the call traces, were computed over the originals, so they cannot be recomputed from the
published copy. The protocol files whose hash is quoted:

| File | SHA-256 quoted in the documents (original) | SHA-256 of the published file |
|---|---|---|
| `acceptance/protocol_v2.json` | `cf49d77f02d002de…` | `152806a5a02614a0…` |
| `acceptance/protocol_v3.json` | `15722d3a79bc6d03…` | `3a5fdb624c0571de…` |
| `acceptance/protocol_reader_trial.json` | `8c43e2f0f622917e…` | `b8a05f9bcbcea518…` |
| `acceptance/protocol_handoff_v1.json` | `8aad026882120f95…` | `f60e88f0a9e53e05…` |
| `docs/acceptance/traces/m44_protocol.json` | `8db5c3ad6f904b2e…` | `746d1b7a14618bfc…` |

A live run records the hash of a pinned copy of its protocol, with `release_commit` filled in (for example
`d09d153a…` for the requalification). Pinned copies are not published; the published `protocol_v4.json` carries zeros
in that field.
