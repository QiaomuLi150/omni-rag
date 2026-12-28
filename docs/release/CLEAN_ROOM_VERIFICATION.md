# Clean-Room Verification

How a release tree is checked. The results of each run are added in a documentation commit that follows the
commit they describe, so a tree never states results about itself.

## Procedure

1. Export the tree with `docs/release/evidence/export_public.py` and commit it as the single root commit of a new
   Git repository. Private history is not transferred.
2. New Python 3.12 virtual environment: `torch` (CPU) and `requirements-cpu.lock`, then `pip check`.
3. Run with an empty `HOME`, cache and temporary directory, without model servers or a vector database:

```bash
# the prototype API refuses to import without a key of at least 24 characters
MMR_PROTOTYPE_API_KEY=clean-room-placeholder-000000000000 python -c "import api.main, api.omni_app, api.prototype_main"
python -m pytest -q tests/test_release_suite_manifest.py tests/test_portable_paths.py
python -m pytest -q acceptance/tests
PYTHON_BIN=python bash docs/release/evidence/before_after.sh --current-only /tmp/omnirag-boundary
PYTHON_BIN=python scripts/run_release_suite.sh
PYTHON_BIN=python SUITE_ORDER=reverse scripts/run_release_suite.sh
```

4. Repeat the imports, test collection and the boundary check from a shallow path and from a renamed directory.
5. Scan the tree for credentials, addresses, host paths, binary media and weight files, and for files the export
   should not carry.
6. Acceptance rehearsal with stand-in models (needs Docker and `qdrant/qdrant:v1.19.1`).
7. Overhead microbenchmark, to check that it runs.

## Results: research-prototype candidate

Commit `eafeb5bb0f3a44e19d6285dd50a98d7b7836cfe2` (public history plus one export commit), checked on 2026-12-27
from a fresh clone on the development host, CPU only, with an empty `HOME`, in a new Python 3.12 environment built
from `requirements-cpu.lock`. It has not run on GitHub Actions.

| Check | Result |
|---|---|
| `pip check`, API imports | clean |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Boundary check | 71 tests passed |
| Release suite, forward order | 2,842 passed, 69 skipped, 122 deselected |
| Release suite, reverse order | 2,842 passed, 69 skipped, 122 deselected |
| Renamed checkout | boundary tests 71 passed |
| Rehearsal with stand-in models | 17 of 17 gates, 17 of 17 model checks |
| Microbenchmark | ran |
| Tree afterwards | unchanged |

**The first run failed one rehearsal model check** (16 of 17): the stand-in reader looked for a source id inside a
citation token, which since the short labels (`E1`, `E2`) holds none, and cited the first block. The stand-in now
finds the block by what it holds; the check and the gateway are unchanged.

Not rebuilt from a clean environment: the GPU serving environment and the `MiniCPM-o` environment.

## Results: published repository

Commit `223126a421a3b03afb3e4a7d122c30ae2782689b`, the first commit of the published history, checked on 2026-12-25.

**On GitHub Actions** ([run](https://github.com/QiaomuLi150/omni-rag/actions/runs/51728188159), `ubuntu-24.04`,
Python 3.12.3): in both file orders the API applications import, the 34 acceptance tooling tests pass, and the release
suite gives 2,495 passed, 69 skipped, 122 deselected.

**From a fresh clone on the development host**, CPU only, with an empty `HOME`, in the Python 3.12 environment built
from `requirements-cpu.lock` on 2026-12-24:

| Check | Result |
|---|---|
| `pip check` | passed |
| Imports, with a prototype key set | passed |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Authorization boundary check | no unapproved delivery on 13 paths (7 once leaking, 6 controls), 11 of 11 approved deliveries, 71 tests passed |
| Release suite, forward order | 2,495 passed, 69 skipped, 122 deselected |
| Release suite, reverse order | the same |
| Renamed checkout | 2,564 tests collected after the 122 deselected; boundary tests 71 passed |
| Acceptance rehearsal, stand-in models | 17 of 17 gates, 17 of 17 model checks, 25 model calls |
| Overhead microbenchmark | runs |
| Scan of 835 files | no credentials, email addresses, account names, host paths, binary files or broken relative links |
| Working tree after the tests | unchanged |

The commit that adds this section also updates the statements that said the workflow had not run. It changes no code.

## Results: an earlier export build

Commit `b5bbbc8d329086e850159c8ce75019f79fd9b498`, an export build made before publication, checked on 2026-12-25
from a fresh clone, with an empty `HOME`. The Python 3.12 environment had been built from `requirements-cpu.lock` on
2026-12-24 and was not rebuilt. The commit that adds this section changes only this file.

| Check | Result |
|---|---|
| `pip check` | passed |
| Imports, with a prototype key set | passed |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Authorization boundary check | no unapproved delivery on 13 paths (7 once leaking, 6 controls), 11 of 11 approved deliveries, 71 tests passed |
| Release suite, forward order | 2,495 passed, 69 skipped, 122 deselected |
| Release suite, reverse order | the same |
| Renamed checkout | 2,564 tests collected after the 122 deselected; boundary tests 71 passed |
| Acceptance rehearsal, stand-in models | 17 of 17 gates, 17 of 17 model checks, 25 model calls |
| Overhead microbenchmark | runs |
| Scan of 835 files | no credentials, email addresses, account names, host paths, binary files or broken relative links |
| Working tree after the tests | unchanged |

This commit and those below are not part of the published history.

## Results: after the release polish

Commit `a9b586b9b69b198a4dee7994eb994a7d1f9e0201` (branch `release/polish`), checked on 2026-12-25 from a fresh
clone, with an empty `HOME`, in the same Python 3.12 environment as the run below. The commit that adds this section
also adds one sentence to README §4. It changes no code.

| Check | Result |
|---|---|
| `pip check` | passed |
| Imports, with a prototype key set | passed |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Authorization boundary check | no unapproved delivery on 13 paths (7 once leaking, 6 controls), 11 of 11 approved deliveries, 71 tests passed |
| Release suite, forward order | 2,495 passed, 69 skipped, 122 deselected |
| Release suite, reverse order | the same |
| Renamed checkout | 2,564 tests collected after the 122 deselected; boundary tests 71 passed |
| Acceptance rehearsal, stand-in models | 17 of 17 gates, 17 of 17 model checks, 25 model calls |
| Overhead microbenchmark | runs |
| Scan of 830 files | no credentials, email addresses, account names, host paths, binary files or broken relative links |
| Working tree after the tests | unchanged |

The 122 deselected are the same tests as in the run below. The cause of the five then listed as unexplained is now
established (they need an index file that is not published), and they stay excluded. The 13 more passing tests are
`tests/test_evidence_presentation.py`.

## Results: publication tree

Commit `3c7c5e3fc8b6e8abfdd972daf83fec5acc9b7178`, checked on 2026-12-25 from a fresh clone, with an empty `HOME`.
The Python 3.12 environment had been built from `requirements-cpu.lock` the day before and was not rebuilt.
The commit that adds this section changes only this file.

| Check | Result |
|---|---|
| `pip check` | passed |
| Imports, with a prototype key set | passed |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Authorization boundary check | no unapproved delivery on 13 paths (7 once leaking, 6 controls), 11 of 11 approved deliveries, 71 tests passed |
| Release suite, forward order | 2,482 passed, 69 skipped, 122 deselected |
| Release suite, reverse order | the same |
| Renamed checkout | 2,551 tests collected after the 122 deselected; boundary tests 71 passed |
| Acceptance rehearsal, stand-in models | 17 of 17 gates, 17 of 17 model checks, 25 model calls |
| Overhead microbenchmark | runs |
| Scan of 828 files | no credentials, email addresses, account names, host paths, binary files or broken relative links |
| Working tree after the tests | unchanged |

The 122 deselected are 108 tests listed one by one in `tests/release_suite_excluded.tsv` (100 need data that is not
in this repository, 3 need history that is not published, 5 fail for a reason that has not been established) and 14
marked as needing a GPU or a live service. Of the 69 skipped, 56 need data, saved records or vectors that are not
here, 9 need a local model, tokenizer or environment, 3 need history that is not published and 1 is marked slow.

## Results: root commit

Commit `43ba88358bf7e6a25cfa43df8bb557cb2b728fd7`, the single root commit, checked on 2026-12-24. Python
3.12.3, no visible GPU, no `nvidia-smi`, on a shared Linux host. The commit that adds this section also
corrects the import command above and adds `data/prototype/` to `.gitignore`. It changes no code.

| Check | Result |
|---|---|
| Install from `requirements-cpu.lock`, `pip check` | passed |
| Imports, shallow and renamed checkouts | failed with the command as first written, which set no key for the prototype API; passed with the key set |
| Suite manifest and path portability | 10 passed |
| Acceptance tooling tests | 34 passed |
| Authorization boundary check | 7 once-leaking paths deliver nothing unapproved, 6 controls hold, 11 of 11 approved deliveries, 71 tests passed |
| Release suite, forward order | 2,482 passed, 69 skipped; 122 of 2,673 collected tests deselected |
| Release suite, reverse order | the same |
| Renamed checkout | 2,673 tests collected; boundary check the same |
| Acceptance rehearsal, stand-in models | 17 of 17 gates, 17 of 17 model checks, 25 model calls |
| Overhead microbenchmark | runs |
| Scan of 823 files | no credentials, email addresses, account names, host paths, binary files or broken relative links |
| Working tree after the tests | unchanged |

## Not covered by this procedure

GitHub Actions, live model serving, the model launch commands (they need GPUs), the Streamlit interface,
load, and legal review.
