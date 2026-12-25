# Test suites

## Portable release suite

```bash
PYTHON_BIN=/path/to/python scripts/run_release_suite.sh      # SUITE_ORDER=reverse to reverse the files
```

**Included** when a module tests behaviour of the shipped code and runs from the repository alone:
no network, running service, GPU, model weights, dataset, sibling directory or git history.

The runner gives each run an empty home directory and model cache, points every service URL at a
closed port and loads `tests/release_guard`, which refuses connections off this machine and to any
port number that had a listener when the run started, except a port that the test process itself
starts listening on.

A process started by a test does not get that exception, and the guard compares port numbers without
addresses. So on a machine with many other listeners,
`test_outbound_guard_allows_only_the_listed_loopback_ports` can fail now and then with
`test network guard: connection to port N denied`. It has been seen once: another program was found
listening on the same port number at a different loopback address. The test passes when run again.
The fault is in the test harness, and the tests are left unchanged in this release.

An empty home directory does not hide absolute paths. To check that, the suite was also run with
this host's model cache, datasets and original checkout made to look absent; three tests failed and
are now excluded.

- Modules: `tests/release_suite.txt`.
- Exclusions, one per module or single test, with a category and reason:
  `tests/release_suite_excluded.tsv`. The runner deselects the single tests. The publication copy's list is longer: the
  export adds the tests that need data or history it does not carry.
- `tests/test_release_suite_manifest.py` fails if a test module is in neither list, so a new module
  cannot be left out silently.

| Category | Meaning |
|---|---|
| `data` | Reads a dataset or private record that is not in the repository |
| `gpu-or-service` | Needs a model, Qdrant or a model service |
| `stale-fixture` | A test double or frozen expectation no longer matches the code |
| `unexplained` | Fails for a reason that has not been established. None at present |
| `not-collected` | Every test in the module skips in a clean checkout |
| `machine-layout` | Depends on this host's folders |
| `defect` | A known product defect. None at present |
| `history` | Depends on git history. The publication copy starts a new history, so its list excludes three such tests |

For the `stale-fixture` entries, each affected module was rerun in a scratch copy with the double
completed (a `.content` field on fake replies) or with the working tree's newer harness and test
files; the listed tests then passed, or failed only for missing data.

## Historical research suite

Everything excluded above, plus any module run against datasets, live services or a GPU. These
reproduce dated experiments and are not a release gate.

```bash
python -m pytest tests -q --continue-on-collection-errors
```

It needs the datasets listed in the handoff and is not expected to pass in a clean checkout.
Some of its tests expect running services, so do not run it on a shared host without the guard.

## Limits

- Passing the portable suite does not show behaviour with real models or a real Qdrant.
- Some excluded tests cover product behaviour (document retrieval fallback in the P24 and P25-R
  modules). They need a live Qdrant and are covered only by live acceptance.
- `test_proxy_binds_loopback_only_and_tracks_concurrency` is timing sensitive: it failed once
  while six test processes ran at once, and passed three times alone.
