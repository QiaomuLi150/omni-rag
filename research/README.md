# Research experiments

The scripts in [`experiments/`](experiments/) ran the project's numbered development studies: the benchmark runs of
M2 to M16 (`omni_m*`, `m14_*`, `l15_*`, `live_compat*`) and the studies and acceptance runs of M16 to M17 (`m16*`,
`m17*`, `post_m16*`). They are kept because the evaluation records, the claims ledger and some regression tests
refer to them, but nothing in the serving path (`api/`, `src/`, `ui/`) imports them.

- Names follow the study they belong to: `m16x_acceptance.py` is the acceptance step of study M16-X.
- Most need the evaluation data, model services or GPU of the original runs; they are not part of the
  [CPU release suite](../scripts/run_release_suite.sh), apart from the offline parts that tests import.
- Frozen run records in `config/eval_candidate_*.json` keep the paths these scripts had when they ran.
- Run one from the repository root, as `python research/experiments/<script>.py`.

Operational tools (ingestion, index building, the demo, service management and the test runner) stay in
[`scripts/`](../scripts/).
