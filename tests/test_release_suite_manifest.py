"""Every test module is either in the portable release suite or excluded with a reason."""

from pathlib import Path

TESTS = Path(__file__).resolve().parent
CATEGORIES = {"data", "gpu-or-service", "machine-layout", "history", "stale-fixture", "defect", "not-collected", "unexplained"}


def _lines(name):
    text = (TESTS / name).read_text(encoding="utf-8")
    return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]


def test_every_module_is_listed_exactly_once():
    portable = _lines("release_suite.txt")
    excluded = [line.split("\t")[0] for line in _lines("release_suite_excluded.tsv")]
    present = sorted(f"tests/{path.name}" for path in TESTS.glob("test_*.py"))
    modules = [entry for entry in excluded if "::" not in entry]
    assert sorted(portable + modules) == present
    assert all(entry.split("::")[0] in portable for entry in excluded if "::" in entry)
    assert len(excluded) == len(set(excluded))


def test_every_exclusion_names_a_category_and_a_reason():
    for line in _lines("release_suite_excluded.tsv"):
        fields = line.split("\t")
        assert len(fields) == 3 and fields[1] in CATEGORIES and fields[2].strip(), line
