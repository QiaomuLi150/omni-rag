"""Build the candidate public source tree of one commit, with a reason for every file left out.

    python docs/release/evidence/export_public.py COMMIT NEW_OUTPUT_DIR REDACTIONS.tsv PUBLIC_HEAD

PUBLIC_HEAD is the commit now at the head of the published branch, as `git ls-remote URL refs/heads/main` gives it.
The export is refused unless COMMIT contains it.  A source that does not descend from what is published is older
than it, or unrelated, and its export copied over the public tree would undo published work.  Run
check_publication.py on the result as well.

REDACTIONS.tsv holds one "text<TAB>placeholder" line for each host path prefix, user name and group name
that must not be published.  Keep it outside the repository.  Every listed text is replaced in the exported
files, and the export fails if one is still there.  Keep placeholders for paths under /mnt or /home, so that
the tests of the response sanitizer, which strips those, still test what they did.

Only tracked files of the commit are read.  Nothing is published.  The tree goes to
NEW_OUTPUT_DIR/tree and the file-by-file record to NEW_OUTPUT_DIR/inventory.tsv.
Inclusion is by allowlist: a file that no rule names is left out.
"""

import collections
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT_FILES = {
    ".gitignore",
    "CLEAN_ROOM_VERIFICATION.md",
    "DATA_RIGHTS_INVENTORY.md",
    "DEMONSTRATION_GUIDE.md",
    "ENVIRONMENT.md",
    "PUBLIC_CLAIMS_LEDGER.md",
    "PUBLIC_TEST_COVERAGE_REPORT.md",
    "QUICKSTART.md",
    "README.md",
    "README_RUNBOOK.md",
    "pytest.ini",
    "requirements.txt",
    "requirements-cpu.lock",
    "requirements-dev.txt",
    "requirements-docparse.txt",
    "requirements-serving.txt",
}

# (pattern, reason), first match wins.  These are checked before the allowlist.
LEFT_OUT = [
    (r"docs/sdd/.*", "research records: run data, model outputs, review keys, host details"),
    (r"bench/results/.*", "experiment results over benchmark data"),
    (r"tests/data/answer_regression\.jsonl", "questions and answers quoted from third-party benchmarks"),
    (r"tests/data/(m41_grounding|m42_visual|m5a_real)_regression\.jsonl", "model outputs quoting third-party lecture material"),
    (r"tests/test_(answer_prompts|answer_regression|omni_answer_norm|omni_scoring_rules|omni_smoke|query_language)\.py",
     "test modules quoting third-party benchmark items; dataset terms not checked"),
    (r"tests/test_(lecture_eval_l15|omni_claims|omni_grounding|package_human_eval)\.py",
     "test modules that need a left-out file"),
    (r"bench/(.*/)?[^/]*\.(json|jsonl|csv)", "evaluation sets and their records"),
    (r"(assets|data|reports)/.*", "third-party or unclear rights: film still, sample report, dataset captions"),
    (r"docs/(mvp_examples|ops)/.*|docs/(OMNI_MVP_FINAL_REPORT|REPRODUCIBILITY_HANDOFF_REPORT)\.md",
     "host-specific operating records"),
    (r"tools/.*", "research tooling outside the application"),
    (r"CHANGELOG\.md|[A-Z]+_FINAL_INTEGRATION_HANDOFF\.md|docs/release/integrated_changes\.tsv|docs/acceptance/INTEGRATION\.md"
     r"|docs/release/(ATG_REPRODUCIBILITY_HANDOFF|LIVE_ACCEPTANCE_PLAN|MERGE_REPORT|PUBLICATION_EXPORT"
     r"|REGRESSION_RECONCILIATION|RELEASE_MANIFEST)\.md",
     "internal development records: hand-offs, branch and merge records, superseded plans, development log"),
    (r"(COHORT_ACCOUNTING|FAULT_INJECTION_VALIDITY|LEGACY_ANSWER_RESCORING)_REPORT\.md"
     r"|ORACLE_DENOMINATOR_RECONCILIATION\.md|FINAL_(NUMERICAL_EVIDENCE_AUDIT|PUBLICATION_HANDOFF)\.md",
     "audit working reports over records that are not published"),
]
ALLOWED = [r"\.github/.*", r"(acceptance|api|src|ui|config|deploy|scripts|research|tests)/.*", r"bench/.*\.py", r"bench/fixtures/.*",
           r"docs/(release|acceptance|article)/.*", r"docs/PROTOTYPE_QUICKSTART\.md", r"sample_data/meeting_transcript\.txt",
           r"docs/(PROJECT_OVERVIEW|ARCHITECTURE_AND_TRADEOFFS|EVALUATION_SUMMARY)\.md"]
UNRUNNABLE = "docs/release/evidence/export_excluded_tests.tsv"


def redactions(table):
    pairs = [line.split("\t") for line in Path(table).read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.startswith("#")]
    if not pairs or any(len(pair) != 2 or not pair[0] for pair in pairs):
        sys.exit(f"{table}: expected one 'text<TAB>placeholder' line per redaction")
    return sorted(pairs, key=lambda pair: -len(pair[0]))       # longest first


def main():
    if len(sys.argv) != 5 or Path(sys.argv[2]).exists():
        sys.exit(__doc__)
    repo = Path(__file__).resolve().parents[3]
    commit, out, replacements = sys.argv[1], Path(sys.argv[2]), redactions(sys.argv[3])

    def git(*args, **kw):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True, **kw).stdout

    commit = git("rev-parse", commit + "^{commit}").decode().strip()
    published = sys.argv[4]
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", published, commit],
                      capture_output=True).returncode != 0:
        sys.exit(f"refused: {commit[:12]} does not contain the published commit {published[:12]}; "
                 "this source is older than, or unrelated to, what is published")
    rows = []
    for record in git("ls-tree", "-r", "-z", commit).split(b"\0"):
        if not record:
            continue
        meta, path = record.split(b"\t", 1)
        mode, _, blob = meta.decode().split()
        path = path.decode()
        reason = next((why for pattern, why in LEFT_OUT if re.fullmatch(pattern, path)), None)
        if reason is None and path not in ROOT_FILES and not any(re.fullmatch(p, path) for p in ALLOWED):
            reason = "not named by the allowlist"
        if reason is None and mode == "120000":
            reason = "symbolic link"
        if reason is not None:
            rows.append((path, "left out", reason, ""))
            continue
        data = git("cat-file", "blob", blob)
        changed = False
        if b"\0" not in data:
            text = data.decode("utf-8", "surrogateescape")
            for old, new in replacements:
                text = text.replace(old, new)
            changed = text.encode("utf-8", "surrogateescape") != data
            data = text.encode("utf-8", "surrogateescape")
        target = out / "tree" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o755 if mode == "100755" else 0o644)
        rows.append((path, "included", "host paths replaced" if changed else "", hashlib.sha256(data).hexdigest()))

    # The exported suite lists must name exactly the modules that are there.
    absent = {path for path, status, _, _ in rows if status == "left out" and re.fullmatch(r"tests/test_[^/]*\.py", path)}
    for name in ("tests/release_suite.txt", "tests/release_suite_excluded.tsv"):
        target = out / "tree" / name
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        target.write_text("".join(l for l in lines if l.split("\t")[0].split("::")[0].strip() not in absent), encoding="utf-8")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        rows = [(p, s, "entries of left-out modules removed" if p == name else r, digest if p == name else d)
                for p, s, r, d in rows]

    left = [path for path, status, _, _ in rows if status == "included"
            and any(old in path or old.encode() in (out / "tree" / path).read_bytes() for old, _ in replacements)]
    if left:
        sys.exit("redacted text is still in: " + ", ".join(left[:20]))

    # Tests that need something the export does not hold are excluded in the exported copy, each with its reason.
    if any(row[0] == UNRUNNABLE and row[1] == "included" for row in rows):
        name = "tests/release_suite_excluded.tsv"
        target = out / "tree" / name
        listed = {line.split("\t")[0] for line in target.read_text(encoding="utf-8").splitlines()}
        extra = [line for line in (out / "tree" / UNRUNNABLE).read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#") and line.split("::")[0] not in absent
                 and line.split("\t")[0] not in listed]       # a tree already exported holds them
        target.write_text(target.read_text(encoding="utf-8") + "".join(line + "\n" for line in extra), encoding="utf-8")
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        rows = [(p, s, "exclusions for the exported tree added" if p == name else r, digest if p == name else d)
                for p, s, r, d in rows]

    with (out / "inventory.tsv").open("w", encoding="utf-8") as handle:
        handle.write(f"# commit {commit}\npath\tstatus\treason\tsha256\n")
        handle.writelines("\t".join(row) + "\n" for row in rows)
    kept = [r for r in rows if r[1] == "included"]
    print(f"commit {commit}: {len(kept)} files included, {len(rows) - len(kept)} left out, "
          f"{sum(bool(r[2]) for r in kept)} with host paths replaced")
    for reason, count in collections.Counter(r[2] for r in rows if r[1] == "left out").most_common():
        print(f"  {count:5d}  {reason}")


if __name__ == "__main__":
    main()
