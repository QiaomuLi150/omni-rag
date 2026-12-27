"""Refuse a commit that would undo published work.

    python docs/release/evidence/check_publication.py PUBLIC_HEAD [NEW_COMMIT] [--allow PATH ...]

PUBLIC_HEAD is the commit now at the head of the published branch.  NEW_COMMIT (default HEAD) is refused when

1. it does not contain PUBLIC_HEAD, so publishing it would need a forced push;
2. a published file is gone; or
3. a file is back to content that the published history had already replaced, which is what copying an
   older export over the public tree looks like.

A deletion or a reversal that is meant is named with --allow.  Exit status 0 when nothing is refused.
It compares whole files only: an older change pasted into a newer file is not found.
"""

import argparse
import subprocess
import sys


def problems(repo: str, published: str, new: str, allowed=()) -> list:
    def git(*args):
        return subprocess.run(["git", "-C", repo, *args], capture_output=True, check=True, text=True).stdout

    if subprocess.run(["git", "-C", repo, "merge-base", "--is-ancestor", published, new],
                      capture_output=True).returncode != 0:
        return [f"{new} does not contain the published commit {published}"]

    def files(commit):
        entries = (entry.split("\t", 1) for entry in git("ls-tree", "-r", "-z", commit).split("\0") if entry)
        return {path: meta.split()[2] for meta, path in entries}

    earlier = {}                                   # path -> every content it has had up to PUBLIC_HEAD
    fields = git("log", "--raw", "--no-abbrev", "--no-renames", "-m", "-z", "--format=", published).split("\0")
    for meta, path in zip(fields, fields[1:]):
        if meta.lstrip("\n").startswith(":"):
            earlier.setdefault(path, set()).update(meta.split()[2:4])
    before, after, found = files(published), files(new), []
    for path, blob in sorted(before.items()):
        if path in allowed:
            continue
        if path not in after:
            found.append(f"deleted: {path}")
        elif after[path] != blob and after[path] in earlier.get(path, ()):
            found.append(f"put back to an earlier version: {path}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("published")
    parser.add_argument("new", nargs="?", default="HEAD")
    parser.add_argument("--allow", action="append", default=[])
    parser.add_argument("--repo", default=".")
    args = parser.parse_args()
    found = problems(args.repo, args.published, args.new, set(args.allow))
    for line in found:
        print("refused:", line)
    print("publication check:", "FAIL" if found else "PASS")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
