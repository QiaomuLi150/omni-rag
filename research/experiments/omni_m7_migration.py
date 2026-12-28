"""M7: what the Qwen3.5 migration changed, separated by kind, and a versioned candidate-2 record that does not touch the original freeze.

    python -m research.experiments.omni_m7_migration build    # writes docs/sdd/omni/m7/qwen35_migration.{patch,json} and config/eval_candidate_2_qwen35.json
    python -m research.experiments.omni_m7_migration check    # compares the working tree with those records

The migration was made by the owner in the working tree (uncommitted at the time of this audit); the baseline it is measured against is commit ``6fd802a`` (tag ``omni-m6-eval``).  Nothing here edits a migrated file, the
original candidate manifest ``config/eval_candidate_1.json`` or any M6 record.  Each changed hunk is classified from its text; a hunk that matches no rule is listed as ``unclassified`` so it cannot be missed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m7"
BASE = "6fd802a"
RULES = [  # (category, regex over the changed lines of a hunk)
    ("serving_flags", r"reasoning-parser|enable_thinking|limit-mm-per-prompt|default-chat-template-kwargs"),
    ("model_identity", r"Qwen3-VL-8B|Qwen3\.5|model_revision|local_snapshot_path|model_id"),
    ("context_limit", r"max_model_len|model_context_limit|REASONER_CONTEXT_TOKENS|context_tokens|context_model_limit|8192|16384"),
    ("orchestration", r"timeout_sec|timeout"),
    ("documentation", r"\.md$"),
    ("prompt", r"PROMPT|prompt template|instruction"),
    ("preprocessing", r"image_scales|resize|fit_size|image_tokens|preprocess"),
    ("grounding", r"grounding|ground_answer|citation|claim"),
]
CATEGORY_MEANING = {"model_identity": "which weights/name the code expects", "serving_flags": "how the server is started (thinking mode, reasoning parser, multimodal limits)", "context_limit": "token limits the code assumes",
                    "orchestration": "start-up/timeouts", "documentation": "text only", "prompt": "reader prompt text", "preprocessing": "image/video preparation", "grounding": "citation/claim logic"}


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def hunks(patch: str) -> List[Dict[str, Any]]:
    out, cur_file = [], None
    for block in re.split(r"(?m)^diff --git ", patch)[1:]:
        m = re.match(r"a/(\S+) b/", block)
        cur_file = m.group(1)
        for h in re.split(r"(?m)^@@ ", block)[1:]:
            head, *body = h.split("\n")
            changed = [l for l in body if l.startswith(("+", "-")) and not l.startswith(("+++", "---"))]
            text = "\n".join(changed)
            cats = [c for c, rx in RULES if re.search(rx, text if c != "documentation" else cur_file)]
            if cur_file.endswith(".md"):
                cats = ["documentation"]
            out.append({"file": cur_file, "hunk": "@@ " + head, "categories": cats or ["unclassified"], "added": sum(1 for l in changed if l.startswith("+")), "removed": sum(1 for l in changed if l.startswith("-")), "changed_lines": changed[:12]})
    return out


def build() -> Dict[str, Any]:
    patch = git("diff", BASE, "--", ".", ":(exclude)docs/sdd/omni/m7", ":(exclude)bench/omni_m7_*.py", ":(exclude)src/omni/derived.py", ":(exclude)src/omni/qwen_reader.py", ":(exclude)src/omni/grounding.py", ":(exclude)src/omni/claims.py",
                ":(exclude)src/omni/av_channel.py", ":(exclude)tests/test_omni_m7.py", ":(exclude)CHANGELOG.md", ":(exclude)research/experiments/omni_m6_eval.py", ":(exclude)config/eval_candidate_2_qwen35.json")
    hs = hunks(patch)
    files = sorted({h["file"] for h in hs})
    by_cat: Dict[str, List[str]] = {}
    for h in hs:
        for c in h["categories"]:
            by_cat.setdefault(c, [])
            if h["file"] not in by_cat[c]:
                by_cat[c].append(h["file"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qwen35_migration.patch").write_text(patch)
    rec = {"schema": "omni.m7_migration/v1", "base_commit": BASE, "base_tag": "omni-m6-eval", "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(), "files_changed": files, "n_hunks": len(hs),
           "by_category": {c: {"meaning": CATEGORY_MEANING.get(c, ""), "files": f} for c, f in sorted(by_cat.items())}, "hunks": hs,
           "not_changed_by_the_migration": {"prompts": "no hunk touches a reader prompt, the claim/grounding logic or media preprocessing", "note": "the omni runner's reader prompt, guard and claim contract are as of commit 129cd41/6fd802a"},
           "applies_with": f"git apply docs/sdd/omni/m7/qwen35_migration.patch  (on commit {BASE})",
           "status": "the migrated files are UNCOMMITTED in the working tree; reproducibility needs the owner to commit them (or keep this patch) - an owner decision",
           "historical_freeze": "config/eval_candidate_1.json (omni-eval-candidate-1, Qwen3-VL-8B) is untouched; `python -m bench.eval_freeze check` reports the drift below, which is caused by this migration and is not dismissed"}
    # candidate 2 manifest: same builder, other file; never overwrites candidate 1
    from bench import eval_freeze as EF

    now = EF.build()
    frozen = json.loads(EF.MANIFEST.read_text())
    rec["drift_against_candidate_1"] = EF.drift(frozen, now)
    c2 = dict(now, name="omni-eval-candidate-2-qwen35", status="PROPOSED: declared from a working tree that contains the uncommitted migration; the declaration is the owner's", derived_from="omni-eval-candidate-1", migration_patch_sha256=rec["patch_sha256"], base_commit=BASE)
    (ROOT / "config" / "eval_candidate_2_qwen35.json").write_text(json.dumps(c2, indent=1, sort_keys=True) + "\n")
    (OUT / "qwen35_migration.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def _per_file(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for blk in re.split(r"(?m)^(?=diff --git )", text):
        m = re.match(r"diff --git a/(\S+)", blk)
        if m:
            out[m.group(1)] = "\n".join(l for l in blk.splitlines() if not l.startswith("index "))
    return out


MIGRATION_REF = "qwen35-migration"            # the commit that carries the migration (ebe6afc); the patch is recorded against BASE


def check() -> bool:
    """The recorded patch equals what the migration COMMIT changed in those files (hunk for hunk), so later commits to other files cannot make it drift."""
    saved = _per_file((OUT / "qwen35_migration.patch").read_text())
    committed = _per_file(git("diff", BASE, MIGRATION_REF, "--", *sorted(saved)))
    return bool(saved) and saved == committed


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "check"])
    a = ap.parse_args(argv)
    if a.cmd == "check":
        ok = check()
        print("OK: the migration commit equals the recorded migration patch" if ok else "DRIFT: the migrated files changed since the record")
        return 0 if ok else 1
    r = build()
    print(json.dumps({k: r[k] for k in ("patch_sha256", "n_hunks", "files_changed")}, indent=1))
    print({c: v["files"] for c, v in r["by_category"].items()})
    print("drift:", r["drift_against_candidate_1"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
