#!/usr/bin/env python3
"""Print (and optionally save) the effective serving configuration of a model service, read from the live process.

    python scripts/serving_provenance.py [generation] [--out FILE] [--require-applied] [--expect-flag STRUCTURED_JSON]

Attach the output to any Qwen-dependent evaluation record: it states what the service really runs with, not what the committed yaml says.
--require-applied: exit 1 unless the running command equals the yaml's. --expect-flag: exit 1 unless --structured-outputs-config is live with exactly this value.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.serving.effective_config import effective_serving  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", nargs="?", default="generation")
    ap.add_argument("--out")
    ap.add_argument("--require-applied", action="store_true")
    ap.add_argument("--expect-flag")
    a = ap.parse_args()
    r = effective_serving(a.profile)
    text = json.dumps(r, indent=1)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    bad = []
    if not r.get("running"):
        bad.append("service not running")
    if a.require_applied and not r.get("yaml_matches_running"):
        bad.append("running command differs from the yaml: " + json.dumps(r.get("differences")))
    if a.expect_flag is not None and r.get("structured_outputs_config_live") != a.expect_flag:
        bad.append(f"--structured-outputs-config live = {r.get('structured_outputs_config_live')!r}")
    for b in bad:
        print("FAIL", b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
