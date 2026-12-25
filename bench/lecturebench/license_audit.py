"""Collect licence evidence for a corpus folder and audit every asset (see ``src/lectures/licensecheck.py``).

    python -m bench.lecturebench.license_audit collect --root data/lectures/ocw_6006_s2020      # ~9 public GETs, snapshots kept under license_evidence/
    python -m bench.lecturebench.license_audit audit   --root data/lectures/ocw_6006_s2020 --out bench/lecturebench/corpus/ocw_6006_s2020/license_audit.json
    python -m bench.lecturebench.license_audit review-template --root ...                      # blank reviews.json entries for the person who views the videos

``audit`` is offline.  A reviewer's decision goes in ``<root>/reviews.json`` (see ``licensecheck.load_reviews``); the tool never writes one.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import acquire_ocw as ao  # noqa: E402
from src.lectures import licensecheck as lc  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402

TERMS_URL = ao.BASE + "/terms/"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["collect", "audit", "review-template"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, help="where to write the audit (media-free; safe to commit)")
    a = ap.parse_args(argv)
    manifest = CorpusManifest.read(a.root / "manifest.json")
    if a.command == "collect":
        fetch = lambda url: ao.http_get(url)[0]
        ev = lc.collect_evidence(a.root, manifest, fetch, ao.BASE + ao.COURSE + "/", TERMS_URL, lambda n: ao.BASE + ao.notes_page_path(n))
        print(json.dumps({"records": len(ev["records"]), "snapshots": "license_evidence/"}, indent=1))
        return 0
    if a.command == "review-template":
        rows = [{"asset_id": x.asset_id, "reviewer": "", "date": "", "times_viewed": [], "audio_heard": [], "checked": [], "exceptions": [], "decision": "",
                 "notes": "view every sampled time of the review packet (at least 10) and listen to every audio interval; 'checked' lists imagery, audio and persons once each is done; "
                          "an exception is {start_s, end_s, what}: third-party images, music, recorded persons other than the lecturers, anything not owned by MIT"}
                for x in manifest.assets if x.role == "video"]
        print(json.dumps(rows, indent=1))
        return 0
    evidence = json.loads((a.root / "license_evidence" / "evidence.json").read_text())
    audit = lc.audit_manifest(a.root, manifest, evidence, lc.load_reviews(a.root / "reviews.json"), lc.review_issues(a.root / "reviews.json"))
    text = json.dumps(audit, indent=1, sort_keys=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)
    (a.root / "license_audit.json").write_text(text)
    print(json.dumps({"counts": audit["counts"], "policy": audit["policy"], "manifest_problems": audit["manifest_problems"]}, indent=1))
    return 0 if audit["policy"]["internal_noncommercial_research"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
