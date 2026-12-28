"""M5-C real-model smoke harness (PREPARED AND REHEARSED ON THE CPU; the real run needs its own authorisation).

    python -m research.experiments.omni_m5c_smoke budget
    python -m research.experiments.omni_m5c_smoke rehearse
    python -m research.experiments.omni_m5c_smoke run --authorized-by NAME --confirm-ceilings     # REAL services; refuses without both flags

The same rights-checked corpus as the M5-B smoke, COPIED from ``docs/sdd/omni/m5b/real`` (catalogue, isolated on-disk index, frames, project-owned media): no ingestion embedding call is spent and the corpus is
identical.  Seven cases, one per M5-C behaviour, all fixed in advance; the query material is the M5-B material (cut from the corpus assets, so retrieval results are workflow checks, not accuracy claims).
Nothing is re-run or adjusted; the first ceiling violation stops the run.  Embeddings: Qwen3-VL-Embedding through the provider; CLAP in-process on the CPU.  No reranker, no shared Qdrant, concurrency 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m5b_smoke as B

ROOT = B.ROOT
REUSE = ROOT / "docs" / "sdd" / "omni" / "m5b" / "real"
CASES: List[Dict[str, Any]] = [
    {"id": "C1", "kind": "text + image (different recordings)", "text": "a bird singing", "image": "blue.jpg", "expect": "Bird Song.wav",
     "why": "M5-B S5 again: the text finds the bird, the picture finds the blue clip. Both recordings must reach the reader (one read natively, one as its text), the attached picture must not be dropped, and the difference must be reported without claiming a contradiction"},
    {"id": "C2", "kind": "text + image (same recording)", "text": "a blue screen with a low rumble", "image": "blue.jpg", "expect": "rumble_blue.mp4",
     "why": "complementary inputs that point at one recording: no disagreement note, one native read"},
    {"id": "C3", "kind": "video", "text": "", "video": "beep_cut.mp4", "expect": "beep_red.mp4",
     "why": "M5-B S3 again: the 6 s cut of the beep clip; the observer should be given the adjacent high-ranked windows (event at 4-6 s); a reported silence must not become a heard beep"},
    {"id": "C4", "kind": "audio (speech)", "text": "", "audio": "spoken.wav", "role": "speech", "expect": None,
     "why": "M5-B S4 again: the transcript has no word in common with any text of the corpus and the spaces disagree: expect ABSTAINED_NO_SUPPORT with NO observer and NO final-reader call (if it does not abstain, that is reported as is)"},
    {"id": "C5", "kind": "negative text", "text": "a submarine sonar ping in deep water", "expect": None,
     "why": "M5-B S6 again: one word ('water') occurs in a title, so the pre-observer assessment cannot fire; the reader is told which question words occur in no evidence item and the answer carries a 'not found' note"},
    {"id": "C6", "kind": "negative image", "text": "", "image": "noise.jpg", "expect": None,
     "why": "M5-B S7 again: the answer must not attribute a retrieved title to the user's noise picture"},
    {"id": "C7", "kind": "positive text, no title word", "text": "a steady engine hum", "expect": "20070128.turbine.wav",
     "why": "a deliberate FALSE-ABSTENTION probe: the turbine recording is the plausible target but its title shares no word with the request; if the searched spaces disagree the assessment will wrongly abstain, and that is the failure mode this case measures"},
]
CEILINGS = {"embedding": 14, "reranker": 0, "shared_qdrant": 0, "minicpmo": 9, "qwen": 7}
EXPECTED_MAX = {"embedding": 12, "minicpmo": 8, "qwen": 7, "reranker": 0, "shared_qdrant": 0}          # 9 query embeddings (C1 2, C2 2, C3 1, C4 1, C5 1, C6 1, C7 1) + 2 control searches; <= 2 ASR + 6 observers (C4 expected 0, at most 1); 7 readers (C4 expected 0)


def budget() -> Dict[str, Any]:
    return {"ceilings": CEILINGS, "intended_maximum": EXPECTED_MAX, "cases": [{k: c.get(k) for k in ("id", "kind", "text", "expect", "why")} for c in CASES], "corpus": f"copied from {REUSE} (no ingestion call)",
            "concurrency": 1, "automatic_retries": 0, "not_used": ["shared Qdrant", "reranker", "product routes :8000-:8004", "any download"],
            "stop_rule": "first ceiling/authorisation violation or service error stops the run; the trace is kept; nothing is re-run or adjusted"}


def rehearse(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    return B.rehearse(out_dir, ceilings=CEILINGS, cases=CASES, tag="m5c", reuse_from=REUSE)


def run_real(authorized_by: str, out_dir: Path) -> Dict[str, Any]:
    return B.run_real(authorized_by, out_dir, ceilings=CEILINGS, cases=CASES, tag="m5c", reuse_from=REUSE)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m5c" / "real"))
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        print(json.dumps(budget(), indent=1))
        return 0
    if a.cmd == "rehearse":
        rec = rehearse(Path(a.out) if a.out else None)
        print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
        return 0 if rec["within_ceilings"] and not rec["stopped"] else 1
    if not a.confirm_ceilings:
        print("refused: pass --confirm-ceilings to confirm the ceilings printed by `budget` are the authorised ones", file=sys.stderr)
        return 2
    rec = run_real(a.authorized_by, Path(a.out))
    print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
    return 0 if not rec["stopped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
