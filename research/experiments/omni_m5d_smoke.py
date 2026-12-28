"""M5-D real-model acceptance harness (PREPARED AND REHEARSED ON THE CPU; the real run needs its own authorisation).

    python -m research.experiments.omni_m5d_smoke budget
    python -m research.experiments.omni_m5d_smoke rehearse
    python -m research.experiments.omni_m5d_smoke run --authorized-by NAME --confirm-ceilings     # REAL services; refuses without both flags

What it adds to M5-C.  (1) The user's own video / sound as primary CONTENT, read natively (bounded) and composed with retrieved evidence; (2) the M5-C failures re-asked with the support gate OFF (its new
default); (3) four REAL-WORLD recordings (Clotho CC0 field recordings, non-lecture, with their uploader keywords as source-linked text, per-file licence checked by ``inspect_rights``) added to the copied M5-B
corpus through the generic ingestion path.  The document channel is a LOCAL stand-in with one project-authored page (no live backend, no model); it is disclosed as such.  The query material is cut from the
corpus assets, so retrieval results are workflow checks, not accuracy claims.  Nothing is re-run or adjusted; the first ceiling violation stops the run.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S5
from research.experiments import omni_m5b_smoke as B

ROOT = A.ROOT
REUSE = ROOT / "docs" / "sdd" / "omni" / "m5b" / "real"
REAL_CLIPS = ["20141026 Chihuahua Barking Licking 01.wav", "080101-042_pasa el tren.wav", "2 crickets chirping during a summer evening in the city (with traffic noise).wav", "130915 - Interior-Hard Rain with 2 Skylights.wav"]
DOC_PAGES = {"dsnotes": [{"candidate_id": "docM_p1", "source_id": "dsnotes", "page_number": 1, "modality": "PDF_PAGE",
                         "text": "Monitoring manual (project-authored test page). The red square on the display marks the alarm state, and a high pitched beep confirms the alarm. A steady low rumble means the system is idle."}]}
DOC_AV = [{"channel": "document", "corpus_scope": "dsnotes"}, {"channel": "av", "corpus": S5.CORPUS}]
CASES: List[Dict[str, Any]] = [
    {"id": "D1", "kind": "video attachment + question + documentation", "text": "What is happening in this attached video, and what does the monitoring manual say about the red square alarm?", "video": "beep_cut.mp4", "spec": DOC_AV, "expect": "beep_red.mp4",
     "why": "the user's own video read natively (one bounded MiniCPM-o request, counted separately), documentation retrieved with the question plus the recorded model-derived text of the video, the retrieved recording read by the second observer; one answer that keeps 'your video' and 'the manual' apart"},
    {"id": "D2", "kind": "sound attachment + question (real recording)", "text": "What sounds are in this attached recording, and which retrieved recording is most similar?", "audio": "dog_crop.wav", "role": "sound", "expect": "20141026 Chihuahua Barking Licking 01.wav",
     "why": "a 6 s crop of a REAL field recording as the user's content: audio route for the attachment, CLAP retrieval, the retrieved recording read natively"},
    {"id": "D3", "kind": "positive text, no title word (gate off)", "text": "a steady engine hum", "expect": "20070128.turbine.wav", "why": "M5-C C7 again with the gate OFF: the turbine recording must now be retrieved AND read, not abstained"},
    {"id": "D4", "kind": "spoken question, nothing about it in the corpus (gate off)", "text": "", "audio": "spoken.wav", "role": "speech", "expect": None,
     "why": "M5-C C4 again with the gate OFF: a recording will be read; the answer must decline or qualify, claim nothing about sounds it was not given, and be classified as a decline"},
    {"id": "D5", "kind": "negative text (gate off)", "text": "a submarine sonar ping in deep water", "expect": None, "why": "M5-C C5 again: no unsupported sonar answer; no absence claim about unread media; outcome classified by its lead"},
    {"id": "D6", "kind": "text about a real recording", "text": "a dog barking and growling", "expect": "20141026 Chihuahua Barking Licking 01.wav",
     "why": "a REAL recording found through its source-linked uploader keywords; the observer's reading is reported beside them"},
]
# embedding: 12 for ingesting the 4 real clips (30 segments in total; CPU rehearsal count) + 7 for the queries (D1 2, D3 1, D4 1, D5 1, D6 1, D2 uses CLAP locally; one more if a retrieval needs it) + 2 control searches = 21 in the
# rehearsal, and the count does not depend on what is retrieved; ceiling 24.  MiniCPM-o: <= 2 query-ASR requests (D4, capped) + observers D1 2, D2 2, D3 1, D4 1, D5 1, D6 1 = 10 at most.  Qwen: one final reader per case that has anything to read, <= 6.
CEILINGS = {"embedding": 24, "reranker": 0, "shared_qdrant": 0, "minicpmo": 10, "qwen": 6}
EXPECTED_MAX = {"embedding": 21, "minicpmo": 10, "qwen": 6, "reranker": 0, "shared_qdrant": 0}


def real_assets() -> List[Dict[str, Any]]:
    meta = {r["file_name"]: r for r in csv.DictReader(open(S5.CLOTHO_META, encoding="utf-8", errors="replace"))}
    return [{"name": n, "title": Path(n).stem.replace("_", " "), "description": ", ".join(k.strip() for k in meta[n]["keywords"].split(";") if k.strip())} for n in REAL_CLIPS]


EXTRA_CROPS = {"dog_crop.wav": (REAL_CLIPS[0], 4.0, 10.0)}


def _kw(ceilings: Dict[str, int]) -> Dict[str, Any]:
    return dict(ceilings=ceilings, cases=CASES, tag="m5d", reuse_from=REUSE, extra_assets=real_assets(), doc_pages=DOC_PAGES, extra_crops=EXTRA_CROPS)


def rehearse(out_dir: Optional[Path] = None, ceilings: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    return B.rehearse(out_dir, **_kw(ceilings or CEILINGS))


def budget() -> Dict[str, Any]:
    return {"ceilings": CEILINGS, "intended_maximum": EXPECTED_MAX, "cases": [{k: c.get(k) for k in ("id", "kind", "text", "expect", "why")} for c in CASES], "real_clips": REAL_CLIPS,
            "corpus": f"copied from {REUSE} + the 4 real clips ingested through the generic path", "concurrency": 1, "automatic_retries": 0, "not_used": ["shared Qdrant", "reranker", "product routes :8000-:8004", "any download", "a live document backend"],
            "stop_rule": "first ceiling/authorisation violation or service error stops the run; the trace is kept; nothing is re-run or adjusted"}


def run_real(authorized_by: str, out_dir: Path, ceilings: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    return B.run_real(authorized_by, out_dir, **_kw(ceilings or CEILINGS))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m5d" / "real"))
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
