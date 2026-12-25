"""Offline replay of retrieval and packing for a question set on SAVED question vectors (no request to any service, no model).

The Stage C run recorded which units and frames each question's model input contained; this rebuilds the input from the stored vectors with the current (unchanged) pipeline configuration and checks
that it is the SAME input (same units in the same order, same frames, same token counts, same cut and dropped units).  When it is, the replayed blocks are the exact text the reader saw, and the
reader prompt (``reader.build_prompt``) is what was sent.  Used by the grading package and by the concurrency test, so that both work from the recorded inputs and not from a re-interpretation.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench.staging import StagingIndex  # noqa: E402
from src.lectures import mvp, retriever as rt  # noqa: E402
from src.lectures.packer import PackConfig, pack  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402
from src.lectures.reader import build_prompt  # noqa: E402
from src.security.principals import Principal  # noqa: E402

CORPUS = ROOT / "data/lectures/ocw_6006_s2020"
LECTURES = ["ocw6006s20_l15"]
FLOOR = 0.8


def replay(qs: List[Dict[str, Any]], vecs: Dict[str, np.ndarray], root: Path = CORPUS) -> Dict[str, Dict[str, Any]]:
    """Per question id: ``result`` (retrieval), ``packed``, ``prompt`` (what the reader sends as text) and ``frames`` (absolute image paths, in the order sent)."""
    ex = mvp.lecture_exclusions(root)
    idx = StagingIndex.build(root, root / "_e1", Path(tempfile.mkdtemp()) / "i", exclude=lambda u: u.start_timestamp is not None and bool(mvp.interval_exclusion(ex, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    man = CorpusManifest.read(root / "manifest.json")
    pr = Principal("d", frozenset({"course:ocw6006s20"}))
    out: Dict[str, Dict[str, Any]] = {}
    try:
        retriever = rt.MomentRetriever(idx, rt.REAL_OMNI, man, floor=FLOOR)              # the pipeline's own construction (defaults: the candidate evidence-selection policy)
        for q in qs:
            v = np.asarray(vecs[q["id"]], dtype=np.float64)
            v = v / np.linalg.norm(v)
            res = retriever.search(q["question"], v, pr, LECTURES)
            packed = pack(res.assembly, PackConfig())
            prompt = build_prompt(q["question"], packed, res.visual_condition)
            frames = [str(root / f.path) if not Path(f.path).is_absolute() else f.path for f in packed.frames]
            out[q["id"]] = {"result": res, "packed": packed, "prompt": prompt, "frames": frames}
    finally:
        idx.close()
    return out


def verify_against_report(replayed: Dict[str, Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare each replayed input with what the recorded run says it sent.  Returns ``{"identical": bool, "differences": {id: [what differs]}}``."""
    diffs: Dict[str, List[str]] = {}
    for r in rows:
        rp = replayed.get(r["id"])
        rec = r.get("packed") or {}
        if rp is None:
            diffs[r["id"]] = ["not replayed"]
            continue
        p = rp["packed"].to_dict()
        d = []
        if p["units_sent"] != rec.get("units_sent"):
            d.append("units_sent")
        if [f["unit_id"] for f in p["frames"]] != [f["unit_id"] for f in rec.get("frames_sent_to_the_model", [])]:
            d.append("frames")
        if p["text_tokens"] != rec.get("text_tokens") or p["image_tokens"] != rec.get("image_tokens"):
            d.append("token_budget")
        if p["truncated"] != rec.get("truncated") or p["dropped"] != rec.get("dropped"):
            d.append("truncated_or_dropped")
        if d:
            diffs[r["id"]] = d
    return {"identical": not diffs, "questions": len(rows), "differences": diffs}


def load_inputs(set_path: Path, vectors: Path, report: Optional[Path] = None, root: Path = CORPUS):
    qs = json.loads(Path(set_path).read_text())["questions"]
    Z = np.load(vectors)
    replayed = replay(qs, dict(zip(Z["ids"].tolist(), Z["vectors"])), root)
    check = verify_against_report(replayed, json.loads(Path(report).read_text())["rows"]) if report else None
    return qs, replayed, check
