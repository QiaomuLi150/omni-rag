"""Offline mechanics check for the evidence-selection changes (standalone notes, broad-notes discount) on the SAVED question vectors of the frozen L15 evaluation: no request, no model.

Old behaviour (both changes off) against new behaviour (both on), per question: which moments, standalone notes and frames would be delivered and whether the reference evidence is among what is
packed for the reader.  It validates that the mechanisms act as designed.  It is a diagnostic, NOT a result to optimise: the same 14 questions must not be tuned on, and a prospective validation on
new questions is the real test.

    python -m research.experiments.l15_eval_offline_mechanics [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench.staging import StagingIndex  # noqa: E402
from src.lectures import mvp, retriever as rt  # noqa: E402
from src.lectures.moments import AssembleConfig  # noqa: E402
from src.lectures.packer import PackConfig, pack  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402
from src.security.principals import Principal  # noqa: E402


def overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    root = a.root
    D = root / "_eval_l15_v1"
    ex = mvp.lecture_exclusions(root)
    idx = StagingIndex.build(root, root / "_e1", Path(tempfile.mkdtemp()) / "i", exclude=lambda u: u.start_timestamp is not None and bool(mvp.interval_exclusion(ex, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    man = CorpusManifest.read(root / "manifest.json")
    pr = Principal("d", frozenset({"course:ocw6006s20"}))
    Z = np.load(D / "question_vectors.npz")
    qv = dict(zip(Z["ids"].tolist(), Z["vectors"]))
    qs = json.loads((ROOT / "bench/lecture_eval_l15_v1.json").read_text())["questions"]
    arms = {"old": dict(cfg=AssembleConfig(broad_notes_seed=True), standalone_notes=False), "new": dict(cfg=AssembleConfig(), standalone_notes=True)}
    out = {}
    try:
        for q in qs:
            v = qv[q["id"]] / np.linalg.norm(qv[q["id"]])
            row = {"category": q["category"]}
            for name, kw in arms.items():
                r = rt.MomentRetriever(idx, rt.REAL_OMNI, man, kw["cfg"], floor=0.8, standalone_notes=kw["standalone_notes"])
                res = r.search(q["question"], v, pr, ["ocw6006s20_l15"])
                packed = pack(res.assembly, PackConfig())
                sent = set(packed.to_dict()["units_sent"])
                gold = q["gold"]
                sp = [(u["t0"], u["t1"]) for m in res.evidence for u in m["units"] if u["kind"] == "transcript_window" and u["unit_id"] in sent]
                span_len = sum(b - a_ for a_, b in gold["speech_spans_s"])
                cov = sum(min(span_len, sum(overlap(t0, t1, a_, b) for t0, t1 in sp)) for a_, b in gold["speech_spans_s"]) if span_len else None
                notes_sent = {u["unit_id"].split(":")[-1] for m in res.evidence for u in m["units"] if u["kind"] == "notes_section" and u["unit_id"] in sent}
                row[name] = {"moments": [m["moment_id"].split("@")[1] for m in res.evidence if not m.get("standalone")], "standalone_notes": [m["moment_id"].split("@")[1] for m in res.evidence if m.get("standalone")],
                             "frames_sent": len(packed.frames), "ref_speech_in_sent_text": None if cov is None else round(min(1.0, cov / span_len), 2),
                             "ref_notes_sent": None if not gold["notes_sections_any_of"] else bool({g.split(":")[-1] for g in gold["notes_sections_any_of"]} & notes_sent),
                             "notes_in_moments": sorted({(u["section_title"] or "")[:20] for m in res.evidence for u in m["units"] if u["kind"] == "notes_section"})}
            out[q["id"]] = row
    finally:
        idx.close()
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
