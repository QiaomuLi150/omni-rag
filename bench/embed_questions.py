"""Stage A of a prospective validation: embed the questions of a FROZEN set, one request each, and save the vectors.  Nothing else is sent anywhere.

Needs the machine owner's authorization of the exact count (``--authorized-by NAME --max-embed-requests N``); N must equal the number of questions; a hard HTTP cap on :8001 (library retries off,
every POST counted, nothing allowed on any other endpoint) enforces it.  The set must be frozen (``research.experiments.lecture_eval_l15 freeze-set``) unless ``--allow-unfrozen`` is given for a dry check.
The saved ``question_vectors.npz`` lets retrieval be compared offline (old vs new configuration) and a later reader stage run with no further embedding request.

    python -m bench.embed_questions --set bench/lecture_eval_l15_v2.json --out DIR --authorized-by NAME --max-embed-requests 12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.e1_embed import QUERY_INSTRUCTION  # noqa: E402
from bench.mit_demo import CountedProvider  # noqa: E402


def main(argv=None, provider=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--max-embed-requests", type=int, default=0)
    ap.add_argument("--allow-unfrozen", action="store_true")
    a = ap.parse_args(argv)
    qset = json.loads(a.set.read_text())
    qs = qset["questions"]
    frozen = a.set.with_suffix(".FROZEN.json")
    if not frozen.exists() and not a.allow_unfrozen:
        print(f"refused: the set is not frozen ({frozen.name} missing): an independent reviewer must approve it first", file=sys.stderr)
        return 2
    if not a.authorized_by.strip() or a.max_embed_requests != len(qs):
        print(f"refused: --authorized-by NAME and --max-embed-requests {len(qs)} (one request per question; the authorized count must equal it) are required", file=sys.stderr)
        return 2
    provider = provider or CountedProvider({"http://127.0.0.1:8001": a.max_embed_requests})
    rows, vecs = [], []
    for q in qs:
        t0 = time.perf_counter()
        r = provider.embed_text([q["question"]], instruction=QUERY_INSTRUCTION)
        v = np.asarray(r.vectors[0], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        rows.append({"id": q["id"], "seconds": round(time.perf_counter() - t0, 3), "dim": int(v.shape[0]), "norm": round(norm, 4), "finite": bool(np.isfinite(v).all())})
        vecs.append(v)
    ok = all(r["finite"] and r["dim"] == 2048 and r["norm"] > 0 for r in rows) and len({tuple(np.round(v[:8], 5)) for v in vecs}) == len(vecs)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "question_vectors.npz", ids=np.array([q["id"] for q in qs]), vectors=np.stack(vecs))
    rep = {"set": str(a.set), "authorized_by": a.authorized_by, "http_requests_per_endpoint": getattr(provider, "http", None), "rows": rows, "integrity_ok": ok}
    (a.out / "embed_questions_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({"requests": rep["http_requests_per_endpoint"], "integrity_ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
