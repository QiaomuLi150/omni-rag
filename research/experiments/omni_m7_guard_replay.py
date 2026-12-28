"""M7: replay the SAVED M6 reader answers through the guard, with and without the opt-in deterministic computed-figure check, writing the corrected kept answers to a NEW file.  The M6 records are only read.

    python -m research.experiments.omni_m7_guard_replay [--out docs/sdd/omni/m7/guard_replay.json]

Step 1 (fidelity): with the guard's defaults the replay must reproduce the kept answer of every saved request - this proves that the delivered-evidence map is rebuilt faithfully from the record.
Step 2: with ``derived=True`` the requests whose kept answer changes are listed with the raw answer, the M6 kept answer, the corrected kept answer and the verified derivation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.omni import claims as claims_mod
from src.omni.grounding import ground_answer

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "real"


def delivered_map(res: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    ents = {e["entry_id"]: e for e in res["manifest"]["entries"]}
    out = {}
    for i, d in (res.get("delivered_evidence") or {}).items():
        e = ents.get(i)
        if not e:
            continue
        n = e.get("notes") or {}
        loc = e.get("locator") or {}
        out[i] = {"text": d["text"], "channel": e["channel"], "origin": e["origin"], "kind": n.get("kind"), "t0": loc.get("t0"), "t1": loc.get("t1"), "time_source": n.get("time_source"), "media_read": n.get("media_read"),
                  "heard_nothing": n.get("heard_nothing_lines"), "nothing_despite_measured_sound": n.get("nothing_despite_measured_sound")}
    return out


def replay(real: Path = REAL) -> Dict[str, Any]:
    rows, mismatches = [], []
    for f in sorted((real / "records").glob("*.json")):
        r = json.loads(f.read_text())
        res = r["result"]
        raw = res.get("answer_raw")
        if not raw or r["arm"] == "closed_book" or not res.get("grounding"):
            continue
        dm = delivered_map(res)
        q = json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())
        query = next(c["query"] for c in q["cases"] if c["id"] == r["case"])
        base = ground_answer(raw, query, dm)
        if base["kept_answer"] != res["grounding"]["kept_answer"]:
            mismatches.append(f.name)
        new = ground_answer(raw, query, dm, derived=True)
        st = claims_mod.assess(new, dm)
        changed = new["kept_answer"] != base["kept_answer"]
        warn = [c for c in st["claims"] if any(x.startswith("name_absent_from_cited_evidence") for x in c["flags"])]
        if changed or warn:
            rows.append({"record": f.name, "case": r["case"], "arm": r["arm"], "raw_answer": raw, "m6_kept_answer": res["grounding"]["kept_answer"], "corrected_kept_answer": new["kept_answer"] if changed else None,
                         "derived_figures": {c["sentence"][:120]: c["derived_figures"] for c in st["claims"] if c.get("derived_figures")}, "name_warnings": [{"sentence": c["sentence"][:160], "flags": [x for x in c["flags"] if x.startswith("name_absent")]} for c in warn],
                         "m6_outcome_code": res.get("outcome_code")})
    return {"schema": "omni.m7_guard_replay/v1", "fidelity_mismatches_with_default_guard": mismatches, "n_records_replayed": len(list((real / "records").glob("*.json"))), "changed": rows,
            "records_sha256": hashlib.sha256(b"".join(f.read_bytes() for f in sorted((real / "records").glob("*.json")))).hexdigest(),
            "note": "the saved M6 records are only read; corrected kept answers live in this file; the raw reader answers are copied unchanged"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m7" / "guard_replay.json"))
    a = ap.parse_args(argv)
    r = replay()
    Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"fidelity_mismatches": r["fidelity_mismatches_with_default_guard"], "changed": [(c["record"], bool(c["corrected_kept_answer"]), len(c["name_warnings"])) for c in r["changed"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
