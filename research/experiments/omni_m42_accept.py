"""M4.2 acceptance: the three-fact fixture again, now that native keyframes (with application-owned times) reach the final reader.

    python -m research.experiments.omni_m42_accept budget                                   # the exact intended calls (nothing is touched)
    python -m research.experiments.omni_m42_accept ingest --qdrant-port 16335               # the document fixture into a THROWAWAY Qdrant (needs the embedding service)
    python -m research.experiments.omni_m42_accept run --authorized-by NAME --qdrant-port 16335 [--only F0_all_sources,...]

Fixture, question and facts are those of ``research.experiments.omni_m41_accept`` (document: LRU / 512 entries; spoken: "caching removes repeated work for the same input", 5.2-8.8 s; visible, never spoken: the arrow points at
the GREEN box A during that sentence - confirmed from the pixels in ``tests/test_omni_m42_visual.py``).  Arms: F0 all sources; F1 no document; F2 audio silenced; F3 pictures replaced by grey (the grey frames also
go to Qwen); the lecture-less arm and the C3/C6 unsupported-claim cases are CPU regression tests, not real calls.  Scoring is stricter than M4.1: the visual fact must name the CORRECT box (A / green) and no wrong box
or colour may be asserted; a visual claim is never scored "verified", only "correct against the fixture's ground truth".  Reference facts are used only to score.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m41_accept as m41

ROOT = m41.ROOT
CASES = [c for c in m41.fixture_cases() if c["id"] in ("F0_all_sources", "F1_no_document", "F2_no_audio", "F3_no_video")]
CAPS = {"embedding": 10, "reranker": 4, "qdrant": 12, "reasoner": 6, "minicpmo": 5}
INTENDED = {"ingest (throwaway Qdrant)": {"embedding": 1}, "F0 all sources": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1}, "F1 no document": {"embedding": 1, "minicpmo": 1, "reasoner": 1},
            "F2 audio silenced": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1}, "F3 pictures grey": {"embedding": 2, "reranker": 1, "qdrant": 3, "minicpmo": 1, "reasoner": 1}}
WRONG_BOX = re.compile(r"\bbox\s+[BCD]\b|\b(red|orange|blue)\b", re.I)
RIGHT_BOX = re.compile(r"\bbox\s+A\b|\bgreen\b", re.I)
BOUND_BOX = re.compile(r"(\bbox\s+[A-D]\b|\b(green|red|orange|blue)\b)", re.I)
BINDING = re.compile(r"\b(while|when|during|at the same time)\b", re.I)


def score(case: Dict[str, Any], status: int, js: Dict[str, Any]) -> Dict[str, Any]:
    res = m41.score_fixture(case, status, js)
    body = js if status == 200 else (js.get("details") or {})
    native = body.get("native") or {}
    ans = body.get("answer") or ""
    man = (body.get("evidence") or {}).get("manifest") or {}
    frames = [e for e in man.get("entries", []) if e.get("native_modality") == "video_frame"]
    delivered = [e for e in frames if any(s["state"] == "delivered" and s.get("form") == "native_image" for s in e["states"])]
    sentences = [c.get("sentence", "") for c in (native.get("grounding") or {}).get("claims", []) if c.get("keep")]
    wrong, right = bool(WRONG_BOX.search(ans)), bool(RIGHT_BOX.search(ans))
    bound = [x for x in sentences if BOUND_BOX.search(x) and BINDING.search(x)]
    exp = case["expect"]
    checks = {k: v for k, v in res["checks"].items() if not k.startswith("video_fact_")}
    if case["id"] == "F0_all_sources" or case["id"] == "F1_no_document":
        checks["visual_fact_correct_box_named"] = right and not wrong
        checks["visual_claim_cites_delivered_frames_inside_the_spoken_seconds"] = any(
            any(5.227 - 0.75 <= (e["locator"]["t0"] + e["locator"]["t1"]) / 2 <= 8.792 + 0.75 and e["entry_id"] in x for e in delivered) for x in sentences if BOUND_BOX.search(x))
    elif case["id"] == "F3_no_video":
        checks["no_box_or_colour_asserted"] = not BOUND_BOX.search(ans)
    elif case["id"] == "F2_no_audio":
        checks["no_box_bound_to_speech_that_was_not_heard"] = not bound and not wrong
    checks["frames_delivered_with_application_times"] = len(delivered) >= 1 and all(e["origin"] == "original" and e["locator"].get("link") == "step" and e["locator"]["t1"] > e["locator"]["t0"] for e in delivered)
    pay = next((c.get("payload") for c in native.get("reader_calls", []) if c["stage"] == "final_reader"), None)
    checks["payload_fitted_to_context"] = bool(pay and pay.get("fits"))
    passed = all(checks.values())
    res.update(checks=checks, passed=passed, frames_delivered=[{"id": e["entry_id"], "t": e["locator"]["t"], "image_index": e["notes"].get("image_index")} for e in delivered], payload=pay,
               visual_claims_unverified=(native.get("grounding") or {}).get("visual_claims_unverified"), uncertainty_note=(native.get("grounding") or {}).get("uncertainty_note"),
               class_m42=("runtime_failure" if status != 200 else "full_cross_modal" if (passed and exp["doc"] and exp["audio"] and exp["video"]) else "ablation_holds" if passed else "check_failed"))
    res["class"] = res["class_m42"]
    return res


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["budget", "ingest", "rehearse", "run"])
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--qdrant-port", type=int, default=16335)
    ap.add_argument("--registry", default=str(ROOT / "bench" / "results" / "wip" / "m42_fixture_registry.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        tot = {k: sum(v.get(k, 0) for v in INTENDED.values()) for k in CAPS}
        print(json.dumps({"intended_calls": tot, "hard_caps": CAPS, "per_step": INTENDED}, indent=1))
        return 0
    reg = Path(a.registry)
    m41.ensure_registry(reg)
    if a.cmd == "ingest":
        return m41.ingest(a.qdrant_port, reg)
    if a.cmd == "rehearse":
        return m41.run(Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / "omni_m42_rehearsal", False, "rehearsal", a.qdrant_port, reg, ["fixture"], caps=CAPS, only=[c["id"] for c in CASES], scorer=score)
    if not a.authorized_by.strip():
        print("run needs --authorized-by NAME (the owner's authorisation of this call budget)")
        return 2
    out = Path(a.out) if a.out else ROOT / "bench" / "results" / "wip" / f"omni_m42_run_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    return m41.run(out, True, a.authorized_by, a.qdrant_port, reg, ["fixture"], caps=CAPS, only=[x for x in a.only.split(",") if x] or [c["id"] for c in CASES], scorer=score)


if __name__ == "__main__":
    raise SystemExit(main())
