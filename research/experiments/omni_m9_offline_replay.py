"""M9: the audio candidate policy replayed on the EXPOSED M6 requests (diagnosis and regression, never validation: n = 4 Clotho cases + 1 leave-gold-out negative).

    python -m research.experiments.omni_m9_offline_replay [--out docs/sdd/omni/m9/offline_replay_exposed.json]

The saved per-space ranked lists of each M6 normal-arm request are served back by a replay index over the saved M6 audio catalogue; the REAL runner (AVChannel, fusion, native-read choice, the observer's local clip
preflight and cut) runs on them with a stand-in observer transport - no service, no model.  Step 1 (fidelity): the ``legacy`` profile must pick the same native-read recording as M6 recorded.  Step 2: the ``m9`` profile.
Reported: where the gold recording ranks in each list, whether it is retrieved / selected / read natively / delivered as text only under each profile, observer-transport calls per request (must be 1), and any loss.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np

from research.experiments import omni_m6_eval as E6
from research.experiments import omni_m9_v1 as V1
from research.experiments.omni_m5a_smoke import A as ACCEPT
from src.omni.av_channel import AVCorpus, AVMediaStore
from src.omni.av_store import AUDIO, DENSE, AVCatalogue
from src.security.principals import Principal

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "real"


class ReplayIndex:
    """Serves the saved hits of one request, per vector space."""

    def __init__(self, lists: Dict[str, List[Dict[str, Any]]]):
        self.lists = lists

    def search(self, vector_name: str, vector: Any, limit: int, scopes: Any, corpus: str) -> List[Dict[str, Any]]:
        return [{"segment_id": h["segment_id"], "score": h["score"], "rank": h["rank"], "payload": {}, "space": vector_name} for h in self.lists.get(vector_name, [])[:limit]]


class ReplayEmbedders:
    models = {"dense_multimodal": "replay", "audio_native": "replay"}

    def embed_query(self, text: str) -> Any:
        return np.zeros(1, np.float32)

    def embed_audio_text(self, text: str) -> Any:
        return np.zeros(1, np.float32)


def replay(real: Path = REAL) -> Dict[str, Any]:
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    cat = AVCatalogue(real / "audio" / "catalogue", E6.RUN_CONFIG["corpus_audio"])
    run = json.loads((real / "m6_run.json").read_text())
    amap = run["build"]["audio"]["asset_map"]
    roots = [Path(ACCEPT.CLOTHO).resolve()]
    principal = Principal("m9-replay", frozenset({E6.RUN_CONFIG["scope_audio"]}))
    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in sorted((real / "records").glob("*__normal.json")):
            rec = json.loads(f.read_text())
            res0 = rec["result"]
            det = ((res0.get("channels") or {}).get("av") or {}).get("detail")
            if not det or not det.get("space_lists"):
                continue
            case = man[rec["case"]]
            neg = case["expected_abstain"]
            gold = [amap[g] for g in (case["gold"].get("corpus_ids") or case["gold"].get("base_case_gold_corpus_ids") or [])]
            m6_native = [m["entry_id"].split("@")[0] for m in res0.get("media_reading", []) if m["status"] == "read"]
            audio = SimpleNamespace(name=E6.RUN_CONFIG["corpus_audio"], corpus=AVCorpus(cat, ReplayIndex(det["space_lists"]), AVMediaStore(cat, roots, Path(tmp) / "work")), principal=principal, emb=ReplayEmbedders())
            row: Dict[str, Any] = {"case": rec["case"], "negative_leave_gold_out": neg, "gold_assets": gold, "m6_native_read": m6_native,
                                   "gold_rank_per_list": {g: V1.asset_rank(det["space_lists"], g) for g in gold}, "profiles": {}}
            for pname, f_ in V1.PROFILES.items():
                stub = V1.StubAudio()
                runner = V1.runner_for(audio, f_(), Path(tmp) / f"obs_{pname}", stub, gold if neg else None)
                res = runner.run(case["query"], [{"channel": "av", "corpus": audio.name}], f"replay-{pname}", 120.0)
                res["trace_native_slot"] = res.get("native_slot")
                d = V1.digest(res, [] if neg else gold, stub.calls)
                row["profiles"][pname] = {k: d[k] for k in ("native_read", "native_read_gold", "gold_selected", "gold_delivered_any", "delivered_assets", "degenerate", "native_slot", "observer_calls_seen")} | {
                    "gold_delivered_as_text_only": d["gold_delivered_any"] and not d["native_read_gold"], "champions": (d["candidate_policy"] or {}).get("champions")}
            row["legacy_reproduces_m6_native_read"] = row["profiles"]["legacy"]["native_read"] == m6_native
            rows.append(row)
    pos = [r for r in rows if not r["negative_leave_gold_out"]]
    return {"schema": "omni.m9_offline_replay/v1", "scope": "EXPOSED M6 requests: diagnosis and regression only; n=%d positives + %d negatives; no statistical claim" % (len(pos), len(rows) - len(pos)), "cases": rows,
            "summary": {"positives": len(pos), "legacy_fidelity_ok": sum(r["legacy_reproduces_m6_native_read"] for r in rows), "of": len(rows),
                        "gold_read_natively_legacy": sum(r["profiles"]["legacy"]["native_read_gold"] for r in pos), "gold_read_natively_m9": sum(r["profiles"]["m9"]["native_read_gold"] for r in pos),
                        "gold_text_only_legacy": sum(r["profiles"]["legacy"]["gold_delivered_as_text_only"] for r in pos), "gold_text_only_m9": sum(r["profiles"]["m9"]["gold_delivered_as_text_only"] for r in pos),
                        "previously_native_gold_lost": [r["case"] for r in pos if r["profiles"]["legacy"]["native_read_gold"] and not r["profiles"]["m9"]["native_read_gold"]],
                        "negatives_native_read_changed": [r["case"] for r in rows if r["negative_leave_gold_out"] and r["profiles"]["legacy"]["native_read"] != r["profiles"]["m9"]["native_read"]],
                        "observer_transport_calls_per_request": sorted({r["profiles"][p]["observer_calls_seen"] for r in rows for p in r["profiles"]})}}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/sdd/omni/m9/offline_replay_exposed.json"))
    a = ap.parse_args(argv)
    r = replay()
    Path(a.out).write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps(r["summary"], indent=1))
    for c in r["cases"]:
        p = c["profiles"]
        print(c["case"][:34], "| gold rank/list", {k: v for g in c["gold_rank_per_list"].values() for k, v in g.items()}, "| legacy native gold:", p["legacy"]["native_read_gold"], "| m9:", p["m9"]["native_read_gold"], "| fidelity:", c["legacy_reproduces_m6_native_read"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
