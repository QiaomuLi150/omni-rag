"""M9 V1: retrieval-only validation of the audio candidate policy on the SEALED validation partition.  PREPARED AND REHEARSED ON THE CPU; a real run needs the owner's conditional authorisation (given: V1 ceilings below).

    python -m research.experiments.omni_m9_v1 plan                 # CPU rehearsal with counting stand-ins: the exact embedding count of the fixed corpus + query set, and the plan hash
    python -m research.experiments.omni_m9_v1 rehearse [--out DIR]
    python -m research.experiments.omni_m9_v1 run --authorized-by NAME --plan-sha HASH --confirm-ceilings [--out DIR]       # REAL embedding service (:8001) only; refuses without all three
    python -m research.experiments.omni_m9_v1 analyze --run DIR    # the tables, from the saved records (CPU)

What a run is.  One isolated audio corpus (the sealed pool: gold + distractor recordings, neutral titles) is ingested once; each distinct sealed query is embedded once (cached).  Every case is then sent through the
REAL runner (retrieval, fusion, the native-read choice, the observer's local clip preflight and cut) twice on the SAME stored vectors: the ``legacy`` profile (candidate-2 behaviour) and the ``m9`` profile.  The
observer's model transport and the final reader are STAND-INS that record which clip they were given and call nothing; so "read natively" below means "the recording the runner sent to the observer", at zero model cost.
Per case, per profile: was the gold recording retrieved (rank per list, fused position), selected, delivered as text only, read natively.  A leave-gold-out negative of each case (gold removed from the candidates, same
vectors) records which recording is read natively when the gold is absent.  Policy parameters are the profile's a-priori values and are NOT tuned here.
Ceilings: embedding 150; Qwen3.5, MiniCPM-o, reranker, shared Qdrant 0; concurrency 1; no automatic retries; the first violation stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from research.experiments import omni_m5a_smoke as S5
from research.experiments import omni_m6_eval as E6
from research.experiments import omni_m6_manifest as MF
from research.experiments.omni_m5a_smoke import CeilingExceeded, CompositeEmbedders, CountingProvider, Ledger
from research.experiments.omni_m9_validation import OUT as VAL_OUT, V1_EMBEDDING_CEILING
from src.omni.m9_profile import legacy_profile, profile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m9"
CEILINGS = {"embedding": V1_EMBEDDING_CEILING, "reranker": 0, "shared_qdrant": 0, "minicpmo": 0, "qwen": 0}
PROFILES = {"legacy": legacy_profile, "m9": profile}


def load_manifest() -> Dict[str, Any]:
    text = (VAL_OUT / "validation_manifest.json").read_bytes()
    if hashlib.sha256(text).hexdigest() != (VAL_OUT / "VALIDATION.sha256").read_text().split()[0]:
        raise SystemExit("refused: the sealed validation manifest changed")
    return json.loads(text)


def cases_of(m: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [c for c in m["cases"] if c["dataset"] == "Clotho"]


def plan_hash(m: Dict[str, Any]) -> str:
    body = {"manifest": hashlib.sha256((VAL_OUT / "validation_manifest.json").read_bytes()).hexdigest(), "ceilings": CEILINGS, "profiles": {k: f() for k, f in PROFILES.items()}, "cases": [c["id"] for c in cases_of(m)],
            "protocol": "ingest pool once; embed each distinct query once; per case run legacy and m9 through the real runner with stand-in observer transport and reader; leave-gold-out negative per case"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class StubAudio:
    """The observer's model transport: records that a clip was handed over and returns one fixed line; no model."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, prompt: str, b64: str) -> str:
        self.calls += 1
        return "- Heard: stand-in observation (no model was called)"


class StubReader:
    def __init__(self) -> None:
        self.calls = 0

    def read(self, prompt: str, media: Any = None) -> Dict[str, Any]:
        self.calls += 1
        return {"text": "stand-in answer", "model": "stand-in", "finish_reason": "stop", "prompt_tokens": 0, "completion_tokens": 0}


def runner_for(audio: Any, prof: Dict[str, Any], work: Path, stub: StubAudio, exclude: Optional[List[str]] = None) -> Any:
    from src.omni.av_channel import AVChannel
    from src.omni.av_observer import AVObserver
    from src.omni.multichannel import MultiChannelRunner, MultiConfig

    Path(work).mkdir(parents=True, exist_ok=True)
    real = AVChannel({audio.name: audio.corpus}, lambda: audio.principal, audio.emb, candidate_policy=prof["av_candidate_policy"], degenerate_space_range=prof["degenerate_space_range"])
    chan = E6.ExcludeAVChannel(real, exclude) if exclude else real
    obs = AVObserver({audio.name: audio.corpus}, lambda: audio.principal, av_transport=None, audio_transport=stub, workdir_base=work, real_endpoint=False, observation_mode=prof["observer_mode"])
    cfg = MultiConfig(native_slot_policy=prof["native_slot_policy"], guard_derived_figures=prof["guard_derived_figures"], guard_typed_attribution=prof["guard_typed_attribution"])
    return MultiChannelRunner({"av": chan}, None, StubReader(), cfg, av_observer=obs)


def asset_rank(lists: Dict[str, List[Dict[str, Any]]], asset: str) -> Dict[str, Optional[int]]:
    out: Dict[str, Optional[int]] = {}
    for key, hits in lists.items():
        seen: List[str] = []
        for h in hits:
            a = h["segment_id"].split("@")[0]
            if a not in seen:
                seen.append(a)
        out[key] = seen.index(asset) + 1 if asset in seen else None
    return out


def digest(res: Dict[str, Any], gold: List[str], work_calls: int) -> Dict[str, Any]:
    """Everything the tables need from one runner result."""
    av = (res.get("channels") or {}).get("av") or {}
    det = av.get("detail") or {}
    ents = {e["entry_id"]: e for e in res["manifest"]["entries"]}
    rows = []
    for eid, e in ents.items():
        if e["channel"] != "av" or e["origin"] != "original":
            continue
        asset = (e.get("locator") or {}).get("asset_id")
        mr = next((m for m in res.get("media_reading", []) if m["entry_id"] == eid), {})
        states = e.get("states") or []
        forms = [s.get("form") for s in states if s["state"] == "delivered"]
        reasons = [s.get("reason", "") for s in states if s["state"] in ("omitted", "delivered")]
        rows.append({"entry": eid, "asset": asset, "fused_rank": e.get("fused_rank"), "selected": any(s["state"] == "selected" for s in states), "delivered_forms": forms, "reading": mr.get("status"),
                     "native_slot_conflict": any("native_slot_conflict" in r for r in reasons), "gold": asset in gold})
    nat = [r for r in rows if r["reading"] == "read"]
    delivered = (res.get("delivered_to_final_reader") or [])
    return {"gold_assets": gold, "entries": rows, "native_read": [r["asset"] for r in nat], "native_read_gold": any(r["gold"] for r in nat), "delivered_ids": delivered,
            "delivered_assets": sorted({r["asset"] for r in rows if r["entry"] in delivered}), "gold_delivered_any": any(r["gold"] and (r["entry"] in delivered or r["delivered_forms"]) for r in rows),
            "gold_selected": any(r["gold"] and r["selected"] for r in rows), "native_slot": (res.get("trace_native_slot") or None),
            "candidate_policy": det.get("candidate_policy"), "degenerate": det.get("degenerate_spaces"), "space_lists": det.get("space_lists"), "outcome": res.get("outcome"), "observer_calls_seen": work_calls}


def execute(provider: Any, audio_embedders: Any, out_dir: Path, ledger: Ledger, real: bool) -> Dict[str, Any]:
    from src.omni.av_wiring import RealAVEmbedders  # noqa: F401  (documented: the real dense/audio embedders are built by the caller)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = load_manifest()
    corp = MF.load_corpus()
    cp = CountingProvider(provider, ledger)
    memo = E6.MemoProvider(cp)
    rec: Dict[str, Any] = {"schema": "omni.m9_v1/v1", "real": real, "plan_sha256": plan_hash(m), "validation_manifest_sha256": hashlib.sha256((VAL_OUT / "validation_manifest.json").read_bytes()).hexdigest(),
                           "ceilings": ledger.ceilings, "profiles": {k: f() for k, f in PROFILES.items()}, "cases": [], "stopped": None}
    audio = None
    try:
        t0 = time.perf_counter()
        from src.omni.av_wiring import RealAVEmbedders as RAE

        emb = CompositeEmbedders(RAE(memo), audio_embedders, ledger)
        audio = E6.build_audio(m["audio_pool"], corp, emb, out_dir / "audio", ledger, E6.RUN_CONFIG["scope_audio"])
        rec["build"] = {"assets": len(audio.cat.assets), "segments": len(audio.cat.segments), "ledger_after_ingestion": dict(ledger.counts), "seconds": round(time.perf_counter() - t0, 1)}
        stub = StubAudio()
        for c in cases_of(m):
            gold = [audio.asset_map[g] for g in c["gold"]["corpus_ids"]]
            row: Dict[str, Any] = {"case": c["id"], "question_type": c["question_type"], "query": c["query"], "gold_assets": gold, "profiles": {}, "negatives": {}}
            lists_seen = None
            for pname, f in PROFILES.items():
                prof = f()
                for variant, excl in (("positive", None), ("negative_leave_gold_out", gold)):
                    snap = dict(ledger.counts)
                    n0 = stub.calls
                    runner = runner_for(audio, prof, out_dir / "work", stub, excl)
                    res = runner.run(c["query"], [{"channel": "av", "corpus": audio.name}], f"m9v1-{c['id'][-12:]}-{pname}-{variant}", 120.0)
                    res["trace_native_slot"] = res.get("native_slot")
                    d = digest(res, [] if excl else gold, stub.calls - n0)
                    d["ledger_delta"] = {k: ledger.counts[k] - snap.get(k, 0) for k in ledger.counts if ledger.counts[k] != snap.get(k, 0)}
                    (row["profiles"] if variant == "positive" else row["negatives"])[pname] = d
                    if variant == "positive":
                        sl = d["space_lists"]
                        if lists_seen is None:
                            lists_seen = sl
                        row.setdefault("identical_candidate_lists_across_profiles", True)
                        row["identical_candidate_lists_across_profiles"] &= (sl == lists_seen)
                        row["gold_rank_per_list"] = {g: asset_rank(sl, g) for g in gold}
            rec["cases"].append(row)
    except CeilingExceeded as exc:
        rec["stopped"] = {"reason": "ceiling", "message": str(exc)}
    except Exception as exc:
        rec["stopped"] = {"reason": type(exc).__name__, "message": str(exc)[:500]}
    finally:
        rec["ledger"] = dict(ledger.counts)
        rec["within_ceilings"] = all(ledger.counts.get(k, 0) <= v for k, v in ledger.ceilings.items())
        rec["ledger_calls"] = ledger.calls
        rec["query_embedding_cache_hits"] = memo.hits
        rec["stand_in_observer_transport_calls"] = stub.calls if audio is not None else 0
        (out_dir / "v1_run.json").write_text(json.dumps(rec, indent=1, default=str))
        try:
            if audio is not None:
                audio.idx.client.close()
        except Exception:
            pass
    return rec


def rehearse(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    from bench import omni_av_fakes as F

    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="m9v1_rehearsal_"))
    ledger = Ledger({"embedding": 10 ** 6, "reranker": 0, "shared_qdrant": 0, "minicpmo": 0, "qwen": 0})
    return execute(S5._FakeProvider(), F.FakeEmbedders(audio_text=False), out, ledger, False)


def plan() -> Dict[str, Any]:
    m = load_manifest()
    reh = rehearse()
    emb = reh["ledger"].get("embedding", 0)
    return {"plan_sha256": plan_hash(m), "validation_manifest_sha256": reh["validation_manifest_sha256"], "cases": len(cases_of(m)), "ceilings": CEILINGS,
            "rehearsal_stopped": reh["stopped"], "rehearsal_embedding_requests_exact": emb, "ingestion_requests": reh["build"]["ledger_after_ingestion"].get("embedding"), "query_requests": emb - reh["build"]["ledger_after_ingestion"].get("embedding", 0),
            "recordings": reh["build"]["assets"], "segments": reh["build"]["segments"], "distinct_queries": len({c["query"] for c in cases_of(m)}), "query_cache_hits": reh["query_embedding_cache_hits"],
            "fits_ceiling": emb <= CEILINGS["embedding"], "margin": CEILINGS["embedding"] - emb, "other_services": {k: reh["ledger"].get(k, 0) for k in ("qwen", "minicpmo", "reranker", "shared_qdrant")},
            "stand_in_observer_transport_calls_in_rehearsal": reh["stand_in_observer_transport_calls"], "concurrency": 1, "automatic_retries": 0,
            "stop_rule": "the first ceiling violation or service error stops the run; records so far are kept; nothing is re-run, adjusted or tuned",
            "limitation": "an isolated pool of %d recordings: easier than the full corpus; hit rates are optimistic" % reh["build"]["assets"]}


def run_real(authorized_by: str, plan_sha: str, out_dir: Path) -> Dict[str, Any]:
    from src.gateway.vllm_provider import VLLMProvider
    from src.omni.av_wiring import RealAVEmbedders

    m = load_manifest()
    if plan_sha != plan_hash(m):
        raise SystemExit(f"refused: --plan-sha {plan_sha[:12]} is not the plan hash (`plan` prints {plan_hash(m)[:12]})")
    pl = plan()
    if not pl["fits_ceiling"] or pl["rehearsal_stopped"]:
        raise SystemExit(f"refused: the rehearsal does not fit the ceiling ({pl['rehearsal_embedding_requests_exact']} > {CEILINGS['embedding']}) or stopped ({pl['rehearsal_stopped']}); nothing was called")
    url = os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001")
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", url):
        raise SystemExit("refused: EMBEDDING_SERVICE_URL is not a loopback endpoint")
    os.environ.setdefault("MMR_CLAP_DEVICE", "cpu")
    ledger = Ledger(CEILINGS)
    provider = VLLMProvider(embedding_url=url, max_retries=0, resend_on_500=False)
    rec = execute(provider, RealAVEmbedders(provider), Path(out_dir), ledger, True)
    rec["authorized_by"] = authorized_by
    (Path(out_dir) / "v1_run.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


# ---- analysis -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def analyze(run: Path) -> Dict[str, Any]:
    rec = json.loads((Path(run) / "v1_run.json").read_text())
    rows = rec["cases"]
    n = len(rows)

    def cnt(pred) -> int:
        return sum(1 for r in rows if pred(r))

    def table(prof: str) -> Dict[str, int]:
        P = lambda r: r["profiles"][prof]
        return {"cases": n, "gold_in_top3_assets_of_any_list": cnt(lambda r: any(rk is not None and rk <= 3 for g in r["gold_rank_per_list"].values() for rk in g.values())),
                "gold_selected": cnt(lambda r: P(r)["gold_selected"]), "gold_delivered_any_form": cnt(lambda r: P(r)["gold_delivered_any"]), "gold_read_natively": cnt(lambda r: P(r)["native_read_gold"]),
                "gold_delivered_as_text_only": cnt(lambda r: P(r)["gold_delivered_any"] and not P(r)["native_read_gold"])}

    out: Dict[str, Any] = {"plan_sha256": rec["plan_sha256"], "cases": n, "stopped": rec["stopped"], "ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "identical_candidate_lists_in_all_cases": all(r.get("identical_candidate_lists_across_profiles") for r in rows),
                           "stand_in_observer_transport_calls_total": rec["stand_in_observer_transport_calls"], "legacy": table("legacy"), "m9": table("m9")}
    gained = [r["case"] for r in rows if r["profiles"]["m9"]["native_read_gold"] and not r["profiles"]["legacy"]["native_read_gold"]]
    lost = [r["case"] for r in rows if r["profiles"]["legacy"]["native_read_gold"] and not r["profiles"]["m9"]["native_read_gold"]]
    out["native_delivery_gained_by_m9"] = gained
    out["native_delivery_lost_by_m9"] = lost
    by: Dict[str, Dict[str, int]] = {}
    for r in rows:
        t = by.setdefault(r["question_type"], {"cases": 0, "legacy_native": 0, "m9_native": 0})
        t["cases"] += 1
        t["legacy_native"] += int(r["profiles"]["legacy"]["native_read_gold"])
        t["m9_native"] += int(r["profiles"]["m9"]["native_read_gold"])
    out["by_question_type"] = by
    neg_changed = [r["case"] for r in rows if r["negatives"]["legacy"]["native_read"] != r["negatives"]["m9"]["native_read"]]
    out["negatives"] = {"leave_gold_out_cases": n, "native_read_differs_between_profiles": len(neg_changed), "cases": neg_changed,
                        "mean_recordings_delivered_legacy": round(sum(len(r["negatives"]["legacy"]["delivered_assets"]) for r in rows) / max(1, n), 2),
                        "mean_recordings_delivered_m9": round(sum(len(r["negatives"]["m9"]["delivered_assets"]) for r in rows) / max(1, n), 2)}
    out["positives_distractors_delivered_mean"] = {p: round(sum(len([a for a in r["profiles"][p]["delivered_assets"] if a not in r["gold_assets"]]) for r in rows) / max(1, n), 2) for p in ("legacy", "m9")}
    out["note"] = "counts with denominators over the sealed validation cases; native reading = the recording the runner handed to a STAND-IN observer transport (no model); small isolated pool: optimistic; no significance claim"
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--plan-sha", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(OUT / "v1_real"))
    an = sub.add_parser("analyze")
    an.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
        return 0
    if a.cmd == "rehearse":
        res = rehearse(a.out)
        print(json.dumps({"stopped": res["stopped"], "ledger": res["ledger"], "cases": len(res["cases"])}, indent=1))
        return 0
    if a.cmd == "analyze":
        t = analyze(Path(a.run))
        (Path(a.run) / "v1_analysis.json").write_text(json.dumps(t, indent=1))
        print(json.dumps(t, indent=1))
        return 0
    if not a.confirm_ceilings:
        print("refused: --confirm-ceilings is required", file=sys.stderr)
        return 2
    run_real(a.authorized_by, a.plan_sha, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
