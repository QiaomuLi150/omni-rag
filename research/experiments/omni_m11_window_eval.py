"""M11 A: centred-excerpt vs production-style overlapping-window CLAP retrieval, ASSET-level, over the same 661 recordings, the same cached caption embeddings and the same checkpoint.  OFFLINE: the plan and the evaluation
code are complete and tested; the one step that needs inference (embedding the windows) is gated and has NOT been run.

    python -m research.experiments.omni_m11_window_eval plan               # CPU: availability of existing window embeddings, the exact window list/count, the missing item budget, expected resources, the frozen design
    python -m research.experiments.omni_m11_window_eval run --authorized-by NAME --plan-sha HASH --confirm-ceilings     # REAL CLAP (CPU) on the missing windows only; refuses without all three and without a window-item ceiling
    python -m research.experiments.omni_m11_window_eval evaluate           # CPU: both configurations from the cached vectors (centred: M10 vectors; windows: the window vectors once embedded)

Production behaviour matched: windows of 10 s with 2 s overlap (step 8 s) from t = 0; a final window shorter than 0.5 s is dropped (``AVIngestor._windows``, verified equal by test); each window is decoded as the ingester decodes it
(16 kHz mono, ``avsync.decode_audio``), cut at [t0, t1), resampled linearly to 48 kHz and embedded by ``laion/clap-htsat-unfused`` (ClapProcessor, padding, L2-normalised; shorter final windows are repeat-padded by the
processor).  Ranking: the production audio channel ranks windows by cosine and groups them by asset (best window represents the asset; at most ``per_asset`` windows kept); for a single list this is asset score = max window cosine,
so that is the aggregation here.  The winning window and its [t0, t1) are kept for every query.  Ties: lower file name first.  Nothing is claimed to improve: the comparison is run and reported either way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.experiments.omni_m10_caption_run import (AUDIO_BATCH, ItemLedger, RealClap, load_partition, pool_files, queries, sha_file)
from research.experiments.omni_m9_caption_retrieval import KS, metrics as cap_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m11"
M10 = ROOT / "docs" / "sdd" / "omni" / "m10" / "run"
WINDOW_S, OVERLAP_S, MIN_LAST_S = 10.0, 2.0, 0.5
SR_DECODE = 16_000


def windows_for(duration_s: float, window_s: float = WINDOW_S, overlap_s: float = OVERLAP_S) -> List[Tuple[float, float]]:
    """The production window list (``AVIngestor._windows`` for an audio-only asset), as (t0, t1)."""
    out: List[Tuple[float, float]] = []
    step = max(0.5, window_s - overlap_s)
    t = 0.0
    while t < duration_s - 1e-6:
        t1 = min(duration_s, t + window_s)
        if t1 - t >= MIN_LAST_S or not out:
            out.append((round(t, 3), round(t1, 3)))
        t += step
        if t1 >= duration_s:
            break
    return out


def duration_of(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def window_table(names: Sequence[str], audio_dir: Path) -> List[Dict[str, Any]]:
    rows = []
    for n in names:
        d = round(duration_of(audio_dir / n), 3)                            # the ingester stores asset.duration_s rounded to 3 decimals
        for k, (a, b) in enumerate(windows_for(d)):
            rows.append({"file": n, "k": k, "t0": a, "t1": b})
    return rows


# ---- availability of window embeddings that already exist -------------------------------------------------------------------------------------------------------------------------------
def availability(names: Sequence[str]) -> Dict[str, Any]:
    pool = set(names)
    base = ROOT / "docs" / "sdd" / "omni"
    stores = []
    for d in sorted(set(base.glob("**/catalogue"))):
        a = json.loads((d / "assets.json").read_text())["assets"]
        found = {Path(x["path"]).name: x for x in a if Path(x["path"]).name in pool and x.get("kind") == "audio"}
        segs = [json.loads(l) for l in (d / "segments.jsonl").read_text().splitlines() if l.strip()]
        ids = {x["asset_id"]: Path(x["path"]).name for x in a}
        n = sum(1 for s in segs if ids.get(s.get("asset_id")) in found)
        stores.append({"store": str(d.parent.relative_to(base)), "recordings_in_pool": sorted(found), "n_recordings_in_pool": len(found), "windows": n})
    union = sorted({f for s in stores for f in s["recordings_in_pool"]})
    return {"stores": stores, "distinct_pool_recordings_with_any_production_windows": len(union), "of": len(names),
            "p29a_collection": "p29a_native_audio_v1 on the SHARED Qdrant: 1,174 points = ONE vector per recording (not windows); not read, not modified",
            "m10_centred_vectors": "docs/sdd/omni/m10/run/audio_vectors.npz: one centred-10-s vector per recording (661), cached",
            "m10_caption_vectors": "docs/sdd/omni/m10/run/text_vectors_{prototype,unseen}.npz: 3,305 caption vectors, cached (reusable: the text tower does not depend on the audio configuration)",
            "reusable_for_this_comparison": "the 3,305 caption vectors and the 661 centred vectors; the window vectors of the existing small stores cover too few recordings to evaluate (see distinct_pool_recordings_with_any_production_windows) and would mix runs, so the plan embeds every window afresh with one fixed procedure"}


def plan() -> Dict[str, Any]:
    from research.experiments import omni_m5a_accept as A

    names = pool_files(load_partition())
    table = window_table(names, Path(A.CLOTHO))
    per = {}
    for r in table:
        per[r["file"]] = per.get(r["file"], 0) + 1
    av = availability(names)
    reuse_windows = sum(s["windows"] for s in av["stores"] if s["store"].startswith("m9/v1_real"))
    n = len(table)
    h = hashlib.sha256(json.dumps([[r["file"], r["t0"], r["t1"]] for r in table]).encode()).hexdigest()
    return {"pool_recordings": len(names), "windows_total": n, "windows_per_recording": {str(k): sum(1 for v in per.values() if v == k) for k in sorted(set(per.values()))}, "window_list_sha256": h,
            "availability": av, "missing_clap_audio_items": n, "missing_clap_text_items": 0, "missing_total_items": n,
            "possible_reuse_of_existing_window_vectors": {"v1_index_windows_of_pool_recordings": reuse_windows, "not_used_because": "one fixed procedure for every window; the saving is under 3 % of the budget"},
            "expected_resources": {"clap_audio_ms_per_window_cpu (M10 measured, 10-s input)": 633, "estimated_clap_seconds": round(n * 0.633, 0), "estimated_minutes": round(n * 0.633 / 60, 1), "decode_resample_ms_per_window": 45, "gpu": "none (CPU, as M10)",
                                 "disk": "2013 x 512 float32 = %.1f MB of vectors" % (n * 512 * 4 / 1e6), "memory": "windows decoded one recording at a time"},
            "ceilings_proposed": {"clap_audio_items": n, "clap_text_items": 0, "qwen": 0, "minicpmo": 0, "embedding_service": 0, "reranker": 0, "shared_qdrant": 0},
            "design": {"configurations": {"centred": "M10 vectors (one centred 10-s excerpt per recording)", "windows": "production windows, all of them, max over windows per asset"},
                       "queries": "the same 3,305 source-linked captions, cached caption vectors, prototype partition for functional verification first, reserved partition once",
                       "metrics": "R@1/5/10/20/50, MRR, nDCG@10, asset level (caption counts with Wilson intervals; per-recording macro; any-caption), winning window [t0, t1) kept, query latency, indexed-window count",
                       "status": "DEVELOPMENT evaluation: all 661 recordings were seen by P29A and the reserved 224 were run once in M10; this comparison is engineering diagnosis, not held-out generalisation"}}


# ---- evaluation (pure numpy) -------------------------------------------------------------------------------------------------------------------------------------------------------------------
def asset_ranking(qv: np.ndarray, wv: np.ndarray, win_asset: np.ndarray, names: Sequence[str]) -> Dict[str, Any]:
    """Asset-level ranking from window vectors.  ``win_asset[i]`` = index into ``names`` of window i.  Returns per-query best score per asset, the winning window index per asset and the rank order (ties: file name)."""
    sims = qv @ wv.T                                       # (queries, windows)
    n_a = len(names)
    best = np.full((len(qv), n_a), -np.inf, np.float32)
    arg = np.zeros((len(qv), n_a), np.int64)
    for i in range(wv.shape[0]):
        a = win_asset[i]
        better = sims[:, i] > best[:, a]
        best[:, a] = np.where(better, sims[:, i], best[:, a])
        arg[:, a] = np.where(better, i, arg[:, a])
    return {"scores": best, "winning_window": arg}


def evaluate_windows(q: List[Dict[str, Any]], qv: np.ndarray, wv: np.ndarray, win_rows: List[Dict[str, Any]], names: Sequence[str]) -> List[Dict[str, Any]]:
    idx = {n: i for i, n in enumerate(names)}
    win_asset = np.array([idx[r["file"]] for r in win_rows])
    t0 = time.perf_counter()
    res = asset_ranking(qv, wv, win_asset, names)
    out = []
    for j, qq in enumerate(q):
        s = res["scores"][j]
        g = idx[qq["file"]]
        rank = 1 + int(np.sum(s > s[g])) + sum(1 for i in np.flatnonzero(s == s[g]) if names[i] < names[g])
        order = sorted(range(len(names)), key=lambda i: (-float(s[i]), names[i]))[:5]
        w = win_rows[int(res["winning_window"][j][g])]
        out.append({"query_id": qq["query_id"], "file": qq["file"], "rank": rank, "gold_score": round(float(s[g]), 4), "gold_winning_window": [w["t0"], w["t1"]],
                    "top5": [(names[i], round(float(s[i]), 4), list(win_rows[int(res["winning_window"][j][i])][k] for k in ("t0", "t1"))) for i in order]})
    out_t = time.perf_counter() - t0
    for r in out:
        r["_batch_ranking_s_per_query"] = round(out_t / len(q), 6)
    return out


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from research.experiments.omni_m10_caption_run import macro

    return {"caption_level": cap_metrics([r["rank"] for r in rows]), "macro": macro(rows)}


def run(out_dir: Path, clap: Any, ledger: ItemLedger, real: bool) -> Dict[str, Any]:
    """Embed every window once (cached), then nothing else.  Ceiling: the planned window count."""
    from research.experiments import omni_m5a_accept as A
    from src.gateway.native_audio import _resample_waveform
    from src.lectures import avsync

    names = pool_files(load_partition())
    table = window_table(names, Path(A.CLOTHO))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "window_vectors.npz"
    if cache.exists():
        return {"cached": True, "windows": len(table)}
    vecs: List[np.ndarray] = []
    t_dec = t_emb = 0.0
    buf: List[np.ndarray] = []

    def flush() -> None:
        nonlocal t_emb
        if buf:
            ledger.spend("clap_audio_items", len(buf))
            t = time.perf_counter()
            vecs.append(clap.audio(list(buf)))
            t_emb += time.perf_counter() - t
            buf.clear()

    cur, x = None, None
    for r in table:
        if r["file"] != cur:
            t = time.perf_counter()
            x = np.asarray(avsync.decode_audio(Path(A.CLOTHO) / r["file"]), np.float32)
            t_dec += time.perf_counter() - t
            cur = r["file"]
        chunk = x[int(r["t0"] * avsync.SR):int(r["t1"] * avsync.SR)]
        buf.append(_resample_waveform(chunk, avsync.SR, 48_000))
        if len(buf) >= AUDIO_BATCH:
            flush()
    flush()
    wv = np.concatenate(vecs)
    np.savez(cache, v=wv, files=np.array([r["file"] for r in table]), t0=np.array([r["t0"] for r in table]), t1=np.array([r["t1"] for r in table]))
    rec = {"windows": len(table), "ledger": dict(ledger.counts), "decode_s": round(t_dec, 1), "clap_audio_s": round(t_emb, 1), "clap_audio_ms_per_window": round(1000 * t_emb / len(table), 1), "real": real}
    (out_dir / "window_embedding_run.json").write_text(json.dumps(rec, indent=1))
    return rec


def _k(rows: List[Dict[str, Any]], k: int) -> float:
    return round(100 * sum(1 for r in rows if r["rank"] <= k) / len(rows), 2) if rows else 0.0


def _mrr(rows: List[Dict[str, Any]]) -> float:
    return round(sum(1 / r["rank"] for r in rows) / len(rows), 4) if rows else 0.0


def _ndcg(rows: List[Dict[str, Any]]) -> float:
    return round(sum(1 / math.log2(r["rank"] + 1) for r in rows if r["rank"] <= 10) / len(rows), 4) if rows else 0.0


def head_to_head(cen: List[Dict[str, Any]], win: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Absolute point changes (windows minus centred) and improved / unchanged / worsened counts at the caption level (rank) and the recording level (mean rank of its captions)."""
    d = {f"recall@{k}_points": round(_k(win, k) - _k(cen, k), 2) for k in KS}
    d["mrr_change"], d["ndcg@10_change"] = round(_mrr(win) - _mrr(cen), 4), round(_ndcg(win) - _ndcg(cen), 4)
    d["captions"] = {"improved": sum(1 for a, b in zip(cen, win) if b["rank"] < a["rank"]), "unchanged": sum(1 for a, b in zip(cen, win) if b["rank"] == a["rank"]), "worsened": sum(1 for a, b in zip(cen, win) if b["rank"] > a["rank"])}
    byc: Dict[str, List[int]] = {}
    byw: Dict[str, List[int]] = {}
    for a, b in zip(cen, win):
        byc.setdefault(a["file"], []).append(a["rank"])
        byw.setdefault(a["file"], []).append(b["rank"])
    mc = {f: sum(v) / len(v) for f, v in byc.items()}
    mw = {f: sum(v) / len(v) for f, v in byw.items()}
    d["recordings_by_mean_rank"] = {"improved": sum(1 for f in mc if mw[f] < mc[f]), "unchanged": sum(1 for f in mc if mw[f] == mc[f]), "worsened": sum(1 for f in mc if mw[f] > mc[f]), "recordings": len(mc)}
    d["median_rank"] = {"centred": sorted(r["rank"] for r in cen)[len(cen) // 2], "windows": sorted(r["rank"] for r in win)[len(win) // 2]}
    return d


def by_window_count(cen: List[Dict[str, Any]], win: List[Dict[str, Any]], nwin: Dict[str, int]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for n in (2, 3, 4):
        c = [r for r in cen if nwin[r["file"]] == n]
        w = [r for r, a in zip(win, cen) if nwin[a["file"]] == n]
        if not c:
            continue
        out[str(n)] = {"recordings": len({r["file"] for r in c}), "captions": len(c), "centred": {"R@1": _k(c, 1), "R@10": _k(c, 10), "mrr": _mrr(c), "mean_rank": round(sum(r["rank"] for r in c) / len(c), 1)},
                       "windows": {"R@1": _k(w, 1), "R@10": _k(w, 10), "mrr": _mrr(w), "mean_rank": round(sum(r["rank"] for r in w) / len(w), 1)}, "change": head_to_head(c, w)}
    return out


def hubness(rows_c: List[Dict[str, Any]], rows_w: List[Dict[str, Any]], nwin: Dict[str, int], pool: Sequence[str]) -> Dict[str, Any]:
    """Does max-over-windows favour recordings with more windows as the top answer?  Share of queries whose rank-1 asset has n windows, against the pool share, for both configurations; and the same for WRONG rank-1 answers."""
    share = {n: round(sum(1 for f in pool if nwin[f] == n) / len(pool), 3) for n in (2, 3, 4)}

    def dist(rows: List[Dict[str, Any]], wrong_only: bool) -> Dict[str, float]:
        sel = [r for r in rows if (r["rank"] > 1 or not wrong_only)]
        return {str(n): round(sum(1 for r in sel if nwin[r["top5"][0][0]] == n) / max(1, len(sel)), 3) for n in (2, 3, 4)}

    return {"pool_share": {str(k): v for k, v in share.items()}, "top1_share_centred": dist(rows_c, False), "top1_share_windows": dist(rows_w, False), "wrong_top1_share_centred": dist(rows_c, True), "wrong_top1_share_windows": dist(rows_w, True)}


def evaluate_all(out_dir: Path = OUT / "run") -> Dict[str, Any]:
    from research.experiments import omni_m5a_accept as A
    from research.experiments.omni_m10_caption_run import evaluate

    names = pool_files(load_partition())
    table = window_table(names, Path(A.CLOTHO))
    z = np.load(out_dir / "window_vectors.npz", allow_pickle=False)
    wv = z["v"]
    cv = np.load(M10 / "audio_vectors.npz", allow_pickle=False)["v"]
    nwin: Dict[str, int] = {}
    for r in table:
        nwin[r["file"]] = nwin.get(r["file"], 0) + 1
    assert wv.shape[0] == len(table) == 2013 and [t["file"] for t in table] == [str(f) for f in z["files"]]
    res: Dict[str, Any] = {"schema": "omni.m11_window_eval/v2", "indexed_windows": int(wv.shape[0]), "indexed_assets": len(names), "status": "development evaluation (P29A-exposed recordings); aggregation = max window; nothing tuned"}
    allc: List[Dict[str, Any]] = []
    allw: List[Dict[str, Any]] = []
    lat: Dict[str, Any] = {}
    for part in ("prototype", "unseen"):
        q = queries(load_partition(), part)
        qv = np.load(M10 / f"text_vectors_{part}.npz", allow_pickle=False)["v"]
        t = time.perf_counter()
        cen = evaluate(q, qv, cv, names)
        t_c = time.perf_counter() - t
        t = time.perf_counter()
        win = evaluate_windows(q, qv, wv, table, names)
        t_w = time.perf_counter() - t
        lat[part] = {"ranking_ms_per_query_centred": round(1000 * t_c / len(q), 3), "ranking_ms_per_query_windows": round(1000 * t_w / len(q), 3)}
        res[part] = {"centred": summarise(cen), "windows": summarise(win), "head_to_head": head_to_head(cen, win), "by_window_count": by_window_count(cen, win, nwin), "hubness": hubness(cen, win, nwin, names),
                     "paired": paired(cen, win), "rows_windows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in win]}
        allc += cen
        allw += win
    res["all_captions"] = {"centred": summarise(allc), "windows": summarise(allw), "head_to_head": head_to_head(allc, allw), "by_window_count": by_window_count(allc, allw, nwin), "hubness": hubness(allc, allw, nwin, names)}
    run_rec = json.loads((out_dir / "window_embedding_run.json").read_text())
    res["costs"] = {"indexed_vectors": {"centred": len(names), "windows": int(wv.shape[0]), "ratio": round(wv.shape[0] / len(names), 2)}, "vector_bytes": {"centred": int(cv.nbytes), "windows": int(wv.nbytes)},
                    "embedding": {"centred_ms_per_item (M10)": 632.5, "windows_ms_per_window": run_rec["clap_audio_ms_per_window"], "windows_decode_s_total": run_rec["decode_s"], "windows_clap_s_total": run_rec["clap_audio_s"], "windows_ledger": run_rec["ledger"],
                                  "total_index_build_s_centred_est": round(661 * 0.6325, 0), "total_index_build_s_windows": round(run_rec["clap_audio_s"] + run_rec["decode_s"], 0)},
                    "ranking_latency_numpy_brute_force": lat, "production_store_bytes_per_point": production_store_bytes_per_point()}
    return res


def production_store_bytes_per_point() -> Dict[str, Any]:
    """Measured on the existing local Qdrant store of the M9 V1 index (255 window points, 512-d audio + 2048-d dense vectors, payloads): bytes of its sqlite file per point; scaled, not measured for the new index."""
    f = ROOT / "docs/sdd/omni/m9/v1_real/audio/qdrant/collection/av_m6_audio_v1/storage.sqlite"
    if not f.exists():
        return {"note": "no reference store present"}
    b = f.stat().st_size
    return {"reference_store_bytes": b, "reference_points": 255, "bytes_per_point": round(b / 255), "scaled_to_661_points_mb": round(661 * b / 255 / 1e6, 1), "scaled_to_2013_points_mb": round(2013 * b / 255 / 1e6, 1),
            "note": "includes the dense 2048-d vector and payload of the AV index; an audio-only 512-d index is smaller"}


def paired(a: List[Dict[str, Any]], b: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Per query: windows better / equal / worse than centred at the rank level and at rank 1 and rank 10."""
    out: Dict[str, Any] = {"queries": len(a)}
    for k in (1, 10):
        out[f"recall@{k}"] = {"only_windows": sum(1 for x, y in zip(a, b) if y["rank"] <= k < x["rank"]), "only_centred": sum(1 for x, y in zip(a, b) if x["rank"] <= k < y["rank"]), "both": sum(1 for x, y in zip(a, b) if x["rank"] <= k and y["rank"] <= k)}
    out["rank_better"], out["rank_worse"], out["rank_equal"] = (sum(1 for x, y in zip(a, b) if y["rank"] < x["rank"]), sum(1 for x, y in zip(a, b) if y["rank"] > x["rank"]), sum(1 for x, y in zip(a, b) if y["rank"] == x["rank"]))
    return out


def frozen_config() -> Dict[str, Any]:
    """Everything the window run must not change: the window list, the M10 frozen CLAP configuration, the aggregation, the device and batching, and the code that runs it."""
    p = json.loads((OUT / "window_plan.json").read_text())
    return {"schema": "omni.m11_frozen_window_config/v1", "window_list_sha256": p["window_list_sha256"], "windows": p["windows_total"], "pool_recordings": p["pool_recordings"],
            "m10_frozen_config_sha256": (ROOT / "docs/sdd/omni/m10/FROZEN_CONFIG.sha256").read_text().strip(), "aggregation": "max cosine over an asset's windows; winning window kept; ties by file name",
            "device": "cpu", "audio_batch": AUDIO_BATCH, "window_s": WINDOW_S, "overlap_s": OVERLAP_S, "ceilings": {"clap_audio_items": p["windows_total"], "clap_text_items": 0, "qwen": 0, "minicpmo": 0, "embedding_service": 0, "reranker": 0, "shared_qdrant": 0, "gpu": 0},
            "code_sha256": {"omni_m11_window_eval.py": sha_file(ROOT / "bench" / "omni_m11_window_eval.py"), "omni_m10_caption_run.py": sha_file(ROOT / "bench" / "omni_m10_caption_run.py")}}


def fcfg_sha(c: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


def preflight() -> Dict[str, Any]:
    """CPU only.  Verifies the sources, the window list, the cached vectors and that the environment equals the one that produced them."""
    from research.experiments import omni_m10_caption_run as R10
    from research.experiments import omni_m5a_accept as A
    from research.experiments import omni_m6_manifest as MF

    names = pool_files(load_partition())
    plan_now = plan()
    recorded = json.loads((OUT / "window_plan.json").read_text())
    pf10 = json.loads((ROOT / "docs/sdd/omni/m10/preflight.json").read_text())
    sha_ok = {r["file"]: r["sha256"] for r in pf10["recordings"]}
    R = MF.clotho_rights()
    bad = []
    for n in names:
        p = Path(A.CLOTHO) / n
        ok, why = MF.clotho_ok(n, str(p), R)
        if not ok or MF.sha_file(p) != sha_ok.get(n):
            bad.append({"file": n, "why": why if not ok else "sha256 differs from the M10 preflight"})
    cen = np.load(M10 / "audio_vectors.npz", allow_pickle=False)
    txt = {p: np.load(M10 / f"text_vectors_{p}.npz", allow_pickle=False)["v"] for p in ("prototype", "unseen")}
    cur = R10.config()
    frozen10 = (ROOT / "docs/sdd/omni/m10/FROZEN_CONFIG.sha256").read_text().strip()
    res10 = {p: json.loads((M10 / f"{p}_results.json").read_text()) for p in ("prototype", "unseen")}
    checks = {"window_list_hash_equals_the_frozen_manifest": plan_now["window_list_sha256"] == recorded["window_list_sha256"], "windows_total_2013": plan_now["windows_total"] == 2013,
              "recordings_present_cleared_and_hash_equal": not bad, "centred_vectors_cover_the_pool_in_order": list(cen["names"]) == names and cen["v"].shape == (661, 512),
              "centred_and_caption_vectors_unit_norm": bool(np.allclose(np.linalg.norm(cen["v"], axis=1), 1.0, atol=1e-4) and all(np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4) for v in txt.values())),
              "caption_vector_counts": {p: v.shape for p, v in txt.items()} == {"prototype": (2185, 512), "unseen": (1120, 512)},
              "m10_runs_used_the_frozen_config": all(r["config_sha256"] == frozen10 for r in res10.values()),
              "environment_equals_the_m10_frozen_configuration (checkpoint weights, versions, audio/text settings, code)": R10.config_sha(cur) == frozen10}
    return {"schema": "omni.m11_window_preflight/v1", "checks": checks, "all_ok": all(checks.values()), "source_problems": bad, "window_list_sha256": plan_now["window_list_sha256"], "windows": plan_now["windows_total"],
            "compatibility": {"shared": "decode (avsync.decode_audio 16 kHz mono) -> linear resample to 48 kHz -> ClapProcessor(padding=True) -> L2; checkpoint laion/clap-htsat-unfused on CPU; text vectors do not depend on the audio configuration",
                              "different": "centred = one 10-s excerpt from the middle; windows = production cuts [t0, t1) of 10 s with 2 s overlap, the final one shorter (repeat-padded by the processor)"},
            "existing_window_indexes": "27 recordings in small stores: NOT mixed in; every window is embedded afresh by one procedure"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    r = sub.add_parser("run")
    r.add_argument("--authorized-by", required=True)
    r.add_argument("--plan-sha", required=True)
    r.add_argument("--confirm-ceilings", action="store_true")
    r.add_argument("--out", default=str(OUT / "run"))
    sub.add_parser("evaluate")
    sub.add_parser("preflight")
    sub.add_parser("freeze")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "plan":
        p = plan()
        (OUT / "window_plan.json").write_text(json.dumps(p, indent=1))
        print(json.dumps({k: p[k] for k in ("pool_recordings", "windows_total", "windows_per_recording", "window_list_sha256", "missing_total_items", "expected_resources", "ceilings_proposed")}, indent=1))
        print(json.dumps({"existing_pool_recordings_with_windows": p["availability"]["distinct_pool_recordings_with_any_production_windows"]}))
        return 0
    if a.cmd == "preflight":
        pf = preflight()
        (OUT / "window_preflight.json").write_text(json.dumps(pf, indent=1, default=str))
        print(json.dumps({"all_ok": pf["all_ok"], "checks": pf["checks"], "source_problems": pf["source_problems"][:3]}, indent=1))
        return 0 if pf["all_ok"] else 2
    if a.cmd == "freeze":
        pf = json.loads((OUT / "window_preflight.json").read_text())
        if not pf["all_ok"]:
            print("refused: the preflight did not pass", file=sys.stderr)
            return 2
        c = frozen_config()
        (OUT / "frozen_window_config.json").write_text(json.dumps(c, indent=1, sort_keys=True))
        (OUT / "FROZEN_WINDOW_CONFIG.sha256").write_text(fcfg_sha(c) + "\n")
        print("frozen window configuration sha256:", fcfg_sha(c))
        return 0
    if a.cmd == "evaluate":
        res = evaluate_all()
        (OUT / "window_eval.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({k: res[k] for k in ("unseen", "prototype")}, indent=1, default=str)[:3000])
        return 0
    p = plan()
    if not a.confirm_ceilings or a.plan_sha != p["window_list_sha256"]:
        print("refused: --confirm-ceilings and the window-list hash printed by `plan` are required", file=sys.stderr)
        return 2
    if not (OUT / "frozen_window_config.json").exists() or fcfg_sha(frozen_config()) != (OUT / "FROZEN_WINDOW_CONFIG.sha256").read_text().strip():
        print("refused: run `preflight` and `freeze` first, and change nothing after the freeze", file=sys.stderr)
        return 2
    os.environ["MMR_CLAP_DEVICE"] = "cpu"
    ceil = {"clap_audio_items": p["windows_total"], "clap_text_items": 0, "clap_items_total": p["windows_total"]}
    ledger = ItemLedger(Path(a.out) / "ledger.json", ceil)
    res = run(Path(a.out), RealClap(), ledger, True)
    res["authorized_by"] = a.authorized_by
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
