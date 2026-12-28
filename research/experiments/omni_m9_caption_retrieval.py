"""M9 follow-up (OFFLINE PREPARATION ONLY): an authentic Clotho CAPTION-to-AUDIO retrieval evaluation.  Nothing here calls a model or a service; a run needs its own authorisation.

    python -m research.experiments.omni_m9_caption_retrieval prepare     # writes docs/sdd/omni/m9/caption_retrieval/partition.json (+sha) from local files: captions, audio, licences, exposure
    python -m research.experiments.omni_m9_caption_retrieval check       # recomputes and compares
    python -m research.experiments.omni_m9_caption_retrieval plan        # call counts of the two retrieval modes, per partition

Three distinct tasks (the owner's distinction, M9 V1 review):  A. caption-to-audio retrieval (this module)  B. Clotho-AQA with the benchmark recording supplied (V2a)  C. end-to-end retrieval + observation + answer.
The question of an AQA item is paired with ONE recording but does not identify it in a library; AQA retrieval figures are diagnostics of the original experiment, never "Clotho retrieval performance".

Queries are the real descriptive captions (five per recording, official Clotho v2 annotations).  Gold = the recording the caption describes (exactly one).  Two modes, reported separately:
  pure_acoustic      each recording is indexed ONLY by its CLAP audio vector; the query goes through the CLAP text tower; no title, keyword, file name or description reaches the index (neutral ids)
  caption_assisted   the dense text space is added with a recording's Freesound KEYWORDS as its text shadow (metadata, not the caption); file names are never indexed; keyword/caption lexical overlap is measured per recording
                     and the metrics are stratified by it, so retrieval that works only because a keyword repeats the caption is visible
Partitions (by recording, never by caption, so five captions of one recording cannot straddle):
  prototype   recordings of the official DEVELOPMENT split: free for offline prototyping of query handling
  unseen      recordings of the official EVALUATION split: sealed by hash now, never used to develop anything; exposed to nothing in this stack
  excluded    recordings that are gold of any M6 / M9 case (their AQA questions were seen) or have no cleared rights record or are missing
Metrics (with denominators and Wilson 95 % intervals): Recall@1/5/10/20/50, MRR, nDCG@10, and NATIVE GOLD-DELIVERY ELIGIBILITY at one native read (gold at rank 1) and at two (rank <= 2) - the figure that decides what the observer can read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from research.experiments import omni_m6_manifest as MF

ROOT = Path(__file__).resolve().parents[2]
RAG = ROOT.parent
CAPTIONS = {"development": RAG / "reports" / "P29A_test_evidence" / "source_annotations" / "clotho_captions_development.csv",
            "evaluation": RAG / "reports" / "P29A_test_evidence" / "source_annotations" / "clotho_captions_evaluation.csv"}
OUT = ROOT / "docs" / "sdd" / "omni" / "m9" / "caption_retrieval"
SEED = "M9-2026-11-04-caption-retrieval"
KS = (1, 5, 10, 20, 50)
STOP = set("a an the of and or in on at to is are was were be been it its this that with from by for as there their they them some while then up down out over into very".split())


def words(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2]


def stem(w: str) -> str:
    return w[:5]


def overlap(caption_words: Sequence[str], other: Sequence[str]) -> float:
    c = {stem(w) for w in caption_words}
    o = {stem(w) for w in other}
    return round(len(c & o) / len(c), 3) if c else 0.0


def load() -> Dict[str, Any]:
    R = MF.clotho_rights()
    from research.experiments import omni_m5a_accept as A

    audio_dir = Path(A.CLOTHO)
    local = set(os.listdir(audio_dir))
    exposed = set()
    for p in (ROOT / "docs/sdd/omni/m6/manifest.json", ROOT / "docs/sdd/omni/m9/validation_manifest.json"):
        for c in json.loads(p.read_text())["cases"]:
            g = c.get("gold") or {}
            for cid in list(g.get("corpus_ids") or []) + list(g.get("base_case_gold_corpus_ids") or []):
                exposed.add(cid.split(":", 1)[-1])
    rows: Dict[str, Dict[str, Any]] = {}
    for split, path in CAPTIONS.items():
        for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
            if r["file_name"] in local:
                rows[r["file_name"]] = {"file": r["file_name"], "official_split": split, "captions": [r[f"caption_{i}"] for i in range(1, 6) if r.get(f"caption_{i}", "").strip()]}
    out: List[Dict[str, Any]] = []
    for name, r in sorted(rows.items()):
        meta = R["meta"].get(name)
        ok, why = MF.clotho_ok(name, str(audio_dir / name), R) if meta else (False, "no per-file licence record")
        kw = (meta or {}).get("keywords", "").replace(";", " ")
        part = "excluded" if (name in exposed or not ok) else ("prototype" if r["official_split"] == "development" else "unseen")
        why_ex = None if part != "excluded" else ("gold of an M6/M9 case" if name in exposed else why)
        ov_kw = round(sum(overlap(words(c), words(kw)) for c in r["captions"]) / max(1, len(r["captions"])), 3) if kw else 0.0
        ov_fn = round(sum(overlap(words(c), words(re.sub(r"[_\-.]", " ", Path(name).stem))) for c in r["captions"]) / max(1, len(r["captions"])), 3)
        out.append({"file": name, "official_split": r["official_split"], "partition": part, "excluded_because": why_ex, "n_captions": len(r["captions"]), "sha256": MF.sha_file(audio_dir / name) if part != "excluded" or name in exposed else None,
                    "licence": (meta or {}).get("license"), "keyword_overlap_mean": ov_kw, "filename_overlap_mean": ov_fn, "order": hashlib.sha256(f"{SEED}:{name}".encode()).hexdigest()[:16]})
    return {"files": out, "local_audio_files": len(local)}


def build() -> Dict[str, Any]:
    d = load()
    files = d["files"]
    by_part: Dict[str, List[Dict[str, Any]]] = {}
    for f in files:
        by_part.setdefault(f["partition"], []).append(f)
    summary = {p: {"recordings": len(v), "captions": sum(x["n_captions"] for x in v)} for p, v in sorted(by_part.items())}
    unseen = sorted(by_part.get("unseen", []), key=lambda f: f["order"])
    proto = sorted(by_part.get("prototype", []), key=lambda f: f["order"])
    return {"schema": "omni.m9_caption_retrieval_partition/v1", "seed": SEED, "sealed_before_any_run": True, "local_audio_files": d["local_audio_files"], "summary": summary,
            "excluded_reasons": {r: sum(1 for f in by_part.get("excluded", []) if f["excluded_because"] == r) for r in sorted({f["excluded_because"] for f in by_part.get("excluded", [])}, key=str)},
            "pool": {"definition": "every recording that is present locally, cleared (per-file licence + both hash records), has official captions, and is not gold of an M6/M9 case: prototype + unseen", "size": len(proto) + len(unseen)},
            "unseen": {"role": "sealed validation; the evaluation split; do not look at results while developing", "recordings": [{k: f[k] for k in ("file", "sha256", "n_captions", "keyword_overlap_mean", "filename_overlap_mean", "licence")} for f in unseen]},
            "prototype": {"role": "offline prototyping of query handling; may be used freely", "recordings": [{k: f[k] for k in ("file", "n_captions", "keyword_overlap_mean", "filename_overlap_mean")} for f in proto]},
            "leakage_controls": {"pure_acoustic": "audio vector only; neutral ids; no keyword, file name, title or description indexed", "caption_assisted": "Freesound keywords as text shadow; file names never indexed; per-recording lexical overlap with the captions reported and metrics stratified (low <0.25, mid, high >=0.5)",
                                 "caption_queries": "the five official captions of a recording are five queries with the same single gold recording; they are never part of any index"},
            "prior_art": "P29A (2026-10-05) ran caption-to-audio retrieval over 1,174 recordings with the earlier stack: Hit@1 17.6 % / Hit@10 54.4 % / MRR 0.296 (development, n=2,840) and 12.7 % / 48.0 % / 0.238 (CERT, n=1,445). It is a baseline for orientation, not for this stack.",
            "excluded": [{k: f[k] for k in ("file", "excluded_because")} for f in by_part.get("excluded", [])]}


def canon(m: Dict[str, Any]) -> str:
    return json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write(m: Dict[str, Any]) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    t = canon(m)
    (OUT / "partition.json").write_text(t)
    h = hashlib.sha256(t.encode()).hexdigest()
    (OUT / "PARTITION.sha256").write_text(f"{h}  partition.json\n")
    return h


def check() -> Any:
    cur = (OUT / "PARTITION.sha256").read_text().split()[0]
    if hashlib.sha256((OUT / "partition.json").read_bytes()).hexdigest() != cur:
        return False, "partition.json changed after it was sealed"
    fresh = hashlib.sha256(canon(build()).encode()).hexdigest()
    return fresh == cur, "recomputed equals the sealed partition" if fresh == cur else "the sources or the rule changed"


# ---- metrics (pure CPU; used by the real run once authorised) -----------------------------------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - a) / d, 4), round((c + a) / d, 4)]


def metrics(ranks: Sequence[Optional[int]]) -> Dict[str, Any]:
    """``ranks``: the 1-based rank of the gold recording for each query (None = not retrieved in the returned list)."""
    n = len(ranks)
    out: Dict[str, Any] = {"queries": n}
    for k in KS:
        c = sum(1 for r in ranks if r is not None and r <= k)
        out[f"recall@{k}"] = {"count": c, "of": n, "rate": round(c / n, 4) if n else 0.0, "wilson95": wilson(c, n)}
    out["mrr"] = round(sum(1.0 / r for r in ranks if r) / n, 4) if n else 0.0
    out["ndcg@10"] = round(sum(1.0 / math.log2(r + 1) for r in ranks if r and r <= 10) / n, 4) if n else 0.0
    out["native_gold_delivery_eligible"] = {"one_native_read (gold at rank 1)": out["recall@1"]["count"], "two_native_reads (gold within rank 2)": sum(1 for r in ranks if r is not None and r <= 2), "of": n}
    return out


def plan(m: Dict[str, Any]) -> Dict[str, Any]:
    u, p = m["unseen"]["recordings"], m["prototype"]["recordings"]
    nq = lambda rs: sum(r["n_captions"] for r in rs)
    pool = len(u) + len(p)
    return {"pool_recordings": pool, "queries": {"unseen": nq(u), "prototype": nq(p)},
            "pure_acoustic": {"embedding_service_calls": 0, "local_clap_audio_embeddings": pool, "local_clap_text_embeddings": {"unseen": nq(u), "prototype": nq(p)}, "models_called": ["CLAP audio+text towers, local CPU/GPU"], "reader_or_observer": 0},
            "caption_assisted": {"embedding_service_calls": {"index (keywords text shadow, one per recording)": pool, "queries (one per caption)": {"unseen": nq(u), "prototype": nq(p)}}, "note": "the dense text space; Qwen3-VL-Embedding on :8001"},
            "authorisation_needed_for": ["any local CLAP computation on this pool (not an embedding-service call, but real model inference)", "any embedding-service call"],
            "suggested_first_run": "pure acoustic on the unseen partition only after query handling is frozen on the prototype partition; then caption-assisted; one pass, no tuning on the unseen results"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "check", "plan"])
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        m = build()
        print("sealed partition sha256:", write(m))
        print(json.dumps({"summary": m["summary"], "excluded_reasons": m["excluded_reasons"], "pool": m["pool"]}, indent=1))
        return 0
    if a.cmd == "check":
        ok, msg = check()
        print(("OK: " if ok else "DRIFT: ") + msg)
        return 0 if ok else 1
    print(json.dumps(plan(json.loads((OUT / "partition.json").read_text())), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
