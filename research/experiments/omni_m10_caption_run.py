"""M10: ONE bounded PURE-ACOUSTIC Clotho caption-to-audio retrieval evaluation with CLAP.  Real inference only after `freeze` and with the owner's item ceilings.

    python -m research.experiments.omni_m10_caption_run preflight                         # CPU: verify the 661 recordings, captions, splits, rights, gold ids, checksums; audit exposure (P29A and Omni artifacts)
    python -m research.experiments.omni_m10_caption_run freeze                            # CPU: write the frozen configuration + its sha256 (pool, preprocessing, checkpoint, text encoding, ranking, metrics, query mapping)
    python -m research.experiments.omni_m10_caption_run run --partition prototype|unseen --authorized-by NAME --config-sha HASH --confirm-ceilings
    python -m research.experiments.omni_m10_caption_run report                            # CPU: tables, failure examples, interpretation inputs, from the saved results
    python -m research.experiments.omni_m10_caption_run rehearse                          # CPU: the whole path with a stand-in CLAP (no model), zero budget

Ceilings (items, not batches): CLAP audio 661, CLAP caption text 3,305, total 3,966; every other model/service 0.  The ledger is persisted: cached vectors are never recounted, a cached vector is never recomputed.
Design forced by the audio ceiling (one item per recording): ONE audio vector per recording, from a CENTRED 10-second excerpt (the CLAP input length; recordings of 10 s or less are used whole).  The production index embeds
10-second windows (2 s overlap) and max-pools over windows, so this evaluation is a LOWER-BOUND proxy for what the production windowed index can retrieve; the difference is not measured here.
Pure acoustic: candidate representations come from the audio only - no title, keyword, file name or description is ever read by the encoder; recording ids are used only to compute metrics.
Caption queries: the raw official caption text, no rewriting, no prefix (the query mapping: caption k of recording f -> gold f).  Every query is ranked against the SAME fixed pool (prototype + unseen = 661).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from research.experiments import omni_m6_manifest as MF
from research.experiments.omni_m9_caption_retrieval import CAPTIONS, KS, metrics as cap_metrics, wilson

ROOT = Path(__file__).resolve().parents[2]
M9 = ROOT / "docs" / "sdd" / "omni" / "m9" / "caption_retrieval"
OUT = ROOT / "docs" / "sdd" / "omni" / "m10"
CEILINGS = {"clap_audio_items": 661, "clap_text_items": 3305, "clap_items_total": 3966, "qwen": 0, "minicpmo": 0, "embedding_service": 0, "reranker": 0, "shared_qdrant": 0}
EXCERPT_S = 10.0
TEXT_BATCH, AUDIO_BATCH = 32, 8
DEVICE = "cpu"


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_partition() -> Dict[str, Any]:
    raw = (M9 / "partition.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != (M9 / "PARTITION.sha256").read_text().split()[0]:
        raise SystemExit("refused: the sealed caption partition changed")
    return json.loads(raw)


def pool_files(m: Dict[str, Any]) -> List[str]:
    """The fixed 661-recording pool in a fixed order: prototype then unseen, each sorted by name."""
    return sorted(r["file"] for r in m["prototype"]["recordings"]) + sorted(r["file"] for r in m["unseen"]["recordings"])


def captions_of(files: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    want = set(files)
    for split, path in CAPTIONS.items():
        for i, r in enumerate(csv.DictReader(open(path, encoding="utf-8", errors="replace")), 2):
            if r["file_name"] in want:
                out[r["file_name"]] = {"split": split, "csv": str(path.relative_to(ROOT.parent)), "csv_line": i, "captions": [(k, r[k]) for k in (f"caption_{j}" for j in range(1, 6)) if r.get(k, "").strip()]}
    return out


def queries(m: Dict[str, Any], partition: str) -> List[Dict[str, Any]]:
    files = sorted(r["file"] for r in m[partition]["recordings"])
    caps = captions_of(files)
    qs = []
    for f in files:
        for key, text in caps[f]["captions"]:
            qs.append({"query_id": hashlib.sha1(f"{f}:{key}".encode()).hexdigest()[:16], "file": f, "caption_key": key, "text": text})
    return qs


# ---- preflight ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def preflight() -> Dict[str, Any]:
    from research.experiments import omni_m5a_accept as A

    m = load_partition()
    files = pool_files(m)
    R = MF.clotho_rights()
    audio_dir = Path(A.CLOTHO)
    caps = captions_of(files)
    prob: List[Dict[str, Any]] = []
    rows = []
    for f in files:
        part = "unseen" if f in {r["file"] for r in m["unseen"]["recordings"]} else "prototype"
        p = audio_dir / f
        ok, why = MF.clotho_ok(f, str(p), R) if p.is_file() else (False, "file missing")
        c = caps.get(f)
        n = len(c["captions"]) if c else 0
        want_split = "evaluation" if part == "unseen" else "development"
        issues = []
        if not ok:
            issues.append(f"rights/hash: {why}")
        if n != 5:
            issues.append(f"{n} captions")
        if c and c["split"] != want_split:
            issues.append(f"official split {c['split']} != partition {part}")
        if issues:
            prob.append({"file": f, "issues": issues})
        rows.append({"file": f, "partition": part, "sha256": MF.sha_file(p) if p.is_file() else None, "licence": R["meta"].get(f, {}).get("license"), "captions": n, "official_split": c["split"] if c else None, "csv_line": c["csv_line"] if c else None})
    sealed = {r["file"]: r["sha256"] for r in m["unseen"]["recordings"]}
    sha_mismatch = [r["file"] for r in rows if r["file"] in sealed and sealed[r["file"]] != r["sha256"]]
    # exposure audit -------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    p29 = ROOT.parent / "reports" / "P29A_test_evidence" / "query_manifests" / "clotho_text_queries.jsonl"
    p29_files: Dict[str, set] = {}
    for line in p29.read_text().splitlines():
        if line.strip():
            q = json.loads(line)
            fn = q["source_annotation_id"].split("/", 2)[2].rsplit("/", 1)[0]
            p29_files.setdefault(q["split"], set()).add(fn)
    omni_docs = ROOT / "docs" / "sdd"
    mentioned: Dict[str, List[str]] = {}
    pool = set(files)
    for p in omni_docs.rglob("*"):
        if not p.is_file() or p.suffix not in (".json", ".jsonl", ".md", ".txt") or "/omni/m9/caption_retrieval/" in str(p) or "/omni/m10/" in str(p) or p.stat().st_size > 30 << 20:
            continue
        try:
            t = p.read_text(errors="ignore")
        except OSError:
            continue
        for f in pool:
            if f in t:
                mentioned.setdefault(f, []).append(str(p.relative_to(ROOT)))
    unseen = {r["file"] for r in m["unseen"]["recordings"]}
    proto = {r["file"] for r in m["prototype"]["recordings"]}
    exposure = {"p29a_splits_and_recording_counts": {k: len(v) for k, v in sorted(p29_files.items())},
                "unseen_recordings_in_p29a": sorted(unseen & set().union(*p29_files.values()))[:3] + ["..."], "unseen_in_p29a_count": len(unseen & set().union(*p29_files.values())),
                "prototype_in_p29a_count": len(proto & set().union(*p29_files.values())),
                "p29a_what": "P29A (2026-10-05, an earlier stack, a blind runner with gold unloaded) used the same official captions as text queries over a 1,174-recording pool and recorded per-query results; the recordings and captions of both partitions were therefore evaluated before by another system",
                "unseen_in_omni_artifacts": {f: v[:3] for f, v in mentioned.items() if f in unseen}, "prototype_in_omni_artifacts_count": sum(1 for f in mentioned if f in proto),
                "omni_artifact_note": "mentions in docs/sdd are as pool distractors / candidates (M5-M9), never as AQA gold (those recordings are excluded from the pool)",
                "qualification": "the unseen partition is unseen by THIS stack's development (no query handling, parameter or prompt was developed on it) but is not a never-evaluated set: P29A evaluated it with a different stack; claims are limited accordingly"}
    return {"schema": "omni.m10_preflight/v1", "pool_size": len(files), "partitions": {"prototype": len(proto), "unseen": len(unseen)}, "queries": {"prototype": sum(r["captions"] for r in rows if r["partition"] == "prototype"), "unseen": sum(r["captions"] for r in rows if r["partition"] == "unseen")},
            "all_cleared_with_hash_equal_to_both_records": not any("rights/hash" in i for pr in prob for i in pr["issues"]), "problems": prob, "unseen_sha256_equals_sealed_partition": not sha_mismatch, "sealed_sha_mismatch": sha_mismatch,
            "gold_ids": "recording file name (exactly one gold per caption)", "exposure": exposure, "recordings": rows}


# ---- frozen configuration ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def config() -> Dict[str, Any]:
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    from src.omni import av_wiring as W

    d = Path(snapshot_download(W.AUDIO_MODEL, local_files_only=True))
    m = load_partition()
    files = pool_files(m)
    return {"schema": "omni.m10_frozen_config/v1", "pool": {"n": len(files), "order_sha256": hashlib.sha256("\n".join(files).encode()).hexdigest(), "partition_sha256": (M9 / "PARTITION.sha256").read_text().split()[0]},
            "checkpoint": {"id": W.AUDIO_MODEL, "snapshot": d.name, "pytorch_model_bin_sha256": sha_file(d / "pytorch_model.bin"), "config_json_sha256": sha_file(d / "config.json"), "preprocessor_config_sha256": sha_file(d / "preprocessor_config.json")},
            "versions": {"transformers": transformers.__version__, "torch": torch.__version__.split("+")[0], "numpy": np.__version__}, "device": DEVICE,
            "audio": {"decode": "src.lectures.avsync.decode_audio (16 kHz mono, as the production ingester)", "excerpt": f"centred {EXCERPT_S:.0f} s (or the whole recording if shorter); one vector per recording", "resample": "src.gateway.native_audio._resample_waveform 16 kHz -> 48 kHz (linear)",
                      "processor": "ClapProcessor(audio=[...], sampling_rate=48000, padding=True) - no truncation occurs at exactly 10 s", "normalisation": "L2", "batch": AUDIO_BATCH},
            "text": {"query": "the raw official caption, unchanged", "processor": "ClapProcessor(text=[...], padding=True)", "normalisation": "L2", "batch": TEXT_BATCH},
            "ranking": "cosine = dot of unit vectors; gold rank = 1 + #recordings with a higher score + #recordings with an equal score and a smaller file name; the same fixed pool for every query",
            "metrics": {"recall_at": list(KS), "mrr": "mean reciprocal gold rank", "ndcg_at_10": "binary single-gold nDCG: 1/log2(rank+1) for rank <= 10", "native_gold_delivery_eligibility": "gold rank 1 (one native read) / gold rank <= 2 (two native reads)",
                        "reported_as": "caption-level counts with Wilson 95% intervals AND per-recording macro (mean over a recording's captions, then over recordings) AND recording-level any-caption recall"},
            "ceilings": CEILINGS, "code_sha256": {"omni_m10_caption_run.py": sha_file(ROOT / "bench" / "omni_m10_caption_run.py"), "omni_m9_caption_retrieval.py": sha_file(ROOT / "bench" / "omni_m9_caption_retrieval.py"), "av_wiring.py": sha_file(ROOT / "src" / "omni" / "av_wiring.py"),
                                                  "native_audio.py": sha_file(ROOT / "src" / "gateway" / "native_audio.py")}}


def config_sha(c: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()


# ---- ledger and embedders ---------------------------------------------------------------------------------------------------------------------------------------------------------------
class ItemLedger:
    """Counts embedding ITEMS (not batches), persisted; refuses a batch that would pass a ceiling BEFORE it runs."""

    def __init__(self, path: Path, ceilings: Dict[str, int]):
        self.path, self.ceilings = Path(path), dict(ceilings)
        self.counts = json.loads(self.path.read_text())["counts"] if self.path.exists() else {"clap_audio_items": 0, "clap_text_items": 0}

    def spend(self, kind: str, n: int) -> None:
        total = self.counts["clap_audio_items"] + self.counts["clap_text_items"]
        if self.counts[kind] + n > self.ceilings[kind] or total + n > self.ceilings["clap_items_total"]:
            raise RuntimeError(f"ceiling: {n} more {kind} would pass the authorised limit ({self.counts}); nothing was embedded")
        self.counts[kind] += n
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"counts": self.counts, "ceilings": self.ceilings, "total": total + n}, indent=1))


class RealClap:
    def __init__(self) -> None:
        os.environ["MMR_CLAP_DEVICE"] = DEVICE
        from src.omni.av_wiring import RealAVEmbedders

        self.proc, self.model, self.device = RealAVEmbedders._load_clap()

    def audio(self, waves: List[np.ndarray]) -> np.ndarray:
        import torch

        from src.gateway.native_audio import _feature_tensor

        inputs = {k: v.to(self.device) for k, v in self.proc(audio=waves, sampling_rate=48_000, return_tensors="pt", padding=True).items()}
        with torch.inference_mode():
            v = _feature_tensor(self.model.get_audio_features(**inputs))
            return torch.nn.functional.normalize(v.float(), p=2, dim=-1).cpu().numpy()

    def text(self, texts: List[str]) -> np.ndarray:
        import torch

        from src.gateway.native_audio import _feature_tensor

        inputs = {k: v.to(self.device) for k, v in self.proc(text=texts, return_tensors="pt", padding=True).items()}
        with torch.inference_mode():
            v = _feature_tensor(self.model.get_text_features(**inputs))
            return torch.nn.functional.normalize(v.float(), p=2, dim=-1).cpu().numpy()


def excerpt(x16: np.ndarray, sr: int = 16000) -> np.ndarray:
    n = int(EXCERPT_S * sr)
    if len(x16) <= n:
        return x16
    s = (len(x16) - n) // 2
    return x16[s:s + n]


def load_waveform(path: Path) -> np.ndarray:
    from src.gateway.native_audio import _resample_waveform
    from src.lectures import avsync

    x = excerpt(np.asarray(avsync.decode_audio(path), np.float32), avsync.SR)
    return _resample_waveform(x, avsync.SR, 48_000)


# ---- ranking and metrics ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def gold_rank(scores: np.ndarray, gold_idx: int, names: Sequence[str]) -> int:
    gs = scores[gold_idx]
    higher = int(np.sum(scores > gs))
    ties = sum(1 for i in np.flatnonzero(scores == gs) if names[i] < names[gold_idx])
    return 1 + higher + ties


def macro(rows: List[Dict[str, Any]], ks: Sequence[int] = KS) -> Dict[str, Any]:
    by: Dict[str, List[int]] = {}
    for r in rows:
        by.setdefault(r["file"], []).append(r["rank"])
    recs = len(by)
    out: Dict[str, Any] = {"recordings": recs, "captions": len(rows)}
    for k in ks:
        out[f"recall@{k}_macro"] = round(sum(sum(1 for x in v if x <= k) / len(v) for v in by.values()) / recs, 4) if recs else 0.0
        out[f"recording_any_caption@{k}"] = {"count": sum(1 for v in by.values() if min(v) <= k), "of": recs}
    out["mrr_macro"] = round(sum(sum(1 / x for x in v) / len(v) for v in by.values()) / recs, 4) if recs else 0.0
    out["ndcg@10_macro"] = round(sum(sum(1 / math.log2(x + 1) for x in v if x <= 10) / len(v) for v in by.values()) / recs, 4) if recs else 0.0
    return out


def evaluate(q: List[Dict[str, Any]], qv: np.ndarray, av: np.ndarray, names: Sequence[str]) -> List[Dict[str, Any]]:
    idx = {n: i for i, n in enumerate(names)}
    sims = qv @ av.T
    rows = []
    for j, qq in enumerate(q):
        s = sims[j]
        order = sorted(range(len(names)), key=lambda i: (-float(s[i]), names[i]))
        rows.append({**{k: qq[k] for k in ("query_id", "file", "caption_key", "text")}, "rank": gold_rank(s, idx[qq["file"]], names), "top5": [(names[i], round(float(s[i]), 4)) for i in order[:5]], "gold_score": round(float(s[idx[qq["file"]]]), 4)})
    return rows


# ---- run ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def run(partition: str, out_dir: Path, clap: Any, ledger: ItemLedger, cfg_sha: str, real: bool) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = load_partition()
    names = pool_files(m)
    frozen = json.loads((OUT / "frozen_config.json").read_text())
    if config_sha(frozen) != cfg_sha and real:
        raise SystemExit("refused: --config-sha is not the frozen configuration's hash")
    if real and config_sha(config()) != config_sha(frozen):
        raise SystemExit("refused: the code, checkpoint or pool changed after the freeze")
    if partition == "unseen":
        if not (out_dir / "prototype_results.json").exists():
            raise SystemExit("refused: the unseen partition is evaluated only after the prototype run has been saved")
        if (out_dir / "unseen_results.json").exists():
            raise SystemExit("refused: the unseen partition has been evaluated; it is run ONCE and never again")
    from research.experiments import omni_m5a_accept as A

    lat: Dict[str, Any] = {}
    cache = out_dir / "audio_vectors.npz"
    t0 = time.perf_counter()
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        av = z["v"]
        assert list(z["names"]) == names
        lat["audio_embedding"] = "cached (no items counted)"
    else:
        vecs, t_load, t_emb = [], 0.0, 0.0
        for i in range(0, len(names), AUDIO_BATCH):
            chunk = names[i:i + AUDIO_BATCH]
            tl = time.perf_counter()
            waves = [load_waveform(Path(A.CLOTHO) / n) for n in chunk]
            t_load += time.perf_counter() - tl
            ledger.spend("clap_audio_items", len(chunk))
            te = time.perf_counter()
            vecs.append(clap.audio(waves))
            t_emb += time.perf_counter() - te
        av = np.concatenate(vecs)
        np.savez(cache, v=av, names=np.array(names))
        lat["audio_embedding"] = {"items": len(names), "decode_resample_s_total": round(t_load, 2), "clap_audio_s_total": round(t_emb, 2), "clap_audio_ms_per_item": round(1000 * t_emb / len(names), 1), "decode_ms_per_item": round(1000 * t_load / len(names), 1)}
    q = queries(m, partition)
    tcache = out_dir / f"text_vectors_{partition}.npz"
    if tcache.exists():
        qv = np.load(tcache, allow_pickle=False)["v"]
        lat["text_embedding"] = "cached (no items counted)"
    else:
        vs, te = [], 0.0
        for i in range(0, len(q), TEXT_BATCH):
            batch = [x["text"] for x in q[i:i + TEXT_BATCH]]
            ledger.spend("clap_text_items", len(batch))
            t1 = time.perf_counter()
            vs.append(clap.text(batch))
            te += time.perf_counter() - t1
        qv = np.concatenate(vs)
        np.savez(tcache, v=qv)
        lat["text_embedding"] = {"items": len(q), "clap_text_s_total": round(te, 2), "clap_text_ms_per_item": round(1000 * te / len(q), 2)}
    tr = time.perf_counter()
    rows = evaluate(q, qv, av, names)
    lat["ranking_s"] = round(time.perf_counter() - tr, 3)
    lat["total_s"] = round(time.perf_counter() - t0, 2)
    ranks = [r["rank"] for r in rows]
    res = {"schema": "omni.m10_caption_results/v1", "partition": partition, "real": real, "config_sha256": cfg_sha, "pool": len(names), "caption_level": cap_metrics(ranks), "macro": macro(rows), "rows": rows, "latency": lat,
           "ledger": dict(ledger.counts), "ceilings": ledger.ceilings, "within_ceilings": ledger.counts["clap_audio_items"] <= 661 and ledger.counts["clap_text_items"] <= 3305 and sum(ledger.counts.values()) <= 3966}
    (out_dir / f"{partition}_results.json").write_text(json.dumps(res, indent=1, default=str))
    return res


class FakeClap:
    """A stand-in CLAP for the rehearsal and the tests: deterministic unit vectors, no model."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def _v(self, seed: str) -> np.ndarray:
        r = np.random.RandomState(int(hashlib.sha1(seed.encode()).hexdigest()[:8], 16))
        v = r.randn(self.dim)
        return v / np.linalg.norm(v)

    def audio(self, waves: List[np.ndarray]) -> np.ndarray:
        return np.stack([self._v("a%d:%d" % (len(w), int(abs(float(np.sum(w))) * 1000) % 100003)) for w in waves])

    def text(self, texts: List[str]) -> np.ndarray:
        return np.stack([self._v("t" + t) for t in texts])


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--partition", choices=["prototype", "unseen"], required=True)
    r.add_argument("--authorized-by", required=True)
    r.add_argument("--config-sha", required=True)
    r.add_argument("--confirm-ceilings", action="store_true")
    r.add_argument("--out", default=str(OUT / "run"))
    sub.add_parser("report")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "preflight":
        p = preflight()
        (OUT / "preflight.json").write_text(json.dumps(p, indent=1, default=str))
        print(json.dumps({k: p[k] for k in ("pool_size", "partitions", "queries", "all_cleared_with_hash_equal_to_both_records", "problems", "unseen_sha256_equals_sealed_partition")}, indent=1))
        print(json.dumps({k: v for k, v in p["exposure"].items() if k not in ("unseen_in_omni_artifacts",)}, indent=1))
        return 0
    if a.cmd == "freeze":
        pf = json.loads((OUT / "preflight.json").read_text())
        if pf["problems"] or not pf["unseen_sha256_equals_sealed_partition"]:
            print("refused: the preflight found problems", file=sys.stderr)
            return 2
        c = config()
        (OUT / "frozen_config.json").write_text(json.dumps(c, indent=1, sort_keys=True))
        (OUT / "FROZEN_CONFIG.sha256").write_text(config_sha(c) + "\n")
        print("frozen configuration sha256:", config_sha(c))
        return 0
    if a.cmd == "run":
        if not a.confirm_ceilings:
            print("refused: --confirm-ceilings is required", file=sys.stderr)
            return 2
        ledger = ItemLedger(Path(a.out) / "ledger.json", CEILINGS)
        res = run(a.partition, Path(a.out), RealClap(), ledger, a.config_sha, True)
        res["authorized_by"] = a.authorized_by
        (Path(a.out) / f"{a.partition}_results.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps({"partition": a.partition, "caption_level": {k: v for k, v in res["caption_level"].items() if k.startswith(("recall", "mrr", "ndcg", "queries"))}, "ledger": res["ledger"], "latency": res["latency"]}, indent=1, default=str))
        return 0
    from research.experiments.omni_m10_caption_report import report

    print(json.dumps(report(OUT / "run"), indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
