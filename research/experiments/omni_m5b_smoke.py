"""M5-B real-model smoke harness (PREPARED AND REHEARSED ON THE CPU; the real run needs its own authorisation): mixed-modality QUERIES (image, audio, video, spoken question, text+image, two negatives) against the
rights-checked M5-A corpus, under hard call ceilings.

    python -m research.experiments.omni_m5b_smoke budget
    python -m research.experiments.omni_m5b_smoke rehearse
    python -m research.experiments.omni_m5b_smoke run --authorized-by NAME --confirm-ceilings     # REAL services; refuses without both flags

Corpus and rights are those of ``research.experiments.omni_m5a_smoke`` (3 project-owned synthetic clips + 4 Clotho clips with per-file licences recorded; MSR-VTT excluded; export/redistribution/public serving disabled by
``allowed_uses``).  The query material is cut from those assets (nothing new is downloaded): a frame of the blue-rumble clip, 3 s of the Bird Song recording, 6 s of the beep clip, a noise picture, and ONE spoken
sentence (``data/lectures/_speech_recordings/s2.aiff``: speech synthesised by this project's earlier fixture; it has no licence file, so it is used only if the owner confirms it may be, otherwise the S4 case is
dropped and its 2 calls are not made).  Embeddings: Qwen3-VL-Embedding through the provider, CLAP in-process on the CPU.  No reranker, no shared Qdrant (an on-disk local store), no optional ASR beyond the one
spoken question, concurrency 1, no automatic retries, nothing re-run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S5
from research.experiments.omni_m5a_smoke import (CLOTHO_ASSETS, CORPUS, OWNED_ASSETS, SCOPE, CeilingExceeded, CompositeEmbedders, CountingAudio, CountingProvider, CountingTransport, Ledger, RightsNotEstablished, inspect_rights)

ROOT = A.ROOT
SPOKEN = ROOT / "data" / "lectures" / "_speech_recordings" / "s2.aiff"
SPOKEN_TEXT = "Second, caching removes repeated work for the same input."
CASES = [
    {"id": "S1", "kind": "image", "text": "", "image": "blue.jpg", "expect": "rumble_blue.mp4", "why": "a frame of the blue-rumble clip: does the joint space retrieve its source?"},
    {"id": "S2", "kind": "audio (sound)", "text": "", "audio": "bird_crop.wav", "role": "sound", "expect": "Bird Song.wav", "why": "3 s of the Bird Song recording through CLAP audio->audio"},
    {"id": "S3", "kind": "video", "text": "", "video": "beep_cut.mp4", "expect": "beep_red.mp4", "why": "6 s of the beep clip: 4 frames + audio windows as a bounded query"},
    {"id": "S4", "kind": "audio (speech)", "text": "", "audio": "spoken.wav", "role": "speech", "expect": None, "why": "a spoken sentence transcribed by the existing ASR path; the transcript retrieves by text (no corpus asset is about caching: the retrieval outcome is reported, the transcript is scored against the sentence)"},
    {"id": "S5", "kind": "text + image (disagreeing)", "text": "a bird singing", "image": "blue.jpg", "expect": "Bird Song.wav", "why": "the text points at the bird, the picture at the blue clip: how are two lists fused and how does the reader treat the disagreement?"},
    {"id": "S6", "kind": "negative text", "text": "a submarine sonar ping in deep water", "expect": None, "why": "nothing in the corpus is about this: what do real embeddings return and what does the reader do (no threshold exists)?"},
    {"id": "S7", "kind": "negative image", "text": "", "image": "noise.jpg", "expect": None, "why": "a random-noise picture: same question for the picture side"},
]
CEILINGS = {"embedding": 40, "reranker": 0, "shared_qdrant": 0, "minicpmo": 9, "qwen": 8}
EXPECTED_MAX: Dict[str, int] = {"embedding": 35, "minicpmo": 9, "qwen": 7, "reranker": 0, "shared_qdrant": 0}   # worst case if every query retrieves something: 26 ingestion + 7 query + 2 control searches; <= 2 ASR requests (capped, usually 1) + 7 observers; 7 readers
EXPECTED = EXPECTED_MAX


def make_query_material(owned_dir: Path, clotho_dir: Path, out: Path, with_spoken: bool = True) -> Dict[str, str]:
    import cv2

    from src.lectures.avsync import decode_audio, write_wav
    from src.omni.av_channel import AVMediaStore

    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(owned_dir / "rumble_blue.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, 3000)
    cv2.imwrite(str(out / "blue.jpg"), cap.read()[1])
    cv2.imwrite(str(out / "noise.jpg"), np.random.default_rng(7).integers(0, 255, (240, 320, 3), dtype=np.uint8))
    write_wav(out / "bird_crop.wav", decode_audio(clotho_dir / "Bird Song.wav")[int(6 * 16000):int(9 * 16000)])
    AVMediaStore._cut(owned_dir / "beep_red.mp4", out / "beep_cut.mp4", 3.0, 9.0, True)
    if with_spoken and SPOKEN.is_file():
        write_wav(out / "spoken.wav", decode_audio(SPOKEN))
    return {p.name: str(p) for p in out.iterdir()}


def budget() -> Dict[str, Any]:
    return {"ceilings": CEILINGS, "intended_maximum": EXPECTED_MAX, "cases": [{k: c.get(k) for k in ("id", "kind", "text", "expect", "why")} for c in CASES], "assets": [a["name"] for a in OWNED_ASSETS + CLOTHO_ASSETS],
            "concurrency": 1, "automatic_retries": 0, "optional_asr": "only the one spoken question (S4): at most 2 MiniCPM-o requests (capped by the transcriber), usually 1", "not_used": ["shared Qdrant", "reranker", "product routes :8000-:8004", "any download"],
            "per_case_calls": {"S1": "1 embedding + observer (<=1 MiniCPM-o) + Qwen", "S2": "CLAP local + observer + Qwen", "S3": "1 embedding (4 frames) + CLAP local + observer + Qwen", "S4": "1 ASR (MiniCPM-o) + 1 embedding + observer + Qwen",
                               "S5": "2 embedding + observer + Qwen", "S6": "1 embedding + (observer + Qwen only if something is retrieved)", "S7": "1 embedding + (observer + Qwen if retrieved)"},
            "stop_rule": "first ceiling/authorisation violation or service error stops the run; the trace is kept; nothing is re-run or adjusted"}


def execute(provider: Any, transport: Any, audio_transport: Any, audio_embedders: Any, transcriber: Any, out_dir: Path, ledger: Ledger, real: bool = False, clotho_dir: Optional[Path] = None, with_spoken: bool = True,
            cases: Optional[List[Dict[str, Any]]] = None, ceilings: Optional[Dict[str, int]] = None, tag: str = "m5b", reuse_from: Optional[Path] = None,
            extra_assets: Optional[List[Dict[str, Any]]] = None, doc_pages: Optional[Dict[str, List[Dict[str, Any]]]] = None, extra_crops: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from bench import omni_av_fakes as F
    from src.gateway.omni_inputs import InputRejected
    from src.gateway.request_media import MediaSettings, RequestMedia
    from src.omni import query_plan as qp
    from src.omni.av_channel import AVChannel, AVCorpus, AVMediaStore
    from src.omni.av_contract import AccessRecord
    from src.omni.av_ingest import AssetSpec, AVIngestor
    from src.omni.av_observer import AVObserver
    from src.omni.av_store import AVCatalogue, AVIndex
    from src.omni.av_wiring import RealAVEmbedders
    from src.omni.multichannel import MultiChannelRunner, MultiConfig, QwenFinalReader
    from src.security.principals import Principal

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clotho_dir = Path(clotho_dir) if clotho_dir else A.CLOTHO
    owned_dir = out_dir / "owned_media"
    cases = CASES if cases is None else cases
    ceil = CEILINGS if ceilings is None else ceilings
    if reuse_from is not None:                                              # M5-C: the corpus ingested in the M5-B smoke is COPIED (catalogue, local index, frames, owned media) so that no ingestion embedding call is spent and the corpus is the same
        import shutil

        for sub in ("owned_media", "catalogue", "qdrant", "frames"):
            if not (out_dir / sub).exists():
                shutil.copytree(Path(reuse_from) / sub, out_dir / sub)
        af = out_dir / "catalogue" / "assets.json"
        af.write_text(af.read_text().replace(str(Path(reuse_from) / "owned_media"), str(owned_dir)))
        sf = out_dir / "catalogue" / "segments.jsonl"
        sf.write_text(sf.read_text().replace(str(Path(reuse_from) / "owned_media"), str(owned_dir)))
    else:
        F.make_synthetic_corpus(owned_dir)
    rec: Dict[str, Any] = {"schema": f"omni.{tag}_smoke/v1", "real": real, "ceilings": ceil, "cases": [], "ingestion": None, "stopped": None}
    rights = inspect_rights(owned_dir, clotho_dir, CLOTHO_ASSETS + list(extra_assets or []))                         # RightsNotEstablished stops everything before any inference
    rec["rights"] = rights
    (out_dir / "rights_record.json").write_text(json.dumps(rights, indent=1, default=str))
    material = make_query_material(owned_dir, clotho_dir, out_dir / "query_material", with_spoken)
    for cname, (csrc, ca, cb) in (extra_crops or {}).items():                  # M5-D: a crop of one of the (authorised) real clips as a query attachment
        from src.lectures.avsync import decode_audio, write_wav

        write_wav(out_dir / "query_material" / cname, decode_audio(clotho_dir / csrc)[int(ca * 16000):int(cb * 16000)])
        material[cname] = str(out_dir / "query_material" / cname)
    cp = CountingProvider(provider, ledger)
    emb = CompositeEmbedders(RealAVEmbedders(cp), audio_embedders, ledger)
    cat = AVCatalogue(out_dir / "catalogue", CORPUS)
    idx = AVIndex.local(f"av_{CORPUS}_v1", str(out_dir / "qdrant"))
    idx.create()
    roots = sorted({owned_dir.resolve(), clotho_dir.resolve()})
    qroot = (out_dir / "query_material").resolve()
    try:
        ing = AVIngestor(cat, idx, emb, out_dir / "frames", transcriber=None, approved_roots=roots)
        reports = [] if reuse_from is not None else [ing.ingest(AssetSpec(str((owned_dir if a in OWNED_ASSETS else clotho_dir) / a["name"]), CORPUS, AccessRecord(**rights["assets"][a["name"]]["access"]), {"origin": "m5a smoke corpus"}, title=a["title"], speech=False))
                   for a in OWNED_ASSETS + CLOTHO_ASSETS]
        rec["ingestion"] = {"segments": len(cat.segments), "ledger_after_ingest": dict(ledger.counts), "refused": [r.to_dict() for r in reports if r.status != "ingested"], "reused_from": str(reuse_from) if reuse_from else None}
        if reuse_from is not None and (idx.count() != len(cat.segments) or not cat.segments):
            raise RuntimeError("the copied index does not match the copied catalogue")
        if extra_assets:                                                          # M5-D: real recordings whose curator keywords are their source-linked text
            more = [ing.ingest(AssetSpec(str(clotho_dir / a["name"]), CORPUS, AccessRecord(**rights["assets"][a["name"]]["access"]), {"origin": "m5d real-media clip (Clotho, per-file licence)"}, title=a["title"],
                                         description=a.get("description"), description_author="Freesound uploader keywords (Clotho-AQA metadata)" if a.get("description") else None, speech=False)) for a in extra_assets]
            reports += more
            rec["ingestion"] = {**rec["ingestion"], "segments": len(cat.segments), "extra_assets": [a["name"] for a in extra_assets], "ledger_after_ingest": dict(ledger.counts), "refused": [r.to_dict() for r in reports if r.status != "ingested"]}
        if rec["ingestion"]["refused"]:
            raise RuntimeError("an asset was refused at ingestion")
        principal = Principal("m5b-smoke", frozenset({SCOPE}))
        media = AVMediaStore(cat, roots, out_dir / "work")
        corp = AVCorpus(cat, idx, media)
        channel = AVChannel({CORPUS: corp}, lambda: principal, emb)
        observer = AVObserver({CORPUS: corp}, lambda: principal, av_transport=CountingTransport(transport, ledger), audio_transport=CountingAudio(audio_transport, ledger), workdir_base=out_dir, real_endpoint=real)
        encoder = qp.QueryEncoder(emb, transcriber, trace_dir=out_dir / "query_trace")
        channels = {"av": channel}
        if doc_pages is not None:                                              # M5-D: a local document stand-in (project-authored pages, no model, no live backend)
            from bench.omni_multi_fakes import FakeDocumentBackend
            from src.omni.channels import DocumentChannel

            channels["document"] = DocumentChannel(FakeDocumentBackend(doc_pages), tuple(doc_pages))
        runner = MultiChannelRunner(channels, None, QwenFinalReader(CountingProvider(provider, ledger)), MultiConfig(), av_observer=observer, query_encoder=encoder)
        for c in cases:
            if c.get("audio") == "spoken.wav" and "spoken.wav" not in material:
                rec["cases"].append({"id": c["id"], "skipped": "no spoken question file (the owner has not confirmed s2.aiff may be used)"})
                continue
            t0 = time.perf_counter()
            entry: Dict[str, Any] = {"id": c["id"], "kind": c["kind"], "text": c["text"], "expected_asset": c["expect"], "why": c["why"]}
            ms = MediaSettings(roots=[qroot], max_bytes={"image": 20 << 20, "audio": 100 << 20, "video": 500 << 20})
            with RequestMedia(ms) as m:
                try:
                    inp = qp.QueryInputs.from_request(c["text"], material.get(c.get("image", "")) if c.get("image") else None, material.get(c.get("audio", "")) if c.get("audio") else None,
                                                      material.get(c.get("video", "")) if c.get("video") else None, c.get("role"), m, read_attachments=c.get("read"))
                    r = runner.run(c["text"], c.get("spec") or [{"channel": "av", "corpus": CORPUS}], f"{tag}-{c['id']}", 100.0, inputs=inp)
                except InputRejected as exc:
                    entry["typed_rejection"] = exc.to_dict()
                    rec["cases"].append(entry)
                    continue
            top = next((e for e in r["manifest"]["entries"] if e["channel"] == "av" and e["origin"] == "original" and e["native_modality"] != "video_frame"), None)
            top_asset = Path(cat.assets[top["source_id"]].path).name if top else None
            obs_call = next((x for x in r["reader_calls"] if x["stage"] == "observer"), {})
            fin_call = next((x for x in r["reader_calls"] if x["stage"] == "final_reader"), {})
            entry.update(top_asset=top_asset, top1_correct_REPORTED_NOT_A_GATE=(top_asset == c["expect"]) if c["expect"] else None, outcome=r["outcome"], outcome_code=r["outcome_code"], coverage=r["coverage"],
                         query=r["query"], channel_status=r["channels"]["av"]["status"], channel_calls=r["channels"]["av"]["calls"], lists=r["channels"]["av"]["searched"].get("lists"), agreement=(r["channels"]["av"].get("detail") or {}).get("agreement"),
                         space_lists=(r["channels"]["av"].get("detail") or {}).get("space_lists"), fused_order=r["fusion"]["fused_order"], reader_budget=r["reader_budget"]["made"], reader_plan=r["reader_plan"],
                         observer={k: obs_call.get(k) for k in ("status", "model", "latency_ms", "clip", "raw_text", "error")}, final_reader={k: fin_call.get(k) for k in ("status", "model", "latency_ms", "raw_text", "images", "error")},
                         answer=r["answer"], claim_status=r["claim_status"], withheld=(r["grounding"] or {}).get("withheld"), media_reading=r["media_reading"], degraded=r["degraded"], reasons=r["outcome_reasons"],
                         manifest_entries=[{k: e[k] for k in ("entry_id", "channel", "origin", "native_modality", "state_set", "acl_scope", "derived_from", "producer")} for e in r["manifest"]["entries"]],
                         support_assessment=r.get("support_assessment"), mixed_query=r.get("mixed_query"), temporal_windows=r.get("temporal_windows"), answer_notes=r.get("answer_notes"), abstention=r.get("abstention"),
                         query_attachment_reading=r.get("query_attachment_reading"), query_observer={k: next((x for x in r["reader_calls"] if x["stage"] == "query_observer"), {}).get(k) for k in ("status", "model", "latency_ms", "clip", "raw_text", "error", "attachment")},
                         derived_retrieval_text=(r.get("query") or {}).get("derived_retrieval_text"), answer_raw=r.get("answer_raw"), citations=r.get("citations"), channels_all={k: {"status": v["status"], "returned": v["returned"]} for k, v in r["channels"].items()},
                         request_s=round(time.perf_counter() - t0, 2), ledger_after=dict(ledger.counts))
            rec["cases"].append(entry)
        rec["rights_controls"] = S5._control_searches(channel, observer, media, cat, emb, principal, ledger)
    except CeilingExceeded as exc:
        rec["stopped"] = {"reason": "ceiling", "message": str(exc)}
    except Exception as exc:
        rec["stopped"] = {"reason": type(exc).__name__, "message": str(exc)[:400]}
    finally:
        rec["ledger"] = dict(ledger.counts)
        rec["within_ceilings"] = all(ledger.counts.get(k, 0) <= v for k, v in ceil.items())
        rec["ledger_calls"] = ledger.calls
        (out_dir / f"{tag}_smoke.json").write_text(json.dumps(rec, indent=1, default=str))
        try:
            idx.client.close()
        except Exception:
            pass
    return rec


def rehearse(out_dir: Optional[Path] = None, ceilings: Optional[Dict[str, int]] = None, **exec_kw: Any) -> Dict[str, Any]:
    from bench import omni_av_fakes as F

    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="m5b_rehearsal_"))
    ledger = Ledger(ceilings or CEILINGS)

    class CountedASR:
        producer = "rehearsal ASR stand-in"

        def transcribe(self, path):
            ledger.spend("minicpmo", "ASR speech span (stand-in)")
            return [{"start": 0.1, "end": 3.4, "text": SPOKEN_TEXT}]

    return execute(S5._FakeProvider(), F.PerceivingMiniCPMo(), F.PerceivingAudioTransport(), F.FakeEmbedders(audio_text=False), CountedASR(), out, ledger, real=False, ceilings=ceilings, **exec_kw)


def run_real(authorized_by: str, out_dir: Path, ceilings: Optional[Dict[str, int]] = None, **exec_kw: Any) -> Dict[str, Any]:
    from src.gateway.vllm_provider import VLLMProvider
    from src.lectures.avsync import HttpTransport
    from src.minicpmo_client import MiniCPMOClient
    from src.omni.av_wiring import RealAVEmbedders, SrcAudioTranscriber

    for var, default in (("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), ("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), ("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")):
        if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", os.environ.get(var, default)):
            raise SystemExit(f"refused: {var} is not a loopback endpoint")
    os.environ.setdefault("MMR_CLAP_DEVICE", "cpu")
    ledger = Ledger(ceilings or CEILINGS)
    provider = VLLMProvider(embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"), generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), max_retries=0, resend_on_500=False)
    mini = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
    client = MiniCPMOClient(base_url=mini, timeout=55.0)
    import src.audio as audio_mod

    orig = audio_mod._minicpm_client

    class _Counted:                                                          # src.audio builds its own client: route it through the ledger
        def __init__(self, inner):
            self.inner = inner

        def generate_audio(self, *a, **k):
            ledger.spend("minicpmo", "ASR speech span")
            return self.inner.generate_audio(*a, **k)

    audio_mod._minicpm_client = lambda timeout: _Counted(orig(timeout))
    rec = execute(provider, HttpTransport(mini, timeout=55.0), lambda p, b: client.generate_audio(p, audio_base64=b, max_new_tokens=220)["text"], RealAVEmbedders(provider), SrcAudioTranscriber(max_model_calls=2), out_dir, ledger, real=True, ceilings=ceilings, **exec_kw)
    rec["authorized_by"] = authorized_by
    (Path(out_dir) / f"{exec_kw.get('tag', 'm5b')}_smoke.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    r = sub.add_parser("rehearse")
    r.add_argument("--out", default=None)
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m5b" / "real"))
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        print(json.dumps(budget(), indent=1))
        return 0
    if a.cmd == "rehearse":
        rec = rehearse(Path(a.out) if a.out else None)
        print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
        return 0 if rec["within_ceilings"] and not rec["stopped"] else 1
    if not a.confirm_ceilings:
        print("refused: pass --confirm-ceilings to confirm the ceilings printed by `budget` are the authorised ones", file=sys.stderr)
        return 2
    rec = run_real(a.authorized_by, Path(a.out))
    print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
    return 0 if not rec["stopped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
