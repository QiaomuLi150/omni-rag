"""M5-A second-corpus functional acceptance on the CPU: a NON-LECTURE audio/video corpus ingested, searched, fetched and read through the generic path.  No model, no service, no GPU, no shared Qdrant.

Corpus ``m5a_second`` (all files already on this machine; nothing was downloaded):
  * 4 MSR-VTT clips WITH an audio track and 1 WITHOUT (``eval/benchmarks/msrvtt_video/videos``): third-party web video from a research benchmark;
  * 4 Clotho clips (``MultiModalRAG/data/benchmarks_universal/phase7a3_clotho_aqa_audio/audio``): Freesound recordings, whose file hashes are independently recorded in the P29A candidate manifest.
Rights.  Both sets are recorded as ``declared_research_use`` under ``DATASET-TERMS-RESEARCH``: the operator's declaration of internal research use of the local benchmark copies.  This system did NOT audit the
datasets' terms, the clips' own copyright or the privacy of the people in them; nothing here is ``cleared`` and nothing may be exported.  The owner must confirm the declaration (or change the record: every
derived item follows it at once).  Descriptive text of the MSR-VTT clips is a curator's description written for this fixture from sampled frames (origin ``original``, author named); Clotho clips carry the Freesound
title from the file name.  No ASR is run (no model is available on the CPU): the audio stays searchable through its audio vector, which is the point of the audio channel.

Embedders are the CPU fakes of ``bench.omni_av_fakes``: text retrieval therefore depends on words shared with the curator text/title (a PLUMBING and contract check, not a measure of retrieval quality), while the
image-query and audio-query checks use real pixels and real waveforms.  The first real-model run is a separately authorised smoke (docs/sdd/omni/M5A_REPORT.md).
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
MSR = ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos"
CLOTHO = external_data_root("clotho_aqa_audio/audio", ROOT)
CLOTHO_MANIFEST = ROOT / "reports" / "P29A_test_evidence" / "candidate_manifests" / "clotho_audio_candidates.jsonl"
CORPUS, SCOPE = "m5a_second", "corpus:m5a_second"
AUTHOR = "M5-A fixture author (descriptions written from sampled frames; not a model output)"
BASIS = ("operator-declared internal research use of the local benchmark copy; the dataset terms, the clips' own copyright and the privacy of recorded people were NOT audited by this system; "
         "not for export or redistribution; to be confirmed by the owner")

ASSETS: List[Dict[str, Any]] = [
    {"name": "video7036.mp4", "dir": MSR, "dataset": "MSR-VTT", "title": None, "speech": None,
     "description": "A tour of a traditional Japanese garden: a gate with the sign Genkyuen Garden, a pond with small islands connected by bridges, trees around the water, and an on-screen caption about four small islands."},
    {"name": "video7366.mp4", "dir": MSR, "dataset": "MSR-VTT", "title": None, "speech": None,
     "description": "Computer game footage of Minecraft: a crafting table inventory screen with items, then a player driving a vehicle across a grass field next to trees."},
    {"name": "video7393.mp4", "dir": MSR, "dataset": "MSR-VTT", "title": None, "speech": None,
     "description": "A person riding an all-terrain vehicle quad bike along a dirt trail through a forest, filmed from the vehicle, with camouflage clothing."},
    {"name": "video7406.mp4", "dir": MSR, "dataset": "MSR-VTT", "title": None, "speech": None,
     "description": "A cooking video: a round golden-brown fried dish like a pancake or tortilla in a pan, then turned out onto a white plate, with a website logo in the corner."},
    {"name": "video7140.mp4", "dir": MSR, "dataset": "MSR-VTT", "title": None, "speech": None,
     "description": "Hands mixing ingredients in a clear plastic measuring jug: yolk and seasoning stirred in, then white flour added, a baking preparation."},
    {"name": "005 - Opening a can of soup.wav", "dir": CLOTHO, "dataset": "Clotho/Freesound", "title": "Opening a can of soup", "description": None, "speech": False},
    {"name": "Bird Song.wav", "dir": CLOTHO, "dataset": "Clotho/Freesound", "title": "Bird Song", "description": None, "speech": False},
    {"name": "Copper Tea Kettle, water, boil, whistle_1.wav", "dir": CLOTHO, "dataset": "Clotho/Freesound", "title": "Copper tea kettle water boil whistle", "description": None, "speech": False},
    {"name": "20070128.turbine.wav", "dir": CLOTHO, "dataset": "Clotho/Freesound", "title": "turbine", "description": None, "speech": False},
]
# practical queries: what a person would type; ``expect`` is the asset that holds the answer (decided from the clip, not from the index)
QUERIES: List[Dict[str, Any]] = [
    {"id": "Q1", "text": "a Japanese garden with a pond and small islands", "expect": "video7036.mp4", "native": "audio_video_segment"},
    {"id": "Q2", "text": "someone playing Minecraft crafting items", "expect": "video7366.mp4", "native": "audio_video_segment"},
    {"id": "Q3", "text": "riding an all-terrain vehicle on a forest trail", "expect": "video7393.mp4", "native": "audio_video_segment"},
    {"id": "Q4", "text": "mixing yolk and flour in a measuring jug", "expect": "video7140.mp4", "native": "video_segment"},
    {"id": "Q5", "text": "the sound of opening a can of soup", "expect": "005 - Opening a can of soup.wav", "native": "audio_segment"},
    {"id": "Q6", "text": "a bird singing", "expect": "Bird Song.wav", "native": "audio_segment"},
    {"id": "Q7", "text": "a tea kettle boiling and whistling", "expect": "Copper Tea Kettle, water, boil, whistle_1.wav", "native": "audio_segment"},
]


def available() -> bool:
    return all((a["dir"] / a["name"]).is_file() for a in ASSETS)


@dataclass
class Stack:
    cat: Any
    index: Any
    emb: Any
    media: Any
    channel: Any
    observer: Any
    principal: Any
    reports: List[Any]
    av_transport: Any
    audio_transport: Any
    tmp: Path
    roots: List[Path]


def build_stack(tmp: Path, assets: Optional[List[Dict[str, Any]]] = None, scope: str = SCOPE, rights: str = "declared_research_use", licence: str = "DATASET-TERMS-RESEARCH", corpus: str = CORPUS,
                transcriber: Any = None, with_observer: bool = True, bad_seen: Optional[str] = None, audio_text: bool = False, basis: str = BASIS) -> Stack:
    from bench import omni_av_fakes as F
    from src.omni.av_channel import AVChannel, AVCorpus, AVMediaStore
    from src.omni.av_contract import AccessRecord
    from src.omni.av_ingest import AssetSpec, AVIngestor
    from src.omni.av_observer import AVObserver
    from src.omni.av_store import AVCatalogue, AVIndex
    from src.security.principals import Principal

    tmp = Path(tmp)
    assets = assets if assets is not None else ASSETS
    roots = sorted({Path(a["dir"]).resolve() for a in assets})
    cat = AVCatalogue(tmp / "catalogue", corpus)
    idx = AVIndex.local(f"av_{corpus}_v1")
    idx.create()
    emb = F.FakeEmbedders(audio_text=audio_text)                 # text->audio is NOT exercised on the real recordings (it needs CLAP); audio->audio is, below
    access = AccessRecord(scope, licence, rights, basis, attribution="MSR-VTT / Clotho (Freesound) benchmark copies", recorded_by="operator declaration, recorded by M5-A")
    ing = AVIngestor(cat, idx, emb, tmp / "frames", transcriber=transcriber, approved_roots=roots)
    reports = [ing.ingest(AssetSpec(str(Path(a["dir"]) / a["name"]), corpus, access, {"dataset": a["dataset"], "original_name": a["name"], "note": "local benchmark copy; not downloaded for M5-A"}, title=a.get("title"),
                                    description=a.get("description"), description_author=AUTHOR if a.get("description") else None, speech=a.get("speech"))) for a in assets]
    principal = Principal("m5a-tester", frozenset({scope}))
    media = AVMediaStore(cat, roots, tmp / "work")
    av_t, au_t = F.PerceivingMiniCPMo(bad_seen=bad_seen), F.PerceivingAudioTransport()
    corp = AVCorpus(cat, idx, media)
    channel = AVChannel({corpus: corp}, lambda: principal, emb)
    observer = AVObserver({corpus: corp}, lambda: principal, av_transport=av_t, audio_transport=au_t, workdir_base=tmp) if with_observer else None
    return Stack(cat, idx, emb, media, channel, observer, principal, reports, av_t, au_t, tmp, roots)


def run(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """All seven acceptance checks over the real second corpus.  Returns the record (also written to ``out_dir/m5a_accept_offline.json``)."""
    import cv2
    import numpy as np

    from src.gateway.canonical_evidence import CanonicalEvidence
    from src.omni import av_contract as C
    from src.omni.av_contract import AVAccessError

    t_run = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="m5a_accept_"))
    st = build_stack(tmp)
    rec: Dict[str, Any] = {"schema": "omni.m5a_accept_offline/v1", "corpus": CORPUS, "embedders": "CPU fakes (bench.omni_av_fakes)", "real_models_used": False, "shared_services_used": False}
    cat = st.cat

    # 1. ingestion -> valid canonical evidence
    problems = C.validate_all(cat.assets.values(), cat.segments.values())
    cands = [CanonicalEvidence.from_candidate(s.to_candidate(cat.asset_of(s))) for s in cat.segments.values()]
    clotho_hashes = {json.loads(l)["asset_filename"]: json.loads(l)["asset_sha256"] for l in CLOTHO_MANIFEST.read_text().splitlines() if l.strip()}
    independent = {a.path.rsplit("/", 1)[-1]: (a.sha256 == clotho_hashes[Path(a.path).name]) for a in cat.assets.values() if Path(a.path).name in clotho_hashes}
    rec["ingestion"] = {"reports": [r.to_dict() for r in st.reports], "assets": len(cat.assets), "segments": len(cat.segments), "contract_problems": problems, "canonical_units": len(cands),
                        "by_native_kind": {k: sum(1 for s in cat.segments.values() if s.kind == k) for k in sorted({s.kind for s in cat.segments.values()})},
                        "model_derived_shadows": sum(1 for s in cat.segments.values() for x in s.shadows if x.origin == "model_derived"), "index_points": st.index.count(),
                        "clotho_sha256_equals_the_independent_P29A_record": independent, "embedder_calls": dict(st.emb.calls)}
    rec["pass_1_valid_canonical_units"] = bool(not problems and len(cands) == len(cat.segments) and all(r.status == "ingested" for r in st.reports) and all(independent.values()))

    # 2. practical queries
    qrows = []
    for q in QUERIES:
        res = st.channel.search(q["text"], {"corpus": CORPUS}, 5, 20.0, f"m5a-{q['id']}")
        top = res.candidates[0] if res.candidates else None
        names = [Path(cat.assets[c.source_id].path).name for c in res.candidates]
        qrows.append({"id": q["id"], "query": q["text"], "status": res.status, "returned": len(res.candidates), "top_asset": names[0] if names else None, "expected": q["expect"], "top1_correct": bool(names and names[0] == q["expect"]),
                      "first_correct_rank": (names.index(q["expect"]) + 1) if q["expect"] in names else None, "top_segment": top.candidate_id if top else None, "top_native_modality": top.native_modality if top else None,
                      "top_span": [top.locator["t0"], top.locator["t1"]] if top else None, "native_scores": top.native_scores if top else None, "spaces": res.searched.get("spaces"), "calls": res.calls,
                      "native_modality_as_expected": bool(top and top.native_modality == q["native"])})
    rec["queries"] = qrows
    rec["pass_2_correct_segment_retrieved"] = all(r["top1_correct"] for r in qrows)
    # non-circular signals: an IMAGE query (a real frame of a real clip) and an AUDIO query (a real waveform) through the same index
    from src.lectures.avsync import decode_audio

    asset7036 = next(a for a in cat.assets.values() if a.path.endswith("video7036.mp4"))
    cap = cv2.VideoCapture(asset7036.path)
    cap.set(cv2.CAP_PROP_POS_MSEC, 9500)
    ok, frame = cap.read()
    cap.release()
    from src.omni.av_store import DENSE, AUDIO
    img_hits = st.index.search(DENSE, st.emb.embed_image_query(frame), 3, [SCOPE], CORPUS)
    soup = next(a for a in cat.assets.values() if "Opening a can of soup" in a.path)
    wav = decode_audio(Path(soup.path))
    aud_hits = st.index.search(AUDIO, st.emb.embed_audio(wav[int(2 * 16000):int(8 * 16000)], 16000), 3, [SCOPE], CORPUS)
    rec["non_circular_queries"] = {"image_query_frame_of_video7036_at_9.5s": {"top_asset": Path(cat.assets[cat.get_segment(img_hits[0]["segment_id"]).asset_id].path).name, "top_span": [cat.get_segment(img_hits[0]["segment_id"]).t0, cat.get_segment(img_hits[0]["segment_id"]).t1], "correct_asset": cat.get_segment(img_hits[0]["segment_id"]).asset_id == asset7036.asset_id},
                                  "audio_query_seconds_2_to_8_of_the_soup_can_clip": {"top_asset": Path(cat.assets[cat.get_segment(aud_hits[0]["segment_id"]).asset_id].path).name, "correct_asset": cat.get_segment(aud_hits[0]["segment_id"]).asset_id == soup.asset_id}}

    # 3. fetch the selected native media
    frows = []
    for q in QUERIES:
        res = st.channel.search(q["text"], {"corpus": CORPUS}, 1, 20.0, "m5a-fetch")
        c = res.candidates[0]
        f = st.media.fetch(c.candidate_id, st.principal, "fetch")
        import av

        with av.open(f.path) as ct:
            dur = float(ct.duration / 1e6)
            nv, na = sum(s.type == "video" for s in ct.streams), sum(s.type == "audio" for s in ct.streams)
        frows.append({"id": q["id"], "segment": c.candidate_id, "kind": f.kind, "bytes": f.bytes, "cut_duration_s": round(dur, 2), "segment_span_s": round(c.locator["t1"] - c.locator["t0"], 2), "video_streams": nv, "audio_streams": na,
                      "source_sha256_matches_catalogue": f.source_sha256 == cat.asset_of(cat.get_segment(c.candidate_id)).sha256, "rights_status": f.access["rights_status"]})
    rec["fetch"] = frows
    rec["pass_3_native_media_fetchable"] = all(abs(r["cut_duration_s"] - r["segment_span_s"]) < 0.6 and r["source_sha256_matches_catalogue"] and r["bytes"] > 0 for r in frows)

    # 4 + 5. the general observer on retrieved evidence; source times and provenance survive
    orows = []
    for q in QUERIES:
        res = st.channel.search(q["text"], {"corpus": CORPUS}, 1, 20.0, "m5a-obs")
        c = res.candidates[0]
        seg = cat.get_segment(c.candidate_id)
        c.extra.pop("windows", None)                                 # M5-C: sibling windows widen the clip (covered by tests/test_omni_m5c.py); this acceptance is about one retrieved window
        pre = st.observer.preflight(c, q["text"])
        o = st.observer.observe(c, q["text"], 60.0)
        asset = cat.asset_of(seg)
        inside = all((x["t0"] is None) or (-0.01 <= x["t0"] <= x["t1"] <= asset.duration_s + 0.5) for x in o.observations)
        fr_inside = all(seg.t0 - 2.5 <= f["t"] <= seg.t1 + 2.5 for f in o.frames)
        orows.append({"id": q["id"], "segment": c.candidate_id, "preflight_ok": pre["ok"], "mode": (o.clip or {}).get("mode"), "status": o.status, "model_calls": o.model_calls, "observations": len(o.observations),
                      "frames": [f["t"] for f in o.frames], "clip": [o.clip["t0"], o.clip["t1"]] if o.clip else None, "segment_span": [seg.t0, seg.t1], "times_inside_asset": inside, "frames_near_segment": fr_inside,
                      "provenance_source_sha256_matches": (o.clip or {}).get("source_sha256") == asset.sha256, "asset_id": (o.clip or {}).get("asset_id") == asset.asset_id,
                      "observation_lines": [{"kind": x["kind"], "text": x["text"][:80], "time_source": x["time_source"]} for x in o.observations][:4]})
    rec["observer"] = orows
    rec["pass_4_general_observer_accepts_retrieved_evidence"] = all(r["status"] == "ok" and r["preflight_ok"] for r in orows)
    rec["pass_5_times_and_provenance_survive"] = all(r["times_inside_asset"] and r["frames_near_segment"] and r["provenance_source_sha256_matches"] and r["asset_id"] for r in orows)

    # 6. missing assets and unauthorised sources fail explicitly (all on the temporary catalogue; the real files are never touched)
    neg: Dict[str, Any] = {}
    kettle = next(a for a in cat.assets.values() if "Kettle" in a.path)
    real_path = kettle.path
    kettle.path = str(Path(real_path).with_name("does-not-exist.wav"))
    res = st.channel.search("a tea kettle boiling and whistling", {"corpus": CORPUS}, 5, 20.0, "m5a-missing")
    neg["missing_asset_search"] = {"status": res.status, "excluded_codes": sorted({x["code"] for x in res.detail["excluded"]}), "returned_assets_include_the_missing_one": any(c.source_id == kettle.asset_id for c in res.candidates)}
    try:
        st.media.fetch(next(s.segment_id for s in cat.segments.values() if s.asset_id == kettle.asset_id), st.principal)
        neg["missing_asset_fetch"] = "NOT REFUSED"
    except AVAccessError as exc:
        neg["missing_asset_fetch"] = exc.code
    kettle.path = real_path
    from src.security.principals import Principal

    stranger = Principal("stranger", frozenset({"corpus:other"}))
    ch2 = type(st.channel)({CORPUS: st.channel.corpus(CORPUS)}, lambda: stranger, st.emb)
    calls_before = dict(st.emb.calls)
    r2 = ch2.search("a bird singing", {"corpus": CORPUS}, 5, 20.0, "m5a-forbidden")
    neg["unauthorised_principal_search"] = {"status": r2.status, "code": (r2.error or {}).get("code"), "embedder_calls_made": {k: st.emb.calls[k] - calls_before[k] for k in calls_before}}
    try:
        st.media.fetch(next(iter(cat.segments)), stranger)
        neg["unauthorised_principal_fetch"] = "NOT REFUSED"
    except AVAccessError as exc:
        neg["unauthorised_principal_fetch"] = exc.code
    r3 = st.channel.search("a bird singing", {"corpus": "no_such_corpus"}, 5, 20.0, "m5a-unknown")
    neg["unknown_corpus"] = {"status": r3.status, "code": (r3.error or {}).get("code")}
    rec["negative_controls"] = neg
    rec["pass_6_missing_and_unauthorised_fail_explicitly"] = bool(
        neg["missing_asset_search"]["excluded_codes"] == ["AV_ASSET_MISSING"] and not neg["missing_asset_search"]["returned_assets_include_the_missing_one"] and neg["missing_asset_fetch"] == "AV_ASSET_MISSING"
        and neg["unauthorised_principal_search"]["status"] == "denied" and not any(neg["unauthorised_principal_search"]["embedder_calls_made"].values()) and neg["unauthorised_principal_fetch"] == "AV_FORBIDDEN_SCOPE"
        and neg["unknown_corpus"]["status"] == "denied")

    # 7. derived evidence cannot bypass the source's rights: change the ASSET record, watch segment, index payload, observation and fetch all follow
    soup_seg = next(s.segment_id for s in cat.segments.values() if s.asset_id == soup.asset_id)
    payload_before = st.index.client.retrieve(st.index.collection, ids=[C.point_uuid(soup_seg)], with_payload=True)[0].payload
    cat.update_access(soup.asset_id, "m5a-test", "owner revoked the declaration (test)", rights_status="needs_review")
    res = st.channel.search("the sound of opening a can of soup", {"corpus": CORPUS}, 5, 20.0, "m5a-revoked")
    bypass: Dict[str, Any] = {"index_payload_still_says": payload_before["rights_status"], "search_excluded": sorted({x["code"] for x in res.detail["excluded"]}),
                              "soup_returned": any(c.source_id == soup.asset_id for c in res.candidates)}
    fake_cand = SimpleNamespace(extra={"corpus": CORPUS, "segment_id": soup_seg})
    bypass["observer_preflight"] = st.observer.preflight(fake_cand, "can of soup")
    n_before = len(st.audio_transport.requests)
    ob = st.observer.observe(fake_cand, "can of soup", 20.0)
    bypass["observer_observe"] = {"status": ob.status, "code": (ob.error or {}).get("code"), "model_calls_made": len(st.audio_transport.requests) - n_before}
    try:
        st.media.fetch(soup_seg, st.principal)
        bypass["fetch"] = "NOT REFUSED"
    except AVAccessError as exc:
        bypass["fetch"] = exc.code
    cat.update_access(soup.asset_id, "m5a-test", "restored (test)", rights_status="declared_research_use")
    bypass["restored_search_returns_it"] = any(c.source_id == soup.asset_id for c in st.channel.search("the sound of opening a can of soup", {"corpus": CORPUS}, 5, 20.0, "m5a-restored").candidates)
    rec["derived_cannot_bypass_asset_rights"] = bypass
    rec["pass_7_derived_evidence_follows_source_access"] = bool(not bypass["soup_returned"] and bypass["search_excluded"] == ["AV_RIGHTS_BLOCKED"] and not bypass["observer_preflight"]["ok"] and bypass["observer_observe"]["status"] == "blocked"
                                                               and bypass["observer_observe"]["code"] == "AV_RIGHTS_BLOCKED" and bypass["observer_observe"]["model_calls_made"] == 0 and bypass["fetch"] == "AV_RIGHTS_BLOCKED"
                                                               and bypass["restored_search_returns_it"])
    rec["passed"] = all(rec[k] for k in rec if k.startswith("pass_"))
    rec["wall_s"] = round(time.perf_counter() - t_run, 1)
    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "m5a_accept_offline.json").write_text(json.dumps(rec, indent=1, default=str))
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    return rec


def runner_traces(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Three queries of the real second corpus through the FULL multi-channel runner (retrieve -> observer -> final reader -> grounding -> claim status) with CPU stand-ins for the models: one video with audio, one
    video without audio, one audio-only recording.  Records the manifests, reader budgets, coverage and claim statuses; the answers are the stand-in reader's and say nothing about a real model."""
    from bench import omni_av_fakes as F
    from src.omni.multichannel import MultiChannelRunner, MultiConfig

    tmp = Path(tempfile.mkdtemp(prefix="m5a_runner_"))
    st = build_stack(tmp)
    out: Dict[str, Any] = {"schema": "omni.m5a_runner_traces/v1", "models": "CPU stand-ins (PerceivingMiniCPMo, PerceivingAudioTransport, EchoReader)", "runs": []}
    for qid in ("Q1", "Q4", "Q5"):
        q = next(x for x in QUERIES if x["id"] == qid)
        reader = F.EchoReader()
        runner = MultiChannelRunner({"av": st.channel}, None, reader, MultiConfig(), av_observer=st.observer)
        r = runner.run(q["text"], [{"channel": "av", "corpus": CORPUS}], f"m5a-{qid}", 60.0)
        ents = [{"entry_id": e["entry_id"], "origin": e["origin"], "native_modality": e["native_modality"], "state_set": e["state_set"], "source_id": e["source_id"], "locator": e["locator"], "derived_from": e["derived_from"],
                 "producer": e["producer"], "acl_scope": e["acl_scope"], "license_keys": e["license_keys"], "license_status": e["license_status"]} for e in r["manifest"]["entries"]]
        out["runs"].append({"id": qid, "query": q["text"], "outcome": r["outcome"], "coverage": r["coverage"], "reader_budget": r["reader_budget"]["made"], "degraded": r["degraded"], "answer": r["answer"],
                            "claim_status": [{"sentence": c["sentence"][:160], "status": c["status"], "can_assert_as_fact": c["can_assert_as_fact"], "verification": c["verification"]} for c in (r["claim_status"] or {}).get("claims", [])],
                            "images_given_to_final_reader": len(reader.media_seen[0]) if reader.media_seen else 0, "manifest": ents, "citations": r["citations"]["valid_ids"]})
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "m5a_runner_traces.json").write_text(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    import sys

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    out = run(out_dir)
    print(json.dumps({k: v for k, v in out.items() if k.startswith("pass_") or k in ("passed", "wall_s")}, indent=1))
    tr = runner_traces(out_dir)
    print(json.dumps([{k: r[k] for k in ("id", "outcome", "coverage", "reader_budget", "images_given_to_final_reader")} for r in tr["runs"]], indent=1))
