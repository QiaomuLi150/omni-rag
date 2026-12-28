"""The staging MVP (E4): query -> retrieval -> linked lecture moments -> synchronized evidence -> reader -> grounded answer with timestamp and document citations.

One isolated entry point (``python -m src.lectures.mvp demo --mode ...``); it never touches the live gateway, the shared Qdrant (the index is an in-process folder) or any model server.

Three modes, each printing **what is real and what is simulated**:

* ``real-text``       the real lecture's transcript and notes (311 real embeddings), the 45 real query vectors from E1, a local Qdrant index, real moment assembly; the reader is simulated
                      (extractive, no model).  Not an evaluation, and **not cross-modal**: no frame vector exists until the video review clears the frames.
* ``synthetic-omni``  an original synthetic lecture (diagrams, synchronized narration audio, captions, notes), simulated vectors with the cross-modal alignment built in, a simulated
                      MiniCPM-o endpoint that checks it receives audio and video with timestamps, and a simulated reader.  Everything about it is simulated except the code path.
* ``real-omni``       real text and frame vectors and the real models.  It **refuses to start** until its prerequisites hold (cleared frames embedded, an authorization, a call budget) and is
                      never run by a test.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures.staging_index import StagingIndex  # noqa: E402
from src.lectures import av_select, avsync, reader as rd, retriever as rt, synth_course as sc  # noqa: E402
from src.lectures.moments import AssembleConfig  # noqa: E402
from src.lectures.packer import PackConfig, pack  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402
from src.lectures.schema import Kind, Unit  # noqa: E402
from src.security.principals import Principal  # noqa: E402

REAL_OMNI_PREREQUISITES = ("real frame vectors (vectors_image.npz) from E1b", "every video asset `cleared` by the human licence review", "a named authorization and a call budget",
                           "the MiniCPM-o compatibility test passed (E3 live test)")


class Blocked(RuntimeError):
    pass


@dataclass
class MVPAnswer:
    mode: str
    question: str
    labels: Dict[str, str]
    retrieval: Dict[str, Any]
    packed: Dict[str, Any]
    reader: Dict[str, Any]
    answer: Dict[str, Any]
    av: Optional[Dict[str, Any]] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__

    def render(self) -> str:
        a = self.answer
        lines = [f"MODE: {self.mode}", "  " + " | ".join(f"{k}: {v}" for k, v in self.labels.items()), f"QUESTION: {self.question}", "", f"ANSWER ({'SIMULATED' if a['simulated'] else 'REAL MODEL'}, {a['mode']}):",
                 "  " + a["text"], "", f"GROUNDED: {a['grounded']}  invalid citations: {a['invalid_citations']}  uncited: {len(a['uncited_sentences'])}  unsupported: {len(a['unsupported_claims'])}  visual-unverified: {len(a['unverified_visual_claims'])}  text-verified: {a['fully_text_supported']}", "CITATIONS:"]
        for c in a["citations"]:
            kinds = sorted({s["kind"] for s in c["sources"]})
            lines.append(f"  [{c['moment_id']}] {c['lecture_id']} {c['time']}  evidence: {', '.join(kinds)}")
            for s in c["sources"][:4]:
                where = s["section_title"] or (f"{s['t0']:.0f}-{s['t1']:.0f}s" if s["t0"] is not None else "")
                lines.append(f"      - {s['kind']} {s['unit_id']} {where}  <- {', '.join(s['asset_ids'])}  {s['source_page'] or ''}")
        if self.av:
            lines += ["", f"JOINT AUDIO-VIDEO ({self.av['mode']}, {'SIMULATED endpoint' if self.av['simulated'] else 'REAL endpoint'}, validated on real endpoint: {self.av['validated_on_real_endpoint']}):",
                      f"  request: {self.av['request']['steps']} steps = {self.av['request']['images']} frames + {self.av['request']['audio_parts']} audio parts, tags {self.av['request']['tags'][0]}..{self.av['request']['tags'][-1]}",
                      f"  reply: {self.av['text']}"]
        lines += ["", f"RETRIEVAL: {self.retrieval['label']}  channels: {', '.join(self.retrieval['channels_used'])}  candidates: {self.retrieval['n_candidates']}  duplicates removed: {len(self.retrieval['removed_duplicates'])}"]
        lines += [f"  moment {m['moment_id']} score {m['score']}  kinds {', '.join(m['kinds'])}  {len(m['links_used'])} link(s)" for m in self.retrieval["moments"]]
        lines += ["CAVEATS: " + " ; ".join(self.retrieval.get("caveats", []))]
        return "\n".join(lines)


class Pipeline:
    def __init__(self, retriever: rt.MomentRetriever, root: Path, reader: Any, principal: Principal, mode: str, labels: Dict[str, str], av_adapter: Optional[avsync.MiniCPMoAVAdapter] = None,
                 workdir: Optional[Path] = None, pack_cfg: PackConfig = PackConfig(), min_cosine: Optional[float] = None, verifier: Any = None, policy: str = "both"):
        self.retriever, self.root, self.reader, self.principal = retriever, Path(root), reader, principal
        self.mode, self.labels, self.av, self.pack_cfg = mode, labels, av_adapter, pack_cfg
        self.policy = policy                             # "both": run the text reader and, if configured, native AV; "provisional": one modality-aware choice (below)
        self.verifier = verifier                         # a FrameVerifier: enables the visual-first route
        self.min_cosine = min_cosine                   # abstain when no text candidate reaches this raw cosine (None: never; the real embedder's scale is not known yet)
        self.workdir = Path(workdir or tempfile.mkdtemp(prefix="mvp_av_"))
        self.av_windows: Dict[str, List[Any]] = {}          # lecture -> the only intervals a native audio-video clip may come from (set by a human; empty: no restriction beyond the exclusions)
        self.exclusions: Dict[str, List[Any]] = {}          # lecture -> reviewed intervals (start, end, why) that must never reach a model request
        self.lecture_ids: Optional[Sequence[str]] = None   # restrict every search to these lectures (REAL-OMNI: the individually cleared ones)

    def ask(self, question: str, qvec: Optional[np.ndarray] = None, lecture_ids: Optional[Sequence[str]] = None, workdir: Optional[Path] = None,
            user_image: Optional[Dict[str, Any]] = None) -> MVPAnswer:
        """``workdir``: where THIS request's audio-video clip files go (the service gives every request its own and removes it).  ``user_image`` (``{"path", "tokens", ...}``): the user's own picture, already
        used in ``qvec``; the reader receives it first, its tokens come out of the packer's image budget, and the question is answered text-first (no frame verification, no native audio-video)."""
        t = {}
        t0 = time.perf_counter()
        lecture_ids = lecture_ids or self.lecture_ids
        from src.lectures.visual_first import classify_query

        plan = classify_query(question)
        if user_image is not None:
            plan = type(plan)("text_first", None, "the user supplied an image: text-first retrieval with the image in the query vector; the image goes to the reader")
        t["classify"] = (time.perf_counter() - t0) * 1000
        res = None
        if plan.route == "visual_first" and self.verifier is not None:
            res = self.retriever.search_visual_first(question, qvec, self.principal, plan.visual_condition, self.verifier, lecture_ids)
            if res is None:
                plan = type(plan)("text_first", None, "visual-first found no confirmed frame: fell back to text-first")
        elif plan.route == "visual_first":
            plan = type(plan)("text_first", None, "visual-first needed but no frame verifier is configured")
        if res is None:
            res = self.retriever.search(question, qvec, self.principal, lecture_ids)
        res.caveats.insert(0, f"route: {plan.route}" + (f" (condition: {plan.visual_condition!r})" if plan.visual_condition else "") + f"; {plan.reason}")
        t["retrieve"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        cfg = self.pack_cfg
        if user_image is not None:                                                  # the user's image takes one image slot and its tokens from the budget the frames would have had
            cfg = dataclasses.replace(cfg, max_images=max(0, cfg.max_images - 1), context=cfg.context - int(user_image.get("tokens", 0)))
        packed = pack(res.assembly, cfg)
        t["pack"] = (time.perf_counter() - t0) * 1000
        self._guard_delivery(res, packed)                                               # prohibited material is refused HERE, before any reader or audio-video request is built
        t0 = time.perf_counter()
        best = max((c.cosine for c in res.candidates if c.kind != "keyframe"), default=1.0)
        policy_info: Optional[Dict[str, Any]] = None
        av = None
        if self.min_cosine is not None and qvec is not None and best < self.min_cosine:
            out = rd.ReaderOutput(rd.ABSTAIN, "abstained", True, notes=[f"best text cosine {best:.2f} < {self.min_cosine}: nothing relevant retrieved"])
        elif self.policy == "provisional":
            out, av, policy_info = self._provisional(question, res, packed, plan, workdir, user_image)
        else:
            out = self._read(question, res, packed, user_image)
        t["infer"] = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        images = bool(av) and out.mode == avsync.AV_JOINT_NATIVE
        text, repairs = out.text, []
        delivered_ids = None if images else {b["moment"] for b in packed.blocks if b["units"]} | {f.moment for f in packed.frames}      # a moment the reader was never shown cannot be cited
        if not out.simulated and not images and not out.text.startswith(rd.ABSTAIN):
            text, repairs = rd.repair_citations(out.text, res, only=delivered_ids)          # each citation must point at a delivered moment that supports its claim
        shown = [f.unit_id for f in packed.frames]
        grounded = rd.ground(text, res, out.simulated, out.mode, images_delivered=True if images else None, extra_invalid=(av or {}).get("rejected_citations", []),
                             truncated=out.truncated or bool((av or {}).get("truncated")), repairs=repairs, raw_text=out.text if repairs else None, delivered_frame_ids=None if images else shown,
                             delivered_moment_ids=delivered_ids,
                             av_clip={"moment_id": av["clip"]["moment_id"], "segments": av["clip"]["segments"]} if images else None)
        if av:                                                          # source times of an audio-video citation come from the application: the segments actually delivered
            for c in grounded.citations:
                if c["moment_id"] == av["clip"].get("moment_id"):
                    c["av_delivered_segments"] = av["clip"]["segments"]
        if repairs:                                                     # the original citations and their statuses are kept apart from the repaired ones
            grounded.original = rd.original_grounding(out.text, res, out.simulated, out.mode, images_delivered=True if images else None)
        t["postprocess"] = (time.perf_counter() - t1) * 1000                            # citation repair and grounding
        t["read"] = (time.perf_counter() - t0) * 1000
        if self.policy != "provisional" and self.av and res.evidence:
            try:
                av = self._joint(question, res, workdir)
            except AVEvidenceMismatch as exc:                      # the audio-video clip would not hold the verified event: the text reader's answer stands alone, and the reason is recorded
                av, policy_info = None, {"av_not_sent": str(exc)}
        reader_d = {"raw_output": out.text, "mode": out.mode, "simulated": out.simulated, "notes": out.notes, "model": out.model, "prompt_tokens": out.prompt_tokens_estimate, "truncated": grounded.truncated,
                    "finish_reason": out.finish_reason, "completion_tokens": out.completion_tokens}
        if policy_info:
            reader_d["policy"] = policy_info
        return MVPAnswer(self.mode, question, self.labels, {k: v for k, v in res.to_dict().items() if k != "candidates"} | {"n_candidates": len(res.candidates)},
                         packed.to_dict(), reader_d, grounded.__dict__, av, {k: round(v, 2) for k, v in t.items()})

    def _guard_delivery(self, res: rt.RetrievalResult, packed: Any) -> None:
        """Tripwire before inference: every timed unit and every frame about to be sent is checked against the reviewed excluded intervals (frames with the same 0.5 s margin as a clip).  The index
        already omits excluded units, so this never fires unless something upstream failed; if it does, nothing is sent to any model."""
        sent = {u for b in packed.blocks for u in b["units"]}
        for m in res.evidence:
            for u in m["units"]:
                if u["unit_id"] in sent and u.get("t0") is not None:
                    hit = interval_exclusion(self.exclusions, u["lecture_id"], u["t0"], u["t1"])
                    if hit:
                        raise ExcludedInterval(f"unit {u['unit_id']} ({u['t0']:.1f}-{u['t1']:.1f} s) overlaps a reviewed excluded interval ({hit}): nothing was sent to any model")
        for f in packed.frames:
            hit = interval_exclusion(self.exclusions, f.unit_id.split(":")[0], f.t - EXCLUSION_MARGIN_S, f.t + EXCLUSION_MARGIN_S)
            if hit:
                raise ExcludedInterval(f"frame {f.unit_id} ({f.t:.1f} s) is within the margin of a reviewed excluded interval ({hit}): nothing was sent to any model")

    def _read(self, question: str, res: rt.RetrievalResult, packed: Any, user_image: Optional[Dict[str, Any]] = None):
        if user_image is None:
            return self.reader.read(question, res, packed)
        return self.reader.read(question, res, packed, user_image=user_image["path"])

    def _provisional(self, question: str, res: rt.RetrievalResult, packed: Any, plan: Any, workdir: Optional[Path] = None, user_image: Optional[Dict[str, Any]] = None):
        out, av, info = self._provisional_choice(question, res, packed, plan, workdir, user_image)
        info.update(self._modality_log(res, packed, plan, out, av, info))
        return out, av, info

    @staticmethod
    def _modality_log(res, packed, plan, out, av, info) -> Dict[str, Any]:
        """What the policy logs for every answer: the selected model, the modalities the question needs, the fallback taken, and the modalities actually delivered to the model."""
        kinds = {u["kind"] for e in res.evidence for u in e["units"]}
        names = {"transcript_window": "speech (transcript)", "notes_section": "lecture notes", "keyframe": "board/visual"}
        required = sorted(set(names[k] for k in kinds if k in names) | ({"board/visual", "original audio"} if plan.route == "visual_first" else set()))
        native = bool(av)
        if native:                       # the audio-video request carries only the clip's pictures and sound: the retrieved transcript text and notes are NOT sent to MiniCPM-o
            delivered = ["board/visual (images: one frame per second of the clip)", "original audio (waveform)", "speech (as audio, not as transcript text)"]
            missing = sorted(({"lecture notes"} if "lecture notes" in required else set()))
            not_sent = sorted({names[k] for k in kinds if k in names and k != "keyframe"})
        else:
            delivered = sorted(({names[k] for k in kinds if k in names and k != "keyframe"}) | ({"board/visual (images)"} if packed.frames else set()))
            missing = sorted(set(required) - set(delivered) - ({"board/visual"} if "board/visual (images)" in delivered else set()))
            not_sent = []
        return {"selected_model": out.model if native else (os.environ.get("GENERATION_MODEL_ID", "Qwen3.8-27B") if info.get("chosen") == "qwen_text_frames" and not out.simulated else out.model), "required_modalities": required,
                "fallback": info["degraded"][0] if info.get("degraded") else ("abstained after a reader failure" if info.get("failures") and out.mode == "abstained-after-failure" else None),
                "delivered_modalities": delivered, "retrieved_but_not_sent_to_the_model": not_sent, "images_delivered": len(packed.frames), "missing_modalities": missing}

    def _provisional_choice(self, question: str, res: rt.RetrievalResult, packed: Any, plan: Any, workdir: Optional[Path] = None, user_image: Optional[Dict[str, Any]] = None):
        """The provisional, UNVALIDATED modality-aware reader policy (from limited synthetic evidence): a question whose anchor is a visual event and whose answer is spoken content
        (the visual-first route) needs the original audio synchronized with the frames, so it goes to native audio-video; everything else goes to Qwen with the text and frames.
        Nothing is dropped silently: if native audio-video is wanted but unavailable or fails, the answer is Qwen text+frames and the policy record says the audio was represented by its
        transcript (``degraded``); a failure of the chosen reader is recorded and the answer abstains.  Decided from the route and the evidence kinds, never from wording or fixtures."""
        wants_av = plan.route == "visual_first"
        info: Dict[str, Any] = {"name": "provisional modality-aware policy (unvalidated)", "wants_native_av": wants_av, "degraded": [], "failures": []}
        if wants_av and self.av and res.evidence:
            try:
                av = self._joint(question, res, workdir)
            except Exception as exc:
                av = None
                info["failures"].append(f"native audio-video failed: {type(exc).__name__}: {exc}"[:300])
            if av:
                info["chosen"] = "native_av"
                info["reason"] = "visual-event-to-speech question: the original audio synchronized with the frames"
                return rd.ReaderOutput(av["text"], avsync.AV_JOINT_NATIVE, av["simulated"], "MiniCPM-o", 0, notes=["native joint audio-video (per-message layout)"], truncated=av.get("truncated", False),
                                       finish_reason=av.get("finish_reason")), av, info
            info["degraded"].append("native audio-video wanted but unavailable: the audio is represented by its transcript (TF_FALLBACK)")
        elif wants_av:
            info["degraded"].append("native audio-video wanted but not configured: the audio is represented by its transcript (TF_FALLBACK)")
        info["chosen"] = "qwen_text_frames"
        info["reason"] = "text, frames and notes evidence" if not wants_av else "fallback for a visual-event-to-speech question"
        try:
            out = self._read(question, res, packed, user_image)
        except Exception as exc:
            info["failures"].append(f"reader failed: {type(exc).__name__}: {exc}"[:300])
            out = rd.ReaderOutput(rd.ABSTAIN, "abstained-after-failure", True, notes=["the chosen reader failed: abstaining, not guessing"])
        return out, None, info


    def clip_window(self, lecture_id: str, t0: float, t1: float) -> Optional[Any]:
        """The longest interval of the moment (at most 20 s from its start) that lies inside the approved audio-video windows (if any are set) and outside every reviewed excluded or unresolved
        interval (widened by EXCLUSION_MARGIN_S each side); None if it is shorter than MIN_CLIP_S.  A clip is trimmed around an excluded interval, never sent across it."""
        segs = [(t0, min(t1, t0 + 20.0))]
        wins = self.av_windows.get(lecture_id)
        if wins:
            segs = [(max(segs[0][0], a), min(segs[0][1], b)) for a, b in wins if min(segs[0][1], b) > max(segs[0][0], a)]
        for xa, xb, _ in self.exclusions.get(lecture_id, []):
            xa, xb = xa - EXCLUSION_MARGIN_S, xb + EXCLUSION_MARGIN_S
            cut = []
            for a, b in segs:
                if xb <= a or xa >= b:
                    cut.append((a, b))
                    continue
                if xa > a:
                    cut.append((a, xa))
                if xb < b:
                    cut.append((xb, b))
            segs = cut
        segs = [(a, b) for a, b in segs if b - a >= MIN_CLIP_S]
        return max(segs, key=lambda x: x[1] - x[0]) if segs else None

    def _joint(self, question: str, res: rt.RetrievalResult, workdir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
        top = next((e for e in res.evidence if not e.get("standalone")), None)      # a standalone notes moment has no video time to cut a clip from
        if top is None:
            return None
        lecture = top["lecture_id"]
        anchors = av_select.anchors_of(top)
        segs = av_select.plan_segments(top["t0"], top["t1"], anchors, self.av_windows.get(lecture), self.exclusions.get(lecture, []), EXCLUSION_MARGIN_S,
                                       lead_s=AV_LEAD_S, max_total_s=AV_MAX_CLIP_S, min_total_s=MIN_CLIP_S, extend_s=AV_MAX_CLIP_S if self.av_windows.get(lecture) else 0.0)
        if segs is None:
            raise ExcludedInterval(f"no excerpt of at least {MIN_CLIP_S:.0f} s of {lecture} {top['t0']:.0f}-{top['t1']:.0f} s lies outside the reviewed excluded intervals and inside the approved audio-video windows: not sent")
        planned = av_select.clip_consistency(top["t0"], top["t1"], anchors, segs)
        if not planned["ok"]:                                          # the clip was moved away from the event that justified it: nothing is assembled or sent
            raise AVEvidenceMismatch(planned["reason"])
        video = next((self.root / a["asset_id"].split(":")[0] / "lecture.mp4" for u in top["units"] for a in u["assets"] if a["role"] == "video"), None)
        if video is None or not video.exists():
            video = next((p for p in (self.root / lecture).glob("*.mp4")), None)
        if video is None:
            return None
        clip = avsync.assemble_clip_segments(video, segs, (workdir or self.workdir) / top["moment_id"].replace("@", "_"), lecture, question_tokens=len(question.split()) * 2)
        consistency = av_select.clip_consistency(top["t0"], top["t1"], anchors, [(st.t0, st.t1) for st in clip.steps])
        if not consistency["ok"]:                                    # what was actually cut (steps can be dropped to fit the context) must still hold the event
            raise AVEvidenceMismatch(consistency["reason"])
        clip.citation_id = top["moment_id"]                          # the identifier the application made; the model copies it, the application supplies the source times
        for st in clip.steps:                                           # the media as actually cut: every second against the reviewed intervals, not the plan
            hit = interval_exclusion(self.exclusions, lecture, st.t0, st.t1)
            if hit:
                raise ExcludedInterval(f"the assembled clip step {st.t0:.2f}-{st.t1:.2f} s overlaps a reviewed excluded interval ({hit}): not sent")
        r = self.av.answer(clip, question)
        text, log, rejected = avsync.resolve_av_citations(r.text, clip)
        bad = [t for t in r.cited_times if not any(st.t0 - 1 <= t <= st.t1 + 1 for st in clip.steps)]      # tags are whole seconds
        return {"mode": r.mode, "simulated": r.simulated, "validated_on_real_endpoint": r.validated_on_real_endpoint, "request": r.request, "text": text, "raw_text": r.text,
                "cited_times": r.cited_times, "cited_times_outside_clip": bad, "citation_resolution": log, "rejected_citations": rejected,
                "truncated": bool((r.detail or {}).get("truncated")), "finish_reason": (r.detail or {}).get("finish_reason"),
                "clip": {"moment_id": top["moment_id"], "t0": clip.t0, "t1": clip.t1, "segments": [list(x) for x in clip.segments], "anchors": anchors, "moment": [top["t0"], top["t1"]], "beyond_moment_s": round(max(0.0, clip.t1 - top["t1"]), 3), "dropped": clip.dropped_steps,
                         "duration_s": clip.duration(), "exclusion_margin_s": EXCLUSION_MARGIN_S, "consistency": consistency},
                "delivered": (r.detail or {}).get("manifest") or clip.manifest()}


MIN_CLIP_S = 6.0               # a shorter excerpt is not worth a native audio-video request
AV_LEAD_S = 3.0                # the excerpt starts this long before the verified visual event
AV_MAX_CLIP_S = 40.0           # about 40 one-second steps: well inside the 8,192-token context (see avsync.max_steps)
EXCLUSION_MARGIN_S = 0.5       # reviewed intervals are widened by this much each side when a clip is trimmed (caption timing is not exact)


class AVEvidenceMismatch(RuntimeError):
    """The audio-video clip that could be delivered does not contain the event that justified selecting it: it is not sent and the caller falls back (or says the evidence is insufficient)."""


class ExcludedInterval(RuntimeError):
    """A request would carry a source interval that the human review excluded or left unresolved."""


def lecture_exclusions(root: Path) -> Dict[str, List[Any]]:
    """{lecture_id: [(start_s, end_s, why)]}: the excluded and unresolved concerns of complete, cleared human reviews (an accepted concern stays in) plus the confirmed exclusions (``confirmed_exclusions.json``)."""
    from src.lectures import licensecheck

    reviews = licensecheck.load_reviews(Path(root) / "reviews.json")
    confirmed = licensecheck.load_confirmed_exclusions(root)
    out = {}
    for asset in sorted(set(reviews) | set(confirmed)):
        iv = licensecheck.all_exclusion_intervals(Path(root), reviews, asset)
        if iv:
            out[asset.split(":")[0]] = iv
    return out


def interval_exclusion(exclusions: Dict[str, List[Any]], lecture_id: str, t0: float, t1: float) -> Optional[str]:
    for a, b, why in exclusions.get(lecture_id, []):
        if t0 < b and t1 > a:
            return f"{a:.0f}-{b:.0f} s, {why}"
    return None


# ---------------------------------------------------------------------------
# mode builders
# ---------------------------------------------------------------------------

def load_units(root: Path) -> List[Unit]:
    return [Unit.from_payload(json.loads(l)) for f in sorted((Path(root) / "_derived").glob("*/units.jsonl")) for l in f.read_text().splitlines() if l.strip()]


def build_synthetic_omni(workdir: Path) -> "tuple[Pipeline, Callable[[str], np.ndarray], Any]":
    workdir = Path(workdir)
    root = sc.build(workdir / "course")
    units = load_units(root)
    sim = sc.SimConcept()
    idx = StagingIndex.build_from_arrays(units, sim.vectors_for(units), workdir / "index")
    manifest = CorpusManifest.read(root / "manifest.json")
    retriever = rt.MomentRetriever(idx, rt.SYNTHETIC_OMNI, manifest, AssembleConfig(pad_s=0.5, cluster_gap_s=1.0, min_overlap_s=3.0))      # a 40 s course with 10 s windows: no padding into the neighbour
    by_id = {u.item_id: u for u in units}
    oracle = lambda uid: sc.SEGMENTS[min(int(by_id[uid].start_timestamp // sc.SEG_S), len(sc.SEGMENTS) - 1)].board_fact
    labels = {"retrieval": "SIMULATED vectors (cross-modal alignment built in), real local Qdrant + real moment assembly", "reader": "SIMULATED (extractive, board facts from the fixture's table)",
              "joint AV": "SIMULATED MiniCPM-o endpoint (checks that audio and video arrive with timestamps)"}
    pipe = Pipeline(retriever, root, rd.SimulatedReader(oracle), Principal("demo", frozenset({sc.ACL_SCOPE})), "SYNTHETIC-OMNI", labels,
                    avsync.MiniCPMoAVAdapter(avsync.MockMiniCPMo(segment_of_audio=sc.segment_of_audio), simulated=True), workdir / "av", min_cosine=0.3)
    return pipe, (lambda q: sim.text(q, "q:" + q)), idx


def real_queries(root: Path, e1_out: Path) -> Dict[str, np.ndarray]:
    from bench.lecturebench.staging import weak_label_questions

    qs, embed = weak_label_questions(root, e1_out)
    return {q.question: embed(q.question) for q in qs}


def build_real_text(root: Path, e1_out: Path, index_dir: Path) -> "tuple[Pipeline, Dict[str, np.ndarray], Any]":
    root, e1_out = Path(root), Path(e1_out)
    if not (e1_out / "vectors_text.npz").exists():
        raise Blocked(f"no {e1_out}/vectors_text.npz: E1b has not produced real text vectors here")
    if (e1_out / "vectors_image.npz").exists():
        z = np.load(e1_out / "vectors_image.npz", allow_pickle=False)
        leaked = sorted(set(z["lecture"].tolist()) & set(lecture_clearance(root)[1])) if "lecture" in z.files else ["unknown (no lecture column)"]
        if leaked:
            raise Blocked("frame vectors exist for lectures that are not cleared: refusing to index them (" + ", ".join(leaked) + ")")
    idx = StagingIndex.build(root, e1_out, index_dir, exclude=lambda u: u.kind == Kind.KEYFRAME)       # REAL-TEXT is text only, whatever frame vectors exist
    manifest = CorpusManifest.read(root / "manifest.json")
    retriever = rt.MomentRetriever(idx, rt.REAL_TEXT, manifest, floor=0.8)
    labels = {"retrieval": "REAL text vectors (transcript + notes), REAL query vectors from E1, real local Qdrant, real moment assembly; NO frame vectors: not cross-modal",
              "reader": "SIMULATED (extractive, no model)", "evaluation": "none: this is a demonstration, not a measurement"}
    pipe = Pipeline(retriever, root, rd.SimulatedReader(), Principal("demo", frozenset({"course:ocw6006s20"})), "REAL-TEXT", labels)
    return pipe, real_queries(root, e1_out), idx


def lecture_clearance(root: Path) -> "tuple[List[str], Dict[str, str]]":
    """(lectures whose video is cleared by a recorded human review, {lecture: why not}) for every lecture that has frames; decided per video, never per corpus."""
    from bench import e1_embed as e1

    plan = e1.build_plan(Path(root))
    gate = e1.license_gate(Path(root), plan)
    lectures = sorted({i.lecture_id for i in plan.items if i.group == "image"} | {a.split(":")[0] for a in gate})
    gated = {a.split(":")[0]: why for a, why in gate.items()}
    return [l for l in lectures if l not in gated], gated


def real_omni_blockers(root: Path, e1_out: Path, lectures: Optional[Sequence[str]] = None) -> List[str]:
    """What stops REAL-OMNI on ``lectures`` (default: every individually cleared lecture).  One cleared lecture is enough; nothing about the others is needed, except that no frame
    vector of an uncleared lecture may exist in the folder."""
    root, e1_out = Path(root), Path(e1_out)
    cleared, gated = lecture_clearance(root)
    out = []
    want = list(lectures) if lectures else cleared
    for l in want:
        if l in gated:
            out.append(f"lecture {l} is not cleared by the human review: {gated[l]}")
        elif l not in cleared:
            out.append(f"lecture {l} has no video in the plan")
    if not want:
        out.append("no lecture is cleared by the human review: " + "; ".join(f"{l}: {w[:80]}" for l, w in sorted(gated.items())))
    f = e1_out / "vectors_image.npz"
    if not f.exists():
        out.append("no real frame vectors: " + REAL_OMNI_PREREQUISITES[0])
    else:
        z = np.load(f, allow_pickle=False)
        have = set(z["lecture"].tolist()) if "lecture" in z.files else set()
        leaked = sorted(have & set(gated))
        if leaked:
            out.append("frame vectors of uncleared lectures are present: " + ", ".join(leaked))
        out += [f"no frame vectors for the cleared lecture {l}" for l in want if l in cleared and l not in have]
    return out


class BudgetExhausted(RuntimeError):
    pass


class CallBudget:
    """A hard cap on live model calls (embedding and generation) for one REAL-OMNI session; every call is logged."""

    def __init__(self, n: int, per_kind: Optional[Dict[str, int]] = None):
        self.left, self.log = n, []
        self.per_kind = dict(per_kind) if per_kind else None            # e.g. {"embed_text": 3, "generate": 4, "minicpmo": 1}: a cap per service as well as in total

    def spend(self, kind: str) -> None:
        if self.left <= 0:
            raise BudgetExhausted(f"call budget used up before the {kind} call")
        if self.per_kind is not None and self.log.count(kind) >= self.per_kind.get(kind, 0):
            raise BudgetExhausted(f"the authorized {kind} calls ({self.per_kind.get(kind, 0)}) are used up")
        self.left -= 1
        self.log.append(kind)


class BudgetedProvider:
    def __init__(self, provider: Any, budget: CallBudget):
        self.provider, self.budget = provider, budget

    def embed_text(self, texts, instruction=None):
        self.budget.spend("embed_text")
        return self.provider.embed_text(texts, instruction=instruction)

    def generate(self, prompt, media=None, max_tokens=160, **kw):
        self.budget.spend("generate")
        return self.provider.generate(prompt, media=media, max_tokens=max_tokens, **kw)


def build_real_omni(root: Path, e1_out: Path, index_dir: Path, authorized_by: str, max_model_calls: int, provider: Any = None, scope: str = "course:ocw6006s20", floor: float = 0.8, policy: str = "provisional", lectures: Optional[Sequence[str]] = None,
                     use_verifier: bool = False, av_transport: Any = None, per_kind: Optional[Dict[str, int]] = None):
    """The REAL-OMNI pipeline: real text and frame vectors in the local index, the real question embedder and the real Qwen reader behind a call budget.  It refuses unless the frame
    vectors exist, every video is cleared by a recorded human review, and an authorization and a budget are given.  Returns ``(pipeline, embed, index, budget)``; nothing is called here."""
    blockers = real_omni_blockers(root, e1_out, lectures)
    if not authorized_by.strip() or max_model_calls < 1:
        blockers.append("no named authorization and call budget (--authorized-by NAME --max-model-calls N)")
    if blockers:
        raise Blocked("REAL-OMNI is not available yet:\n  - " + "\n  - ".join(blockers) + "\n  prerequisites: " + "; ".join(REAL_OMNI_PREREQUISITES))
    if provider is None:
        from src.gateway.vllm_provider import VLLMProvider

        provider = VLLMProvider()
    budget = CallBudget(max_model_calls, per_kind)
    bp = BudgetedProvider(provider, budget)
    exclusions = lecture_exclusions(root)
    timed = lambda u: u.start_timestamp is not None and u.end_timestamp is not None
    idx = StagingIndex.build(root, e1_out, index_dir, exclude=lambda u: timed(u) and bool(interval_exclusion(exclusions, u.lecture_id, u.start_timestamp, u.end_timestamp)))
    manifest = CorpusManifest.read(Path(root) / "manifest.json")
    retriever = rt.MomentRetriever(idx, rt.REAL_OMNI, manifest, floor=floor)
    labels = {"retrieval": "REAL text and frame vectors, real local Qdrant, real moment assembly", "reader": f"REAL {os.environ.get('GENERATION_MODEL_ID', 'Qwen3.8-27B')} via the shared server, call budget {max_model_calls}",
              "question embedding": "REAL embedder (one call per question)", "authorized by": authorized_by}
    av = None
    if av_transport is not None:                                    # native audio-video: every POST spends from the same budget
        class _Counted:
            def post(self, payload):
                budget.spend("minicpmo")
                return av_transport.post(payload)

        av = avsync.MiniCPMoAVAdapter(_Counted(), simulated=False, real_endpoint=True, layout="per_message")
        labels["native audio-video"] = "REAL MiniCPM-o 4.5, per-message layout (provisional policy: visual-event-to-speech questions)"
    verifier = None
    if use_verifier:
        from src.lectures.visual_first import QwenFrameVerifier

        verifier = QwenFrameVerifier(bp, Path(root))
        labels["visual-first"] = "Qwen verifies candidate frames against the visual condition (one request per visual-first question)"
    pipe = Pipeline(retriever, Path(root), rd.QwenFramesReader(bp, Path(root)), Principal("demo", frozenset({scope})), "REAL-OMNI", labels, av, verifier=verifier)
    pipe.policy = policy
    pipe.exclusions = exclusions
    pipe.lecture_ids = list(lectures) if lectures else lecture_clearance(root)[0]
    labels["excluded intervals"] = "; ".join(f"{l}: {len(v)}" for l, v in sorted(exclusions.items())) or "none recorded"
    labels["lectures"] = ", ".join(pipe.lecture_ids) + " (individually cleared; others are not searched)"

    def embed(question: str) -> np.ndarray:
        from src.lectures.staging_index import QUERY_INSTRUCTION

        return np.asarray(bp.embed_text([question], instruction=QUERY_INSTRUCTION).vectors[0], dtype=np.float64)

    return pipe, embed, idx, budget


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["demo"])
    ap.add_argument("--mode", choices=["real-text", "synthetic-omni", "real-omni"], default="synthetic-omni")
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    ap.add_argument("--e1-out", type=Path, default=None)
    ap.add_argument("--question", default=None)
    ap.add_argument("--query-id", type=int, default=None, help="real-text: index of one of the real stored E1 queries")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--max-model-calls", type=int, default=0)
    a = ap.parse_args(argv)
    e1_out = a.e1_out or a.root / "_e1"
    work = Path(tempfile.mkdtemp(prefix="mvp_"))
    try:
        if a.mode == "real-omni":
            pipe, embed, idx, budget = build_real_omni(a.root, e1_out, work / "index", a.authorized_by, a.max_model_calls)
            question = a.question or "How does the lecturer's diagram relate to what is being said?"
            ans = pipe.ask(question, embed(question))
            idx.close()
            print(json.dumps(ans.to_dict(), indent=1, default=str) if a.json else ans.render() + f"\nMODEL CALLS: {budget.log} (budget left {budget.left})")
            return 0
        if a.mode == "real-text":
            pipe, queries, idx = build_real_text(a.root, e1_out, work / "index")
            texts = sorted(queries)
            question = a.question if a.question in queries else (texts[a.query_id % len(texts)] if a.query_id is not None else next((t for t in texts if "hash" in t.lower()), texts[0]))
            qvec = queries.get(question)
            if a.question and a.question not in queries:
                question, qvec = a.question, None            # free text: no embedder is called, so the lexical channel only
        else:
            pipe, embed, idx = build_synthetic_omni(work)
            question = a.question or "how many slots does the hash table drawn on the board have, and why do the chains stay short?"
            qvec = embed(question)
        ans = pipe.ask(question, qvec)
        idx.close()
    except Blocked as e:
        print(str(e), file=sys.stderr)
        return 3
    print(json.dumps(ans.to_dict(), indent=1, default=str) if a.json else ans.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
