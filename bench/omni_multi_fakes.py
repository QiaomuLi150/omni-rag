"""CPU-only stand-ins and a ready-made stack for the multi-channel workflow (M4).  Nothing here calls a service.

* ``FakeDocumentBackend``   returns controller-shaped retrieval-only output ranked by word overlap, counts its calls.
* ``ScriptedMiniCPMo``      a lecture AV endpoint that "perceives" the synthetic course: from the decoded AUDIO of a step it knows which segment is playing and reports that segment's BOARD fact (which is
                            in the pictures only) and spoken line, one observation per line with a time tag.  The facts exist nowhere else in the stack, so a fact in the final answer proves the path.
* ``ExtractiveReader``      a final reader that can only quote what its prompt contains (so "the fact is in the answer" means "the fact was delivered"), citing the id of each block it quotes.
* ``build_stack``           the real ``LectureChannel`` + the real ``LectureObserver`` (frozen ``Pipeline._joint``) on the synthetic course, the fake document backend and the extractive reader.

The synthetic course is the lecture backend's own test fixture (SIMULATED vectors).  Nothing here says anything about retrieval or answer quality of the real system.
"""

from __future__ import annotations

import re
import tempfile

import numpy as np
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from src.lectures import avsync, mvp, synth_course as sc
from src.omni.channels import DocumentChannel, LectureChannel
from src.omni.multichannel import LectureObserver, MultiChannelRunner, MultiConfig

DOC_FACT = "the table should be resized when the load factor exceeds 0.75"
DOC_PAGES = [
    {"candidate_id": "docA_p12", "source_id": "dsnotes", "page_number": 12, "modality": "PDF_PAGE", "image_path": "pages/dsnotes_012.png",
     "text": "Hash table maintenance. In practice " + DOC_FACT + ", because longer chains slow every lookup. Rehashing doubles the number of slots."},
    {"candidate_id": "docA_p3", "source_id": "dsnotes", "page_number": 3, "modality": "PDF_PAGE", "image_path": "pages/dsnotes_003.png",
     "text": "Binary search trees keep keys ordered. A tree of n nodes has height at least log n."},
    {"candidate_id": "docB_p1", "source_id": "unrelated", "page_number": 1, "modality": "PDF_PAGE", "image_path": None,
     "text": "Quarterly revenue rose by four percent while operating costs stayed flat across all regions."},
]


def _words(t: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]{4,}", (t or "").lower())}


class FakeDocumentBackend:
    """``run_retrieval`` of ``DocumentChannel`` over a few pages per scope; ranks by distinct question-word overlap (ties: input order)."""

    def __init__(self, scopes: Optional[Dict[str, List[Dict[str, Any]]]] = None, delay_s: float = 0.0, raises: Optional[BaseException] = None, outcome: str = "ANSWERED_SUPPORTED"):
        self.scopes = scopes if scopes is not None else {"dsnotes": list(DOC_PAGES)}
        self.calls: List[Dict[str, Any]] = []
        self.delay_s, self.raises, self.outcome = delay_s, raises, outcome

    def __call__(self, query: str, scope: str, deadline_s: float, request_id: str, opts: Dict[str, Any], attachments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.calls.append({"query": query, "scope": scope, "deadline_s": deadline_s, "opts": dict(opts), "request_id": request_id, "attachments": dict(attachments) if attachments else None})
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.raises is not None:
            raise self.raises
        q = _words(query)
        scored = sorted(((len(q & _words(p["text"])), -i, p) for i, p in enumerate(self.scopes.get(scope, []))), key=lambda x: (x[0], x[1]), reverse=True)
        ev = [dict(p, reranker_score=round(0.9 - 0.1 * k, 3), first_stage_rank=k + 1) for k, (s, _, p) in enumerate(scored) if s > 0][: int(opts.get("max_evidence_segments") or 5)]
        return {"outcome": self.outcome, "evidence": ev, "answer": "Retrieved (retrieval_only mode)", "telemetry": {"stage_ledger": [], "primary_failure_reason": "NONE"}}


class ScriptedMiniCPMo(avsync.MockMiniCPMo):
    """Answers like a perceiving model would for the synthetic course: the board fact and the spoken line of the segment whose audio it hears, with the time tag of the first step."""

    def __init__(self, **kw: Any):
        super().__init__(segment_of_audio=sc.segment_of_audio, **kw)

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        base = super().post(payload)
        req = self.requests[-1]
        seg = max(set(req["heard_segments"]), key=req["heard_segments"].count)
        s = sc.SEGMENTS[min(max(seg, 0), len(sc.SEGMENTS) - 1)]
        tags = req["tags"]
        t0, t1 = (tags[0][3:-1], tags[-1][3:-1]) if tags else ("0:00", "0:00")
        text = f"- Seen: the board shows {s.board_fact} [t={t0}]\n- Heard: {s.speech} [t={t1}]"
        self.captured = getattr(self, "captured", []) + [self._stats(payload)]
        base["choices"][0]["message"]["content"] = text
        return base


def _stats(self, payload):
    """What the endpoint actually received, as numbers: per step the audio RMS and the picture's pixel spread, and the last text part (the prompt)."""
    import base64
    import cv2
    import wave

    rms, spread, last = [], [], None
    for m in payload["messages"]:
        for p in m["content"]:
            if p.get("type") == "audio_url":
                with wave.open(p["audio_url"]["url"]) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
                rms.append(float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0)
            elif p.get("type") == "image_url":
                img = cv2.imdecode(np.frombuffer(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
                spread.append(float(img.std()))
            elif p.get("type") == "text":
                last = p["text"]
    return {"audio_rms": rms, "picture_std": spread, "prompt_tail": last}


ScriptedMiniCPMo._stats = _stats


class ExtractiveReader:
    """Quotes the blocks of the prompt that share words with the question, each followed by its id.  A block that is not in the prompt cannot appear in the answer."""

    def __init__(self, delay_s: float = 0.0, raises: Optional[BaseException] = None, cite: bool = True, cite_invalid: bool = False):
        self.prompts: List[str] = []
        self.delay_s, self.raises, self.cite, self.cite_invalid = delay_s, raises, cite, cite_invalid
        self.lock = threading.Lock()

    def read(self, prompt: str, media: Optional[List[str]] = None) -> Dict[str, Any]:
        with self.lock:
            self.prompts.append(prompt)
        if self.delay_s:
            time.sleep(self.delay_s)
        if self.raises is not None:
            raise self.raises
        q = _words(re.search(r"Question: (.*)\n", prompt).group(1))
        out = []
        for m in re.finditer(r"^(SOURCE TEXT|OBSERVATION) \[([^\]]+)\][^\n]*?: (.*?)(?=\n\n|\Z)", prompt, re.M | re.S):
            kind, bid, body = m.group(1), m.group(2), m.group(3)
            if q & _words(body):
                sentence = " ".join(body.split())[:400].rstrip(".")
                out.append(("The lecture clip was observed to show or say: " if kind == "OBSERVATION" else "") + sentence + ("." if not sentence.endswith(".") else "") + (f" [{bid}]" if self.cite else ""))
        if self.cite_invalid:
            out.append("An extra claim. [made-up-id]")
        if "No evidence was available" in prompt:
            out.append("Some of what was asked is unavailable because a source returned no evidence.")
        return {"text": " ".join(out) or "The evidence does not answer the question.", "model": "extractive-fake", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}


def build_stack(tmp: Path, config: Optional[MultiConfig] = None, doc: Optional[FakeDocumentBackend] = None, reader: Optional[ExtractiveReader] = None, observer: Optional[Any] = "default",
                with_av: bool = True, doc_scopes=("dsnotes",), av_transport: Optional[Any] = None):
    """Returns ``(runner, handles)``.  The lecture side is the REAL ``LectureChannel`` over the synthetic course's real retriever; the observer is the REAL ``LectureObserver`` over the real ``Pipeline._joint`` with a scripted AV endpoint."""
    pipe, embed, idx = mvp.build_synthetic_omni(Path(tmp) / "course")
    transport = av_transport or ScriptedMiniCPMo()
    service = SimpleNamespace(retriever=pipe.retriever, principal=pipe.principal, index=idx, lecture_ids=sorted({u.lecture_id for u in idx.units.values()}), settings=SimpleNamespace(root=pipe.root),
                              av_transport=transport if with_av else None, workdir_base=Path(tempfile.mkdtemp(prefix="obs_base_", dir=str(tmp))), exclusions={}, av_windows={})
    doc = doc or FakeDocumentBackend()
    reader = reader or ExtractiveReader()
    channels = {"document": DocumentChannel(doc, doc_scopes), "lecture": LectureChannel(lambda: service, embed_query=lambda svc, q: embed(q))}
    obs = LectureObserver(lambda: service, max_keyframes=0) if observer == "default" else observer
    runner = MultiChannelRunner(channels, obs, reader, config or MultiConfig())
    return runner, SimpleNamespace(pipe=pipe, idx=idx, service=service, doc=doc, reader=reader, transport=transport, lecture_ids=service.lecture_ids, close=idx.close)


# ------------------------------------------------------------------------------------------------- the speech fixture course on the CPU (M4.2)
SPEECH_COURSE = Path(__file__).resolve().parents[1] / "data" / "lectures" / "_speech_course"
BOX_COLOURS = {"A": ("green", (60, 200, 90)), "B": ("orange", (40, 150, 255)), "C": ("red", (60, 60, 230)), "D": ("blue", (230, 120, 40))}      # BGR, as drawn by synth_speech_course


def arrow_letter(img) -> Optional[Dict[str, Any]]:
    """Which box the white arrow of the speech fixture's frame points at, read from the PIXELS (no model): the arrow's column against the centroids of the four coloured boxes.  None if there is no arrow.
    ``margin`` = how much nearer the chosen box is than the next one (pixels): the relationship is unambiguous when it is large."""
    import cv2

    img = np.asarray(img)
    h, w = img.shape[:2]
    top = img[int(0.2 * h):int(0.42 * h)]
    white = (top > 225).all(axis=2)
    if white.sum() < 20:
        return None
    ax = float(np.nonzero(white)[1].mean())
    cents = {}
    for k, (name, bgr) in BOX_COLOURS.items():
        m = (np.abs(img.astype(int) - np.array(bgr)) < 28).all(axis=2)
        m[: int(0.42 * h)] = False
        if m.sum() > 50:
            cents[k] = float(np.nonzero(m)[1].mean())
    if len(cents) < 2:
        return None
    order = sorted(cents, key=lambda k: abs(cents[k] - ax))
    return {"box": order[0], "colour": BOX_COLOURS[order[0]][0], "arrow_x": round(ax, 1), "margin": round(abs(cents[order[1]] - ax) - abs(cents[order[0]] - ax), 1)}


class CaptionHearingMiniCPMo:
    """A stand-in endpoint for the speech course: it 'hears' the narration by reading the captions at the original lecture time of each step (the per-step ``[t=m:ss]`` tag the frozen builder inserts), reports
    NOTHING when the audio it received is silent, and reports a deliberately WRONG picture line ('arrow points to box C', as in the real failures) so that only the delivered frames can give the right box."""

    def __init__(self):
        from src.omni import clip_select as cs

        self.cues = cs.parse_vtt((SPEECH_COURSE / "SPK1" / "captions.vtt").read_text())
        self.requests: List[Dict[str, Any]] = []

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import wave

        parts = [p for m in payload["messages"] for p in m["content"]]
        tags, rms = [], []
        for p in parts:
            if p.get("type") == "text" and p["text"].startswith("[t="):
                mm = re.match(r"\[t=(\d+):(\d+)\]", p["text"])
                tags.append(int(mm.group(1)) * 60 + int(mm.group(2)))
            elif p.get("type") == "audio_url":
                with wave.open(p["audio_url"]["url"]) as w:
                    x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(float)
                rms.append(float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0)
        self.requests.append({"tags": tags, "audio_rms": rms, "prompt": parts[-1].get("text", "") if parts else ""})
        lines, said = [], set()
        for t, r in zip(tags, rms):
            cue = next((c for c in self.cues if c.t0 <= t + 0.5 <= c.t1), None)
            if cue and r > 50 and cue.text not in said:
                said.add(cue.text)
                lines.append(f"- Heard: {cue.text} [t={t // 60}:{t % 60:02d}]")
        if not lines:
            lines.append("- Heard: nothing [t=0:00]")
        lines.append(f"- Seen: a white arrow points to box C [t=0:{tags[0] % 60:02d}]")
        return {"choices": [{"message": {"role": "assistant", "content": "\n".join(lines)}, "finish_reason": "stop"}], "usage": {}}


class PixelReader:
    """A final reader that LOOKS at the attached images (pixels, via ``arrow_letter``) instead of trusting any text: for the heard observation whose words match the question it reads the arrow in the FRAME images
    listed with that observation and answers from them, or says it cannot be determined (no arrow in the frames, or frames that disagree)."""

    def __init__(self):
        self.prompts: List[str] = []
        self.media: List[List[str]] = []
        self.arrow_reads: List[List[Optional[Dict[str, Any]]]] = []          # per call, per attached image: what the pixels show (the files are temporary and gone after the request)

    def read(self, prompt: str, media: Optional[List[str]] = None) -> Dict[str, Any]:
        import cv2

        self.prompts.append(prompt)
        self.media.append(list(media or []))
        self.arrow_reads.append([arrow_letter(cv2.imread(p)) for p in (media or [])])
        q = _words(re.search(r"Question: (.*)\n", prompt).group(1))
        out = []
        for m in re.finditer(r"^SOURCE TEXT \[([^\]]+)\][^\n]*?: (.*?)(?=\n\n|\Z)", prompt, re.M | re.S):
            if q & _words(m.group(2)):
                out.append(" ".join(m.group(2).split())[:300].rstrip(".") + f". [{m.group(1)}]")
        frame_idx = {fid: int(i) for fid, i in re.findall(r"^FRAME \[([^\]]+)\] - image (\d+) of", prompt, re.M)}
        for m in re.finditer(r"^OBSERVATION \[([^\]]+)\][^\n]*?reported hearing[^\n]*?: (.*?)(?: Frames from these seconds: ((?:\[[^\]]+\] ?)+)\.)?$", prompt, re.M):
            oid, text, frames = m.group(1), m.group(2), re.findall(r"\[([^\]]+)\]", m.group(3) or "")
            topic = re.search(r"speaker (?:say|says|said) about ([a-z ]+)", prompt.split("Question:")[1].split("\n")[0].lower())     # the spoken topic the question names
            if not ((_words(topic.group(1)) if topic else q) & _words(text)):
                continue
            out.append(f"The speaker says {text.strip().rstrip('.').lower()}. [{oid}]")
            seen = [arrow_letter(cv2.imread(media[frame_idx[f] - 1])) for f in frames if f in frame_idx and frame_idx[f] <= len(media)]
            boxes = {s["box"] for s in seen if s}
            cite = "".join(f"[{f}]" for f in frames)
            if len(boxes) == 1:
                s = next(x for x in seen if x)
                out.append(f"While the speaker talks about it, the arrow points at box {s['box']} ({s['colour']}) {cite}[{oid}].")
            else:
                out.append("What the arrow points at while the speaker talks about it cannot be determined from the frames.")
        return {"text": " ".join(out) or "The evidence does not answer the question.", "model": "pixel-reader-fake", "finish_reason": "stop", "prompt_tokens": len(prompt) // 4}


def build_speech_stack(tmp: Path, ablate: Optional[str] = None, with_doc: bool = True, with_lecture: bool = True, max_keyframes: int = 4, reader: Optional[Any] = None, config: Optional[MultiConfig] = None):
    """The REAL fixture lecture backend (``FixtureLectureService`` over the repository's speech course, real ``MomentRetriever``, real clip assembly and keyframe cutting) with the caption-hearing endpoint, the
    fake document backend holding the runbook fixture and the pixel-reading final reader.  The query vector is the stored vector of the caching sentence (no embedding service)."""
    from src.omni.fixture_lecture import FixtureLectureService

    transport = CaptionHearingMiniCPMo()
    svc = FixtureLectureService(SPEECH_COURSE, provider=None, av_transport=transport, workdir_base=Path(tmp) / "work")
    doc = FakeDocumentBackend(scopes={"m41_pipeline_fixture": [{"candidate_id": "runbook_c1", "source_id": "pipeline_runbook.md", "page_number": None, "modality": "TEXT", "image_path": None,
                                                              "text": "The request pipeline's cache uses least-recently-used eviction with a capacity of 512 entries. An entry expires 90 seconds after it was stored."}]})
    channels = {}
    if with_doc:
        channels["document"] = DocumentChannel(doc, ["m41_pipeline_fixture"])
    qvec = svc.index.vec["SPK1:tw:000005227"]
    if with_lecture:
        channels["lecture"] = LectureChannel(lambda: svc, embed_query=lambda s, q: qvec)
    obs = LectureObserver(lambda: svc, ablate=ablate, max_keyframes=max_keyframes)
    reader = reader or PixelReader()
    return MultiChannelRunner(channels, obs if with_lecture else None, reader, config or MultiConfig()), SimpleNamespace(svc=svc, doc=doc, transport=transport, reader=reader, close=svc.close)
