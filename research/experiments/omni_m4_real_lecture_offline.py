"""M4: the lecture channel and the observer stage on the REAL lecture data, with no model call.

    python -m research.experiments.omni_m4_real_lecture_offline [--out FILE]

Builds the real lecture index on the CPU (as ``LectureService`` does, with the reviewed exclusions), runs ``LectureChannel`` with the question vector E1 stored for a notes title of lecture 15 (so the
embedding service is not needed), and runs the real ``LectureObserver`` -> frozen ``Pipeline._joint`` on the top moment with a RECORDING transport that returns a canned reply.  It shows which moment is
retrieved, which clip the approved-window / exclusion rules allow, and exactly what the audio-video request would carry.  Nothing leaves the process.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
LECTURE_ROOT = ROOT / "data" / "lectures" / "ocw_6006_s2020"


class RecordingTransport:
    def __init__(self) -> None:
        self.requests: list = []

    def post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        parts = [p for m in payload["messages"] for p in m["content"]]
        self.requests.append({"messages": len(payload["messages"]), "images": sum(p.get("type") == "image_url" for p in parts), "audio_parts": sum(p.get("type") == "audio_url" for p in parts),
                              "first_tags": [p["text"] for p in parts if p.get("type") == "text" and p["text"].startswith("[t=")][:3], "max_tokens": payload.get("max_tokens")})
        return {"choices": [{"message": {"content": "- (canned) the lecturer reuses a result that was written down [t=16:10]\n- nothing relevant"}, "finish_reason": "stop"}]}


def run(title: str = "Re-using Subproblem Solutions", lecture: str = "ocw6006s20_l15") -> Dict[str, Any]:
    from bench.lecturebench.staging import StagingIndex, weak_label_questions
    from src.lectures import mvp, retriever as rt
    from src.lectures.http_service import load_av_windows
    from src.lectures.provenance import CorpusManifest
    from src.omni.channels import LectureChannel
    from src.omni.multichannel import LectureObserver
    from src.security.principals import Principal

    root, e1 = LECTURE_ROOT, LECTURE_ROOT / "_e1"
    _, embed = weak_label_questions(root, e1)
    excl = mvp.lecture_exclusions(root)
    timed = lambda u: u.start_timestamp is not None and u.end_timestamp is not None
    tmp = Path(tempfile.mkdtemp(prefix="m4_real_"))
    try:
        idx = StagingIndex.build(root, e1, tmp / "i", exclude=lambda u: timed(u) and bool(mvp.interval_exclusion(excl, u.lecture_id, u.start_timestamp, u.end_timestamp)))
        retr = rt.MomentRetriever(idx, rt.REAL_OMNI, CorpusManifest.read(root / "manifest.json"), floor=0.8)
        transport = RecordingTransport()
        svc = SimpleNamespace(retriever=retr, principal=Principal("lecture-service", frozenset({"course:ocw6006s20"})), index=idx, lecture_ids=[lecture], settings=SimpleNamespace(root=root), av_transport=transport,
                              workdir_base=tmp, exclusions=excl, av_windows=load_av_windows(root))
        res = LectureChannel(lambda: svc, embed_query=lambda s, q: embed(title)).search(title, {"channel": "lecture", "lectures": [lecture]}, 3, 10.0, "offline")
        out: Dict[str, Any] = {"query_vector_of": title, "channel": res.to_dict(), "approved_av_windows": load_av_windows(root).get(lecture)}
        mv = [c for c in res.candidates if c.native_modality == "audio_video_segment"]
        if mv:
            obs = LectureObserver(lambda: svc).observe(mv[0], "Which sub-problem is reused?", 60.0)
            out["observer"] = {"status": obs.status, "error": obs.error, "clip": obs.clip, "observations": obs.observations, "av_request_shape": transport.requests, "moment": mv[0].candidate_id}
        idx.close()
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="Re-using Subproblem Solutions")
    a = ap.parse_args(argv)
    res = run(a.title)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    o = res.get("observer") or {}
    print(json.dumps({"moments": [(c["candidate_id"], c["locator"]["t0"], c["locator"]["t1"]) for c in res["channel"]["candidates"]], "observer_status": o.get("status"), "clip": o.get("clip"), "av_request": o.get("av_request_shape")}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
