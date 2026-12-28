"""M4.2: the keyframe payload on the REAL lecture, offline (no model call): real index, real clip assembly and frame cutting on lecture 15, a recording transport that returns canned lines and a recording final reader.
Shows the frame sizes, the scale chosen, the image/text token estimate against the 8,192-token context, and the ids and times of the frames the final reader would receive.

    python -m research.experiments.omni_m42_mit_payload_offline [--out FILE]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

from research.experiments.omni_m4_real_lecture_offline import LECTURE_ROOT, RecordingTransport


class CannedTransport(RecordingTransport):
    def post(self, payload):
        super().post(payload)
        return {"choices": [{"message": {"content": "- Heard: When we solve it, let's write it in a table somewhere. [t=0:05]\n- Seen: a hand-drawn recursion tree [t=0:05]"}, "finish_reason": "stop"}]}


class RecordingReader:
    def __init__(self):
        self.calls = []

    def read(self, prompt, media=None):
        self.calls.append({"prompt_chars": len(prompt), "media": list(media or [])})
        import cv2

        self.calls[-1]["sizes"] = [list(cv2.imread(p).shape[:2][::-1]) for p in (media or [])]
        return {"text": "Not determined.", "model": "recording", "finish_reason": "stop", "prompt_tokens": 0}


def run() -> dict:
    from bench.lecturebench.staging import StagingIndex, weak_label_questions
    from src.lectures import mvp, retriever as rt
    from src.lectures.http_service import load_av_windows
    from src.lectures.provenance import CorpusManifest
    from src.omni.channels import LectureChannel
    from src.omni.multichannel import LectureObserver, MultiChannelRunner, MultiConfig
    from src.security.principals import Principal

    root, e1 = LECTURE_ROOT, LECTURE_ROOT / "_e1"
    _, embed = weak_label_questions(root, e1)
    excl = mvp.lecture_exclusions(root)
    timed = lambda u: u.start_timestamp is not None and u.end_timestamp is not None
    tmp = Path(tempfile.mkdtemp(prefix="m42_mit_"))
    try:
        idx = StagingIndex.build(root, e1, tmp / "i", exclude=lambda u: timed(u) and bool(mvp.interval_exclusion(excl, u.lecture_id, u.start_timestamp, u.end_timestamp)))
        svc = SimpleNamespace(retriever=rt.MomentRetriever(idx, rt.REAL_OMNI, CorpusManifest.read(root / "manifest.json"), floor=0.8), principal=Principal("lecture-service", frozenset({"course:ocw6006s20"})),
                              index=idx, lecture_ids=["ocw6006s20_l15"], settings=SimpleNamespace(root=root), av_transport=CannedTransport(), workdir_base=tmp, exclusions=excl, av_windows=load_av_windows(root))
        title = "Re-using Subproblem Solutions"
        reader = RecordingReader()
        runner = MultiChannelRunner({"lecture": LectureChannel(lambda: svc, embed_query=lambda s, q: embed(title))}, LectureObserver(lambda: svc), reader, MultiConfig())
        from research.experiments.omni_m41_accept import MIT_Q3

        r = runner.run(MIT_Q3, [{"channel": "lecture", "lectures": ["ocw6006s20_l15"]}], "offline", 90.0)
        frames = [{"id": e["entry_id"], "t": e["locator"]["t"], "step": [e["locator"]["t0"], e["locator"]["t1"]], "sent_size": e["notes"]["sent_size"]} for e in r["manifest"]["entries"] if e["native_modality"] == "video_frame"]
        idx.close()
        return {"outcome": r["outcome"], "payload": r["reader_calls"][-1]["payload"], "frames": frames, "reader_media_sizes": reader.calls[0]["sizes"], "clip_plan": next(iter(r["clip_plans"].values()), None),
                "observations": [(e["entry_id"], e["notes"].get("kind"), e["locator"]["t0"], e["locator"]["t1"], e["locator"]["link"]) for e in r["manifest"]["entries"] if e["origin"] == "model_derived"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run()
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("outcome", "payload", "reader_media_sizes")}, default=str)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
