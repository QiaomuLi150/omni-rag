"""Offline dry run of the L15 demonstration path with STUB models (no network, no shared service): the real index, the real video and the real exclusions; stored E1 query vectors stand in for the
question embeddings and the verifier replays the frame it chose in the first real run.  It shows which frames and speech are delivered, the exact audio-video segments cut and their mapping, and
that nothing touches the excluded interval.  It says NOTHING about answer quality (the answers are stubs).

    python -m research.experiments.l15_offline_dryrun
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import mvp  # noqa: E402

PROXY = {"q4": "q:title:ocw6006s20_l15:ns:p003s01", "q5": "q:title:ocw6006s20_l15:ns:p002s01", "q6": "q:title:ocw6006s20_l15:ns:p005s02"}


def main() -> int:
    root = ROOT / "data/lectures/ocw_6006_s2020"
    out = root / "_e1"
    Q = np.load(out / "vectors_query.npz")
    qv = {i: v / np.linalg.norm(v) for i, v in zip(Q["ids"].tolist(), Q["vectors"])}
    qs = {q["id"]: q for q in json.loads((ROOT / "bench/mit_questions_draft.json").read_text())["questions"]}
    state = {"cur": None, "calls": [], "av": []}

    class Stub:
        def embed_text(self, texts, instruction=None):
            state["calls"].append("embed")
            return type("E", (), {"vectors": [qv[state["cur"]].tolist()]})()

        def generate(self, prompt, media=None, max_tokens=0, **kw):
            state["calls"].append(("generate", len(media or []), max_tokens))
            tag = re.search(r"\[(ocw6006s20_l15@\d+-\d+)\]", prompt).group(1)
            return type("G", (), {"text": f"stub answer [{tag}].", "model": "STUB", "prompt_tokens": 0, "finish_reason": "stop"})()

    class StubAV:
        def post(self, payload):
            state["av"].append(payload)
            cid = re.search(r"copied exactly: \[([^\]]+)\]", payload["messages"][0]["content"][0]["text"]).group(1)      # the stub copies the identifier the application asked for
            return {"choices": [{"message": {"content": f"stub answer [{cid}]."}, "finish_reason": "stop"}]}

    pipe, embed, idx, budget = mvp.build_real_omni(root, out, Path(tempfile.mkdtemp()) / "i", "offline-dry-run", 20, provider=Stub(), lectures=["ocw6006s20_l15"], use_verifier=True, av_transport=StubAV(),
                                                  per_kind={"embed_text": 5, "generate": 9, "minicpmo": 3})
    for q in qs.values():
        if q.get("av_windows_s"):
            pipe.av_windows.setdefault(q["lecture"], []).extend(map(tuple, q["av_windows_s"]))

    class Replay:
        def verify(self, frames, condition):
            return [i for i, u in enumerate(frames) if abs(u.start_timestamp - 905.905) < 0.01]

    pipe.verifier = Replay()
    rep = {}
    for qid in ("q4", "q5", "q6"):
        state["cur"] = PROXY[qid]
        d = pipe.ask(qs[qid]["question"], embed(qs[qid]["question"])).to_dict()
        row = {"policy": {k: d["reader"]["policy"][k] for k in ("chosen", "selected_model", "delivered_modalities", "missing_modalities", "retrieved_but_not_sent_to_the_model", "fallback", "failures")},
               "moments": [{"moment": m["moment_id"], "frames": [(round(u["t0"]), u["found_by"].get("temporal_link_s")) for u in m["units"] if u["kind"] == "keyframe"],
                            "windows": [(round(u["t0"]), round(u["t1"])) for u in m["units"] if u["kind"] == "transcript_window"]} for m in d["retrieval"]["moments"]],
               "packed_frames": [(f["t"], f["moment"]) for f in d["packed"]["frames"]]}
        if d.get("av"):
            av = d["av"]
            steps = av["delivered"]["steps"]
            row["av"] = {"clip": av["clip"], "steps": len(steps), "first_step": steps[0], "last_step": steps[-1], "citation_resolution": av["citation_resolution"], "rejected": av["rejected_citations"],
                         "steps_in_padded_exclusion": sum(1 for s in steps if s["t0"] < 944.62 + 0.5 and s["t1"] > 942.95 - 0.5), "instruction_identifier": re.search(r"copied exactly: (\[[^\]]+\])", state["av"][-1]["messages"][0]["content"][0]["text"]).group(1)}
            row["citations"] = [(c["moment_id"], c.get("av_delivered_segments")) for c in d["answer"]["citations"]]
            row["dimensions"] = d["answer"]["dimensions"]
        rep[qid] = row
    rep["stub_calls_no_network"] = state["calls"]
    print(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
