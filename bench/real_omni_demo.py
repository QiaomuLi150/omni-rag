"""The first REAL-OMNI demonstration on the original synthetic speech course: real embeddings, a local Qdrant index, real question embedding, real Qwen text+frames reasoning, and real native
MiniCPM-o audio-video inference, each behind a hard call budget.  Everything is original generated content (no MIT material).

Needs the service owner's authorization of the exact call counts (``--embed-calls`` to :8001, ``--qwen-calls`` to :8003, ``--av-calls`` to :8004).  The Qwen path (text + frames) is
**TF_FALLBACK** and is labelled so; the MiniCPM-o path is native joint audio-video in the per-message layout.  ``--dry-run`` runs the whole script with simulated vectors and stub models.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import e1_embed as e1  # noqa: E402
from bench.lecturebench.staging import StagingIndex  # noqa: E402
from src.lectures import avsync, mvp, reader as rd, retriever as rt, synth_speech_course as sp  # noqa: E402
from src.lectures.moments import AssembleConfig  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402
from src.security.principals import Principal  # noqa: E402


class CountedTransport:
    def __init__(self, inner, budget: mvp.CallBudget):
        self.inner, self.budget = inner, budget

    def post(self, payload):
        self.budget.spend("minicpmo")
        return self.inner.post(payload)


def build(course: Path, e1_out: Path, provider, av_transport, embed_calls: int, qwen_calls: int, av_calls: int, workdir: Path, use_verifier: bool = False):
    budget = mvp.CallBudget(embed_calls + qwen_calls + av_calls)
    emb_budget, qwen_budget, av_budget = mvp.CallBudget(embed_calls), mvp.CallBudget(qwen_calls), mvp.CallBudget(av_calls)

    class Split:                                            # each service has its own cap
        def embed_text(self, texts, instruction=None):
            emb_budget.spend("embed_text")
            return provider.embed_text(texts, instruction=instruction)

        def generate(self, prompt, media=None, max_tokens=160, **kw):
            qwen_budget.spend("generate")
            return provider.generate(prompt, media=media, max_tokens=max_tokens, **kw)

    bp = Split()
    idx = StagingIndex.build(course, e1_out, workdir / "index")
    manifest = CorpusManifest.read(course / "manifest.json")
    retriever = rt.MomentRetriever(idx, rt.REAL_OMNI, manifest, AssembleConfig(pad_s=0.5, cluster_gap_s=1.0, min_overlap_s=2.0), floor=0.8)
    labels = {"corpus": "ORIGINAL synthetic course SPK1 (text-to-speech narration, generated diagrams): no MIT material", "retrieval": "REAL embeddings (Qwen3-VL-Embedding-2B) of text units and frames, real local Qdrant",
              "reader 1": "REAL Qwen3-VL-8B, text + frames: TF_FALLBACK (the audio is represented by its captions), NOT native audio-video",
              "reader 2": "REAL MiniCPM-o 4.5, native joint audio-video, per-message layout (not the official omni_mode layout)"}
    av = avsync.MiniCPMoAVAdapter(CountedTransport(av_transport, av_budget), simulated=False, real_endpoint=True, layout="per_message")
    from src.lectures.visual_first import QwenFrameVerifier

    pipe = mvp.Pipeline(retriever, course, rd.QwenFramesReader(bp, course), Principal("demo", frozenset({"course:synspeech"})), "REAL-OMNI (synthetic course)", labels, av, workdir / "av",
                        verifier=QwenFrameVerifier(bp, course) if use_verifier else None)

    def embed(q: str):
        return np.asarray(bp.embed_text([q], instruction=e1.QUERY_INSTRUCTION).vectors[0], dtype=np.float64)

    return pipe, embed, idx, (emb_budget, qwen_budget, av_budget)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--course", type=Path, required=True)
    ap.add_argument("--e1-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--embed-calls", type=int, default=2)
    ap.add_argument("--qwen-calls", type=int, default=2)
    ap.add_argument("--av-calls", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="real_omni_"))
    if a.dry_run:
        sim = e1.SimulatedEmbedder()

        class Prov:
            def embed_text(self, texts, instruction=None):
                return type("E", (), {"vectors": [sim._vec(texts[0], 2048).tolist()]})()

            def generate(self, prompt, media=None, max_tokens=160, **kw):
                import re

                tag = re.search(r"like \[([^\]]+)\]", prompt).group(1)
                return type("G", (), {"text": f"(stub) The arrow points at box A, which is green [{tag}].", "model": "stub", "prompt_tokens": 1})()

        provider, av_transport, who = Prov(), avsync.MockMiniCPMo(), "dry-run"
    else:
        if not a.authorized_by.strip():
            print("refused: --authorized-by NAME is required (the shared-service owner's authorization of the exact call counts)", file=sys.stderr)
            return 2
        from src.gateway.vllm_provider import VLLMProvider

        provider, av_transport, who = VLLMProvider(), avsync.HttpTransport("http://127.0.0.1:8004"), a.authorized_by.strip()
    pipe, embed, idx, budgets = build(a.course, a.e1_out, provider, av_transport, a.embed_calls, a.qwen_calls, a.av_calls, work)
    results = []
    try:
        for q in sp.QUESTIONS:
            ans = pipe.ask(q["question"], embed(q["question"]))
            d = ans.to_dict()
            d["expected_all"] = list(q["answer_all"])
            d["qwen_contains_expected"] = all(w in ans.answer["text"].lower() for w in q["answer_all"])
            d["av_contains_expected"] = bool(ans.av and all(w in ans.av["text"].lower() for w in q["answer_all"]))
            results.append(d)
            print(ans.render(), "\n" + "-" * 80)
    finally:
        idx.close()
    log = {"authorized_by": who, "calls": {"embedding": budgets[0].log, "qwen": budgets[1].log, "minicpmo": budgets[2].log}}
    (a.out / "real_omni_demo.json").write_text(json.dumps({"calls": log, "results": results}, indent=1, default=str))
    print(json.dumps(log, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
