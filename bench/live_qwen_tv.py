"""The bounded real Qwen text-plus-visual reasoning test on rights-free evidence (prepared; NOT run without the service owner's authorization): at most 8 requests to the Qwen server.

Evidence: the original synthetic course (``synth_course``: diagrams whose board-only facts and spoken-only facts are known by construction) retrieved by the staging pipeline with SIMULATED
vectors (the retrieval is not what is measured here) and packed within the 8,192-token context.  Six questions are sent with their frames (TV: three board questions, three joint
speech+board questions) and two board questions are sent again **without** the frames (the control that shows the frames carry the answer).
Measured per request: the server's actual prompt tokens against the packer's estimate (and the 8,192 limit), clipping (what the packer dropped or truncated), latency, answer correctness (all
expected facts present), **factual support** (the share of the answer's content words found in the evidence text or the board facts of the retrieved frames) and citation validity.
It validates neither original-audio understanding nor the complete Omni-RAG system.
``--dry-run`` runs everything against an offline stub; ``--authorized-by`` is required for the real server.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import mvp, reader as rd, synth_course as sc  # noqa: E402
from src.lectures.packer import PackConfig, pack  # noqa: E402

MAX_REQUESTS = 8
ENDPOINT = "http://127.0.0.1:8003"
S = sc.SEGMENTS
BOARD = [("board-hash", "How many slots does the hash table drawn on the board have?", (S[1].board_fact,)),
         ("board-stack", "What is top equal to in the stack diagram on the board?", (S[3].board_fact,))]
JOINT = [("joint-hash", "How many slots does the hash table drawn on the board have, and why do the chains stay short?", (S[1].board_fact, S[1].speech_fact)),
         ("joint-stack", "What is top in the stack diagram on the board, and why do push and pop take constant time?", (S[3].board_fact, S[3].speech_fact))]
# 4 questions, each sent twice: the SAME retrieved evidence and prompt, once with the packed frames attached (TV) and once without (T): a paired design, 8 requests
QUESTIONS = [(qid + suffix, q, facts, with_frames) for qid, q, facts in BOARD + JOINT for suffix, with_frames in (("", True), ("-NOFRAMES", False))]


def support(answer: str, evidence_text: str) -> float:
    """Share of the answer's content words (citations and digits kept, stop words dropped) that occur in the evidence text: a crude factual-support check, not a judge."""
    a = {w for w in re.findall(r"[a-z0-9]+", re.sub(r"\[[^\]]*\]", " ", answer.lower())) if w not in rd.STOP and len(w) > 1}
    e = set(re.findall(r"[a-z0-9]+", evidence_text.lower()))
    return round(len(a & e) / len(a), 3) if a else 1.0


def run(transport: Callable[[Dict[str, Any]], Dict[str, Any]], authorized_by: str, out: Optional[Path] = None) -> Dict[str, Any]:
    work = Path(tempfile.mkdtemp(prefix="qwen_tv_"))
    pipe, embed, idx = mvp.build_synthetic_omni(work)
    from src.lectures.reader import QwenFramesReader  # noqa: F401

    rows: List[Dict[str, Any]] = []
    for qid, question, facts, with_frames in QUESTIONS:
        if len(rows) >= MAX_REQUESTS:
            raise SystemExit("request cap reached")
        res = pipe.retriever.search(question, embed(question), pipe.principal)
        packed = pack(res.assembly, PackConfig())
        prompt = rd.build_prompt(question, packed)
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        if with_frames:
            from src.lectures.avsync import _data_uri

            for f in packed.frames:
                parts.insert(0, {"type": "image_url", "image_url": {"url": _data_uri(str(pipe.root / f.path))}})
        t0 = time.time()
        try:
            body = transport({"messages": [{"role": "user", "content": parts}], "max_tokens": 160, "temperature": 0.0})
        except Exception as exc:                                    # a failure is a row, not a crash; two in a row stop the run
            rows.append({"qid": qid, "frames_sent": len(packed.frames) if with_frames else 0, "error": f"{type(exc).__name__}: {exc}"[:300], "latency_s": round(time.time() - t0, 3), "authorized_by": authorized_by})
            if len(rows) >= 2 and "error" in rows[-2]:
                break
            continue
        latency = round(time.time() - t0, 3)
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})
        evid = " ".join(u["text"] for m in res.evidence for u in m["units"]) + " " + " ".join(sc.SEGMENTS[min(int(u["t0"] // sc.SEG_S), 3)].board_fact for m in res.evidence for u in m["units"] if u["kind"] == "keyframe" and with_frames)
        g = rd.ground(text, res, False, "TV" if with_frames else "T")
        rows.append({"qid": qid, "frames_sent": len(packed.frames) if with_frames else 0, "packed_tokens_estimate": packed.total_tokens, "prompt_tokens_actual": usage.get("prompt_tokens"),
                     "completion_tokens_actual": usage.get("completion_tokens"), "latency_s": latency, "within_8192": (usage.get("prompt_tokens") or 0) + 160 <= 8192, "clipping": {"dropped": len(packed.dropped), "truncated": len(packed.truncated)}, "answer": text,
                     "correct": all(f.lower() in text.lower() for f in facts), "support": support(text, evid), "citations_valid": not g.invalid_citations, "cites": [c["moment_id"] for c in g.citations],
                     "authorized_by": authorized_by})
        if out:
            (out / "live_qwen_tv_ledger.json").write_text(json.dumps(rows, indent=1))
    idx.close()
    ok = [r for r in rows if "error" not in r]
    pairs = {}
    for r in ok:
        pairs.setdefault(r["qid"].replace("-NOFRAMES", ""), {})["T" if r["qid"].endswith("-NOFRAMES") else "TV"] = r
    paired = [(p["TV"], p["T"]) for p in pairs.values() if "TV" in p and "T" in p]
    mean = lambda v: round(sum(v) / len(v), 3) if v else None
    summary = {"requests": len(rows), "failures": [r["qid"] for r in rows if "error" in r], "pairs": len(paired),
               "correct_with_frames": f"{sum(a['correct'] for a, _ in paired)}/{len(paired)}", "correct_without_frames": f"{sum(b['correct'] for _, b in paired)}/{len(paired)}",
               "answered_only_with_frames": [a["qid"] for a, b in paired if a["correct"] and not b["correct"]],
               "mean_support_with_frames": mean([a["support"] for a, _ in paired]), "mean_support_without_frames": mean([b["support"] for _, b in paired]),
               "prompt_tokens_with_frames": [a["prompt_tokens_actual"] for a, _ in paired], "prompt_tokens_without_frames": [b["prompt_tokens_actual"] for _, b in paired],
               "packer_estimate_error_mean": mean([abs((r["prompt_tokens_actual"] or 0) - r["packed_tokens_estimate"]) for r in ok]), "all_within_8192": all(r["within_8192"] for r in ok),
               "any_clipping": any(r["clipping"]["dropped"] or r["clipping"]["truncated"] for r in ok), "citations_all_valid": all(r["citations_valid"] for r in ok),
               "latency_s_mean_with_frames": mean([a["latency_s"] for a, _ in paired]), "latency_s_mean_without_frames": mean([b["latency_s"] for _, b in paired]),
               "claim": "a measurement of Qwen reading synthetic board frames plus retrieved text: NOT audio understanding and NOT the complete Omni-RAG system"}
    return {"summary": summary, "rows": rows}


def main(argv=None) -> int:
    import requests

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--authorized-by", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        stub = lambda payload: {"choices": [{"message": {"content": "(stub) The board shows m = 5 slots, n = 7 nodes, levels = 3, top = 4. Linear time at every level. Load factor below one. Only touch the top."}}], "usage": {"prompt_tokens": 1000}}
        who, transport = "dry-run", stub
    else:
        if not a.authorized_by.strip():
            print("refused: --authorized-by NAME is required for the real server", file=sys.stderr)
            return 2
        model = requests.get(f"{ENDPOINT}/v1/models", timeout=5).json()["data"][0]["id"]

        def transport(payload):
            r = requests.post(f"{ENDPOINT}/v1/chat/completions", json={"model": model, **payload}, timeout=240)
            if r.status_code != 200:
                raise SystemExit(f"HTTP {r.status_code}: {r.text[:200]}")
            return r.json()
        who = a.authorized_by
    res = run(transport, who, a.out)
    (a.out / "live_qwen_tv_summary.json").write_text(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
