"""Offline plan for the A-versus-B pilot: which questions B changes, and the exact payloads, before any server is asked.

Arms A and B are run through the unmodified controller (``bench.reader_replay.Replayer``) against the frozen candidate
pools with a **recording stand-in for the reasoner**: it returns a fixed reply and keeps the request it was given.  Nothing
leaves the process, so this is free of shared-service load.  It yields, for each frozen question, the exact first
request body of each arm (as fingerprints), hence:

* ``S_B``: the questions where B's request differs from A's (the only ones worth sending to the reasoner; elsewhere the
  two requests are byte-identical and any difference would be noise);
* the integrity check V2 on the real pages: B differs from A in page text and in nothing else;
* the request counts of the pilot.

Retries (shortening to fit the context, a longer token limit) depend on the live server's answer and cannot be planned here;
the pilot records them.

    python -m bench.ab_plan dry-run --cases ID [ID ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import ab_report, payload_fingerprint as pf  # noqa: E402
from bench import reader_replay  # noqa: E402

REPEAT_SEED = "ab-pilot-1"


class RecordingReasoner:
    """Stands in for the reasoner: answers with a fixed cited reply, never reaches a server."""

    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0):
        self.calls.append({"prompt": prompt, "media": list(media or [])})
        token = prompt.split("Allowed citation tokens: ", 1)[1].split(".", 1)[0].split(",")[0].strip() if "Allowed citation tokens: " in prompt else ""
        return SimpleNamespace(text=f"(dry run) {token}", prompt_tokens=len(prompt) // 3, completion_tokens=4, finish_reason="stop")


def select_repeat_subset(case_ids: Sequence[str], m: int, seed: str = REPEAT_SEED) -> List[str]:
    """The questions on which arm A is sent a second time: a fixed pseudo-random draw, reproducible from the seed alone."""
    return sorted(sorted(case_ids), key=lambda c: hashlib.sha256(f"{seed}:{c}".encode()).hexdigest())[:m]


def dry_run(case_ids: Sequence[str], arms: Sequence[str] = ("A", "B"), controller: Any = None, frozen: Optional[Dict[str, Any]] = None,
            queries: Optional[Dict[str, str]] = None, prompts: Optional[Dict[Tuple[str, str], str]] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Rows (in the replay's format) for each arm on each question, produced without any model call."""
    import logging

    previous = logging.root.manager.disable
    logging.disable(logging.WARNING)                  # the dry run is quiet; the process-wide switch is put back when it ends (it used to leak into every later test)
    try:
        return _dry_run(case_ids, arms, controller, frozen, queries, prompts)
    finally:
        logging.disable(previous)


def _dry_run(case_ids, arms, controller, frozen, queries, prompts):
    if controller is None:
        from src.gateway.production_controller import ProductionMultimodalController

        controller = ProductionMultimodalController(model_gateway=RecordingReasoner(), minicpm_client=SimpleNamespace(base_url="x"))
    frozen = frozen if frozen is not None else reader_replay._load_frozen()
    if queries is None:
        import bench.page_qa as pq

        queries = {q["case_id"]: q["query"] for q in pq.questions()}
    cases = {c: {"query": queries[c], "gold": []} for c in case_ids}
    rp = reader_replay.Replayer(controller, frozen, cases)
    out: Dict[str, Dict[str, Dict[str, Any]]] = {arm: {} for arm in arms}
    for arm in arms:
        for c in case_ids:
            out[arm][c] = rp.run(c, arm, label="dry")
            if prompts is not None and getattr(rp.services._reasoner, "calls", None):
                prompts[(arm, c)] = rp.services._reasoner.calls[-1]["prompt"]
    return out


def plan(rows: Dict[str, Dict[str, Dict[str, Any]]], repeat_size: int = 12) -> Dict[str, Any]:
    integ = ab_report.integrity(rows["A"], rows["B"])
    s_b = sorted(c for c, v in integ["per_question"].items() if v.get("usable") and v["text_differs"])
    repeat = select_repeat_subset(s_b, repeat_size)
    return {
        "frozen_questions": len(rows["A"]), "usable": integ["usable"], "S_B": s_b, "S_B_size": len(s_b),
        "only_text_differs": integ["only_text_differs"], "of_usable": integ["usable"],
        "identical_requests": [c for c, v in integ["per_question"].items() if v.get("usable") and not v["text_differs"]],
        "pages_changed_per_question": {c: integ["per_question"][c]["pages_text_changed"] for c in s_b},
        "mean_first_request_tokens_estimate_a_b": integ["mean_prompt_tokens"],
        "repeat_subset": repeat,
    }


def balanced_selection(candidates: Dict[str, str], per_document: int, seed: str) -> List[str]:
    """``per_document`` questions from each document (all of a document's if it has fewer), each by a seeded draw; the order of documents is by name.

    ``candidates`` maps question id -> document.  Reproducible from the seed alone."""
    by_doc: Dict[str, List[str]] = {}
    for q, d in candidates.items():
        by_doc.setdefault(d, []).append(q)
    chosen: List[str] = []
    for d in sorted(by_doc):
        chosen += sorted(by_doc[d], key=lambda q: hashlib.sha256(f"{seed}:{d}:{q}".encode()).hexdigest())[:per_document]
    return sorted(chosen)


MINI_SEED = "ab-mini-1"
IMAGE_AND_TEMPLATE_TOKENS = 3667      # measured on the 16 S0 questions: real prompt tokens minus the tokenizer's count of the prompt text, identical for all 16
INPUT_LIMIT = 8192 - 128
CONTEXT_MARGIN = 300                  # tokens: the estimate rests on one measured constant, so a margin


def _token_estimate(chosen: Sequence[str], prompts: Dict[Tuple[str, str], str]) -> Dict[str, Any]:
    """Whole-prompt tokens for the chosen questions under A and B: the deployed tokenizer's count of the prompt text plus the image/template part measured in S0."""
    from tokenizers import Tokenizer

    from bench import b2_audit

    tok = Tokenizer.from_file(str(b2_audit.TOKENIZER))
    rows = {c: {arm: len(tok.encode(prompts[(arm, c)]).ids) + IMAGE_AND_TEMPLATE_TOKENS for arm in ("A", "B")} for c in chosen}
    return {"assumption": f"image and template part = {IMAGE_AND_TEMPLATE_TOKENS} tokens for every question (constant in all 16 S0 questions)", "input_limit": INPUT_LIMIT,
            "mean_A": round(sum(r["A"] for r in rows.values()) / len(rows), 1), "mean_B_minus_A": round(sum(r["B"] - r["A"] for r in rows.values()) / len(rows), 1),
            "over_limit": {"A": sum(r["A"] > INPUT_LIMIT for r in rows.values()), "B": sum(r["B"] > INPUT_LIMIT for r in rows.values())},
            "within_300_of_limit": {"A": sum(r["A"] > INPUT_LIMIT - 300 for r in rows.values()), "B": sum(r["B"] > INPUT_LIMIT - 300 for r in rows.values())}, "per_question": rows}


def prepare_mini(per_document: int = 4, repeat: int = 6, seed: str = MINI_SEED, write_frozen: bool = True) -> Dict[str, Any]:
    """The small A-versus-B plan, built entirely from local files (no embedding, no Qdrant, no model).

    1. Frozen evidence for every evaluation question (62 ``dx`` + the holdout) is synthesized from the local corpus and the stored run's delivered
       pages (``bench.pool_offline``, validated against the S0 pools).
    2. A and B are run through the unmodified controller with a recording stand-in for the reasoner; **S_B is the set of questions whose
       first request differs** (exact, by fingerprint).
    3. ``per_document`` questions are drawn from S_B for each source document by a seeded draw.
    4. ``repeat`` of them (seeded) get a second send of A.
    """
    import bench.page_qa as pq
    from bench import pool_offline

    parts = json.loads((ROOT / "docs" / "sdd" / "partitions.json").read_text())
    roles = parts["roles"]
    questions = {q["case_id"]: q for q in pq.questions()}
    evaluation = sorted(set(roles["dx"]) | {c for c, q in questions.items() if q["split"] == "holdout"})
    run = "long_reply_1"
    stored = {r["case_id"]: r for r in map(json.loads, (reader_replay.RESULTS / run / "per_query.jsonl").read_text().splitlines())}
    frozen = {c: pool_offline.synth_record(c, stored[c], run) for c in evaluation if stored[c]["delivered"]}
    prompts: Dict[Tuple[str, str], str] = {}
    rows = dry_run(sorted(frozen), ("A", "B"), frozen=frozen, queries={c: q["query"] for c, q in questions.items()}, prompts=prompts)
    p = plan(rows, repeat)
    exposure = lambda c: "clean" if c in roles["clean"] else ("dx" if c in roles["dx"] else ("seen" if c in roles["seen"] else "other"))
    doc = lambda c: (questions[c]["documents"] or ["?"])[0]
    # a question whose prompt is near the 8,192-token window is shortened by the production retry, and shortening changes what survives of
    # each arm differently: those questions are left out of the draw (a stated rule, applied before any outcome), and counted
    estimate_all = _token_estimate(p["S_B"], prompts)
    safe = [c for c in p["S_B"] if max(estimate_all["per_question"][c].values()) <= INPUT_LIMIT - CONTEXT_MARGIN]
    candidates = {c: doc(c) for c in safe}
    chosen = balanced_selection(candidates, per_document, seed)
    repeated = select_repeat_subset(chosen, repeat, seed + ":repeat")
    out = {
        "seed": seed, "evaluation_questions": len(evaluation), "frozen_evidence_synthesized": len(frozen), "S_B_size": p["S_B_size"],
        "context_safe_S_B": len(safe), "context_unsafe_S_B_left_out": p["S_B_size"] - len(safe),
        "context_safe_by_document": {d: sum(1 for c in safe if doc(c) == d) for d in sorted(set(doc(c) for c in p["S_B"]))},
        "S_B_by_document": {d: sum(1 for c in p["S_B"] if doc(c) == d) for d in sorted(set(candidates.values()))},
        "S_B_by_exposure": {e: sum(1 for c in p["S_B"] if exposure(c) == e) for e in ("clean", "dx", "seen", "other")},
        "chosen": [{"case": c, "document": doc(c), "exposure": exposure(c), "split": questions[c]["split"], "pages_changed_by_B": p["pages_changed_per_question"][c]} for c in chosen],
        "chosen_by_document": {d: sum(1 for c in chosen if doc(c) == d) for d in sorted(set(candidates.values()))},
        "chosen_by_exposure": {e: sum(1 for c in chosen if exposure(c) == e) for e in ("clean", "dx", "seen", "other")},
        "repeat_subset": repeated,
        "prompt_token_estimate": _token_estimate(chosen, prompts),
        "requests": {"embedding": 0, "qdrant": 0, "reasoner_A": len(chosen), "reasoner_B": len(chosen), "reasoner_A_repeat": len(repeated),
                     "grader": 2 * len(chosen) + len(repeated)},
    }
    out["requests"]["reasoner_total"] = out["requests"]["reasoner_A"] + out["requests"]["reasoner_B"] + out["requests"]["reasoner_A_repeat"]
    out["requests"]["planned_total"] = out["requests"]["reasoner_total"] + out["requests"]["grader"]
    if write_frozen:
        # the file keeps the pools taken from the live index in S0 and holds, besides them, only this plan's synthesized questions
        kept = {k: v for k, v in (reader_replay._load_frozen() if reader_replay.FROZEN.exists() else {}).items() if not v.get("synthesized")}
        for c in chosen:
            kept.setdefault(c, frozen[c])
        reader_replay.FROZEN.write_text("".join(json.dumps(r) + "\n" for r in kept.values()))
        out["frozen_file_now_holds"] = len(kept)
    return out


def schedule(case_ids: Sequence[str], repeat_subset: Sequence[str], seed: str = REPEAT_SEED) -> List[Tuple[str, str, str]]:
    """The order of requests: questions in a seeded shuffle, A and B of one question back to back with the order
    alternating (so A is first for half of them), and the repeat of A right after its pair.  Interleaving keeps load
    and time of day from falling on one arm."""
    order = sorted(case_ids, key=lambda c: hashlib.sha256(f"{seed}:order:{c}".encode()).hexdigest())
    jobs: List[Tuple[str, str, str]] = []
    for i, case in enumerate(order):
        for arm in (("A", "B") if i % 2 == 0 else ("B", "A")):
            jobs.append((case, arm, "main"))
        if case in set(repeat_subset):
            jobs.append((case, "A", "repeat"))
    return jobs


def run_pilot(rp: Any, case_ids: Sequence[str], repeat_subset: Sequence[str], prefix: str, authorized_by: str, seed: str = REPEAT_SEED) -> Dict[str, Any]:
    """Send the pilot's requests one at a time, under the run guard, and write ``<prefix>_A``, ``_B`` and ``_A2`` result folders."""
    import time

    guard = reader_replay.RunGuard()
    rows: Dict[str, List[Dict[str, Any]]] = {"A": [], "B": [], "A2": []}
    jobs = schedule(case_ids, repeat_subset, seed)
    for case, arm, kind in jobs:
        load = reader_replay.reasoner_load()
        if not guard.before(load, (case, arm, kind)):
            break
        row = rp.run(case, arm, repeat=0, label=f"{prefix}-{kind}")
        row["load_before"], row["load_after"], row["pilot_role"] = load, reader_replay.reasoner_load(), kind
        guard.after(row)
        rows["A2" if kind == "repeat" else arm].append(row)
        if guard.stop:
            break
    for name, rs in rows.items():
        out = reader_replay.RESULTS / f"{prefix}_{name}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "replay.jsonl").write_text("\n".join(json.dumps(r) for r in rs) + ("\n" if rs else ""))
    manifest = {"prefix": prefix, "authorized_by": authorized_by, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed, "git": reader_replay._git_sha(),
                "cases": list(case_ids), "repeat_subset": list(repeat_subset), "jobs": jobs, "sent": sum(len(v) for v in rows.values()), "planned": len(jobs),
                "stopped": guard.stop, "salted": bool(rp.services.salt), "client_hooked": rp.services.hooked}
    (reader_replay.RESULTS / f"{prefix}_A" / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dry-run"); d.add_argument("--cases", nargs="+", required=True); d.add_argument("--out", type=Path)
    m = sub.add_parser("prepare-mini", help="offline: synthesize frozen evidence, fix S_B, draw the small balanced A-vs-B plan"); m.add_argument("--out", type=Path)
    r = sub.add_parser("run", help="SENDS REQUESTS to the shared reasoner: needs the machine owner's authorization")
    r.add_argument("--plan", type=Path, default=reader_replay.RESULTS / "ab_mini_plan" / "plan.json"); r.add_argument("--prefix", required=True)
    r.add_argument("--cache-isolation", choices=["salt", "none"], default="salt", help="salt: each request carries its own cache_salt (what the cache test checks)")
    r.add_argument("--authorized-by", required=True, help="name of the person who authorized this run; written to the manifest")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        import uuid

        from src.gateway.production_controller import get_production_controller
        import bench.page_qa as pq
        from bench import vllm_probe

        chosen = json.loads(a.plan.read_text())
        cases_ids = [c["case"] for c in chosen["chosen"]]
        frozen = reader_replay._load_frozen()
        missing = [c for c in cases_ids if c not in frozen]
        if missing:
            raise SystemExit(f"frozen evidence missing for {missing}: run `prepare-mini` first (offline)")
        queries = {q["case_id"]: q for q in pq.questions()}
        cases = {c: {"query": queries[c]["query"], "gold": sorted(queries[c]["gold"])} for c in cases_ids}
        rp = reader_replay.Replayer(get_production_controller(), frozen, cases, probe=vllm_probe.Probe(),
                                    salt=f"{a.prefix}-{uuid.uuid4().hex[:8]}" if a.cache_isolation == "salt" else None)
        print(json.dumps(run_pilot(rp, cases_ids, chosen["repeat_subset"], a.prefix, a.authorized_by, chosen["seed"]), indent=1))
        return 0
    if a.cmd == "prepare-mini":
        out = prepare_mini()
        text = json.dumps(out, indent=1)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(text + "\n")
        print(text)
        return 0
    rows = dry_run(a.cases)
    result = plan(rows)
    text = json.dumps(result, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
