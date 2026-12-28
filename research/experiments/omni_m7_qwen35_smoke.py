"""M7: the small Qwen3.5 compatibility smoke - PREPARED AND REHEARSED ON THE CPU; running it needs its own authorisation.

    python -m research.experiments.omni_m7_qwen35_smoke budget
    python -m research.experiments.omni_m7_qwen35_smoke rehearse
    python -m research.experiments.omni_m7_qwen35_smoke run --authorized-by NAME --plan-sha HASH --confirm-ceilings      # REAL :8003; refuses without all three

What it is.  The reader INPUTS of 14 requests of the saved M6 run (the prompt text and, for pages, the image files) are rebuilt deterministically from the saved trace, verified against the prompt length recorded in the
trace, and sent once each to the migrated reader.  Nothing else is called: no retrieval, no embedding, no observer, no reranker, no shared Qdrant.
What it is NOT.  It is not a controlled model-only comparison: the old reader is no longer served, so there is no same-input run of it today; the M6 answers are the only old-reader evidence.  Differences between the M6 reader
call and this one are recorded in ``DIFFERENCES``.  The answers are judged by a person against the same sheet protocol; no number is computed from them here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "docs" / "sdd" / "omni" / "m6" / "real"
OUT = ROOT / "docs" / "sdd" / "omni" / "m7"
# (purpose, case id, arm)
SUBSET = [
    ("numeric reasoning", "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0", "normal"), ("numeric reasoning", "finqa_43f5345704c50af25ff89108b50e63607a6670f5", "normal"), ("numeric reasoning", "tat-qa_e9649a4311f4919527237fc3b4a937ec", "normal"),
    ("visual-document interpretation", "chartqa_578fd576b09adf9ecd6d", "normal"), ("visual-document interpretation", "docvqa_1509", "normal"), ("visual-document interpretation", "docvqa_483", "normal"),
    ("grounded citation and attribution", "tat-qa_97ba1e6eccf8ed838fd3ae2b01714d5c", "normal"), ("grounded citation and attribution", "scifact_274", "normal"), ("grounded citation and attribution", "nfcorpus_PLAIN-3161", "normal"),
    ("appropriate abstention", "N1_cross_corpus_text", "normal"), ("appropriate abstention", "N2_cross_modality", "normal"), ("appropriate abstention", "N3_leave_gold_out_text", "normal"),
    ("reader-output formatting (closed book)", "finqa_4c7c4b4975e62f56947329abeb2045639af4c3e0", "closed_book"), ("reader-output formatting (closed book)", "tat-qa_e9649a4311f4919527237fc3b4a937ec", "closed_book"),
]
CEILINGS = {"qwen": 14, "minicpmo": 0, "embedding": 0, "reranker": 0, "shared_qdrant": 0}
DIFFERENCES = {"model": "Qwen3-VL-8B-Instruct (M6) -> Qwen/Qwen3.5-9B (served model id, revision c2022362...)", "server_context": "max_model_len 8192 -> 16384 (the input is identical; only the headroom differs)",
               "thinking": "server default enable_thinking=false and --reasoning-parser qwen3 (the old server had neither); requests do not set it per call", "multimodal_limits": "--limit-mm-per-prompt image 16, video 2 (<= 2 images are sent here)",
               "input_text": "identical to M6 (rebuilt from the trace, length verified against the saved prompt_chars)", "images": "the original page files re-encoded at the size M6 sent (same resize and JPEG quality); the vision tokenisation of the new model is its own",
               "decoding": "temperature 0, max_tokens 420 as in M6; seed not controlled by the client", "runner_config": "MultiConfig.context_tokens is 16384 in the working tree: a NEW runner request would pack pictures differently; this smoke does not use the runner's packing",
               "not_controlled": "vLLM prefix caching, batching and the model's own sampling defaults (the snapshot has no generation_config.json)"}


def blocks_of(res: Dict[str, Any], query: str) -> Dict[str, Any]:
    """The prompt blocks of a document-channel request, in the runner's order and wording."""
    ents = {e["entry_id"]: e for e in res["manifest"]["entries"]}
    blocks, pages = [], []
    de = res.get("delivered_evidence") or {}
    for eid, d in de.items():
        e = ents[eid]
        if e["channel"] != "document" or e["origin"] != "original":
            continue
        forms = [f for f in d["forms"] if f]
        if "text_shadow" in forms:
            blocks.append(f"SOURCE TEXT [{eid}] - {e['source_id']}, page {(e.get('locator') or {}).get('page')}: {d['text']}")
    imgs = []
    for eid, d in de.items():
        e = ents[eid]
        st = next((s for s in e["states"] if s.get("form") == "native_image"), None)
        if st:
            has_text = "text_shadow" in [f for f in d["forms"] if f]
            blocks.append(f"PAGE IMAGE [{eid}] - image {st['image_index']} attached to this request: the original picture of page {(e.get('locator') or {}).get('page')} of {e['source_id']}, as the source's own page image (not a machine's extraction)"
                          + ("; its text extraction is in the SOURCE TEXT item with the same id" if has_text else "; this page has no text extraction, so the picture is the only evidence"))
            imgs.append((st["image_index"], eid, st["sent_size"]))
    return {"blocks": blocks, "images": [i for i in sorted(imgs)]}


def reconstruct(rec: Dict[str, Any], manifest_case: Dict[str, Any], tmp: Path) -> Dict[str, Any]:
    from src.omni.multichannel import MultiChannelRunner

    res = rec["result"]
    if rec["arm"] == "closed_book":
        from research.experiments import omni_m6_eval as E

        prompt = E.RUN_CONFIG["closed_book_prompt"].format(q=manifest_case["query"])
        return {"prompt": prompt, "media": [], "saved_prompt_chars": None, "match": None, "kind": "closed_book"}
    b = blocks_of(res, manifest_case["query"])
    missing = res.get("missing_channels") or {}
    prompt = MultiChannelRunner._final_prompt(manifest_case["query"], b["blocks"], missing, with_frames=False, media="lecture", unread=[], user_images=False, unmatched=[], mixed=None, silent=[], query_obs=False,
                                              measured=None, disagree=None, page_images=bool(b["images"]))
    saved = next((c.get("prompt_chars") for c in res["reader_calls"] if c.get("stage") == "final_reader"), None)
    paths = []
    man = json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())
    pools = json.loads((REAL / "pools" / "docimg" / "meta.json").read_text())["meta"] if (REAL / "pools" / "docimg" / "meta.json").exists() else {}
    for n, eid, (w, h) in b["images"]:
        src = pools[eid]["image_path"]
        im = cv2.imread(src, cv2.IMREAD_COLOR)
        pic = im if (w, h) == (im.shape[1], im.shape[0]) else cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        out = tmp / f"{hashlib.sha1(eid.encode()).hexdigest()[:8]}_{n}.jpg"
        cv2.imwrite(str(out), pic, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(out))
    return {"prompt": prompt, "media": paths, "saved_prompt_chars": saved, "rebuilt_prompt_chars": len(prompt), "match": saved == len(prompt) if saved is not None else None, "kind": "runner_prompt"}


def load_inputs(tmp: Path) -> List[Dict[str, Any]]:
    man = {c["id"]: c for c in json.loads((ROOT / "docs/sdd/omni/m6/manifest.json").read_text())["cases"]}
    out = []
    for purpose, cid, arm in SUBSET:
        f = REAL / "records" / f"{cid}__{arm}.json"
        rec = json.loads(f.read_text())
        r = reconstruct(rec, man[cid], tmp)
        out.append({"purpose": purpose, "case": cid, "arm": arm, "record_sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16], **r})
    return out


def plan_hash() -> str:
    return hashlib.sha256(json.dumps({"subset": SUBSET, "ceilings": CEILINGS, "differences": DIFFERENCES, "records": (OUT / "RECORDS.sha256").read_text() if (OUT / "RECORDS.sha256").exists() else None}, sort_keys=True).encode()).hexdigest()


INVENTORY = OUT / "smoke_inputs_inventory.json"


def inventory() -> List[Dict[str, Any]]:
    """The exact reader inputs: full sha256 of every prompt and of every image file sent, in order."""
    with tempfile.TemporaryDirectory() as t:
        return [{"purpose": i["purpose"], "case": i["case"], "arm": i["arm"], "prompt_sha256": hashlib.sha256(i["prompt"].encode()).hexdigest(), "prompt_chars": len(i["prompt"]),
                 "images_sha256": [hashlib.sha256(Path(m).read_bytes()).hexdigest() for m in i["media"]], "record_sha256": i["record_sha256"]} for i in load_inputs(Path(t))]


def verify_inventory() -> Dict[str, Any]:
    """Equal to the committed inventory, or the run does not start (changed input = a different experiment)."""
    want, now = json.loads(INVENTORY.read_text()), inventory()
    bad = [f"{a['case']}/{a['arm']}" for a, b in zip(want["inputs"], now) if a != b]
    return {"ok": want["inputs"] == now and len(now) == len(want["inputs"]) == 14, "changed": bad, "inventory_sha256": hashlib.sha256(json.dumps(now, sort_keys=True).encode()).hexdigest()}


def budget() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as t:
        ins = load_inputs(Path(t))
    return {"plan_sha256": plan_hash(), "ceilings": CEILINGS, "requests": [{k: i[k] for k in ("purpose", "case", "arm", "saved_prompt_chars", "rebuilt_prompt_chars", "match") if k in i} for i in ins],
            "all_rebuilt_prompts_match_the_saved_length": all(i["match"] in (True, None) for i in ins), "images": sum(len(i["media"]) for i in ins), "calls": {"qwen": len(ins), "minicpmo": 0, "embedding": 0, "reranker": 0, "shared_qdrant": 0},
            "concurrency": 1, "automatic_retries": 0, "differences_from_the_m6_reader_call": DIFFERENCES,
            "recorded_per_call": ["served model id from the response", "finish_reason", "prompt_tokens", "completion_tokens", "raw content", "reasoning_removed", "latency", "prompt/image hashes"],
            "stop_rule": "first ceiling violation or service error stops the run; nothing is re-run or adjusted"}


def execute(provider: Any, out_dir: Path, ceilings: Dict[str, int], real: bool, deployment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from src.omni.qwen_reader import AuditedQwenReader

    inv = verify_inventory()
    if not inv["ok"]:
        raise SystemExit(f"refused: the reader inputs differ from the approved inventory ({inv['changed']}); no call was made")

    n = {"qwen": 0}

    class Counting:
        def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
            if n["qwen"] + 1 > ceilings["qwen"]:
                raise RuntimeError("qwen ceiling reached; nothing was sent")
            n["qwen"] += 1
            return provider.generate(prompt, media=media, max_tokens=max_tokens, temperature=temperature)

    reader = AuditedQwenReader(Counting(), max_tokens=420, deployment=deployment)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, stopped = [], None
    with tempfile.TemporaryDirectory() as t:
        for i in load_inputs(Path(t)):
            import time

            t0 = time.perf_counter()
            try:
                r = reader.read(i["prompt"], i["media"] or None)
            except Exception as exc:                                                    # stop rule: the first service error ends the run; nothing is re-sent
                rows.append({"purpose": i["purpose"], "case": i["case"], "arm": i["arm"], "error": f"{type(exc).__name__}: {str(exc)[:400]}", "latency_s": round(time.perf_counter() - t0, 2)})
                stopped = f"{i['case']}/{i['arm']}: {type(exc).__name__}"
                break
            rows.append({"purpose": i["purpose"], "case": i["case"], "arm": i["arm"], "prompt_sha256": hashlib.sha256(i["prompt"].encode()).hexdigest()[:16], "images": [hashlib.sha256(Path(m).read_bytes()).hexdigest()[:16] for m in i["media"]],
                         "rebuilt_matches_saved_length": i["match"], "latency_s": round(time.perf_counter() - t0, 2), **r})
    rec = {"schema": "omni.m7_qwen35_smoke/v1", "real": real, "plan_sha256": plan_hash(), "calls": dict(n), "ceilings": ceilings, "stopped": stopped, "inventory": inv, "deployment": deployment, "rows": rows, "differences": DIFFERENCES}
    (out_dir / "qwen35_smoke.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def rehearse() -> Dict[str, Any]:
    from types import SimpleNamespace

    class Fake:
        def generate(self, prompt, media=None, max_tokens=512, temperature=0.0):
            return SimpleNamespace(text="Rehearsal answer [x].", model="rehearsal-stand-in", finish_reason="stop", prompt_tokens=len(prompt) // 4, completion_tokens=5)

    with tempfile.TemporaryDirectory() as d:
        return execute(Fake(), Path(d), CEILINGS, False)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    sub.add_parser("rehearse")
    iv = sub.add_parser("inventory")
    iv.add_argument("--write", action="store_true")
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--plan-sha", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(OUT / "qwen35_smoke_real"))
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        print(json.dumps(budget(), indent=1))
        return 0
    if a.cmd == "inventory":
        if a.write:
            INVENTORY.write_text(json.dumps({"schema": "omni.m7_smoke_inventory/v1", "plan_sha256": plan_hash(), "inputs": inventory()}, indent=1))
        print(json.dumps(verify_inventory(), indent=1))
        return 0
    if a.cmd == "rehearse":
        r = rehearse()
        print(json.dumps({"calls": r["calls"], "rows": len(r["rows"])}))
        return 0
    if not a.confirm_ceilings or a.plan_sha != plan_hash():
        print("refused: --confirm-ceilings and the plan hash printed by `budget` are required", file=sys.stderr)
        return 2
    from src.gateway.vllm_provider import VLLMProvider

    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003")):
        raise SystemExit("refused: not a loopback endpoint")
    from src.omni.qwen_reader import deployment_from_config

    dep = deployment_from_config()
    import urllib.request

    served = json.load(urllib.request.urlopen(os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003") + "/v1/models", timeout=10))["data"][0]      # read-only: no inference
    if served["id"] != dep["model_id"]:
        raise SystemExit(f"refused: the service serves {served['id']!r}, the configuration says {dep['model_id']!r}; no call was made")
    dep = {**dep, "served_id": served["id"], "served_max_model_len": served.get("max_model_len"), "served_root": served.get("root")}
    prov = VLLMProvider(generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"), max_retries=0, resend_on_500=False)
    r = execute(prov, Path(a.out), CEILINGS, True, dep)
    r["authorized_by"] = a.authorized_by
    (Path(a.out) / "qwen35_smoke.json").write_text(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
