#!/usr/bin/env python3
"""Inspect a small matched set of the completed M16-P reader replays.

This tool is offline-only. It reads the restricted private dispatch records
created during the prior bounded replay and emits a small, explicit contract
audit. It does not call a model, rewrite a benchmark record, or copy the
complete prompt into the committed artifact.
"""

from __future__ import annotations

try:
    from scripts._paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
except ImportError:
    from _paths import eval_data_root, external_data_root, project_root, python_bin, repo_root
import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from research.experiments.post_m16p_reader_diagnostic import score


ROOT = project_root(repo_root(__file__))
M16P = ROOT / "evaluation-data" / "m16p"
FROZEN = M16P / "frozen_v1"
PRIVATE_DEFAULT = Path("/tmp/post_m16p_reader_private")
DEFAULT_QIDS = (
    "05ebd29262e621c850d17f493c6a8b70",
    "06df29ff562cc3a18efc80097bd086c9",
    "1fb2f703d22e753bec82f0dd471311af",
    "2033624ae004ea71bbf38eab31d36abc",
)


def jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _field(block: str, name: str) -> str:
    match = re.search(rf"(?m)^{re.escape(name)}:\s*(.*)$", block)
    return match.group(1).strip() if match else ""


def parse_blocks(prompt: str, manifest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    blocks = []
    for raw in re.findall(r"<EVIDENCE>\n(.*?)\n</EVIDENCE>", prompt, flags=re.DOTALL):
        content_match = re.search(r"\ncontent:\n(.*)$", raw, flags=re.DOTALL)
        content = content_match.group(1).strip() if content_match else ""
        candidate_id = _field(raw, "candidate_id")
        entry = manifest.get(candidate_id, {})
        table_title = ""
        table_name = ""
        if content:
            title_match = re.search(r"(?m)^Table title:\s*(.*)$", content)
            name_match = re.search(r"(?m)^Table name:\s*(.*)$", content)
            table_title = title_match.group(1).strip() if title_match else ""
            table_name = name_match.group(1).strip() if name_match else ""
        blocks.append({
            "candidate_id": candidate_id,
            "document": _field(raw, "document"),
            "modality": _field(raw, "modality"),
            "manifest_source_name": entry.get("source_name"),
            "manifest_image_path": entry.get("image_path"),
            "table_title": table_title,
            "table_name": table_name,
            "content_chars": len(content),
            "content_sha256": digest(content),
            "content": content,
        })
    return blocks


def _media_identity(value: str) -> str:
    path = Path(value)
    return f"image:{path.stem}" if path.suffix else path.name


def _classify(raw: str, em: bool, abstained: bool, physical_complete: bool, answers: list[str]) -> str:
    if not physical_complete:
        return "MISSING_PHYSICAL_EVIDENCE"
    if em:
        return "CORRECT_OFFICIAL_SCORE"
    if abstained:
        return "UNSUPPORTED_ABSTENTION_WITH_PHYSICAL_DISPATCH"
    normalized = raw.casefold()
    if any(str(answer).casefold() in normalized for answer in answers):
        return "ANSWER_FORMAT_OR_CANONICALIZATION"
    return "READER_REASONING_OR_VISUAL_GROUNDING"


def inspect(private_dir: Path, qids: tuple[str, ...]) -> dict[str, Any]:
    evaluator = {str(row["qid"]): row for row in jsonl(FROZEN / "frozen_evaluator.jsonl")}
    requests = {str(row["qid"]): row for row in jsonl(FROZEN / "frozen_requests.jsonl")}
    manifest = {str(row.get("item_id")): row for row in jsonl(FROZEN / "corpus_manifest.jsonl") if row.get("item_id")}
    summary = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/sdd/omni/post_m16p/reader_diagnostic/summary.json").read_text()
    )
    records = summary.get("records") or []
    by_hash = {
        (row.get("arm"), row.get("qid_sha256")): row
        for row in records
        if row.get("arm") == "gold_support_only"
    }
    output = []
    for qid in qids:
        gold = evaluator[qid]
        private_path = private_dir / f"post_m16p_reader_gold_support_only_{qid}.json"
        private = json.loads(private_path.read_text(encoding="utf-8"))
        dispatch = (private.get("dispatches") or [{}])[0]
        raw = str(private.get("model_answer_before_release_validation") or "")
        answers = [
            str(item.get("answer") if isinstance(item, dict) else item)
            for item in gold.get("answers") or []
        ]
        em, f1 = score(raw, gold)
        sanitized = by_hash[("gold_support_only", digest(qid))]
        blocks = parse_blocks(str(dispatch.get("prompt") or ""), manifest)
        support_ids = [
            f"{item.get('doc_part')}:{item.get('doc_id')}"
            for item in gold.get("supporting_context") or []
        ]
        media_items = [str(value) for value in dispatch.get("media_items") or []]
        media_ids = [_media_identity(value) for value in media_items]
        block_ids = {str(item.get("candidate_id")) for item in blocks}
        physical_image_ok = all(
            support_id in block_ids and support_id in media_ids
            for support_id in support_ids
            if support_id.startswith("image:")
        )
        physical_non_image_ok = all(
            support_id in block_ids
            for support_id in support_ids
            if not support_id.startswith("image:")
        )
        physical_complete = physical_image_ok and physical_non_image_ok and all(Path(value).is_file() for value in media_items)
        output.append({
            "qid": qid,
            "question": requests[qid]["question"],
            "expected_answers": answers,
            "annotated_support_identities": support_ids,
            "reader_input_blocks": blocks,
            "reader_dispatch_media": [
                {"path": value, "identity": identity, "exists": Path(value).is_file()}
                for value, identity in zip(media_items, media_ids)
            ],
            "application_physical_support_complete": physical_complete,
            "provider_media_consumption": "UNOBSERVABLE",
            "raw_reader_output": raw,
            "abstained": bool(sanitized.get("abstained")),
            "outcome": sanitized.get("outcome"),
            "official_scorer": {
                "name": "m16p_existing_scorer_v1",
                "em": bool(em),
                "f1": float(f1),
            },
            "failure_classification": _classify(
                raw,
                bool(em),
                bool(sanitized.get("abstained")),
                physical_complete,
                answers,
            ),
        })
    return {
        "schema": "omni-rag-post-m16p-reader-contract-sanity-v1",
        "offline_only": True,
        "sample_size": len(output),
        "arm": "gold_support_only",
        "reader_dispatch_media_is_observed_but_provider_consumption_is_not": True,
        "cases": output,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-dir", type=Path, default=PRIVATE_DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qid", action="append", dest="qids")
    args = parser.parse_args()
    qids = tuple(args.qids or DEFAULT_QIDS)
    result = inspect(args.private_dir, qids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_size": result["sample_size"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
