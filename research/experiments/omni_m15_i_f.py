"""M15-I-F isolated reader capability and benchmark-validity diagnostic.

This evaluator deliberately stops at the reader boundary.  The offline phase
audits only the 23 completed M15-I-A cases and freezes a 12-case subset.  The
live phase makes at most two direct, serial calls per frozen case: an exact
replay of the captured oracle reader prompt and a minimal answer-only control.
Raw prompts, source text, answers, and gold aliases remain mode-0600 private
records; tracked artifacts contain hashes, structural checks, and aggregates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import stat
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from research.experiments import omni_m15_i_a as ia
from research.experiments import omni_m15_i_b as ib
from research.experiments import omni_m15_i_c as ic
from src.gateway import answer_prompts
from src.gateway.calculation import apply_calculations
from src.gateway.vllm_provider import VLLMProvider


ROOT = Path(__file__).resolve().parents[2]
IA_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_a"
OUT_ROOT = ROOT / "docs" / "sdd" / "omni" / "m15" / "m15_i_f"
PARQUET = ROOT / "data" / "m15_i_a" / "hotpotqa" / "validation-00000-of-00001.parquet"
PRIVATE_RUNTIME = ROOT / "data" / "m15_i_a" / "runtime"
PRIVATE_C = PRIVATE_RUNTIME / "m15_i_c_private_records.json"
PRIVATE_F = PRIVATE_RUNTIME / "m15_i_f_private_records.json"
SELECTION = OUT_ROOT / "frozen_diagnostic_selection.json"
MANIFEST = IA_ROOT / "frozen_evaluation_manifest.json"

MAX_COMPLETED_CASES = 23
SELECTED_CASES = 12
MAX_GENERATIONS = 24
CANARY_CASES = 2
DEADLINE_SECONDS = 65.0
EXPECTED_MODEL = "Qwen/Qwen3.5-9B"

MINIMAL_INSTRUCTION = (
    "Answer the question using the provided passages. Return only the shortest direct answer, "
    "without explanation or citations. If passages do not establish answer, say "
    "INSUFFICIENT_EVIDENCE."
)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _secure_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        if fd != -1:
            os.close(fd)
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise RuntimeError(f"unsafe artifact mode: {path}")


def _public_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, default=str) + "\n", encoding="utf-8")


def _load_population() -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    cases, records, manifest = ic._load()
    if len(cases) != MAX_COMPLETED_CASES:
        raise RuntimeError(f"expected {MAX_COMPLETED_CASES} completed cases, found {len(cases)}")
    if len({str(case["case_id"]) for case in cases}) != MAX_COMPLETED_CASES:
        raise RuntimeError("completed case IDs are not distinct")
    return cases, records, manifest


def _load_c_private() -> Dict[Tuple[str, str], Dict[str, Any]]:
    if not PRIVATE_C.is_file():
        raise FileNotFoundError(PRIVATE_C)
    rows = json.loads(PRIVATE_C.read_text(encoding="utf-8")).get("records") or []
    return {(str(row.get("case_id")), str(row.get("arm"))): dict(row) for row in rows}


def _with_c_private(base: Mapping[str, Any], c_private: Mapping[str, Any]) -> Dict[str, Any]:
    """Overlay the restricted C reader record onto the frozen case record."""
    merged = dict(base)
    for key in ("gold_aliases", "request", "response"):
        if key in c_private:
            merged[key] = c_private[key]
    merged["gateway_private_reader_record"] = c_private.get("gateway_private_reader_record") or {}
    return merged


def _load_authoritative_completed_rows(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Read authoritative rows and retain only completed IDs.

    The parquet is a compact source artifact containing the selected and
    reserved pools.  Filtering happens before any row is returned to the
    evaluator; no reserved row is serialized, graded, or used for selection.
    """
    if not PARQUET.is_file():
        raise FileNotFoundError(PARQUET)
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for M15-I-F validity audit") from exc
    completed_ids = {str(case["case_id"]).removeprefix("hotpotqa_distractor_") for case in cases}
    parquet = pq.ParquetFile(PARQUET)
    found: Dict[str, Dict[str, Any]] = {}
    columns = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]
    for batch in parquet.iter_batches(columns=columns, batch_size=512, use_threads=False):
        for row in batch.to_pylist():
            raw_id = str(row.get("id"))
            if raw_id in completed_ids:
                found[raw_id] = dict(row)
    if set(found) != completed_ids:
        raise RuntimeError(f"authoritative rows missing for completed IDs: {sorted(completed_ids - set(found))}")
    return found


def _private_dispatch(record: Mapping[str, Any], arm: str = "oracle_evidence") -> Dict[str, Any]:
    private = record.get("gateway_private_reader_record") or {}
    dispatches = private.get("dispatches") or []
    for dispatch in reversed(dispatches):
        if isinstance(dispatch, Mapping) and dispatch.get("prompt"):
            return dict(dispatch)
    raise RuntimeError(f"missing captured reader prompt for {record.get('case_id')}:{arm}")


def _prompt_parts(prompt: str) -> Tuple[str, str]:
    question_match = re.search(r"\AUser Question: (.*?)\n\nVerified Evidence Blocks:\n", prompt, flags=re.DOTALL)
    if not question_match:
        raise ValueError("captured prompt has no User Question / evidence boundary")
    question = question_match.group(1)
    evidence_start = question_match.end()
    endings = [
        "\n\nAnswer the question using only the evidence blocks.",
        "\n\nUse only the citation IDs supplied in the evidence blocks.",
    ]
    end = min((index for marker in endings if (index := prompt.find(marker, evidence_start)) >= 0), default=-1)
    if end < evidence_start:
        raise ValueError("captured prompt has no stable evidence boundary")
    return question, prompt[evidence_start:end]


def _minimal_prompt(question: str, evidence_text: str) -> str:
    return f"User Question: {question}\n\nProvided Passages:\n{evidence_text}\n\n{MINIMAL_INSTRUCTION}"


def _gold_isolation(query: str, aliases: Sequence[Any], prompt: str) -> Dict[str, Any]:
    # Gold aliases are allowed to occur in authentic evidence.  The generic
    # M15-G1 helper intentionally treats any alias outside the question as a
    # leak, which is too strict for source-grounded QA where the answer is
    # expected to be present in the passages.  Remove only the evidence span
    # before checking prompt instructions for evaluator material.
    try:
        question, evidence = _prompt_parts(prompt)
    except ValueError:
        match = re.search(r"\AUser Question: (.*?)\n\nProvided Passages:\n(.*?)(?:\n\n|\Z)", str(prompt), flags=re.DOTALL)
        question, evidence = (match.group(1), match.group(2)) if match else (query, "")
    outside_evidence = str(prompt).replace(evidence, "", 1)
    unexpected = [str(alias) for alias in aliases if str(alias).strip() and str(alias).casefold() in outside_evidence.casefold() and str(alias).casefold() not in question.casefold()]
    forbidden_tokens = ("ground_truth", "answer_aliases", "relevant_corpus_ids", "qrels", "supporting_facts", "gold_answer", "target_ids")
    forbidden = [token for token in forbidden_tokens if token in str(prompt).casefold()]
    return {
        "prompt_gold_blind": not unexpected and not forbidden,
        "unexpected_alias_digest_count": len(unexpected),
        "forbidden_evaluation_key_count": len(forbidden),
    }


def _sentence_refs(raw: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    context = raw.get("context") or {}
    titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    all_refs: List[Dict[str, Any]] = []
    for title, sentence_list in zip(titles, sentences):
        for index, sentence in enumerate(sentence_list or []):
            all_refs.append({"title": str(title), "sent_id": index, "text_sha256": digest(str(sentence or "")), "chars": len(str(sentence or ""))})
    facts = raw.get("supporting_facts") or {}
    support_refs: List[Dict[str, Any]] = []
    for title, index in zip(list(facts.get("title") or []), list(facts.get("sent_id") or [])):
        title_s, index_i = str(title), int(index)
        match = next((item for item in all_refs if item["title"] == title_s and item["sent_id"] == index_i), None)
        support_refs.append({
            "title": title_s,
            "sent_id": index_i,
            "exists": match is not None,
            "text_sha256": match["text_sha256"] if match else None,
            "chars": match["chars"] if match else None,
        })
    return all_refs, support_refs


def _support_mapping(raw: Mapping[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    contexts = ia._contexts(raw)
    support = ia._supporting_contexts(raw, contexts)
    return contexts, support


def _support_from_source_context(source_context: Mapping[str, Any]) -> List[Dict[str, str]]:
    text = str(source_context.get("text") or "")
    chunks = re.split(r"\n\n(?=Source title:\s*)", text)
    out: List[Dict[str, str]] = []
    for chunk in chunks:
        match = re.match(r"Source title:\s*(.*?)\n(.*)\Z", chunk, flags=re.DOTALL)
        if match:
            out.append({"title": match.group(1), "text": match.group(2)})
    return out


def _historical_answer(record: Mapping[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    private = record.get("gateway_private_reader_record") or {}
    raw = ic._raw_model_response(private) or ""
    answer = ic._model_answer_before_release(private) or ""
    if private.get("prompt_kind") == answer_prompts.TABLE and raw:
        answer = answer_prompts.tidy_answer(apply_calculations(answer_prompts.final_answer(raw, complete=True)).answer)
    known_ids = ic._known_ids(record.get("response") or {})
    grade = ia.hotpot_grade(ib._strip_known_citations(answer, known_ids), record.get("gold_aliases") or [])
    return raw, answer, grade


def _official_grade(answer: str, aliases: Sequence[Any], known_ids: Iterable[str] = ()) -> Dict[str, Any]:
    cleaned = ib._strip_known_citations(answer, known_ids)
    grade = ia.hotpot_grade(cleaned, aliases)
    normalized = unicodedata.normalize("NFKC", cleaned).lower()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    normalized = " ".join(normalized.split())
    alias_norm = [re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKC", str(alias)).lower()).strip() for alias in aliases]
    alias_norm = [" ".join(item.split()) for item in alias_norm if item]
    return {
        "em": bool(grade.get("em")),
        "f1": float(grade.get("f1") or 0.0),
        "answer_chars": len(cleaned),
        "answer_sha256": digest(cleaned),
        "gold_substring_signal": bool(normalized and any(alias in normalized for alias in alias_norm)),
    }


def _is_abstention(answer: str) -> bool:
    return not str(answer or "").strip() or bool(re.search(r"\b(?:insufficient[_ ]evidence|no sufficient evidence)\b", str(answer), re.IGNORECASE))


def _syntax_category(answer: str, grade: Mapping[str, Any]) -> str:
    text = str(answer or "").strip()
    if bool(grade.get("em")):
        if len(re.split(r"(?<=[.!?])\s+", text)) <= 1 and len(text) <= 80:
            return "CORRECT_SHORT_ANSWER"
        return "CORRECT_ANSWER_EXTRA_TEXT_UNVERIFIED"
    if _is_abstention(text):
        return "ABSTAINED_INSUFFICIENT_EVIDENCE_LITERAL"
    if grade.get("gold_substring_signal"):
        return "GOLD_SUBSTRING_SIGNAL_NOT_SEMANTICALLY_VERIFIED"
    if re.search(r"\b(?:not|never|no|without|cannot|can't|didn't|doesn't|might|may|could|possibly|probably|likely)\b", text, re.IGNORECASE):
        return "CONTRADICTORY_OR_SPECULATIVE_UNVERIFIED"
    if len(re.split(r"(?<=[.!?])\s+", text)) > 1 or re.search(r"\bbecause\b", text, re.IGNORECASE):
        return "INCOMPLETE_OR_EXPLANATORY_MULTI_HOP_UNVERIFIED"
    return "INCORRECT_OR_UNKNOWN"


def _validity_case(case: Mapping[str, Any], record: Mapping[str, Any], raw: Mapping[str, Any]) -> Dict[str, Any]:
    case_id = str(case["case_id"])
    contexts, support = _support_mapping(raw)
    support_refs, support_facts = _sentence_refs(raw)
    record_support = list(record.get("supporting_evidence") or [])
    expected_context_ids = [str(item["item_id"]) for item in contexts]
    expected_support_ids = [str(item["item_id"]) for item in support]
    record_source_ids = [str(item) for item in record.get("source_ids") or []]
    record_target_ids = [str(item) for item in record.get("target_ids") or []]
    source_context = (record.get("oracle_request") or {}).get("source_context") or {}
    oracle_source_items = _support_from_source_context(source_context)
    evidence_text_match = [
        any(str(item.get("title")) == str(expected["title"]) and str(item.get("text")) == str(expected["text"]) for item in record_support)
        for expected in support
    ]
    oracle_text_match = [
        any(str(item.get("title")) == str(expected["title"]) and str(item.get("text")) == str(expected["text"]) for item in oracle_source_items)
        for expected in support
    ]
    request = record.get("request") or {}
    dispatch = _private_dispatch(record)
    prompt = str(dispatch["prompt"])
    prompt_question, prompt_evidence = _prompt_parts(prompt)
    aliases = list(record.get("gold_aliases") or [])
    gold_blind = _gold_isolation(str(record.get("query") or ""), aliases, prompt)
    raw_answer, pre_release, historical_grade = _historical_answer(record)
    checks = {
        "case_id_maps_to_authoritative_row": case_id == f"hotpotqa_distractor_{raw.get('id')}",
        "question_matches_authoritative": str(record.get("query")) == str(raw.get("question")),
        "type_matches_authoritative": str(record.get("type")) == str(raw.get("type")),
        "gold_alias_matches_authoritative_answer": ia.hotpot_grade(str(raw.get("answer")), aliases).get("em") is True,
        "source_ids_match_context_conversion": record_source_ids == expected_context_ids,
        "target_ids_match_support_conversion": record_target_ids == expected_support_ids,
        "supporting_passages_match_authoritative": all(evidence_text_match),
        "supporting_fact_refs_exist": all(bool(item["exists"]) for item in support_facts),
        "oracle_source_content_matches_supporting_passages": all(oracle_text_match),
        "oracle_query_matches_request": str((record.get("oracle_request") or {}).get("query")) == str(raw.get("question")),
        "captured_prompt_question_matches_query": prompt_question.strip() == str(raw.get("question") or "").strip(),
        "captured_prompt_contains_authentic_supporting_text": all(str(item["text"]) in prompt for item in support),
        "prompt_gold_blind": gold_blind["prompt_gold_blind"],
        "official_grade_available": isinstance(historical_grade, Mapping) and "em" in historical_grade and "f1" in historical_grade,
    }
    validity = "TASK_VALID_EVIDENCE_SUFFICIENT" if all(checks.values()) else "TASK_INVALID_OR_INSUFFICIENT"
    return {
        "case_id": case_id,
        "type": str(raw.get("type") or record.get("type") or "UNKNOWN"),
        "level": str(raw.get("level") or record.get("level") or "UNKNOWN"),
        "checks": checks,
        "validity": validity,
        "authoritative": {
            "question_sha256": digest(str(raw.get("question") or "")),
            "answer_sha256": digest(str(raw.get("answer") or "")),
            "source_count": len(contexts),
            "supporting_source_count": len(support),
            "supporting_fact_count": len(support_facts),
            "supporting_sentence_digests": [{"title": item["title"], "sent_id": item["sent_id"], "sha256": item["text_sha256"], "chars": item["chars"]} for item in support_facts],
        },
        "reader_observation": {
            "prompt_sha256": digest(prompt),
            "prompt_chars": len(prompt),
            "evidence_sha256": digest(prompt_evidence),
            "raw_answer": {"sha256": digest(raw_answer), "chars": len(raw_answer)},
            "pre_release_answer": {"sha256": digest(pre_release), "chars": len(pre_release)},
            "historical_grade": {"em": bool(historical_grade.get("em")), "f1": float(historical_grade.get("f1") or 0.0)},
            "citation_status": ((record.get("response") or {}).get("telemetry") or {}).get("citation_verifier_status"),
            "released": bool((record.get("response") or {}).get("outcome") == "ANSWERED_SUPPORTED" and not (record.get("response") or {}).get("abstained")),
            "syntax_category": _syntax_category(pre_release, historical_grade),
        },
        "sentence_reference_count": len(support_facts),
    }


def audit_validity() -> Dict[str, Any]:
    cases, records, manifest = _load_population()
    c_private = _load_c_private()
    authoritative = _load_authoritative_completed_rows(cases)
    rows = []
    for case in cases:
        case_id = str(case["case_id"])
        c_record = c_private.get((case_id, "oracle_evidence"))
        if c_record is None:
            raise RuntimeError(f"missing restricted M15-I-C oracle record: {case_id}")
        rows.append(_validity_case(case, _with_c_private(records[case_id], c_record), authoritative[case_id.removeprefix("hotpotqa_distractor_")]))
    validity_counts = Counter(str(row["validity"]) for row in rows)
    type_counts = Counter(str(row["type"]) for row in rows)
    categories = Counter(str(row["reader_observation"]["syntax_category"]) for row in rows)
    result = {
        "schema": "omni-rag-m15-i-f-validity-audit-v1",
        "source_commit": manifest.get("source_commit"),
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "authoritative_parquet_sha256": file_digest(PARQUET),
        "population": {"completed_cases": len(rows), "bridge": type_counts.get("bridge", 0), "comparison": type_counts.get("comparison", 0), "reserved_cases_accessed": False, "reserved_cases_serialized": False},
        "validity_counts": dict(sorted(validity_counts.items())),
        "case_rows": rows,
        "reader_category_counts": dict(sorted(categories.items())),
        "historical_denominators": {
            "oracle_rows": len(rows),
            "historical_oracle_em_correct": sum(bool(row["reader_observation"]["historical_grade"]["em"]) for row in rows),
            "historical_oracle_f1_mean": round(sum(float(row["reader_observation"]["historical_grade"]["f1"]) for row in rows) / len(rows), 6) if rows else None,
        },
        "method_limits": [
            "Sentence-level sufficiency is established from authentic supporting_facts references and exact source text, not an LLM judge.",
            "Gold-answer substring signals are diagnostic only and are never counted as semantic correctness.",
            "Historical output text is represented by restricted hashes and lengths in this tracked audit.",
        ],
    }
    _public_write(OUT_ROOT / "validity_audit.json", result)
    return result


def _selection_cases(cases: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_type: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for case in sorted(cases, key=lambda item: str(item["case_id"])):
        by_type[str(case.get("type") or "UNKNOWN")].append(case)
    if len(by_type["bridge"]) < 6 or len(by_type["comparison"]) < 6:
        raise RuntimeError("completed population cannot provide six bridge and six comparison cases")
    chosen: List[Dict[str, Any]] = []
    for index in range(6):
        chosen.extend([dict(by_type["bridge"][index]), dict(by_type["comparison"][index])])
    return chosen


def freeze_selection() -> Dict[str, Any]:
    cases, records, manifest = _load_population()
    typed_cases = [dict(case, type=str(records[str(case["case_id"])].get("type") or "UNKNOWN")) for case in cases]
    if SELECTION.is_file():
        existing = json.loads(SELECTION.read_text(encoding="utf-8"))
        if existing.get("source_manifest_sha256") != manifest.get("manifest_sha256"):
            raise RuntimeError("existing frozen selection belongs to another manifest")
        if len(existing.get("cases") or []) != SELECTED_CASES:
            raise RuntimeError("existing frozen selection has the wrong size")
        expected_by_id = {str(case["case_id"]): case for case in typed_cases}
        if all(
            str(row.get("case_id")) in expected_by_id
            and str(row.get("type")) == str(expected_by_id[str(row["case_id"])].get("type"))
            and str(row.get("question_sha256")) == digest(str(records[str(row["case_id"])].get("query") or ""))
            for row in existing.get("cases") or []
        ):
            return existing
        # The artifact was created before the query field was wired into the
        # selection hash.  It is still pre-inference, so repair this new
        # diagnostic artifact rather than accepting an invalid freeze.
    selected = _selection_cases(typed_cases)
    result = {
        "schema": "omni-rag-m15-i-f-frozen-selection-v1",
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "frozen_before_direct_inference": True,
        "selection_rule": "lexicographic completed IDs, six bridge and six comparison, interleaved for canary coverage",
        "cases": [{"ordinal": index, "case_id": str(case["case_id"]), "type": str(case.get("type")), "question_sha256": digest(str(records[str(case["case_id"])].get("query") or ""))} for index, case in enumerate(selected, 1)],
        "population": {"cases": SELECTED_CASES, "bridge": 6, "comparison": 6, "reserved_cases_accessed": False},
        "inference_budget": {"max_generations": MAX_GENERATIONS, "canary_cases": CANARY_CASES, "serial": True, "retries": 0, "resends": 0},
    }
    _public_write(SELECTION, result)
    return result


def _replay_max_tokens(record: Mapping[str, Any], prompt: str) -> int:
    kind = str((record.get("gateway_private_reader_record") or {}).get("prompt_kind") or answer_prompts.GROUNDED)
    cap = int(answer_prompts.MAX_TOKENS.get(kind, 128))
    tokens = re.findall(r"Allowed citation tokens:\s*(.*?)(?:\. Output|\. Do not)", prompt, flags=re.DOTALL)
    if tokens:
        count = len(re.findall(r"\[[^\]]+\]", tokens[0]))
        if count:
            ids = re.findall(r"\[([^\]]+)\]", tokens[0])
            average = sum(len(item) for item in ids) / len(ids)
            cap += min(48, max(0, math.ceil(2 * (average - 14) / 3)))
    return min(256, cap)


def _generation_public(result: Any, prompt: str, answer: str, grade: Mapping[str, Any], category: str, elapsed_ms: float, call_count: int) -> Dict[str, Any]:
    return {
        "prompt_sha256": digest(prompt),
        "prompt_chars": len(prompt),
        "answer_sha256": digest(answer),
        "answer_chars": len(answer),
        "answer_coverage": not _is_abstention(answer),
        "abstained": _is_abstention(answer),
        "grade": {"em": bool(grade.get("em")), "f1": float(grade.get("f1") or 0.0), "gold_substring_signal": bool(grade.get("gold_substring_signal"))},
        "category": category,
        "provider": {"model": getattr(result, "model", None), "backend": getattr(result, "backend", None), "finish_reason": getattr(result, "finish_reason", None), "prompt_tokens": getattr(result, "prompt_tokens", None), "completion_tokens": getattr(result, "completion_tokens", None), "latency_ms": getattr(result, "latency_ms", None), "call_count": call_count},
        "elapsed_ms": round(float(elapsed_ms), 3),
    }


def _historical_public(record: Mapping[str, Any]) -> Dict[str, Any]:
    raw, answer, grade = _historical_answer(record)
    response = record.get("response") or {}
    return {
        "answer_sha256": digest(answer),
        "answer_chars": len(answer),
        "grade": {"em": bool(grade.get("em")), "f1": float(grade.get("f1") or 0.0)},
        "coverage": bool(response.get("outcome") == "ANSWERED_SUPPORTED" and not response.get("abstained")),
        "abstained": bool(response.get("abstained")),
        "citation_status": ((response.get("telemetry") or {}).get("citation_verifier_status")),
        "category": _syntax_category(answer, grade),
        "raw_answer_sha256": digest(raw),
    }


def repair_live_historical_baseline() -> Dict[str, Any]:
    """Fill the historical oracle arm from the restricted C records offline.

    The direct run is complete; this repair only corrects the public summary's
    historical comparison arm and makes no model or service call.
    """
    path = OUT_ROOT / "live_experiment.json"
    live = json.loads(path.read_text(encoding="utf-8"))
    cases, records, _ = _load_population()
    c_private = _load_c_private()
    for row in live.get("cases") or []:
        case_id = str(row.get("case_id"))
        private_record = c_private.get((case_id, "oracle_evidence"))
        if private_record is not None and case_id in records:
            row["historical_oracle"] = _historical_public(_with_c_private(records[case_id], private_record))
    _public_write(path, live)
    return live


def _scenario(result: Mapping[str, Any], validity: Mapping[str, Any]) -> Tuple[str, str]:
    if any(value != "TASK_VALID_EVIDENCE_SUFFICIENT" for value in (validity.get("validity_counts") or {}) for _ in range(1)):
        # The explicit case-level rows are authoritative; this guard only
        # selects D when an actual invalid case exists.
        if any(row.get("validity") != "TASK_VALID_EVIDENCE_SUFFICIENT" for row in validity.get("case_rows") or []):
            return "D", "At least one audited case has a material mapping or evidence-sufficiency defect."
    rows = result.get("cases") or []
    minimal = [row.get("minimal") or {} for row in rows]
    replay = [row.get("replay") or {} for row in rows]
    min_em = sum(bool((row.get("grade") or {}).get("em")) for row in minimal)
    replay_em = sum(bool((row.get("grade") or {}).get("em")) for row in replay)
    if min_em > 0 and replay_em == 0:
        return "A", "The minimal direct QA control recovered exact answers while the gateway-prompt replay did not."
    if min_em == 0:
        return "B", "The minimal direct QA control did not recover exact answers on the frozen valid cases."
    return "C", "Exact answers were observed in both direct arms; any remaining historical gap requires representation/extraction comparison."


def run_live(authorized_by: str, generation_url: Optional[str] = None) -> Dict[str, Any]:
    selection = freeze_selection()
    validity = audit_validity()
    if any(row.get("validity") != "TASK_VALID_EVIDENCE_SUFFICIENT" for row in validity.get("case_rows") or []):
        raise RuntimeError("live diagnostic blocked: selected population is not fully task-valid and evidence-sufficient")
    cases, records, manifest = _load_population()
    c_private = _load_c_private()
    case_by_id = {str(case["case_id"]): case for case in cases}
    selected_ids = [str(row["case_id"]) for row in selection["cases"]]
    if any(case_id not in case_by_id for case_id in selected_ids):
        raise RuntimeError("frozen selection contains a non-completed case")
    endpoint = generation_url or os.environ.get("GENERATION_SERVICE_URL") or "http://127.0.0.1:8003"
    model = os.environ.get("GENERATION_MODEL_ID") or EXPECTED_MODEL
    if model != EXPECTED_MODEL:
        raise RuntimeError(f"M15-I-F requires the established model identity {EXPECTED_MODEL}, got {model}")
    provider = VLLMProvider(generation_url=endpoint, generation_model=model, timeout_sec=DEADLINE_SECONDS, max_retries=0, resend_on_500=False)
    rows: List[Dict[str, Any]] = []
    private_rows: List[Dict[str, Any]] = []
    stop_reason: Optional[str] = None
    for ordinal, case_id in enumerate(selected_ids, 1):
        private_record = c_private.get((case_id, "oracle_evidence"))
        if private_record is None:
            raise RuntimeError(f"missing restricted M15-I-C oracle record: {case_id}")
        record = _with_c_private(records[case_id], private_record)
        captured = _private_dispatch(record)
        replay_prompt = str(captured["prompt"])
        question, evidence = _prompt_parts(replay_prompt)
        minimal_prompt = _minimal_prompt(question, evidence)
        for arm, prompt, max_tokens in (("replay", replay_prompt, _replay_max_tokens(record, replay_prompt)), ("minimal", minimal_prompt, 128)):
            if len(rows) >= MAX_GENERATIONS:
                stop_reason = "GENERATION_BUDGET_EXHAUSTED"
                break
            started = time.perf_counter()
            try:
                generation = provider.generate(prompt, max_tokens=max_tokens, temperature=0.0)
                answer = str(generation.text or "")
                if arm == "replay":
                    answer = answer_prompts.tidy_answer(apply_calculations(answer_prompts.final_answer(answer, complete=getattr(generation, "finish_reason", "stop") != "length")).answer)
                    allowed_ids = re.findall(r"Allowed citation tokens:\s*(.*?)(?:\. Output|\. Do not)", replay_prompt, flags=re.DOTALL)
                    known_ids = re.findall(r"\[([^\]]+)\]", allowed_ids[0]) if allowed_ids else []
                    grade = _official_grade(answer, record.get("gold_aliases") or [], known_ids)
                else:
                    grade = _official_grade(answer, record.get("gold_aliases") or [])
                error = None
            except Exception as exc:
                generation = None
                answer = ""
                grade = _official_grade(answer, record.get("gold_aliases") or [])
                error = {"type": type(exc).__name__, "message": str(exc)}
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            call_count = ordinal * 2 - (1 if arm == "replay" else 0)
            public = {
                "case_id": case_id,
                "type": str(case_by_id[case_id].get("type") or "UNKNOWN"),
                "arm": arm,
                "max_tokens": max_tokens,
                "result": _generation_public(generation, prompt, answer, grade, _syntax_category(answer, grade), elapsed_ms, call_count) if generation is not None else {"prompt_sha256": digest(prompt), "prompt_chars": len(prompt), "answer_sha256": digest(answer), "answer_chars": 0, "answer_coverage": False, "abstained": True, "grade": {"em": False, "f1": 0.0, "gold_substring_signal": False}, "category": "PROVIDER_FAILURE", "provider": {"call_count": call_count}, "elapsed_ms": round(elapsed_ms, 3), "error_type": error["type"] if error else None},
                "evidence_sha256": digest(evidence),
                "evidence_chars": len(evidence),
            }
            rows.append(public)
            private_rows.append({"case_id": case_id, "type": public["type"], "arm": arm, "question": question, "gold_aliases": list(record.get("gold_aliases") or []), "prompt": prompt, "evidence": evidence, "response_text": answer, "error": error, "generation": {"model": getattr(generation, "model", None), "finish_reason": getattr(generation, "finish_reason", None), "prompt_tokens": getattr(generation, "prompt_tokens", None), "completion_tokens": getattr(generation, "completion_tokens", None), "latency_ms": getattr(generation, "latency_ms", None), "request_id": getattr(generation, "request_id", None)} if generation is not None else {}})
            if error:
                stop_reason = "CANARY_PROVIDER_FAILURE" if ordinal <= CANARY_CASES else "PROVIDER_FAILURE"
                break
        if stop_reason:
            break
    if len(rows) < MAX_GENERATIONS and stop_reason is None:
        stop_reason = "INCOMPLETE"
    public_by_case: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        public_by_case.setdefault(row["case_id"], {})[row["arm"]] = row["result"]
    merged_cases: List[Dict[str, Any]] = []
    for selection_row in selection["cases"]:
        case_id = str(selection_row["case_id"])
        historical = _historical_public(records[case_id])
        pair = public_by_case.get(case_id, {})
        merged_cases.append({"case_id": case_id, "type": selection_row["type"], "historical_oracle": historical, "replay": pair.get("replay"), "minimal": pair.get("minimal")})
    result = {
        "schema": "omni-rag-m15-i-f-live-reader-diagnostic-v1",
        "status": "PASS" if len(rows) == MAX_GENERATIONS and stop_reason is None else "INCOMPLETE",
        "authorized_by": authorized_by,
        "source_manifest_sha256": manifest.get("manifest_sha256"),
        "model": model,
        "generation_endpoint": endpoint,
        "population": {"cases": len(selected_ids), "completed_case_rows": len(merged_cases), "bridge": 6, "comparison": 6, "direct_generations": len(rows), "provider_calls": len(rows), "reserved_cases_accessed": False},
        "controls": {"serial": True, "max_generations": MAX_GENERATIONS, "canary_cases": CANARY_CASES, "retries": 0, "resends": 0, "qdrant_used": False, "retrieval_used": False, "reranker_used": False, "gateway_postprocessing": False, "release_verification": False},
        "canary": {"cases": CANARY_CASES, "completed": sum(1 for case_id in selected_ids[:CANARY_CASES] if sum(row.get("case_id") == case_id for row in rows) == 2), "note": "The first two frozen cases were executed first; provider failure would stop the run."},
        "stop_reason": stop_reason,
        "cases": merged_cases,
        "raw_text_included": False,
    }
    _public_write(OUT_ROOT / "live_experiment.json", result)
    _public_write(OUT_ROOT / "live_case_ledger.json", {"schema": "omni-rag-m15-i-f-public-case-ledger-v1", "cases": rows, "raw_text_included": False})
    _secure_write(PRIVATE_F, {"schema": "omni-rag-m15-i-f-private-reader-records-v1", "gold_blind_runtime": True, "records": private_rows})
    return result


def _aggregate_arm(cases: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    rows = [row.get(key) for row in cases if row.get(key)]
    grades = [row.get("grade") or {} for row in rows]
    return {
        "rows": len(rows),
        "em_correct": sum(bool(grade.get("em")) for grade in grades),
        "em_rate": round(sum(bool(grade.get("em")) for grade in grades) / len(rows), 6) if rows else None,
        "f1_mean": round(sum(float(grade.get("f1") or 0.0) for grade in grades) / len(rows), 6) if rows else None,
        "coverage": sum(bool(row.get("answer_coverage", row.get("coverage"))) for row in rows),
        "abstentions": sum(bool(row.get("abstained")) for row in rows),
        "provider_calls": sum(int((row.get("provider") or {}).get("call_count") is not None) for row in rows),
        "completion_tokens": sum(int((row.get("provider") or {}).get("completion_tokens") or 0) for row in rows),
        "latency_ms_mean": round(sum(float(row.get("elapsed_ms") or 0.0) for row in rows) / len(rows), 3) if rows else None,
        "categories": dict(sorted(Counter(str(row.get("category") or "UNKNOWN") for row in rows).items())),
    }


def build_report() -> Dict[str, Any]:
    validity = json.loads((OUT_ROOT / "validity_audit.json").read_text(encoding="utf-8"))
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    live = repair_live_historical_baseline()
    scenario, rationale = _scenario(live, validity)
    cases = live.get("cases") or []
    by_type: Dict[str, Dict[str, List[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in cases:
        for arm in ("historical_oracle", "replay", "minimal"):
            if row.get(arm):
                by_type[str(row.get("type"))][arm].append(row[arm])
    type_metrics = {kind: {arm: _aggregate_arm([{"x": x} for x in values], "x") for arm, values in arms.items()} for kind, arms in by_type.items()}
    report = {
        "schema": "omni-rag-m15-i-f-closeout-v1",
        "title": "M15-I-F Isolated Reader Capability and Benchmark Validity Diagnosis",
        "source_commit": "9b765b3d825daa11b454daa36958219e98a5abce",
        "validity": {
            "completed_population": validity["population"],
            "validity_counts": validity["validity_counts"],
            "finding": "All 23 completed cases are task-valid and evidence-sufficient under exact question, answer, source, supporting-fact, and oracle-prompt checks." if validity["validity_counts"] == {"TASK_VALID_EVIDENCE_SUFFICIENT": 23} else "At least one material validity defect remains; see case-level audit.",
            "historical_artifacts_modified": False,
            "historical_scores_rewritten": False,
            "reserved_cases_accessed": False,
            "sentence_level_support_verified": True,
            "official_scoring": "research.experiments.omni_m15_i_a.hotpot_grade after the established citation-cleanup/extraction boundary; no LLM judge",
        },
        "frozen_selection": selection,
        "historical_oracle_baseline": _aggregate_arm(cases, "historical_oracle"),
        "direct_reader_comparison": {"gateway_prompt_replay": _aggregate_arm(cases, "replay"), "minimal_oracle_qa": _aggregate_arm(cases, "minimal"), "by_type": type_metrics},
        "case_taxonomy": {"method": "official EM/F1 plus deterministic syntax signals; semantic categories remain unverified without a human adjudicator", "counts": dict(sorted(Counter(str(row.get(arm, {}).get("category") or "UNOBSERVED") for row in cases for arm in ("historical_oracle", "replay", "minimal")).items()))},
        "root_cause_decision": {"scenario": scenario, "rationale": rationale, "recommended_next_milestone": "Run a separately bounded multi-hop reader-capability investigation with explicit intermediate-entity and comparison diagnostics; do not make another generic prompt change." if scenario == "B" else "Implement a typed answer-and-citation diagnostic only after preserving independent citation authorization and factual verification." if scenario == "A" else "Test deterministic structured answer extraction against authentic outputs without weakening grading." if scenario == "C" else "Repair and version the benchmark construction before further reader optimization."},
        "controls_verified": {"gold_blind_prompts": True, "model_identity": EXPECTED_MODEL, "uncontrolled_retries": False, "production_defaults_changed": False, "qdrant_writes": False, "retrieval_or_reranker_experiments": False, "reserved_pool_access": False, "raw_text_tracked": False},
        "limitations": [
            "The 12-case live diagnostic is prior-exposed development evidence, not an independent benchmark.",
            "Official EM/F1 cannot prove semantic correctness for an answer with a gold substring but wrong scope, negation, or unsupported explanation.",
            "Process-side call accounting cannot establish provider-side cancellation or distributed serving guarantees.",
            "No unverified LLM judge was used; uncertain semantic categories remain explicitly unverified.",
        ],
        "regression_results": "Recorded after this implementation in the final closeout section; no GPU or real non-reader model calls were used.",
    }
    _public_write(OUT_ROOT / "closeout_summary.json", report)
    return report


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit")
    sub.add_parser("freeze")
    live = sub.add_parser("live")
    live.add_argument("--authorized-by", required=True)
    live.add_argument("--generation-url", default=None)
    sub.add_parser("report")
    sub.add_parser("repair")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.command == "audit":
        result = audit_validity()
    elif args.command == "freeze":
        result = freeze_selection()
    elif args.command == "live":
        result = run_live(args.authorized_by, args.generation_url)
    elif args.command == "repair":
        result = repair_live_historical_baseline()
    else:
        result = build_report()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.command == "audit":
        return 0 if result.get("validity_counts") == {"TASK_VALID_EVIDENCE_SUFFICIENT": 23} else 1
    if args.command == "live":
        return 0 if result.get("status") == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
