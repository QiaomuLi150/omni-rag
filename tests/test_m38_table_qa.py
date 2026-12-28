"""M38 regressions through the ordinary /v1/search route with isolated fakes."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import io
import re
import socket
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from api import dependencies
from api.admission import global_admission_controller
from api.main import app
from api.outbound_guard import _check as _outbound_guard_check
from src.agent.service import SearchAgent
from src.gateway import production_controller as controller_module
from src.gateway.base import GenerationResult
from src.gateway.calculation import apply_calculations, validate_grounded_difference
from src.gateway.citations import bracket_terminal_known_citation, parse_citations
from src.gateway.production_controller import ProductionMultimodalController


@contextmanager
def _block_network_connections():
    """Apply the tracked outbound guard's deny-all policy for one fake run."""
    original_socket = socket.socket
    original_create_connection = socket.create_connection
    attempts = []

    class DeniedSocket(original_socket):
        def connect(self, address):
            attempts.append(repr(address))
            _outbound_guard_check(address, set())

        def connect_ex(self, address):
            attempts.append(repr(address))
            _outbound_guard_check(address, set())

    def denied_create_connection(address, *args, **kwargs):
        attempts.append(repr(address))
        _outbound_guard_check(address, set())

    socket.socket = DeniedSocket
    socket.create_connection = denied_create_connection
    try:
        yield attempts
    finally:
        socket.socket = original_socket
        socket.create_connection = original_create_connection


class _FakeGateway:
    __omni_fake_provider__ = True

    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, **kwargs):
        self.calls.append({"prompt": prompt, "media": list(media or []), "max_tokens": max_tokens})
        citation_match = re.search(r"Allowed citation tokens: \[([^\]]+)\]", prompt)  # a label, such as E1
        reply = self.reply.replace("{id}", citation_match.group(1) if citation_match else "")
        return GenerationResult(
            text=reply,
            model="fake-reader",
            backend="fake",
            finish_reason="stop",
            prompt_tokens=32,
            completion_tokens=12,
            latency_ms=1.0,
            request_id=f"m38-fake-{len(self.calls)}",
        )

    def embed_text(self, *_args, **_kwargs):
        raise AssertionError("M38 requests must not dispatch embeddings")

    def embed_multimodal(self, *_args, **_kwargs):
        raise AssertionError("M38 requests must not dispatch multimodal embeddings")

    def rerank(self, *_args, **_kwargs):
        raise AssertionError("M38 supplied evidence requires no reranker call")


def _request(
    fake: _FakeGateway,
    monkeypatch,
    body: dict,
    *,
    retrieved_text: bool = False,
    named_rows_enabled: bool = False,
):
    for key in (
        "MMR_TABLE_NAMED_ROW_COMPARISONS",
        "MMR_READER_TYPED_CONTRACT",
        "MMR_READER_ANSWER_CONTRACT",
        "MMR_M15L_CANONICALIZE",
        "MMR_M16O_NATIVE_EVIDENCE_PACKAGING",
        "MMR_M18B_EVIDENCE_HANDLES",
        "MMR_M16W_SOURCE_BINDING",
        "MMR_READER_FINGERPRINT_KEY",
        "MMR_READER_OBSERVABILITY",
    ):
        monkeypatch.delenv(key, raising=False)
    if named_rows_enabled:
        monkeypatch.setenv("MMR_TABLE_NAMED_ROW_COMPARISONS", "1")

    old_agent = dependencies._agent_instance
    old_controller = getattr(controller_module, "_controller_instance", None)
    global_admission_controller.reset()
    try:
        with _block_network_connections() as attempts:
            monkeypatch.setattr("src.gateway.controller_retrieval.PersistentSearchEngine", lambda **_kwargs: object())
            monkeypatch.setattr(controller_module, "HierarchicalRouter", lambda **_kwargs: None)
            controller = ProductionMultimodalController(
                model_gateway=fake,
                minicpm_client=SimpleNamespace(),
                max_generation_tokens=256,
                max_model_calls=1,
            )
            assert controller.gateway is fake
            controller.hierarchical_router = None
            if retrieved_text:
                controller._retrieve_corpus_candidates = lambda *_args, **_kwargs: ([{
                    "id": "doc_lima",
                    "candidate_id": "doc_lima",
                    "source_id": "travel-note",
                    "source_name": "travel-note",
                    "content": "The itinerary names Lima.",
                    "modality": "TEXT",
                    "score": 0.9,
                    "first_stage_rank": 1,
                    "first_stage_ranks": {"text_dense": 1},
                    "retrieval_tracks": ["text_dense"],
                    "metadata": {},
                }], {"raw_count": 1})
            dependencies._agent_instance = SearchAgent.__new__(SearchAgent)
            controller_module._controller_instance = controller
            with TestClient(app, raise_server_exceptions=False) as client:
                response = client.post("/v1/search", json=body, headers={"X-Request-ID": "m38-fake-route"})
        assert attempts == [], f"fake-provider request attempted network access: {attempts}"
        assert response.status_code == 200, response.text
        assert len(fake.calls) == 1
        return response.json(), fake.calls[0]
    finally:
        global_admission_controller.reset()
        dependencies._agent_instance = old_agent
        controller_module._controller_instance = old_controller


def _table_body(table, question="Which region has more orders, and by how many?"):
    return {
        "query": question,
        "source_context": {"table": table},
        "request_options": {"include_evidence": True},
    }


def _direct_difference_check(answer, table_rows, question, *, named_rows_enabled=False):
    raw = answer
    outcome = apply_calculations(raw)
    evidence = "Table (one row per line, cells separated by |):\n" + "\n".join(
        " | ".join(str(cell) for cell in row) for row in table_rows
    )
    return validate_grounded_difference(
        raw,
        outcome.answer,
        evidence,
        outcome,
        question=question,
        allow_named_rows=named_rows_enabled,
    )


def test_m38_complete_supplied_table_releases_correct_answer_and_exact_candidate_citation(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has <calc>12 - 9</calc> more orders, stated in {id}."
    )
    body, call = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "ANSWERED"
    cited = body["citations"][0]["candidate_id"]
    assert re.fullmatch(r"request_context_[0-9a-f]{16}", cited) and cited not in call["prompt"]
    assert body["answer"] == f"North has 3 more orders, stated in [{cited}]."
    assert body["route"] == "QWEN_TEXT"
    assert body["citations"] and body["citations"][0]["citation_valid"] is True
    assert body["evidence"][0]["source_id"] == "authorized_request_context"
    assert body["telemetry"]["citation_verifier_status"] == "VERIFIED"
    assert body["telemetry"]["calculations_count"] == 1
    assert "calculations" not in body["telemetry"]
    assert "including its square brackets" in call["prompt"]


def test_m38_reversed_values_release_the_other_region(monkeypatch):
    fake = _FakeGateway(
        "Working: North 9, South 12; calculated.\n"
        "Answer: South has <calc>12 - 9</calc> more orders than North [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "9"], ["South", "12"],
    ]))

    assert body["status"] == "ANSWERED"
    assert "South has 3 more orders than North" in body["answer"]
    assert body["citations"][0]["citation_valid"] is True


def test_m38_correct_math_with_wrong_winning_row_is_rejected(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: South has <calc>12 - 9</calc> more orders than North [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []
    reason = _direct_difference_check(
        "South has <calc>12 - 9</calc> more orders than North.",
        [["Region", "Orders"], ["North", "12"], ["South", "9"]],
        "Which region has more orders, and by how many?",
    )[1]
    assert reason == "ANSWER_WINNER_MISMATCH"


def test_m38_three_row_named_comparison_is_supported(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12 and South 9; calculated.\n"
        "Answer: North has <calc>12 - 9</calc> more orders than South [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body(
        [["Region", "Orders"], ["North", "12"], ["South", "9"], ["East", "7"]],
        question="By how many orders does North have more than South?",
    ), named_rows_enabled=True)

    assert body["status"] == "ANSWERED"
    assert "North has 3 more orders than South" in body["answer"]
    assert body["citations"][0]["citation_valid"] is True


def test_m38_three_row_unnamed_comparison_fails_closed(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has <calc>12 - 9</calc> more orders than South [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"], ["East", "7"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["citations"] == []
    reason = _direct_difference_check(
        "North has <calc>12 - 9</calc> more orders than South.",
        [["Region", "Orders"], ["North", "12"], ["South", "9"], ["East", "7"]],
        "Which region has more orders, and by how many?",
    )[1]
    assert reason == "MULTIROW_COMPARISON_DISABLED"
    reason = _direct_difference_check(
        "North has <calc>12 - 9</calc> more orders than South.",
        [["Region", "Orders"], ["North", "12"], ["South", "9"], ["East", "7"]],
        "Which region has more orders, and by how many?",
        named_rows_enabled=True,
    )[1]
    assert reason == "MULTIROW_COMPARISON_NOT_EXPLICIT"


def test_m38_negated_numeric_comparison_is_rejected(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North does not have more orders than South; difference <calc>12 - 9</calc> [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    reason = _direct_difference_check(
        "North does not have more orders than South; difference <calc>12 - 9</calc>.",
        [["Region", "Orders"], ["North", "12"], ["South", "9"]],
        "Which region has more orders, and by how many?",
    )[1]
    assert reason == "ANSWER_WINNER_MISMATCH"


def test_m38_named_lower_comparison_uses_the_smaller_row(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: South has <calc>12 - 9</calc> fewer orders than North [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ], question="By how many orders does South have fewer than North?"))

    assert body["status"] == "ANSWERED"
    assert "South has 3 fewer orders than North" in body["answer"]


def test_m38_equal_values_release_neither_and_zero_difference(monkeypatch):
    fake = _FakeGateway(
        "Working: North 10, South 10; calculated.\n"
        "Answer: Neither region has more orders; the difference is <calc>10 - 10</calc> orders [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "10"], ["South", "10"],
    ]))

    assert body["status"] == "ANSWERED"
    assert "Neither region has more orders" in body["answer"]
    assert "difference is 0 orders" in body["answer"]
    assert body["citations"][0]["citation_valid"] is True


def test_m38_equal_values_do_not_release_a_contradictory_winner(monkeypatch):
    fake = _FakeGateway(
        "Working: North 10, South 10; calculated.\n"
        "Answer: North has <calc>10 - 10</calc> more orders than South [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "10"], ["South", "10"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["citations"] == []


def test_m38_zero_value_comparison_is_supported(monkeypatch):
    fake = _FakeGateway(
        "Working: North 0, South 3; calculated.\n"
        "Answer: South has <calc>3 - 0</calc> more orders than North [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "0"], ["South", "3"],
    ]))

    assert body["status"] == "ANSWERED"
    assert "South has 3 more orders than North" in body["answer"]


def test_m38_missing_table_value_rejects_an_unsupported_calculation(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12 and South 8; calculated.\n"
        "Answer: North has <calc>12 - 8</calc> more orders [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", ""],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["abstained"] is True
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []


def test_m38_wrong_difference_is_rejected_even_when_operands_are_present(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has 2 more orders (<calc>12 - 9</calc>) [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []


def test_m38_repeated_operand_cannot_replace_a_table_value(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has <calc>12 - 12</calc> more orders [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []


def test_m38_unauthorized_table_citation_remains_rejected(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has <calc>12 - 9</calc> more orders [intruder_42]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []


def test_m38_known_id_elsewhere_in_prose_is_not_repaired_as_a_citation(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: The source ID {id} is noted. North has <calc>12 - 9</calc> more orders."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", "12"], ["South", "9"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["telemetry"]["citation_verifier_status"] == "NO_CITATIONS"
    assert body["citations"] == []


def test_m38_source_context_text_does_not_use_table_terminal_id_repair(monkeypatch):
    fake = _FakeGateway("Lima {id}")
    body, _ = _request(fake, monkeypatch, {
        "query": "Which city is named in the note?",
        "source_context": {"text": "The itinerary names Lima."},
        "request_options": {"include_evidence": True},
    })

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["citations"] == []


def test_m38_terminal_repair_ignores_quoted_negated_and_descriptive_ids():
    candidate_id = "request_context_d98192e0bbb09375"
    known = [candidate_id]
    quoted = f'The quoted token is "{candidate_id}"'
    negated = f"Do not cite {candidate_id}"
    descriptive = f"The source ID is {candidate_id}"

    assert bracket_terminal_known_citation(quoted, known) == quoted
    assert bracket_terminal_known_citation(negated, known) == negated
    assert bracket_terminal_known_citation(descriptive, known) == descriptive


def test_m38_bracketed_quoted_id_remains_syntactic_not_semantic_verification():
    candidate_id = "request_context_d98192e0bbb09375"
    parsed = parse_citations(f'The quoted text is "supported [{candidate_id}]".', [candidate_id])

    assert parsed.valid_ids == [candidate_id]
    assert parsed.invalid_tokens == []


def test_m38_valid_retrieved_text_answer_remains_accepted(monkeypatch):
    fake = _FakeGateway("Lima [doc_lima]")
    body, call = _request(fake, monkeypatch, {
        "query": "Which city is named in the travel note?",
        "corpus_scope": "nfcorpus_dev",
        "request_options": {"include_evidence": True},
    }, retrieved_text=True)

    assert body["status"] == "ANSWERED"
    assert body["answer"] == "Lima [doc_lima]"
    assert body["citations"] and body["citations"][0]["citation_valid"] is True
    assert body["evidence"][0]["source_id"] == "travel-note"
    assert "Verified Evidence Blocks:" in call["prompt"]


def test_m38_attached_image_answer_path_is_unchanged(monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
    image_data = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    fake = _FakeGateway("The image is a blue square [user_image].")
    body, call = _request(fake, monkeypatch, {
        "query": "What color is the square?",
        "image": image_data,
        "request_options": {"include_evidence": True},
    })

    assert body["status"] == "ANSWERED"
    assert body["route"] == "QWEN_IMAGE"
    assert body["answer"] == "The image is a blue square [user_image]."
    assert body["citations"] and body["citations"][0]["citation_valid"] is True
    assert len(call["media"]) == 1


def test_m38_multiple_rows_and_columns_fail_closed_as_unsupported(monkeypatch):
    fake = _FakeGateway(
        "Working: North 12, South 9; calculated.\n"
        "Answer: North has <calc>12 - 9</calc> more orders [ {id} ]."
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders", "Staff"],
        ["North", "12", "4"],
        ["South", "9", "3"],
        ["East", "8", "2"],
    ]))

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []


@pytest.mark.parametrize(
    "north,south,expression,answer,expected",
    [
        ("2.5", "1.25", "2.5 - 1.25", "North has <calc>2.5 - 1.25</calc> more orders", "North has 1.25 more orders"),
        ("-2", "-5", "-2 - (-5)", "North has <calc>-2 - (-5)</calc> more orders", "North has 3 more orders"),
    ],
)
def test_m38_decimal_and_negative_table_values_are_supported(
    monkeypatch, north, south, expression, answer, expected
):
    fake = _FakeGateway(
        f"Working: North {north}, South {south}; calculated.\n"
        f"Answer: {answer} [ {{id}} ]"
    )
    body, _ = _request(fake, monkeypatch, _table_body([
        ["Region", "Orders"], ["North", north], ["South", south],
    ]))

    assert body["status"] == "ANSWERED"
    assert expected in body["answer"]
    assert body["citations"][0]["citation_valid"] is True
    assert body["telemetry"]["calculations_count"] == 1
    assert "calculations" not in body["telemetry"]

def test_m38_mixed_known_and_unknown_citations_withhold_the_answer(monkeypatch):
    fake = _FakeGateway("Paris is the capital [ {id}, intruder_42 ].")
    body, _ = _request(fake, monkeypatch, {
        "query": "Which city is the capital of France?",
        "source_context": {"text": "Paris is the capital of France."},
        "request_options": {"include_evidence": True},
    })

    assert body["status"] == "INSUFFICIENT_EVIDENCE"
    assert body["abstained"] is True
    assert "Paris is the capital" not in body["answer"]
    assert body["primary_failure_reason"] == "UNSUPPORTED_ANSWER"
    assert body["citations"] == []
    assert body["telemetry"]["citation_verifier_status"] == "INVALID_CITATIONS"
