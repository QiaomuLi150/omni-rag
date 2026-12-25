"""Accounting labels distinguish controller stages from provider POST counts."""

from src.gateway.reader_accounting import inference_accounting_snapshot, public_usage


def row(step="primary_answer", *, count=1, exact=True, started=True, status=200, reason="primary"):
    return {
        "authorized_step_id": step,
        "reason": reason,
        "dispatch_started": started,
        "provider_call_count": count,
        "provider_call_count_exact": exact,
        "provider_call_count_source": "provider_adapter_counter",
        "provider_status": status,
    }


def telemetry(dispatch_count, rows, completed=0):
    return {
        "inference_dispatches": {
            "physical_dispatch_count": dispatch_count,
            "completed_generation_count": completed,
        },
        "reader_execution": {"dispatches": rows},
    }


def test_zero_dispatch_is_explicit_when_ledger_confirms_zero():
    result = inference_accounting_snapshot(telemetry(0, []))
    assert result["reader_dispatch_attempts"] == 0
    assert result["reader_invocations_started"] == 0
    assert result["provider_attempts_adapter_reported"] == 0
    assert result["provider_attempts_exact"] is True
    assert result["provider_attempts_status"] == "NOT_DISPATCHED"
    assert result["unconfirmed_provider_attempt_dispatches"] == 0


def test_one_successful_generation_has_distinct_counts():
    result = inference_accounting_snapshot(telemetry(1, [row()], completed=1))
    assert result["reader_dispatch_attempts"] == 1
    assert result["reader_invocations_started"] == 1
    assert result["reader_dispatches_returned"] == 1
    assert result["provider_attempts_adapter_reported"] == 1
    assert result["provider_attempts_exact"] is True
    assert result["provider_retry_or_resend_posts"] == 0
    assert result["provider_dispatches_with_status"] == 1


def test_one_dispatch_can_report_two_adapter_posts_after_resend():
    usage = public_usage(telemetry(1, [row(count=2)], completed=1), {})
    assert usage["model_calls"] == 1
    assert usage["model_calls_scope"] == "reader_dispatch_attempts"
    assert usage["inference_accounting"]["provider_attempts_adapter_reported"] == 2
    assert usage["inference_accounting"]["provider_retry_or_resend_posts"] == 1
    assert usage["inference_accounting"]["per_http_attempt_receipts"] == "NOT_RETAINED"


def test_ambiguous_adapter_count_is_not_promoted_to_exact():
    result = inference_accounting_snapshot(telemetry(1, [row(count=1, exact=False)]))
    assert result["provider_attempts_adapter_known_sum"] == 1
    assert result["provider_attempts_adapter_reported"] is None
    assert result["provider_attempts_exact"] is False
    assert result["provider_attempts_status"] == "PARTIAL_ADAPTER_COUNT"
    assert result["unconfirmed_provider_attempt_dispatches"] == 1


def test_controller_fallback_count_is_not_mislabeled_as_adapter_reporting():
    observed = row(count=1, exact=False)
    observed["provider_call_count_source"] = "controller_default"
    result = inference_accounting_snapshot(telemetry(1, [observed]))
    assert result["provider_attempts_adapter_known_sum"] is None
    assert result["provider_attempts_adapter_reported"] is None
    assert result["provider_attempts_exact"] is False
    assert result["unconfirmed_provider_attempt_dispatches"] == 1


def test_minicpm_budget_attempt_remains_separate_from_adapter_post_counts():
    t = telemetry(1, [row(count=None, exact=False)])
    t["reader_execution"]["dispatches"][0]["provider_call_count_source"] = "unavailable"
    t["reader_execution"]["dispatches"][0]["provider_call_count"] = None
    t["minicpm_request_budget"] = {"attempted": 1}
    usage = public_usage(t, {})
    assert usage["inference_accounting"]["provider_attempts_adapter_reported"] is None
    assert usage["inference_accounting"]["provider_attempts_exact"] is False
    assert usage["minicpm_provider_calls"] == 1
    assert usage["minicpm_calls_scope"] == "budgeted_minicpm_client_attempts"


def test_dispatch_without_reader_receipt_is_unconfirmed():
    result = inference_accounting_snapshot(telemetry(1, []))
    assert result["reader_dispatch_attempts"] == 1
    assert result["reader_invocations_started"] == 0
    assert result["provider_attempts_adapter_reported"] is None
    assert result["provider_attempts_exact"] is False
    assert result["provider_attempts_status"] == "UNKNOWN_ATTEMPT_COUNT"
    assert result["unconfirmed_provider_attempt_dispatches"] == 1


def test_primary_and_repair_are_separate_reader_invocations():
    rows = [
        row(),
        row("table_answer_repair", started=False, count=0, reason="explicit_table_answer_repair"),
    ]
    result = inference_accounting_snapshot(telemetry(1, rows, completed=1))
    assert result["reader_dispatch_attempts"] == 1
    assert result["reader_invocations_started"] == 1
    assert result["provider_attempts_adapter_reported"] == 1
    assert result["reader_repair_intents"] == 1
    assert result["reader_repair_invocations_started"] == 0

    rows[1]["dispatch_started"] = True
    rows[1]["provider_call_count"] = 1
    result = inference_accounting_snapshot(telemetry(2, rows, completed=2))
    assert result["reader_dispatch_attempts"] == 2
    assert result["reader_invocations_started"] == 2
    assert result["provider_attempts_adapter_reported"] == 2
    assert result["reader_repair_intents"] == 1
    assert result["reader_repair_invocations_started"] == 1


def test_legacy_without_ledger_remains_explicitly_unavailable():
    usage = public_usage({}, {})
    assert usage["model_calls"] == 0
    assert usage["model_calls_scope"] == "legacy"
    assert usage["inference_accounting"]["provider_attempts_exact"] is None
    assert usage["inference_accounting"]["provider_attempts_status"] == "UNAVAILABLE"
    assert usage["inference_accounting"]["unconfirmed_provider_attempt_dispatches"] is None


def test_empty_reader_observation_without_ledger_is_not_called_zero():
    result = inference_accounting_snapshot({"reader_execution": {"dispatches": []}})
    assert result["provider_attempts_adapter_reported"] is None
    assert result["provider_attempts_exact"] is None
    assert result["provider_attempts_status"] == "UNAVAILABLE"
