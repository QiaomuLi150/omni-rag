"""Privacy-safe reader observations and explicitly scoped inference counts."""

from src.gateway.minicpm_budget import model_post_summary


def _nonnegative_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def inference_accounting_snapshot(telemetry):
    """Summarize controller and adapter counts without calling them physical receipts.

    ``model_calls`` remains the legacy reader-dispatch count in ``public_usage``.
    Per-invocation adapter counters can include HTTP resends, while the dispatch
    ledger counts one controller invocation. The API does not retain an
    independent record for every HTTP attempt, so exact physical attempt totals
    are never inferred when adapter evidence is absent or ambiguous.
    """
    if not isinstance(telemetry, dict):
        telemetry = {}

    ledger = telemetry.get("inference_dispatches")
    ledger = ledger if isinstance(ledger, dict) else None
    dispatch_count = ledger.get("physical_dispatch_count") if ledger else None
    if not _nonnegative_int(dispatch_count):
        dispatches = ledger.get("physical_dispatches") if ledger else None
        dispatch_count = len(dispatches) if isinstance(dispatches, list) else None

    responses_returned = ledger.get("completed_generation_count") if ledger else None
    if not _nonnegative_int(responses_returned):
        responses_returned = None

    execution = telemetry.get("reader_execution")
    reader_rows = execution.get("dispatches") if isinstance(execution, dict) else None
    if not isinstance(reader_rows, list):
        reader_rows = telemetry.get("reader_dispatches")
    rows_available = isinstance(reader_rows, list)
    rows = [row for row in reader_rows if isinstance(row, dict)] if rows_available else []
    started = [row for row in rows if row.get("dispatch_started") is True]

    reported_counts = [
        row["provider_call_count"]
        for row in started
        if row.get("provider_call_count_source") == "provider_adapter_counter"
        if _nonnegative_int(row.get("provider_call_count"))
    ]
    exact_rows = [
        row
        for row in started
        if row.get("provider_call_count_source") == "provider_adapter_counter"
        if row.get("provider_call_count_exact") is True
        and _nonnegative_int(row.get("provider_call_count"))
    ]

    if rows_available and dispatch_count is None and not started:
        # An empty/intent-only observation without a ledger cannot prove that
        # it is the complete set of dispatches.
        unconfirmed = None
        exact = None
    elif rows_available:
        unmatched_dispatches = max(0, (dispatch_count or 0) - len(started))
        unconfirmed = len(started) - len(exact_rows) + unmatched_dispatches
        if dispatch_count is not None and len(started) > dispatch_count:
            unconfirmed += len(started) - dispatch_count
        if unconfirmed == 0 and (dispatch_count is not None or started):
            exact = True
        elif started or (dispatch_count or 0) > 0:
            exact = False
        else:
            exact = True
    elif dispatch_count == 0:
        unconfirmed = 0
        exact = True
    elif dispatch_count is not None:
        unconfirmed = dispatch_count
        exact = False
    else:
        unconfirmed = None
        exact = None

    known_sum = sum(reported_counts) if reported_counts else (
        0 if dispatch_count == 0 or (rows_available and not started) else None
    )
    exact_total = known_sum if exact is True else None
    retry_posts = (
        sum(max(0, row["provider_call_count"] - 1) for row in exact_rows)
        if exact is True
        else None
    )
    provider_status_rows = sum(
        _nonnegative_int(row.get("provider_status")) for row in started
    )

    def is_repair(row):
        step = str(row.get("authorized_step_id", "")).casefold()
        reason = str(row.get("reason", "")).casefold()
        return "repair" in step or "repair" in reason

    repair_rows = [row for row in rows if is_repair(row)]
    if exact is True and not started:
        attempt_status = "NOT_DISPATCHED"
    elif exact is True:
        attempt_status = "EXACT_ADAPTER_COUNT"
    elif reported_counts:
        attempt_status = "PARTIAL_ADAPTER_COUNT"
    elif (dispatch_count or 0) > 0:
        attempt_status = "UNKNOWN_ATTEMPT_COUNT"
    else:
        attempt_status = "UNAVAILABLE"

    return {
        "schema": "omni-rag-inference-accounting-v1",
        "reader_dispatch_attempts": dispatch_count,
        "reader_invocations_started": len(started) if rows_available else (0 if dispatch_count == 0 else None),
        "reader_dispatches_returned": responses_returned,
        "provider_attempts_adapter_reported": exact_total,
        "provider_attempts_adapter_known_sum": known_sum,
        "provider_attempts_exact": exact,
        "provider_attempts_status": attempt_status,
        "provider_retry_or_resend_posts": retry_posts,
        "provider_dispatches_with_status": provider_status_rows if rows_available else None,
        "unconfirmed_provider_attempt_dispatches": unconfirmed,
        "reader_repair_intents": len(repair_rows) if rows_available else None,
        "reader_repair_invocations_started": sum(row.get("dispatch_started") is True for row in repair_rows) if rows_available else None,
        "per_http_attempt_receipts": "NOT_RETAINED",
        "adapter_count_scope": "provider_adapter_counter_posts",
    }


def apply_failure_observation(telemetry, observation):
    if not observation:
        return
    telemetry.reader_execution = observation
    telemetry.reader_dispatches = list(observation.get('dispatches',[]))
    calls=[r for r in telemetry.reader_dispatches if r.get('dispatch_started')]
    telemetry.reader_provider_call_count = sum((r.get('provider_call_count') or 0) for r in calls)
    observation['provider_call_count_exact'] = all(r.get('provider_call_count_exact',False) for r in calls)
    telemetry.native_evidence_packaging = dict(observation.get('native_evidence_packaging',{}))
    telemetry.evidence_pack_observation = dict(observation.get('evidence_pack_observation',{}))
    usage=[r for r in calls if r.get('usage_available')]
    available = bool(calls) and len(usage)==len(calls) and all(r.get('provider_call_count')==1 for r in calls)
    # Partial known cost stays available separately, never presented as a total.
    telemetry.tokens.input_tokens=sum(r['input_tokens'] for r in usage) if available else None
    telemetry.tokens.output_tokens=sum(r['output_tokens'] for r in usage) if available else None
    telemetry.tokens.total_tokens=(telemetry.tokens.input_tokens+telemetry.tokens.output_tokens) if available else None
    telemetry.tokens.usage_status='AVAILABLE' if available else ('UNAVAILABLE' if calls else 'NOT_DISPATCHED')
    observation['known_usage']={k:sum(r[k] for r in usage) for k in ['input_tokens','output_tokens']}
    observation['usage_status']=telemetry.tokens.usage_status


def public_usage(telemetry, legacy_metrics):
    """Keep transport status semantics; expose known calls on dictionary metrics."""
    ledger=telemetry.get('inference_dispatches') or {}
    count=ledger.get('physical_dispatch_count')
    return {'model_calls':int(count) if count is not None else getattr(legacy_metrics,'model_calls_count',0),
            'model_calls_scope':'reader_dispatch_attempts' if count is not None else 'legacy',
            'inference_accounting':inference_accounting_snapshot(telemetry),
            **({'minicpm_provider_calls':telemetry['minicpm_request_budget']['attempted'],
                'minicpm_calls_scope':'budgeted_minicpm_client_attempts',
                'generation_model_posts':model_post_summary(telemetry['minicpm_request_budget'])}
               if telemetry.get('minicpm_request_budget') is not None else {}),
            **(telemetry.get('tokens') or {})}
