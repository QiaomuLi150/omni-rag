"""Streamlit front end for the isolated Omni-RAG prototyping API.

Run from the repository root with ``streamlit run ui/prototype.py``. The UI is
a thin client: indexing and question answering both go through the dedicated
prototype API, never directly to Qdrant or model services.
"""

from __future__ import annotations

import base64
from html import escape
import ipaddress
import mimetypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import requests
import streamlit as st

# `streamlit run ui/prototype.py` puts ui/ on the path, not the repository root.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ui.components import theme  # noqa: E402
from ui.components.delivery_note import delivery_note, location, media_sent, sent_as  # noqa: E402


API_BASE_URL = os.getenv("SEARCH_API_BASE_URL", "http://127.0.0.1:8005").rstrip("/")
API_KEY = os.getenv("SEARCH_API_KEY", "").strip()
PROTOTYPE_API_KEY = os.getenv("PROTOTYPE_API_KEY", "").strip()
REQUEST_TIMEOUT_SECONDS = float(os.getenv("UI_REQUEST_TIMEOUT_SECONDS", "70"))
INGESTION_TIMEOUT_SECONDS = float(os.getenv("UI_INGESTION_TIMEOUT_SECONDS", "1800"))
MAX_IMAGE_BYTES = 18 * 1024 * 1024
MAX_AUDIO_BYTES = 35 * 1024 * 1024
MAX_VIDEO_BYTES = 35 * 1024 * 1024
MAX_INGESTION_BYTES = 20 * 1024 * 1024
TEXT_SUFFIXES = ["txt", "md", "markdown", "rst", "html", "htm", "pdf", "jsonl"]
IMAGE_SUFFIXES = ["jpg", "jpeg", "png", "webp", "bmp"]
AUDIO_SUFFIXES = ["wav", "mp3", "flac", "ogg", "m4a"]
VIDEO_SUFFIXES = ["mp4", "mov", "webm", "mkv"]
AV_LICENCES = [
    "OWNED",
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-3.0",
    "CC-BY-NC-SA-4.0",
    "DATASET-TERMS-RESEARCH",
]


def _is_loopback_api_url(value: str) -> bool:
    """Only allow the prototype UI to send uploads or queries to a loopback IP."""
    try:
        parsed = urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except (ValueError, TypeError):
        return False
    return (
        parsed.scheme in {"http", "https"}
        and address.is_loopback
        and parsed.username is None
        and parsed.password is None
        and (port is None or 1 <= port <= 65535)
        and parsed.path in {"", "/"}
        and not parsed.query
        and not parsed.fragment
    )


def _api_endpoint_label(value: str) -> str:
    """Display endpoint location without credentials, path, query, or fragment."""
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or "invalid-host"
        if ":" in host:
            host = f"[{host}]"
        port = f":{parsed.port}" if parsed.port is not None else ""
        return f"{parsed.scheme}://{host}{port}"
    except ValueError:
        return "invalid endpoint configuration"


API_BASE_IS_LOOPBACK = _is_loopback_api_url(API_BASE_URL)


def _require_loopback_api() -> None:
    if not API_BASE_IS_LOOPBACK:
        raise RuntimeError("Prototype API URL must be a loopback IP such as http://127.0.0.1:8005.")


st.set_page_config(
    page_title="Omni-RAG · Multimodal RAG console",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if PROTOTYPE_API_KEY:
        headers["X-Prototype-API-Key"] = PROTOTYPE_API_KEY
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


def _response_error(response: requests.Response) -> str:
    try:
        body = response.json()
        detail = str(body.get("detail") or body.get("message") or "")[:500]
        if body.get("error_code"):
            detail = f"`{str(body['error_code'])[:64]}` {detail}"
    except (ValueError, AttributeError):
        detail = response.text[:500]
    return f"HTTP {response.status_code}. {detail}".strip()


def _json_response(response: requests.Response) -> dict[str, Any]:
    if response.status_code >= 400:
        raise RuntimeError(_response_error(response))
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError("The prototype API returned a non-JSON response.") from exc
    if not isinstance(body, dict):
        raise RuntimeError("The prototype API response was not a JSON object.")
    return body


def _list_corpora() -> list[dict[str, Any]]:
    _require_loopback_api()
    response = requests.get(
        f"{API_BASE_URL}/prototype/corpora",
        headers=_headers(),
        timeout=(3, 10),
        allow_redirects=False,
    )
    return _json_response(response).get("corpora", [])


def _compatible_attachment_contexts(corpora: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Return corpus scopes supported as complementary context for media uploads.

    The current controller has a tested attachment + scoped-text path for
    image, audio, and video questions. Other corpus modalities use distinct
    reader/retrieval contracts and must be selected through corpus-only mode
    until an explicit mixed-media contract is available.
    """
    return {
        str(row["scope"]): row
        for row in corpora
        if row.get("scope") and row.get("modality") == "text"
    }


def _data_uri(upload: Any, expected_kind: str) -> str:
    """Encode one in-memory media attachment; the Streamlit app does not persist it."""
    data = upload.getvalue()
    max_bytes = {
        "image": MAX_IMAGE_BYTES,
        "audio": MAX_AUDIO_BYTES,
        "video": MAX_VIDEO_BYTES,
    }.get(expected_kind)
    if max_bytes is None:
        raise ValueError("Unsupported media attachment type.")
    if not data:
        raise ValueError("The uploaded file is empty.")
    if len(data) > max_bytes:
        raise ValueError(f"Choose a {expected_kind} smaller than {max_bytes // (1024 * 1024)} MiB.")

    mime = (getattr(upload, "type", None) or "").lower()
    if not mime or mime == "application/octet-stream":
        mime = mimetypes.guess_type(getattr(upload, "name", ""))[0] or ""
    if not mime.startswith(f"{expected_kind}/"):
        raise ValueError(f"The uploaded file does not look like {expected_kind} media.")
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _post_search(payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """Send one application request without redirects or client-side retries."""
    _require_loopback_api()
    started = time.perf_counter()
    response = requests.post(
        f"{API_BASE_URL}/v1/search",
        json=payload,
        headers=_headers(),
        timeout=(5, REQUEST_TIMEOUT_SECONDS),
        allow_redirects=False,
    )
    return _json_response(response), (time.perf_counter() - started) * 1000


def _get_operator_trace(
    request_id: str, operator_key: str | None = None
) -> tuple[dict[str, Any] | None, str | None]:
    """Fetch private diagnostics with session and operator credentials separately."""
    operator_key = str(operator_key or st.session_state.get("omni_operator_trace_key", "")).strip()
    if not operator_key:
        return None, "Operator trace is hidden. Enter a session-scoped operator key to view it."
    if not API_BASE_IS_LOOPBACK:
        return None, "Operator traces are unavailable because the prototype API URL is not loopback."
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id or ""):
        return None, "The API did not return a valid request ID for trace lookup."
    try:
        headers = _headers()
        headers["Authorization"] = f"Bearer {operator_key}"
        response = requests.get(
            f"{API_BASE_URL}/ops/traces/{quote(request_id, safe='')}",
            headers=headers,
            timeout=(3, 10),
            allow_redirects=False,
        )
    except requests.RequestException:
        return None, "Operator trace could not be reached. The QA request itself was not repeated."
    if response.status_code == 404:
        return None, "No trace was found for this request. Trace storage may be disabled."
    if response.status_code == 503:
        return None, "Operator trace storage or operator authentication is not configured on the API."
    if response.status_code in {401, 403}:
        return None, "The operator key was rejected by the API."
    if response.status_code >= 400:
        return None, f"Trace lookup returned HTTP {response.status_code}."
    try:
        body = response.json()
    except ValueError:
        return None, "The operator endpoint returned an invalid response."
    return (body, None) if isinstance(body, dict) else (None, "The operator endpoint returned an invalid response.")


def _usage_observability(response: dict[str, Any]) -> list[str]:
    usage = response.get("usage") or {}
    lines = []
    input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
    if input_tokens is not None or output_tokens is not None:
        qualifier = " (estimated)" if usage.get("estimated") or usage.get("usage_status") == "ESTIMATED" else ""
        lines.append(f"Tokens in/out: {input_tokens if input_tokens is not None else 'n/a'}/{output_tokens if output_tokens is not None else 'n/a'}{qualifier}")
    if usage.get("model_calls") is not None:
        lines.append(f"Application model calls: {usage['model_calls']}")
    telemetry = response.get("telemetry") or {}
    if telemetry.get("minicpm_provider_calls") is not None:
        lines.append(f"MiniCPM provider calls: {telemetry['minicpm_provider_calls']}")
    dispatches = telemetry.get("reader_dispatches") or []
    exact_receipts = [item for item in dispatches if item.get("provider_call_count_exact") is True]
    if exact_receipts:
        calls = sum(int(item.get("provider_call_count") or 0) for item in exact_receipts)
        lines.append(f"Exact provider receipts: {calls} across {len(exact_receipts)} dispatch record(s)")
    media_status = telemetry.get("provider_media_consumption") or telemetry.get("native_media_consumption")
    if media_status:
        lines.append(f"Provider media consumption: {media_status}")
    if not any("MiniCPM provider calls" in line or "Exact provider receipts" in line for line in lines):
        lines.append("Provider-side physical call count: not reported")
    return lines


WITHHELD_REASONS = {
    "IMAGE_BUDGET_EXHAUSTED": "the reader's image limit was already used",
    "HANDOFF_DISABLED": "a page image with no text, and the text reader is not sent images",
    "VISION_READER_NOT_CONFIGURED": "no vision reader is configured",
    "VISION_READER_UNAVAILABLE": "the vision reader was unavailable",
    "READER_CONTRACT_UNSUPPORTED": "the typed-answer setting does not allow the vision reader",
    "MEDIA_OUTSIDE_ALLOWED_ROOTS": "its file is outside the folders the server may read",
    "MEDIA_FILE_MISSING": "its file is missing",
    "UNSUPPORTED_REPRESENTATION": "its file is not a supported image",
    "NO_READABLE_CONTENT": "it has no readable text or image",
    "AUDIO_NOT_SENT": "the reader takes one recording, and another was sent",
    "VIDEO_NOT_SENT": "the reader takes one video, and another was sent",
    "IMAGE_NOT_SENT": "the audio and video reader is not sent images",
    "EXCERPT_LIMIT": "its times did not fit in the one video excerpt",
    "TOP_MATCH_UNAVAILABLE": "the best match could not be read, and nothing was put in its place",
    "VIDEO_EXCERPT_FAILED": "the retrieved part of the video could not be cut out",
    "NO_FRAME_IN_INTERVAL": "none of the excerpt's frames falls in its time",
}
# The routes whose delivery the gateway plans item by item and records.
PLANNED_DELIVERY_ROUTES = {"QWEN_TEXT", "QWEN_IMAGE", "ASR_QWEN"}
NATIVE_DELIVERY_ROUTES = {"MINICPM_AUDIO", "MINICPM_AV", "MULTIMODAL_TEMPORAL"}  # one recording or video per call


def _reader_calls(telemetry: dict[str, Any]) -> int:
    return max(int(telemetry.get("reader_provider_call_count") or 0),
               int(telemetry.get("reader_physical_dispatch_count") or 0))


def _delivery_recorded(response: dict[str, Any]) -> bool:
    """True when an item not marked as withheld is known to have been sent to the reader."""
    telemetry = response.get("telemetry") or {}
    if response.get("route") in NATIVE_DELIVERY_ROUTES:
        return _reader_calls(telemetry) > 0
    return (response.get("route") in PLANNED_DELIVERY_ROUTES
            and telemetry.get("context_budget_status") == "E0_CURRENT_DELIVERED"
            and _reader_calls(telemetry) > 0)


def _reader_declined(response: dict[str, Any]) -> bool:
    """True when the reader was called and the gateway read its reply as a refusal."""
    telemetry = response.get("telemetry") or {}
    return (bool(response.get("abstained"))
            and str(telemetry.get("citation_verifier_status") or "").endswith("_MODEL_DECLINED")
            and _reader_calls(telemetry) > 0)


def _withheld_reason(item: dict[str, Any]) -> str | None:
    record = (item.get("metadata") or {}).get("reader_delivery") or {}
    if record.get("status") != "WITHHELD":
        return None
    return str(record.get("reason") or "NO_REASON_GIVEN")


def _reason_text(reason: str) -> str:
    plain = WITHHELD_REASONS.get(reason)
    return f"`{reason}` ({plain})" if plain else f"`{reason}`"


def _source_label(item: dict[str, Any]) -> str:
    source = item.get("source_name") or item.get("source_id") or "Unknown source"
    page = item.get("page_number")
    return f"{source}, page {page}" if page is not None else str(source)


def _render_withheld_notice(response: dict[str, Any], withheld: list[dict[str, Any]]) -> None:
    """Say next to the answer what was selected but not given to the reader."""
    if withheld:
        count = len(withheld)
        rows = "\n".join(f"- {_source_label(item)}: {_reason_text(_withheld_reason(item))}" for item in withheld)
        st.warning(f"**{count} selected item{'s' if count != 1 else ''} not given to the reader**, "
                   f"and not cited:\n\n{rows}")
        return
    # A declined answer returns no evidence, only how much of it was withheld.
    count = int((response.get("telemetry") or {}).get("reader_withheld_count") or 0)
    if count:
        st.warning(f"**{count} selected item{'s' if count != 1 else ''} could not be given to the reader.** "
                   "This reply does not say which.")


def _render_partial_notice(response: dict[str, Any]) -> None:
    """Counts of items the reader got only in part; a declined answer carries nothing else."""
    telemetry = response.get("telemetry") or {}
    partial = int(telemetry.get("reader_partial_count") or 0)
    shortened = int(telemetry.get("reader_truncated_count") or 0)
    lines = []
    if partial:
        lines.append(f"{partial} selected item{'s' if partial != 1 else ''} sent as text without "
                     f"{'their' if partial != 1 else 'its'} image, recording or video.")
    if shortened:
        lines.append(f"{shortened} selected item{'s' if shortened != 1 else ''} sent with shortened text.")
    if lines:
        st.info(" ".join(lines))


def _render_evidence_item(index: int, item: dict[str, Any]) -> None:
    source = item.get("source_name") or item.get("source_id") or "Unknown source"
    candidate = item.get("candidate_id") or item.get("evidence_id") or "unknown"
    modality = item.get("modality") or "unknown modality"
    reason = _withheld_reason(item)
    withheld = f" · withheld: {_reason_text(reason)}" if reason else ""
    metadata = item.get("metadata") or {}
    where = location(item) or location(metadata)
    if metadata.get("evidence_kind") == "speech_transcript":
        modality, where = f"speech transcript {where}".rstrip(), ""
    form = sent_as(metadata)
    st.markdown(f"**{index}. {source}**{', ' + where if where else ''} · `{candidate}` · {modality}"
                f"{' · sent as ' + form if form and not reason else ''}{withheld}")
    note = delivery_note(item.get("metadata"))
    if note:
        st.caption(f"Partly delivered, {note}.")
    snippet = item.get("snippet") or item.get("text") or ""
    if snippet:
        st.code(str(snippet)[:1200], language="text")


def _render_evidence(response: dict[str, Any], evidence: list[dict[str, Any]]) -> None:
    """List what was sent to the reader apart from what was selected but withheld, keeping the ranks."""
    ranked = list(enumerate(evidence, start=1))
    withheld = [(index, item) for index, item in ranked if _withheld_reason(item)]
    others = [(index, item) for index, item in ranked if not _withheld_reason(item)]
    title = f"Retrieved evidence ({len(evidence)} items{f', {len(withheld)} withheld' if withheld else ''})"
    with st.expander(title):
        if _delivery_recorded(response):
            st.markdown(f"**Sent to the reader ({len(others)})**")
            st.caption("Sent means put into the reader's request: long text may be shortened, and an item with "
                       "text may go without its image; an item marked partly delivered did. It does not show that the reader "
                       "used it.")
        else:
            st.caption("This reply does not record what the reader was given.")
        for index, item in others:
            _render_evidence_item(index, item)
        if withheld:
            st.markdown(f"**Withheld from the reader ({len(withheld)})**")
            for index, item in withheld:
                _render_evidence_item(index, item)


def _citation_numbers(citations: list[dict[str, Any]]) -> dict[str, int]:
    """Number each cited ID once, in the order the reply lists its citations."""
    numbers: dict[str, int] = {}
    for citation in citations:
        cid = str(citation.get("citation_id") or citation.get("candidate_id") or "")
        if cid and cid not in numbers:
            numbers[cid] = len(numbers) + 1
    return numbers


def _with_citation_marks(answer: str, citations: list[dict[str, Any]]) -> str:
    """Show each cited ID in the answer as a numbered badge; the IDs stay listed under Citations.

    Only bracketed IDs that the reply's own citation list names are replaced; any other text is left as it is.
    """
    numbers = _citation_numbers(citations)
    if not numbers:
        return answer

    def replace(match: re.Match[str]) -> str:
        ids = [part.strip() for part in match.group(1).split(",")]
        if not all(part in numbers for part in ids):
            return match.group(0)
        return " ".join(f":blue-badge[{numbers[part]}]" for part in ids)

    return re.sub(r"\[([^\[\]\n]{1,300})\]", replace, answer)


def _render_result(record: dict[str, Any]) -> None:
    response = record["response"]
    route = response.get("route") or "route unavailable"
    outcome = response.get("outcome") or response.get("status") or "unknown"
    timings = response.get("timings_ms") or {}
    evidence = response.get("evidence") or []
    citations = response.get("citations") or []
    declined = _reader_declined(response)
    status = str(response.get("outcome_class") or outcome)

    with st.container(key="omni_answer_card"):
        theme.answer_header(response, status, str(route))
        answer = response.get("answer") or "The gateway returned no answer text."
        if response.get("outcome_class") in ("DEPENDENCY_FAILURE", "REQUEST_FAILED"):
            st.error(f"**No result: the request failed** (`{response['outcome_class']}`). {answer}")
        elif response.get("abstained"):
            st.info(answer)
        else:
            st.markdown(_with_citation_marks(str(answer), citations))
        if response.get("degraded"):
            st.warning("A step ran in a lesser way: " + ", ".join(f"`{code}`" for code in response.get("degradations") or []))
        if declined:
            st.caption("**The reader declined.** It was called and replied that what it was given does not answer "
                       "the question; this does not show whether retrieval found the right evidence. The API reports "
                       "this with the reason code `RETRIEVAL_INSUFFICIENT`, which it also uses when no reader is "
                       "called.")
        for warning in response.get("warnings") or []:
            st.warning(str(warning))
        media = media_sent(response)
        if media:
            st.markdown(f"**Media sent to the model:** {media}.")
        _render_withheld_notice(response, [item for item in evidence if _withheld_reason(item)])
        _render_partial_notice(response)

    request_id = response.get("request_id") or "unknown"
    metric_columns = st.columns([1.6, 1, 1, 1.1])
    metric_columns[0].metric("Answer status", status)
    metric_columns[1].metric("Evidence", len(evidence))
    metric_columns[2].metric("Citations", len(citations))
    metric_columns[3].metric("Time", f"{record['elapsed_ms'] / 1000:.2f} s")
    st.caption(f"Request `{request_id}` · gateway outcome `{outcome}` · route `{route}` · server time "
               f"{timings.get('total_server_ms', 'n/a')} ms · application model calls "
               f"{(response.get('usage') or {}).get('model_calls', 'n/a')}")
    with st.expander("Request pipeline", expanded=True):
        steps = response.get("public_action_trace") or []
        if steps:
            theme.trace_timeline(steps)
            st.dataframe(
                [{
                    "Step": step.get("step"),
                    "Action": step.get("action"),
                    "Reason code": (step.get("reason_code") or "—")
                    + (" (reader declined)" if declined and step.get("action") == "ABSTAIN" else ""),
                    "Candidates": step.get("candidates_returned", 0),
                    "New evidence": step.get("new_evidence_count", 0),
                    "Time (ms)": step.get("latency_ms"),
                    "Degraded": step.get("degraded", False),
                } for step in steps],
                hide_index=True,
                use_container_width=True,
            )
            if declined:
                reranked = (response.get("telemetry") or {}).get("candidate_count_after_reranking")
                st.caption("The zeros in the abstention row are the same for every abstention; they are not "
                           "retrieval counts." + (f" {reranked} candidates were reranked." if reranked is not None else ""))
        else:
            st.caption("The API did not include a public action trace for this request.")
        for line in _usage_observability(response):
            st.caption(line)

    with st.expander(f"Citations ({len(citations)})", expanded=bool(citations)):
        if not citations:
            st.caption("No citations were returned.")
        numbers = _citation_numbers(citations)
        for citation in citations:
            citation_id = citation.get("citation_id") or citation.get("candidate_id") or "unknown"
            valid = citation.get("citation_valid")
            where = ", ".join(part for part in (citation.get("source_name"), location(citation)) if part)
            number = numbers.get(str(citation_id))
            st.write(
                f"{f':blue-badge[{number}] ' if number else ''}`{citation_id}` · {where + ' · ' if where else ''}{citation.get('modality') or 'unknown modality'} · "
                f"structurally valid: {valid if valid is not None else 'not reported'}"
            )
        st.caption("Structural citation validity confirms source identity, not factual support.")

    if evidence:
        _render_evidence(response, evidence)

    trace_record = record.get("operator_trace")
    trace_error = record.get("operator_trace_error")
    if trace_record:
        with st.expander("Restricted operator trace", expanded=False):
            st.caption("Contains source and candidate identities. Keep this view limited to authorized operators.")
            st.json(trace_record, expanded=False)
    elif trace_error:
        st.caption(trace_error)


# Questions the sample handbook of the CPU demonstration can answer (deploy/standins/sample).
DEMO_EXAMPLES = [
    "How often is pump P-7 serviced?",
    "Where is the assembly point for a fire alarm?",
    "Where are forklifts charged?",
]


def _use_example(question: str) -> None:
    st.session_state["question_text"] = question


def _render_ask_tab(corpora: list[dict[str, Any]]) -> None:
    compose, result = st.columns([5, 7], gap="large")
    with compose, st.container(key="omni_compose"):
        _render_ask_form(corpora)
    with result:
        last = st.session_state.get("omni_prototype_last")
        if last:
            st.caption(f"Last question: {last['mode']} · {last['query']}")
            _render_result(last)
        else:
            with st.container(key="omni_empty"):
                theme.label("Result")
                st.markdown("**The cited answer appears here.**")
                st.caption("With it: the evidence that was sent to the model, the citations it checked, "
                           "and the time each step of the request took.")


def _render_ask_form(corpora: list[dict[str, Any]]) -> None:
    options = {row["scope"]: row for row in corpora if row.get("scope")}
    attachment_contexts = _compatible_attachment_contexts(corpora)
    modes = ["Ask an ingested corpus", "Ask about an image", "Ask about audio", "Ask about video frames"]
    st.subheader("Ask a question", anchor=False)
    st.caption("Choose where the evidence should come from. Add a text corpus to an image, audio, or video question for cross-modal context.")
    mode = st.radio("Question source", modes, horizontal=True, key="question_source")
    scope: str | None = None
    upload = None

    if mode == modes[0]:
        if not options:
            st.info("Ingest a text or PDF corpus in the **Ingest documents** tab before asking corpus questions.")
        else:
            scope = st.selectbox(
                "Indexed corpus",
                list(options),
                format_func=lambda item: f"{item} · {options[item].get('modality', 'unknown')}",
            )
            modality = options[scope].get("modality")
            if modality == "audio":
                st.info("Text questions search the audio index and send the selected audio segment to MiniCPM for answering.")
            elif modality == "video":
                st.info("Text questions search indexed video segments and use the native video reader route.")
    elif mode == modes[1]:
        upload = st.file_uploader("Image", type=IMAGE_SUFFIXES, key="ask_image")
        if attachment_contexts and st.checkbox("Also search an ingested text corpus", value=False):
            scope = st.selectbox("Text corpus to search", list(attachment_contexts), key="image_corpus")
        elif options and not attachment_contexts:
            st.info("No compatible text corpus is indexed yet. Other corpus types remain available in corpus-only mode.")
    elif mode == modes[2]:
        upload = st.file_uploader("Audio recording", type=AUDIO_SUFFIXES, key="ask_audio")
        st.caption("Audio questions use the native audio reader; an optional text corpus can provide supporting context.")
        if attachment_contexts and st.checkbox("Also search an ingested text corpus", value=False, key="audio_include_corpus"):
            scope = st.selectbox("Text corpus to search", list(attachment_contexts), key="audio_corpus")
        elif options and not attachment_contexts:
            st.info("No compatible text corpus is indexed yet. Other corpus types remain available in corpus-only mode.")
    else:
        upload = st.file_uploader("Video", type=VIDEO_SUFFIXES, key="ask_video")
        st.caption("Video questions use the native video path; speech in a soundtrack may also be transcribed. An optional text corpus can provide supporting context.")
        if attachment_contexts and st.checkbox("Also search an ingested text corpus", value=False, key="video_include_corpus"):
            scope = st.selectbox("Text corpus to search", list(attachment_contexts), key="video_corpus")
        elif options and not attachment_contexts:
            st.info("No compatible text corpus is indexed yet. Other corpus types remain available in corpus-only mode.")

    query = st.text_area(
        "Question",
        placeholder="Ask a factual question grounded in the selected corpus or attachment.",
        max_chars=2000,
        height=90,
        key="question_text",
    )
    if scope and str(scope).startswith("proto_demo_handbook"):
        theme.label("Try one")
        for number, example in enumerate(DEMO_EXAMPLES):
            st.button(example, key=f"omni_example_{number}", on_click=_use_example, args=(example,))
    include_evidence = st.checkbox(
        "Show retrieved evidence in the response",
        value=True,
        help="Evidence snippets may contain private source text. Turn this off to show citations and summary telemetry only.",
    )
    if not PROTOTYPE_API_KEY:
        st.warning("Set PROTOTYPE_API_KEY for this Streamlit process before sending requests.")
    ask_clicked = st.button(
        "Ask Omni-RAG",
        type="primary",
        use_container_width=True,
        disabled=not PROTOTYPE_API_KEY or not API_BASE_IS_LOOPBACK,
    )
    if ask_clicked:
        # A new submission owns the result area, including validation and
        # transport failures. Never leave an earlier answer looking current.
        st.session_state.pop("omni_prototype_last", None)
        if not query.strip():
            st.warning("Enter a question first.")
        elif mode == modes[0] and not scope:
            st.warning("Ingest and select a corpus first.")
        elif mode != modes[0] and upload is None:
            st.warning("Attach a file for this workflow.")
        else:
            request_options: dict[str, Any] = {"include_evidence": include_evidence, "include_trace": True}
            if scope and options.get(scope, {}).get("modality") == "audio":
                request_options["prefer_retrieved_audio_for_reader"] = True
            payload: dict[str, Any] = {
                "query": query.strip(),
                "request_options": request_options,
            }
            if scope:
                payload["corpus_scope"] = scope
            try:
                media_kind = {
                    modes[1]: "image",
                    modes[2]: "audio",
                    modes[3]: "video",
                }.get(mode)
                if media_kind is not None:
                    if upload is None:
                        raise ValueError(f"Attach a {media_kind} file for this workflow.")
                    payload[media_kind] = _data_uri(upload, media_kind)
                elif mode != modes[0]:
                    raise ValueError("Select a supported question source.")
                with st.spinner("Waiting for the prototype gateway…"):
                    response, elapsed_ms = _post_search(payload)
                operator_trace, operator_trace_error = _get_operator_trace(
                    str(response.get("request_id") or "")
                )
                st.session_state["omni_prototype_last"] = {
                    "query": query.strip(),
                    "mode": mode,
                    "corpus_scope": scope,
                    "response": response,
                    "elapsed_ms": elapsed_ms,
                    "operator_trace": operator_trace,
                    "operator_trace_error": operator_trace_error,
                }
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
            except requests.Timeout:
                st.error("The request timed out. The UI did not retry it; check server logs before submitting again.")
            except requests.RequestException as exc:
                st.error(f"Could not reach the prototype API ({type(exc).__name__}). Check readiness before submitting again.")


def _render_ingestion_record(record: dict[str, Any]) -> None:
    result = record.get("result") or record
    st.success(
        f"Indexed `{result.get('scope', 'new corpus')}`: "
        f"{result.get('items', '—')} searchable items from {result.get('documents', '—')} source(s)."
    )
    speech = result.get("transcripts") or {}
    if speech.get("files_not_fully_transcribed"):
        st.warning("Speech was not fully transcribed in: " + ", ".join(speech["files_not_fully_transcribed"])
                   + ". These files can still be found by sound or picture.")
    elif speech.get("passages"):
        st.caption(f"Speech transcribed into {speech['passages']} searchable passages.")
    if record.get("request_id"):
        st.caption(f"Build request `{record['request_id']}` · {result.get('elapsed_seconds', 'n/a')} s")
    with st.expander("Build summary", expanded=False):
        st.json({key: value for key, value in result.items() if key != "embedding_calls"}, expanded=False)
        if result.get("embedding_calls"):
            st.caption(f"Ingestion-reported embedding calls: {result['embedding_calls']}")

    trace = record.get("operator_trace")
    if trace:
        stages = trace.get("stages") or []
        with st.expander("Ingestion pipeline details", expanded=True):
            if stages:
                rows = []
                for stage in stages:
                    rows.append({
                        "Stage": str(stage.get("stage", "unknown")).replace("_", " ").title(),
                        "Status": stage.get("status", "unknown"),
                        "Time (ms)": stage.get("elapsed_ms", "—"),
                        "Items": stage.get("items", stage.get("points_upserted", stage.get("vectors_returned", "—"))),
                        "Batches": stage.get("batches", "—"),
                    })
                st.dataframe(rows, hide_index=True, use_container_width=True)
            st.caption("Embedding counts are application/ingester observations; exact provider HTTP receipts may be unavailable.")
            st.json(trace, expanded=False)
    elif record.get("operator_trace_error"):
        st.caption(record["operator_trace_error"])


def _render_ingest_tab() -> None:
    with st.container(key="omni_ingest_form"):
        _render_ingest_form()
    previous = st.session_state.get("omni_prototype_last_ingest")
    if previous:
        _render_ingestion_record(previous)


def _render_ingest_form() -> None:
    st.subheader("Build a searchable corpus", anchor=False)
    st.caption(
        "Uploads are stored on this prototype host, split into searchable units, embedded, and indexed in a "
        "new collection for a uniquely named `proto_…` scope. The prototype registry is separate from the "
        "normal serving registry."
    )
    st.caption("Each build creates a new prototype scope. It does not replace existing corpora. Qdrant uses the configured project service; unique names are not a separate Qdrant tenant.")
    left, right = st.columns(2, gap="large")
    with left:
        kind_label = st.selectbox(
            "Indexing profile",
            ["Text passages", "Visual PDF pages", "Image collection", "Audio recordings", "Video recordings"],
        )
        kind = {
            "Text passages": "text",
            "Visual PDF pages": "pages",
            "Image collection": "images",
            "Audio recordings": "audio",
            "Video recordings": "video",
        }[kind_label]
        suffixes = {
            "text": TEXT_SUFFIXES,
            "pages": ["pdf"],
            "images": IMAGE_SUFFIXES + ["txt"],
            "audio": AUDIO_SUFFIXES,
            "video": VIDEO_SUFFIXES,
        }[kind]
        upload = st.file_uploader(
            "Documents",
            type=suffixes,
            accept_multiple_files=True,
            help=(
                "Audio/video: up to 5 files, 35 MiB each, 70 MiB total, 180 seconds per recording, and 24 total segments. "
                "Text/images/PDF: up to 50 files, 10 MiB each, 20 MiB total. ZIP archives and CSV files are not accepted."
            ),
        )
        files = upload or []
        total_bytes = sum(len(item.getvalue()) for item in files)
        max_files = 5 if kind in {"audio", "video"} else 50
        max_file_bytes = 35 * 1024 * 1024 if kind in {"audio", "video"} else 10 * 1024 * 1024
        upload_valid = len(files) <= max_files and all(len(item.getvalue()) <= max_file_bytes for item in files)
        if files:
            st.caption(f"{len(files)} file(s) · {total_bytes / (1024 * 1024):.2f} MiB")
            st.dataframe(
                [{"File": item.name, "Size": f"{len(item.getvalue()) / 1024:.1f} KiB"} for item in files],
                hide_index=True,
                use_container_width=True,
            )
            if len(files) > max_files:
                st.error(f"This profile accepts at most {max_files} files per build.")
            elif any(len(item.getvalue()) > max_file_bytes for item in files):
                st.error(f"Each file must be at most {max_file_bytes // (1024 * 1024)} MiB for this profile.")
        if not PROTOTYPE_API_KEY:
            st.warning("The prototype API key is not configured for the Streamlit process.")
    with right:
        name = st.text_input("New corpus label", placeholder="team_handbook", max_chars=20)
        st.caption("The API adds a unique suffix to each build; reusing a label creates a separate corpus.")
        description = st.text_input("Description (optional)", max_chars=160)
        if kind == "images":
            elements = False
            st.caption("Optional `.txt` captions are paired with images that share the same filename stem.")
        elif kind in {"audio", "video"}:
            elements = False
            st.caption(
                "Media are segmented for native retrieval. Audio uses the local CLAP encoder; video uses the Qwen visual embedder. "
                "Speech in a recording is also transcribed by the media model (one request per speech span) unless "
                "transcription is turned off. No answer is generated during indexing."
            )
            status = st.selectbox(
                "Rights status",
                ["needs_review", "cleared", "declared_research_use"],
                help="Indexing is disabled until you record an authorized internal-processing basis.",
            )
            licence = st.selectbox("License / ownership basis", ["-- choose --", *AV_LICENCES])
            basis = st.text_input("Rights basis", max_chars=500, placeholder="For example: operator-owned recording; permission granted for internal model processing")
            rights_source = st.text_input("Rights source (optional)", max_chars=300)
            attribution = st.text_input("Attribution (optional)", max_chars=300)
        else:
            status, licence, basis, rights_source, attribution = None, None, None, None, None
            elements = st.checkbox(
                "Index tables and text elements separately when supported",
                value=True,
                help="Uses the existing element extractor for Markdown/PDF. JSONL records remain passage-indexed.",
            )

    av_upload = kind in {"audio", "video"}
    max_build_bytes = 70 * 1024 * 1024 if av_upload else MAX_INGESTION_BYTES
    rights_ok = not av_upload or (
        status in {"cleared", "declared_research_use"}
        and licence in AV_LICENCES
        and bool((basis or "").strip())
    )
    name_valid = bool(re.fullmatch(r"[a-z][a-z0-9_]{1,19}", name.strip()))
    if st.button(
        "Build searchable corpus",
        type="primary",
        disabled=(
            not API_BASE_IS_LOOPBACK or not files or not upload_valid or total_bytes > max_build_bytes
            or not PROTOTYPE_API_KEY or not rights_ok
        ),
    ):
        if total_bytes > max_build_bytes:
            st.error(f"Combined upload exceeds the {max_build_bytes // (1024 * 1024)} MiB per-build limit.")
        elif not name_valid:
            st.error("Use 2–20 lowercase letters, digits, or underscores, starting with a letter.")
        else:
            body = {
                "name": name.strip(),
                "kind": kind,
                "description": description.strip(),
                "elements": elements,
                "files": [
                    {
                        "filename": item.name,
                        "content_base64": base64.b64encode(item.getvalue()).decode("ascii"),
                    }
                    for item in files
                ],
            }
            if av_upload:
                body["media_rights"] = {
                    "rights_status": status,
                    "licence_key": licence,
                    "basis": basis,
                    "rights_source": rights_source,
                    "attribution": attribution,
                }
            headers = _headers()
            try:
                _require_loopback_api()
                with st.spinner("Validating, parsing, embedding, and indexing. This may take several minutes…"):
                    response = requests.post(
                        f"{API_BASE_URL}/prototype/corpora",
                        json=body,
                        headers=headers,
                        timeout=(5, INGESTION_TIMEOUT_SECONDS),
                        allow_redirects=False,
                    )
                result = _json_response(response)
                request_id = response.headers.get("X-Request-ID", "")
                operator_trace, operator_trace_error = _get_operator_trace(request_id) if request_id else (None, "The API did not return a request ID for trace lookup.")
                build_record = {
                    "result": result,
                    "request_id": request_id,
                    "operator_trace": operator_trace,
                    "operator_trace_error": operator_trace_error,
                }
                st.session_state["omni_prototype_last_ingest"] = build_record
                # Re-fetch the prototype-only registry on the next render so
                # the newly built scope is immediately selectable.
                st.rerun()
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
            except requests.Timeout:
                st.error("The ingestion request timed out. Indexing may still be running; refresh the corpus list and check server logs before resubmitting.")
            except requests.RequestException as exc:
                st.error(f"Could not reach the prototype API ({type(exc).__name__}). Check readiness before resubmitting.")



def _render_corpus_tab(corpora: list[dict[str, Any]]) -> None:
    head, refresh = st.columns([4, 1], vertical_alignment="bottom")
    with head:
        st.subheader("Corpus library", anchor=False)
        st.caption("These are the prototype corpora available to this local app. They are separate registry entries; each build creates a new scope.")
    with refresh:
        if st.button("Refresh list", use_container_width=True):
            st.rerun()
    modalities = sorted({str(row.get("modality") or "unknown") for row in corpora})
    counts = st.columns(3)
    counts[0].metric("Prototype corpora", len(corpora))
    counts[1].metric("Modalities", len(modalities))
    counts[2].metric("Text corpora", len([row for row in corpora if row.get("modality") == "text"]))
    if not corpora:
        st.info("No prototype corpora yet. Open **Ingest documents** to add a source.")
        return
    grid = st.columns(3)
    for number, row in enumerate(corpora):
        with grid[number % 3], st.container(key=f"omni_corpus_{number}"):
            theme.corpus_card_header(row)
            if row.get("collection"):
                st.caption(f"Qdrant collection `{row['collection']}`")
    with st.expander("Table view"):
        st.dataframe(
            [{
                "Corpus scope": row.get("scope", ""),
                "Modality": row.get("modality", "unknown"),
                "Description": row.get("description") or "—",
                "Qdrant collection": row.get("collection") or "—",
            } for row in corpora],
            hide_index=True,
            use_container_width=True,
        )
    st.caption("The library lists prototype-created corpora only. It does not expose unrelated production scopes.")


def _key_state(configured: bool, on: str = "Configured", off: str = "Not set") -> str:
    return theme.pill(on, "good") if configured else theme.pill(off, "muted")


def main() -> None:
    theme.apply()
    with st.container(key="omni_hero"):
        pitch, flow = st.columns([3, 2], gap="large")
        with pitch:
            theme.hero_intro()
            st.title("Omni-RAG", anchor=False)
            theme.hero_body()
        with flow:
            theme.hero_flow()

    with st.sidebar:
        theme.sidebar_brand()
        theme.label("Connection")
        endpoint = _api_endpoint_label(API_BASE_URL)
        operator_trace_key = str(st.session_state.get("omni_operator_trace_key") or "")
        theme.status_rows([
            ("API endpoint", f"<code>{escape(endpoint)}</code>"),
            ("Prototype API key", _key_state(bool(PROTOTYPE_API_KEY))),
            ("Search API key", _key_state(bool(API_KEY))),
            ("Operator diagnostics", _key_state(bool(operator_trace_key), "Enabled", "Hidden")),
        ])
        if not API_BASE_IS_LOOPBACK:
            st.error("Safety lock: this prototype only sends data to a loopback IP. Update SEARCH_API_BASE_URL.")
        operator_trace_key = st.text_input(
            "Operator trace key (optional)",
            type="password",
            key="omni_operator_trace_key",
            help="Used only for this Streamlit session. It is sent separately from the prototype API key.",
        )
        if st.button("Check API readiness", use_container_width=True, disabled=not PROTOTYPE_API_KEY or not API_BASE_IS_LOOPBACK):
            try:
                _require_loopback_api()
                health = requests.get(
                    f"{API_BASE_URL}/health/ready",
                    headers=_headers(),
                    timeout=(3, 8),
                    allow_redirects=False,
                )
                if health.ok:
                    body = health.json()
                    state = str(body.get("status", "ready")).upper()
                    if state in {"READY", "HEALTHY", "OK", "FULL"}:
                        st.success(f"Gateway status: {state}")
                    else:
                        st.warning(f"Gateway status: {state}")
                else:
                    st.error(f"Readiness returned HTTP {health.status_code}.")
            except requests.RequestException as exc:
                st.error(f"Prototype API unavailable ({type(exc).__name__}).")
        st.caption("The UI does not retry requests. After a timeout, check request status before resubmitting.")
        if theme.demo_mode():
            st.divider()
            theme.note("Stand-in models",
                       "Word hashing for search, word overlap for reranking and extractive answers, with no model "
                       "weights. The page shows the real request path, not answer quality.")
        st.divider()
        st.caption("Prototype uploads are stored on this host. Audio/video builds require documented processing rights.")
        theme.links()

    try:
        corpora = _list_corpora()
    except (RuntimeError, requests.RequestException) as exc:
        corpora = []
        st.warning(f"The prototype API is not ready ({type(exc).__name__}). Use the sidebar readiness check.")

    ask_tab, ingest_tab, corpus_tab = st.tabs([
        ":material/forum: Ask a question", ":material/upload_file: Ingest documents",
        ":material/library_books: Corpus library"])
    with ask_tab:
        _render_ask_tab(corpora)
    with ingest_tab:
        _render_ingest_tab()
    with corpus_tab:
        _render_corpus_tab(corpora)

    with st.expander("Supported inputs and limitations"):
        st.markdown(
            "- **Text passages:** TXT, Markdown, reStructuredText, HTML, text-layer PDF, and JSONL records. "
            "Tables in Markdown/PDF can be extracted as elements; scanned PDFs need an OCR-enabled document environment.\n"
            "- **Visual PDF pages:** PDF pages are rendered and indexed as native page evidence, with a 300-page build cap.\n"
            "- **Image collection:** JPG/JPEG/PNG/WEBP/BMP files can include a same-stem TXT caption.\n"
            "- CSV, Office documents, and ZIP archives are not accepted. Audio/video corpus ingestion is supported with explicit rights metadata and bounded segmentation.\n"
            "- Image, audio, and video questions send in-memory attachments; they can optionally retrieve complementary evidence from an indexed text corpus.\n"
            "- A question takes one attachment (image, recording or video), with or without one text corpus. Other combinations, "
            "including audio together with video, are not supported.\n"
            "- Uploaded source files and derived PDF images persist on the prototype host. Corpus builds create new collections and never replace an existing scope.\n"
            "- Citation authorization is structural; it does not prove the cited source factually supports the answer."
        )
    theme.footer()


if __name__ == "__main__":
    main()
