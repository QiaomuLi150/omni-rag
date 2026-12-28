"""Answering: the delivery plan, the reader call and citation verification.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    ATTACHED_IMAGE_NOTE,
    Any,
    CONTRACT_ANSWER_CITATIONS,
    CitationHandles,
    Dict,
    DispatchFenceError,
    DispatchLedger,
    EvidenceCitation,
    LONG_REPLY_TOKENS,
    List,
    ModelUnavailableError,
    NO_SPEECH,
    NativeDelivery,
    Optional,
    Path,
    ProductionRoute,
    ProviderAttemptReceiptHook,
    REASONER_CONTEXT_TOKENS,
    ROOT,
    ReaderDelivery,
    ReceiptError,
    SearchEvidence,
    SecurityValidationError,
    Sequence,
    TYPED_ANSWERED,
    TemporalHandoffError,
    TemporalVideoHandoff,
    Tuple,
    TypedContractError,
    _ReplyClipped,
    _clipped_by_context,
    _context_overflow_tokens,
    _m16o_native_image_cap,
    _private_reader_record_target,
    answer_prompts,
    apply_calculations,
    as_delivered,
    asdict,
    attach_authorized_citations,
    bracket_terminal_known_citation,
    build_evidence_handle_registry,
    canonical_answer_for_release,
    canonicalize_answer,
    declines_to_answer,
    dispatching,
    excerpt_note,
    for_prompt,
    hashlib,
    hmac,
    is_transcript,
    json,
    logger,
    needs_handoff,
    os,
    parse_citations,
    parse_typed_answer,
    plan_native_delivery,
    plan_reader_delivery,
    prepare_temporal_handoff_from_evidence,
    re,
    render_evidence_with_handles,
    resolve_evidence_handles,
    shortened_rows,
    speech_evidence,
    strip_citations,
    time,
    typed_response_format,
    typed_schema_digest,
    uuid,
    validate_grounded_difference,
    video_duration,
    without_excerpt,
    without_unseen,
)


class AnsweringMixin:
    """Answering: the delivery plan, the reader call and citation verification."""

    # =========================================================================
    # Grounded Generation: Qwen (:8003) vs MiniCPM (:8004) (Section 6 & 13)
    # =========================================================================

    def _choose_answer_prompt(
        self, query: str, route: ProductionRoute, evidence: List[SearchEvidence], evidence_text: str
    ) -> str:
        """Which prompt answers this request: ``attachment``, ``table`` or ``grounded``.

        See :mod:`src.gateway.answer_prompts` for what each one asks.
        """
        if getattr(self, "attachment_prompt_enabled", True) and len(evidence) == 1:
            meta = evidence[0].metadata or {}
            kind = meta.get("attachment_kind") if meta.get("attachment") else None
            # Only when the reasoner on this route is actually shown the attachment.
            shown = {
                "image": route == ProductionRoute.QWEN_IMAGE,
                "audio": route == ProductionRoute.MINICPM_AUDIO,
                "video": route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL),
            }
            if kind and shown.get(kind):
                return answer_prompts.ATTACHMENT
            if route == ProductionRoute.QWEN_IMAGE and evidence[0].image_path:
                # One retrieved native image/page gets a concise visual
                # instruction and its exact citation token. The normal
                # citation verifier still fails closed if the model omits it.
                return answer_prompts.VISUAL
        mode = getattr(self, "calculation_prompt", "auto")
        if mode != "never" and route in (ProductionRoute.QWEN_TEXT, ProductionRoute.ASR_QWEN) and evidence:
            if mode == "always":
                return answer_prompts.TABLE
            if any((ev.metadata or {}).get("source_context") for ev in evidence):
                return answer_prompts.TABLE
            if answer_prompts.asks_for_a_figure(query) and answer_prompts.has_figures(evidence_text):
                return answer_prompts.TABLE
        return answer_prompts.GROUNDED

    def _image_handoff_blocked(self) -> Optional[str]:
        """Why image-only evidence cannot go to the vision reader, or None if it can.

        Off unless MMR_TEXT_ROUTE_IMAGE_HANDOFF is set: in the live comparison the
        page reached the vision reader and the reader did not use it.  Asked only
        when such evidence is waiting.  The health check is not a model call; it
        lets a text question keep its text reader, with the omission recorded,
        while the vision reader is down.
        """
        if os.environ.get("MMR_TEXT_ROUTE_IMAGE_HANDOFF", "0").strip().lower() not in ("1", "true", "yes", "on"):
            return "HANDOFF_DISABLED"
        provider = getattr(self.gateway, "provider", None)
        if not getattr(provider, "vision_url", ""):
            return "VISION_READER_NOT_CONFIGURED"
        ready = getattr(provider, "vision_ready", None)
        if ready is None or not ready():
            return "VISION_READER_UNAVAILABLE"
        return None

    def _generate_answer(
        self,
        query: str,
        route: ProductionRoute,
        evidence: List[SearchEvidence],
        deadline_sec: float,
        input_image: Optional[str] = None,
        input_audio: Optional[str] = None,
        input_video: Optional[str] = None,
        prefer_retrieved_audio_for_reader: bool = False,
        context_budget_mode: str = "E0_CURRENT",
        dispatch_ledger: Optional[DispatchLedger] = None,
        execution_observation: Optional[Dict[str, Any]] = None,
        temporary_files: Optional[List[str]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Dispatches generation to the designated model:
        - QWEN_TEXT, ASR_QWEN -> the Qwen3.8 reader; QWEN_IMAGE -> the vision reader, if one is set
        - MINICPM_AUDIO, MINICPM_AV, MULTIMODAL_TEMPORAL -> MiniCPM-o 4.5 on :8004
        """
        t0 = time.time()
        media_removed = self._authorize_evidence_media(evidence)
        evidence = for_prompt(evidence)  # after the media check, which edits the items themselves
        try:
            provider_receipt_hook = ProviderAttemptReceiptHook.from_environment()
        except ReceiptError as exc:
            # An explicitly enabled audit hook must fail before provider
            # dispatch if its private receipt store is not usable.
            raise ModelUnavailableError("provider-attempt receipt hook is not safely configured") from exc
        provider_attempt_handles = []
        reader_fingerprint: Optional[str] = None
        reader_fingerprint_key = os.environ.get("MMR_READER_FINGERPRINT_KEY")
        reader_fingerprint_status = "KEY_UNCONFIGURED" if not reader_fingerprint_key else "RECORDED"
        reader_observability_enabled = bool(reader_fingerprint_key) or os.environ.get("MMR_READER_OBSERVABILITY", "0").strip().lower() in {"1", "true", "yes"}
        reader_fingerprint_dispatch_count = 0
        reader_dispatches: List[Dict[str, Any]] = []
        private_reader_payloads: Dict[str, Dict[str, Any]] = {}
        private_reader_record_dir = os.environ.get("MMR_READER_PRIVATE_RECORD_DIR", "").strip()
        answer_canonicalization_enabled = (
            os.environ.get("MMR_M15L_CANONICALIZE", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        last_evidence_pack_observation: Dict[str, Any] = {}
        evidence_text_packaging_elapsed_ms = 0.0
        native_image_packaging_elapsed_ms = 0.0
        native_evidence_packaging_enabled = (
            os.environ.get("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        # Some deterministic non-Qwen route fixtures construct the controller
        # without the image-page setting; keep the M16-O opt-in bookkeeping
        # inert for those routes while preserving the deployed limit.
        native_image_cap = _m16o_native_image_cap(getattr(self, "max_image_pages", 5))
        # M15-I-E keeps the historical evidence text byte-for-byte equivalent
        # by default.  The opt-in representation adds only source/component
        # boundaries around the same selected, authorized content.
        evidence_format = (
            "source_structured_v1"
            if os.environ.get("MMR_READER_EVIDENCE_FORMAT", "").strip().lower() == "source_structured_v1"
            else "legacy"
        )
        m18b_handle_requested = os.environ.get("MMR_M18B_EVIDENCE_HANDLES", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        m18b_handle_registry = None

        def evidence_contract_observation() -> Dict[str, Any]:
            """Describe the reader evidence without copying source text."""
            blocks = []
            for item in evidence:
                metadata = item.metadata or {}
                block = {
                    "candidate_id": str(item.candidate_id),
                    "citation_id": str(item.citation_token or item.candidate_id),
                    "authorized_source_id": str(item.source_id or item.source_name or ""),
                    "representation": evidence_format,
                    "selected": True,
                    "delivered": True,
                }
                component_summary = metadata.get("source_context_component_summary")
                if isinstance(component_summary, dict):
                    block["source_context_components"] = component_summary
                blocks.append(block)
            return {
                "authorized_source_ids": [str(item.source_id or item.source_name or "") for item in evidence],
                "selected_evidence_ids": [str(item.candidate_id) for item in evidence],
                "delivered_canonical_evidence_ids": [str(item.candidate_id) for item in evidence],
                "evidence_order": [str(item.citation_token or item.candidate_id) for item in evidence],
                "evidence_blocks": blocks,
                "evidence_format": evidence_format,
                "pack_observation": dict(last_evidence_pack_observation),
            }

        def _dispatch_record_for(logical_step_id: str) -> Optional[Dict[str, Any]]:
            for item in reversed(reader_dispatches):
                if item.get("authorized_step_id") == logical_step_id and item.get("terminal_state") is None:
                    return item
            return None

        def _finish_reader_dispatch(
            item: Optional[Dict[str, Any]],
            dispatch_record: Optional[Any],
            result: Optional[Any] = None,
            error: Optional[BaseException] = None,
        ) -> None:
            if item is None:
                return
            if dispatch_record is not None:
                read = dispatch_record.get if isinstance(dispatch_record, dict) else lambda key, default=None: getattr(dispatch_record, key, default)
                item["dispatch_id"] = str(read("dispatch_id", "")) or None
                state = read("state")
                item["terminal_state"] = getattr(state, "value", str(state)) if state is not None else None
                item["transport_status"] = read("transport_status")
                item["completion_status"] = read("completion_status")
            if result is not None:
                item["provider_request_id"] = getattr(result, "request_id", None)
                item["provider_model"] = getattr(result, "model", None)
                has_adapter_count = hasattr(result, "provider_call_count")
                item["provider_call_count"] = getattr(result, "provider_call_count", 1)
                item["provider_call_count_exact"] = (
                    getattr(result, "provider_call_count_exact", False)
                    if has_adapter_count else False
                )
                item["provider_call_count_source"] = (
                    "provider_adapter_counter" if has_adapter_count else "controller_default"
                )
                item['provider_status'] = getattr(result,'provider_status',None)
                item['finish_reason'] = getattr(result,'finish_reason',None)
                supplied = getattr(result,'usage_available',None)
                item['usage_available'] = supplied if supplied is not None else all(
                    isinstance(getattr(result,k,None),int) for k in ['prompt_tokens','completion_tokens'])
                item['input_tokens'] = getattr(result,'prompt_tokens',None) if item['usage_available'] else None
                item['output_tokens'] = getattr(result,'completion_tokens',None) if item['usage_available'] else None
                private_item = private_reader_payloads.get(str(item.get("authorized_step_id")))
                if private_item is not None:
                    private_item["raw_response"] = getattr(result, "text", None)
            elif error is not None:
                has_adapter_count = hasattr(error, "provider_call_count")
                item["provider_call_count"] = (
                    getattr(error, "provider_call_count", 1)
                    if item.get("dispatch_started") else 0
                )
                item["provider_call_count_exact"] = (
                    getattr(error, "provider_call_count_exact", False)
                    if item.get("dispatch_started") and has_adapter_count else True
                )
                item["provider_call_count_source"] = (
                    "provider_adapter_counter" if item.get("dispatch_started") and has_adapter_count
                    else "controller_default" if item.get("dispatch_started")
                    else "pre_dispatch"
                )
                if isinstance(error,(FileNotFoundError,SecurityValidationError)):
                    item['provider_call_count']=0
                    item['provider_call_count_exact']=True
                    item["provider_call_count_source"] = "pre_transport_validation"
                item["error_type"] = type(error).__name__
                item['provider_status'] = getattr(error,'provider_status',None)
                item['usage_available'] = False
                if isinstance(error,DispatchFenceError):
                    item['fence_reason'] = error.code
                private_item = private_reader_payloads.get(str(item.get("authorized_step_id")))
                if private_item is not None:
                    private_item["error_type"] = type(error).__name__
            item["finished"] = True

        def _write_private_reader_record(raw_answer: str, prompt_kind: str) -> None:
            """Persist raw reader material only when an evaluator opts in."""
            if not private_reader_record_dir:
                return
            try:
                directory = Path(private_reader_record_dir)
                directory.mkdir(parents=True, exist_ok=True)
                try:
                    directory.chmod(0o700)
                except OSError:
                    pass
                record = {
                    "schema": "omni-rag-m15-i-c-private-reader-record-v1",
                    "request_id": str(ledger.request_id),
                    "record_instance_id": uuid.uuid4().hex,
                    "prompt_kind": prompt_kind,
                    "model_answer_before_release_validation": raw_answer,
                    "dispatches": list(private_reader_payloads.values()),
                    "raw_material_scope": "restricted_evaluator_only",
                }
                # Request IDs are caller-provided and can repeat across
                # benchmark arms or concurrent retries.  Never replace a
                # prior restricted record: preserve the canonical name for
                # the first record and use an explicit collision suffix for
                # later records with the same request ID.
                target = _private_reader_record_target(
                    directory, str(ledger.request_id), record["record_instance_id"]
                )
                record["record_filename"] = target.name
                temporary = directory / ("." + target.name + "." + uuid.uuid4().hex + ".tmp")
                temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                try:
                    temporary.chmod(0o600)
                except OSError:
                    pass
                temporary.replace(target)
            except Exception as exc:  # pragma: no cover - evaluator filesystem failure is non-fatal to serving
                logger.warning("Could not persist restricted reader record for %s: %s", ledger.request_id, exc)

        def record_reader_fingerprint(
            prompt: str,
            media_items: Sequence[Any],
            tokens: int,
            *,
            authorized_step_id: str,
            reason: str,
        ) -> Optional[Dict[str, Any]]:
            """Record only a keyed identity of the exact reader dispatch input."""
            nonlocal reader_fingerprint, reader_fingerprint_dispatch_count
            if not reader_observability_enabled:
                item = {'authorized_step_id':authorized_step_id,'reason':reason,
                        'dispatch_started':False,'provider_call_count':0}
                reader_dispatches.append(item)
                return item
            key = reader_fingerprint_key

            def media_identity(item: Any) -> Dict[str, Any]:
                if isinstance(item, (bytes, bytearray, memoryview)):
                    raw = bytes(item)
                    return {"kind": "bytes", "length": len(raw), "hmac_sha256": hmac.new(key.encode(), raw, hashlib.sha256).hexdigest() if key else None}
                value = str(item)
                path = Path(value)
                if path.is_file():
                    try:
                        raw = path.read_bytes()
                        return {"kind": "file", "length": len(raw), "hmac_sha256": hmac.new(key.encode(), raw, hashlib.sha256).hexdigest() if key else None}
                    except OSError:
                        pass
                return {"kind": type(item).__name__, "length": len(value), "hmac_sha256": hmac.new(key.encode(), value.encode(), hashlib.sha256).hexdigest() if key else None}

            evidence_contract = evidence_contract_observation()
            # Timing is useful in request telemetry but is not part of the
            # model-facing input.  Exclude it from the HMAC identity so two
            # identical reader payloads have the same fingerprint.
            pack_observation = evidence_contract.get("pack_observation")
            if isinstance(pack_observation, dict):
                pack_observation.pop("text_packaging_elapsed_ms", None)
            body = {
                "schema": "omni-rag-m15-g7-reader-input-fingerprint-v1",
                "prompt": prompt,
                "media": [media_identity(item) for item in media_items],
                "evidence_contract": evidence_contract,
                "route": route.value,
                "model": (os.environ.get("GENERATION_VISION_MODEL_ID") if media_items and os.environ.get("GENERATION_VISION_URL") else None)
                         or os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B"),
                "generation": {"max_tokens": int(tokens), "temperature": 0.0},
                "context_budget_mode": context_budget_mode,
                "answer_contract": answer_contract,
                "evidence_format": evidence_format,
                "structured_output": {
                    "enabled": typed_contract_enabled,
                    "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None,
                    "citation_id_count": len(typed_allowed_ids) if typed_contract_enabled else 0,
                },
                "reader_intervention": {
                    "name": "M15_I_K_MULTI_HOP_REASONING_HINT",
                    "enabled": multi_hop_hint_enabled,
                },
            }
            canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            if key:
                reader_fingerprint = hmac.new(key.encode(), canonical, hashlib.sha256).hexdigest()
                reader_fingerprint_dispatch_count += 1
            item = {
                "request_id": str(ledger.request_id),
                "authorized_step_id": str(authorized_step_id),
                "reason": str(reason),
                "route": route.value,
                "model": body["model"],
                "generation": dict(body["generation"]),
                "answer_contract": answer_contract,
                "evidence_format": evidence_format,
                "structured_output": dict(body["structured_output"]),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt_chars": len(prompt),
                "media": body["media"],
                "evidence_contract": evidence_contract,
                "reader_intervention": dict(body["reader_intervention"]),
                "reader_input_fingerprint": reader_fingerprint,
                "reader_input_fingerprint_status": reader_fingerprint_status,
                "dispatch_started": False,
                "provider_call_count": 0,
                "finished": False,
            }
            reader_dispatches.append(item)
            if private_reader_record_dir:
                private_reader_payloads[str(authorized_step_id)] = {
                    "authorized_step_id": str(authorized_step_id),
                    "prompt": prompt,
                    "media_items": [str(value) for value in media_items],
                    "raw_response": None,
                }
            return item

        def reader_fingerprint_meta(meta: Dict[str, Any]) -> None:
            meta["reader_input_fingerprint"] = reader_fingerprint
            meta["reader_input_fingerprint_status"] = reader_fingerprint_status
            meta["reader_input_fingerprint_dispatch_count"] = reader_fingerprint_dispatch_count
            meta["reader_dispatches"] = reader_dispatches
            meta["reader_intervention"] = {
                "name": "M15_I_K_MULTI_HOP_REASONING_HINT",
                "enabled": multi_hop_hint_enabled,
            }
        # The deployed Qwen endpoint has a 16384-token context limit. Keep
        # evidence packaging bounded at generation time as well as at item
        # count: visual assets remain attached separately, while OCR/text is
        # clipped per block so a five-item context cannot become a 25k-token
        # request. The canonical ID and media metadata are always retained.
        def pack_evidence(max_evidence_chars: int, floor_per_evidence: int = 1200) -> str:
            nonlocal last_evidence_pack_observation, evidence_text_packaging_elapsed_ms
            packaging_started = time.perf_counter()
            max_chars_per_evidence = max(floor_per_evidence, max_evidence_chars // max(1, len(evidence)))
            ev_blocks = []
            observed_blocks = []
            source_document_count = 0
            source_component_count = 0
            for source_index, ev in enumerate(evidence):
                original_text = (ev.text or "").strip()
                if original_text and is_transcript(ev):
                    original_text = (f"Speech recognised in {ev.source_name}, {ev.start_timestamp:.1f}–"
                                     f"{ev.end_timestamp:.1f} s: \"{original_text}\"")
                evidence_text = original_text
                if not evidence_text and (ev.metadata or {}).get("attachment_placeholder"):
                    evidence_text = str(ev.metadata["attachment_placeholder"])
                elif not evidence_text and delivery is not None and str(ev.candidate_id) in delivery.handed_over:
                    evidence_text = ATTACHED_IMAGE_NOTE  # ties this citation to the image
                original_chars = len(evidence_text)
                original_text_or_note = evidence_text
                truncated = False
                if len(evidence_text) > max_chars_per_evidence:
                    evidence_text = evidence_text[:max_chars_per_evidence].rstrip() + " …[evidence_text_truncated]"
                    truncated = True
                candidate_id = str(ev.candidate_id)
                document = ev.source_id or ev.source_name
                if handles is not None and str(document) == candidate_id:  # no document of its own
                    document = (ev.source_name if str(ev.source_name) != candidate_id
                                else handles.label(candidate_id))
                source_context = bool((ev.metadata or {}).get("source_context"))
                component_summary = (ev.metadata or {}).get("source_context_component_summary")
                if isinstance(component_summary, dict):
                    source_context = True
                if evidence_format == "source_structured_v1":
                    components = [
                        part.strip()
                        for part in re.split(r"\n\n(?=Source title:\s*)", evidence_text)
                        if part.strip()
                    ] if source_context else [evidence_text]
                    # The serializer can prepend a request-context title;
                    # it is a wrapper, not an independent supporting source.
                    if source_context and len(components) > 1 and not components[0].startswith("Source title:"):
                        components = components[1:]
                    if not components:
                        components = [evidence_text]
                    source_document_count += 1
                    source_component_count += len(components)
                    structured_lines = [
                        "<SOURCE_DOCUMENT>",
                        f"source_index: {source_index}",
                        f"authorized_source_id: {document}",
                        f"component_count: {len(components)}",
                    ]
                    for component_index, component in enumerate(components):
                        structured_lines.extend([
                            f"<SOURCE_COMPONENT index={component_index}>",
                            component,
                            "</SOURCE_COMPONENT>",
                        ])
                    structured_lines.append("</SOURCE_DOCUMENT>")
                    delivered_content = "\n".join(structured_lines)
                else:
                    delivered_content = evidence_text
                    source_document_count += 1
                    source_component_count += 1
                table_structure_available = (
                    str(ev.modality or "").upper() == "TABLE"
                    or len([line for line in original_text.splitlines() if "|" in line]) >= 2
                )
                table_structure_delivered = bool(
                    table_structure_available
                    and len([line for line in delivered_content.splitlines() if "|" in line]) >= 2
                )
                observed_blocks.append({
                    "candidate_id": str(ev.candidate_id),
                    "source_text_chars": original_chars,
                    "delivered_text_chars": len(evidence_text),
                    "delivered_source_chars": (len(original_text_or_note[:max_chars_per_evidence].rstrip())
                                               if truncated else original_chars),
                    "truncated": truncated,
                    "truncation_reason": "E0_PER_BLOCK_LIMIT" if truncated else None,
                    "source_component_count": len(components) if evidence_format == "source_structured_v1" else 1,
                    "table_structure_available": table_structure_available,
                    "table_structure_delivered": table_structure_delivered,
                })
                ev_blocks.append(
                    "\n".join([
                        "<EVIDENCE>",
                        f"citation_id: {handles.token(candidate_id) if handles else ev.citation_token or f'[{ev.candidate_id}]'}",
                        f"candidate_id: {handles.label(candidate_id) if handles else ev.candidate_id}",
                        f"document: {document}",
                        f"page: {ev.page_number if ev.page_number is not None else 'n/a'}",
                        f"modality: {ev.modality}",
                        *([f"time: {ev.start_timestamp:.3f}s–{ev.end_timestamp:.3f}s"] if ev.start_timestamp is not None or ev.end_timestamp is not None else []),
                        "",
                        "content:",
                        delivered_content,
                        "</EVIDENCE>",
                    ])
                )
            last_evidence_pack_observation = {
                "format": evidence_format,
                "max_evidence_chars": int(max_evidence_chars),
                "max_chars_per_evidence": int(max_chars_per_evidence),
                "blocks": observed_blocks,
                "source_document_count": source_document_count,
                "source_component_count": source_component_count,
                "table_blocks_available": sum(bool(block["table_structure_available"]) for block in observed_blocks),
                "table_blocks_serialized": sum(bool(block["table_structure_delivered"]) for block in observed_blocks),
                "table_blocks_truncated": sum(
                    bool(block["table_structure_available"] and block["truncated"]) for block in observed_blocks
                ),
            }
            elapsed_ms = (time.perf_counter() - packaging_started) * 1000.0
            evidence_text_packaging_elapsed_ms += elapsed_ms
            last_evidence_pack_observation["text_packaging_elapsed_ms"] = round(elapsed_ms, 3)
            return "\n\n".join(ev_blocks)

        # What the reader can be given, decided before anything is worded or
        # offered for citation.  The opt-in context packager chooses its own
        # representation.
        delivery: Optional[ReaderDelivery] = None
        handles: Optional[CitationHandles] = None  # short prompt labels for the delivered IDs
        selected_evidence = evidence
        if context_budget_mode == "E0_CURRENT" and route in (
            ProductionRoute.QWEN_TEXT, ProductionRoute.QWEN_IMAGE, ProductionRoute.ASR_QWEN
        ):
            sends_images = route == ProductionRoute.QWEN_IMAGE
            handoff_blocked = None
            if not sends_images and needs_handoff(evidence):
                if os.environ.get("MMR_READER_TYPED_CONTRACT", "").strip().lower() == CONTRACT_ANSWER_CITATIONS:
                    handoff_blocked = "READER_CONTRACT_UNSUPPORTED"  # not offered by the vision reader
                else:
                    handoff_blocked = self._image_handoff_blocked()
            image_cap = native_image_cap if sends_images and native_evidence_packaging_enabled else 1
            delivery = plan_reader_delivery(
                evidence, sends_images=sends_images, input_image=input_image, handoff_blocked=handoff_blocked,
                image_cap=min(image_cap, getattr(self, "max_image_pages", 5)),
            )
            evidence = delivery.evidence

        minicpm_route = route in (
            ProductionRoute.MINICPM_AUDIO, ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL
        )
        native: Optional[NativeDelivery] = None
        temporal_handoff_meta: Dict[str, Any] = {}
        joint_av_meta: Dict[str, Any] = {}
        excerpt_clip: Optional[TemporalVideoHandoff] = None
        delivered_video: Dict[str, Any] = {}
        joint_av_enabled = False
        if minicpm_route:
            # One recording or video per call: only what is in it can be cited.
            temporal_handoff_enabled = os.environ.get("MMR_TEMPORAL_VIDEO_HANDOFF", "1").strip().lower() in {"1", "true", "yes", "on"}
            joint_av_enabled = os.environ.get("MMR_NATIVE_JOINT_AV", "0").strip().lower() in {"1", "true", "yes", "on"}
            max_intervals = max(1, int(os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_INTERVALS", "4")))
            max_total_s = float(os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_SECONDS", "60"))
            native = plan_native_delivery(
                evidence,
                takes_video=route != ProductionRoute.MINICPM_AUDIO,
                input_audio=input_audio,
                input_video=input_video,
                attachments_are_evidence=getattr(self, "attachment_evidence_enabled", True),
                retrieved_audio_only=prefer_retrieved_audio_for_reader,
                # The excerpt writer keeps no sound, so the joint path gets the source.
                excerpt_video=temporal_handoff_enabled and not joint_av_enabled,
                max_intervals=max_intervals,
                max_total_s=max_total_s,
            )
            temporal_handoff_meta = {
                "enabled": temporal_handoff_enabled,
                "status": "DISABLED" if not temporal_handoff_enabled else "NOT_APPLIED",
                "reason": "DISABLED_BY_SETTING" if not temporal_handoff_enabled else (
                    "ATTACHED_VIDEO_SENT_WHOLE" if native.kind == "video" and input_video else "NO_VIDEO_INTERVAL"
                ),
            }
            joint_av_meta = {
                "enabled": joint_av_enabled,
                "status": "DISABLED" if not joint_av_enabled else "NOT_APPLIED",
                "reason": "OPT_IN_DISABLED" if not joint_av_enabled else "NO_VIDEO_SOURCE",
            }
            if temporal_handoff_enabled and joint_av_enabled:
                # The current temporal handoff writer is visual-only.  Do not
                # feed its silent clip to the explicit joint path; preserve
                # the source audio and record the incompatibility instead.
                temporal_handoff_meta = {
                    "enabled": True,
                    "status": "REFUSED",
                    "reason": "JOINT_AV_REQUIRES_SOURCE_AUDIO",
                }
            if native.excerpt:
                kept = os.environ.get("MMR_TEMPORAL_HANDOFF_DIR")
                try:
                    excerpt_clip = prepare_temporal_handoff_from_evidence(
                        native.excerpt,
                        input_video=None,
                        workdir=Path(kept or str(ROOT / "data" / "temporal_handoff")),
                        allowed_roots=list(getattr(getattr(self, "media_settings", None), "roots", []) or []),
                        # No more than the video model reads, or it would skip some of them.
                        max_frames=max(1, min(self.max_sampled_video_frames, int(
                            os.environ.get("MMR_TEMPORAL_HANDOFF_MAX_FRAMES", str(self.max_sampled_video_frames))))),
                        max_intervals=max_intervals,
                        max_total_s=max_total_s,
                    )
                    temporal_handoff_meta = excerpt_clip.to_dict()
                    temporal_handoff_meta["enabled"] = True
                    if not kept and temporary_files is not None:
                        temporary_files.append(excerpt_clip.clip_path)
                    native = without_unseen(native, excerpt_clip.frame_times_s)
                except (TemporalHandoffError, OSError, ValueError) as exc:
                    # Never fall back to handing the reader the whole source.
                    native = without_excerpt(native, "VIDEO_EXCERPT_FAILED")
                    temporal_handoff_meta = {
                        "enabled": True,
                        "status": "REFUSED",
                        "reason": type(exc).__name__,
                        "detail": str(exc),
                    }
            if native.kind == "video" and not (input_video and str(native.path) == str(input_video)):
                # A video is cited by the time the reader is shown, not by a retrieved segment inside it.
                if excerpt_clip is not None:
                    native, replaced, delivered = as_delivered(
                        native, excerpt_clip.intervals, excerpt_clip.source_duration_s,
                        excerpt_clip.interval_frame_counts)
                elif native.path:
                    try:
                        length = video_duration(Path(native.path))
                    except (TemporalHandoffError, OSError, ValueError):
                        length = 0.0
                    native, replaced, delivered = as_delivered(native, [(0.0, length)] if length > 0 else [], length)
                else:
                    replaced, delivered = [], []
                if delivered:
                    delivered_video = {"replaced": replaced, "items": delivered}
            sent_ids = set(native.media_ids)
            for item in native.evidence:
                form = (f"NATIVE_{native.kind.upper()}" if str(item.candidate_id) in sent_ids and not is_transcript(item)
                        else "SPEECH_TEXT" if is_transcript(item) else "TEXT")
                item.metadata["delivered_as"] = form
            delivery = native
            evidence = native.evidence
        delivery_record: Dict[str, Any] = {}

        def note_delivery(prompt: Optional[str] = None, media_ids: Sequence[str] = ()) -> None:
            """Record what the reader gets.  ``prompt`` is the one about to be sent."""
            shortened: List[Dict[str, Any]] = []
            omitted: List[Dict[str, Any]] = []
            # A prompt about an attachment carries no packed evidence, so nothing is said about its length.
            if prompt is not None and ev_text and (m18b_handles_enabled or ev_text in prompt):
                shortened, omitted = shortened_rows(evidence, last_evidence_pack_observation.get("blocks", []), media_ids)
                omitted += [{"candidate_id": str(i), "reason": "CONTEXT_BUDGET_OMITTED"}
                            for i in last_evidence_pack_observation.get("omitted_candidate_ids", [])]
            gone = {row["candidate_id"] for row in omitted}
            record: Dict[str, Any] = {
                "media_removed": media_removed,
                "withheld": (delivery.withheld if delivery is not None else []) + omitted,
                "handed_to_vision_reader": delivery.handed_over if delivery is not None else [],
                "partial": [row for row in (delivery.partial if delivery is not None else [])
                            if row["candidate_id"] not in gone],
                "truncated": shortened,
            }
            delivery_record.clear()
            delivery_record.update({key: value for key, value in record.items() if value})
            if delivery_record and execution_observation is not None:
                execution_observation["reader_delivery"] = delivery_record  # kept if the call fails

        note_delivery()
        if selected_evidence and not evidence:
            return "INSUFFICIENT_EVIDENCE", {
                "reader_delivery": delivery_record,
                "temporal_video_handoff": temporal_handoff_meta,
                "no_readable_evidence": True,
                "reader_physical_dispatch_count": 0,
                "dispatch_count": 0,
            }

        ev_text = pack_evidence(12000)
        allowed_tokens = [ev.citation_token or f"[{ev.candidate_id}]" for ev in evidence]
        allowed_token_text = ", ".join(allowed_tokens)
        typed_contract_enabled = (
            os.environ.get("MMR_READER_TYPED_CONTRACT", "").strip().lower()
            == CONTRACT_ANSWER_CITATIONS
            and not minicpm_route
            and route in (ProductionRoute.QWEN_TEXT, ProductionRoute.QWEN_IMAGE, ProductionRoute.ASR_QWEN)
        )
        m18b_handles_enabled = False
        if m18b_handle_requested:
            if (
                route != ProductionRoute.QWEN_IMAGE
                or not typed_contract_enabled
                or not native_evidence_packaging_enabled
                or context_budget_mode != "E0_CURRENT"
            ):
                raise ModelUnavailableError(
                    "M18-B evidence handles require QWEN_IMAGE, typed citations, M16-O native packaging, and E0_CURRENT"
                )
            if os.environ.get("MMR_M16W_SOURCE_BINDING", "0").strip().lower() in {"1", "true", "yes", "on"}:
                raise ModelUnavailableError("M18-B evidence handles require M16-W source binding to be disabled")
            m18b_handles_enabled = True
        # M15-I-K diagnostic intervention. It is disabled by default and is
        # scoped to the existing typed Qwen-reader call: it cannot alter
        # retrieval, evidence selection, citation authorization, or dispatch
        # count.
        multi_hop_hint_enabled = (
            typed_contract_enabled
            and os.environ.get("MMR_M15K_MULTI_HOP_HINT", "0").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        typed_allowed_ids = [str(item.candidate_id) for item in evidence]
        typed_format = typed_response_format(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None
        answer_contract = (
            CONTRACT_ANSWER_CITATIONS
            if typed_contract_enabled
            else (
                "concise_v1"
                if os.environ.get("MMR_READER_ANSWER_CONTRACT", "").strip().lower() == "concise_v1"
                else "default"
            )
        )
        concise_answer_contract = answer_contract == "concise_v1"
        # The prompt family follows what was selected, so withholding a page does
        # not change the wording asked of the reader.
        prompt_kind = self._choose_answer_prompt(query, route, selected_evidence, ev_text)
        if typed_contract_enabled:
            prompt_kind = answer_prompts.GROUNDED
        elif (prefer_retrieved_audio_for_reader and minicpm_route and evidence
              and not any(is_transcript(item) for item in evidence)):
            # The selected corpus recording is the MiniCPM answer input in
            # this explicit opt-in mode. Keep the audio question in the
            # attachment prompt family instead of wrapping it in the generic
            # evidence-sufficiency/abstention contract.
            prompt_kind = answer_prompts.ATTACHMENT
        if context_budget_mode != "E0_CURRENT" and not minicpm_route:
            prompt_kind = answer_prompts.GROUNDED  # the opt-in context packager keeps its own wording
        if delivery is not None and delivery.handed_over and prompt_kind == answer_prompts.TABLE:
            prompt_kind = answer_prompts.GROUNDED  # the vision reader is not asked for working lines
        # The prompt family and the reply budget are decided from the canonical
        # IDs, so that labelling changes the names in the prompt and nothing else.
        canonical_tokens = allowed_tokens
        answer_tokens = self._answer_tokens(prompt_kind, canonical_tokens)
        # The opt-in typed contract, evidence handles and context packager name
        # evidence their own way and keep it.
        if (getattr(self, "citation_labels", True) and not typed_contract_enabled and not m18b_handle_requested
                and (minicpm_route or context_budget_mode == "E0_CURRENT")):
            handles = CitationHandles.for_evidence(
                [str(item.candidate_id) for item in evidence],
                [query, *(part for item in evidence for part in (
                    item.text, item.source_name, (item.metadata or {}).get("attachment_placeholder")))],
            )
            if handles is not None:
                ev_text = pack_evidence(12000)
                allowed_tokens = [handles.token(str(item.candidate_id)) for item in evidence]
                allowed_token_text = ", ".join(allowed_tokens)
        if typed_contract_enabled:
            prompt_content = answer_prompts.typed_answer_citation_prompt(
                query,
                ev_text,
                typed_allowed_ids,
                multi_hop_hint=multi_hop_hint_enabled,
            )
        elif prompt_kind == answer_prompts.VISUAL:
            prompt_content = answer_prompts.visual_evidence_prompt(
                query, ev_text, allowed_tokens[0]
            )
        elif prompt_kind == answer_prompts.ATTACHMENT:
            attachment_kind = (evidence[0].metadata or {}).get("attachment_kind")
            if prefer_retrieved_audio_for_reader and minicpm_route:
                attachment_kind = "audio"
            prompt_content = answer_prompts.attachment_prompt(
                query, str(attachment_kind), allowed_tokens[0]
            )
        elif prompt_kind == answer_prompts.TABLE:
            prompt_content = answer_prompts.table_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
        else:
            prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)

        ledger = dispatch_ledger or DispatchLedger(
            f"standalone_{uuid.uuid4().hex[:12]}", total_budget=self.max_model_calls
        )

        def run_with_provider_receipt(
            *,
            call: Any,
            prompt: str,
            media_items: Sequence[Any],
            tokens: int,
            step_id: str,
            reason: str,
        ) -> Any:
            if provider_receipt_hook is None:
                return call()
            provider = getattr(self.gateway, "provider", None)
            if minicpm_route:
                profile = "minicpm_o"
                model_id = os.environ.get("MINICPMO_MODEL_ID", "openbmb/MiniCPM-o-4_5")
            else:
                profile = "qwen_generation"
                reader_for = getattr(provider, "reader_for", None)
                model_id = reader_for(media_items)[1] if reader_for else os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B")
            sources = []
            for item in evidence:
                metadata = item.metadata or {}
                sources.append({
                    "source_id": str(item.source_id or item.source_name or item.candidate_id),
                    "candidate_id": str(item.candidate_id),
                    "source_sha256": metadata.get("source_sha256") or metadata.get("video_sha256"),
                })
            context = {
                "request_id": str(ledger.request_id),
                "route": route.value,
                "stage_id": f"{route.value}:{step_id}",
                "step_id": step_id,
                "reason": reason,
                "provider_profile": profile,
                "model_id": str(model_id),
                "prompt": prompt,
                "media": list(media_items),
                "sources": sources,
                "generation": {"max_tokens": int(tokens), "temperature": 0.0},
            }
            result, handle = provider_receipt_hook.dispatch_once(context, call)
            provider_attempt_handles.append(handle)
            return result

        def invoke_reader(prompt: str, media_items: List[Any], tokens: int, *, step_id: str, reason: str, parent_dispatch_id: Optional[str] = None):
            from src.gateway.native_media_integrity import guard_reader_media
            guard_reader_media(evidence,media_items)
            # The vision reader is told again to label what it answered from.  The
            # rule follows the route, not the files attached to one dispatch.
            to_vision = route == ProductionRoute.QWEN_IMAGE or bool(delivery is not None and delivery.handed_over)
            if handles is not None and to_vision and prompt_kind == answer_prompts.GROUNDED:
                prompt = f"{prompt}\n\n{answer_prompts.IMAGE_LABEL_REMINDER}"
            note_delivery(prompt, list(delivery.media_ids) if delivery is not None else [])
            if route == ProductionRoute.QWEN_IMAGE:
                from src.gateway.source_binding import bind_native_sources
                prompt = bind_native_sources(prompt, media_items, evidence,
                                             label=handles.label if handles else str)
            # The primary answer and an explicitly authorized repair are
            # distinct logical stages.  This preserves the existing bounded
            # repair behavior while preventing an accidental second dispatch
            # under the primary step's at-most-once key.
            stage_id = "final_reader" if step_id == "primary_answer" else f"final_reader_{step_id}"
            ledger.authorize(
                stage_id,
                route.value,
                step_id,
                reason=reason,
                max_dispatches=1,
                deadline_seconds=deadline_sec,
                parent_dispatch_id=parent_dispatch_id,
            )
            reader_record = record_reader_fingerprint(
                prompt,
                media_items,
                tokens,
                authorized_step_id=step_id,
                reason=reason,
            )
            def outbound():
                reader_record['dispatch_started'] = True
                with dispatching(handles):
                    return run_with_provider_receipt(
                        call=lambda: self.gateway.generate(**{
                            'prompt':prompt,'media':media_items,'max_tokens':tokens,'temperature':0.0,
                            **({'response_format':typed_format} if typed_format is not None else {}),
                        }),
                        prompt=prompt,
                        media_items=media_items,
                        tokens=tokens,
                        step_id=f"{stage_id}:{step_id}",
                        reason=reason,
                    )

            def preserve_execution():
                if execution_observation is None:
                    return
                native_ids=[str(ev.candidate_id) for path in media_items for ev in evidence
                            if ev.image_path and str(ev.image_path)==str(path)]
                execution_observation.update(
                    dispatches=reader_dispatches,
                    selected_evidence_ids=[str(ev.candidate_id) for ev in evidence],
                    native_evidence_packaging={'candidate_ids':native_ids,'payload_count':len(media_items),
                                              'provider_consumption':'UNOBSERVABLE'},
                    evidence_pack_observation=dict(last_evidence_pack_observation),
                    completion_length_exhausted=any(r.get('finish_reason')=='length' for r in reader_dispatches),
                    repair_requested=any(r.get('authorized_step_id')!='primary_answer' for r in reader_dispatches),
                    repair_denied=any(r.get('authorized_step_id')!='primary_answer' and r.get('fence_reason') for r in reader_dispatches),
                )
            try:
                result, record = ledger.invoke(
                    stage_id,
                    route.value,
                    step_id,
                    outbound,
                    reason=reason,
                    deadline_seconds=deadline_sec,
                    parent_dispatch_id=parent_dispatch_id,
                )
            except BaseException as exc:
                snapshot = ledger.snapshot()
                dispatch_record = next(
                    (row for row in reversed(snapshot.get("physical_dispatches", [])) if row.get("authorized_step_id") == step_id),
                    None,
                )
                _finish_reader_dispatch(reader_record, dispatch_record, error=exc)
                preserve_execution()
                raise
            _finish_reader_dispatch(reader_record, record, result=result)
            preserve_execution()
            return result, record

        def invoke_minicpm(
            fn: Any,
            *,
            step_id: str,
            reason: str,
            parent_dispatch_id: Optional[str] = None,
            fingerprint_prompt: Optional[str] = None,
            fingerprint_media: Sequence[Any] = (),
        ):
            ledger.authorize(
                "perception_or_reader",
                route.value,
                step_id,
                reason=reason,
                max_dispatches=1,
                deadline_seconds=deadline_sec,
                parent_dispatch_id=parent_dispatch_id,
            )
            reader_record = None
            if fingerprint_prompt is not None:
                note_delivery(fingerprint_prompt, list(delivery.media_ids) if delivery is not None else [])
                reader_record = record_reader_fingerprint(
                    fingerprint_prompt,
                    fingerprint_media,
                    answer_tokens,
                    authorized_step_id=step_id,
                    reason=reason,
                )
                if reader_record is not None:
                    reader_record["dispatch_started"] = True
            def outbound_minicpm():
                with dispatching(handles):
                    return run_with_provider_receipt(
                        call=fn,
                        prompt=fingerprint_prompt or "",
                        media_items=fingerprint_media,
                        tokens=answer_tokens,
                        step_id=step_id,
                        reason=reason,
                    )
            try:
                result, record = ledger.invoke(
                    "perception_or_reader",
                    route.value,
                    step_id,
                    outbound_minicpm,
                    reason=reason,
                    deadline_seconds=deadline_sec,
                    parent_dispatch_id=parent_dispatch_id,
                )
            except BaseException as exc:
                snapshot = ledger.snapshot()
                dispatch_record = next(
                    (row for row in reversed(snapshot.get("physical_dispatches", [])) if row.get("authorized_step_id") == step_id),
                    None,
                )
                _finish_reader_dispatch(reader_record, dispatch_record, error=exc)
                raise
            _finish_reader_dispatch(reader_record, record, result=result)
            return result, record

        def finish_inner(raw_answer: str, meta: Dict[str, Any], complete: bool = True) -> Tuple[str, Dict[str, Any]]:
            """Turn the reasoner's reply into the answer text and record how it was made."""
            answer = raw_answer.strip()
            meta["reader_reply_empty"] = not answer
            if handles is not None:
                answer = handles.restore(answer)  # canonical IDs from here on
            meta["answer_prompt"] = prompt_kind
            meta["typed_contract"] = {
                "enabled": typed_contract_enabled,
                "status": "NOT_APPLICABLE",
                "citations": [],
                "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids) if typed_contract_enabled else None,
            }
            reader_fingerprint_meta(meta)
            if delivery_record:
                meta["reader_delivery"] = delivery_record
            meta["calculations"] = []
            meta["calculation_failures"] = []
            if m18b_handle_requested:
                meta["evidence_handle_resolution"] = {
                    "enabled": m18b_handles_enabled,
                    "status": "NOT_APPLICABLE",
                    "emitted_handles": [],
                    "resolved_candidate_ids": [],
                    "resolved_source_ids": [],
                    "registry": [dict(row) for row in m18b_handle_registry.entries]
                    if m18b_handle_registry is not None else [],
                }
            if typed_contract_enabled:
                try:
                    typed = parse_typed_answer(answer, CONTRACT_ANSWER_CITATIONS, typed_allowed_ids)
                    if m18b_handles_enabled:
                        emitted_handles = list(typed.citations)
                        if typed.status == TYPED_ANSWERED:
                            resolved = resolve_evidence_handles(
                                emitted_handles,
                                typed.answer,
                                m18b_handle_registry,
                            )
                            candidate_ids = [str(row["candidate_id"]) for row in resolved]
                            source_ids = [str(row["canonical_source_id"]) for row in resolved]
                            typed = type(typed)(
                                answer=typed.answer,
                                status=typed.status,
                                citations=tuple(candidate_ids),
                                contract=typed.contract,
                            )
                            meta["evidence_handle_resolution"].update(
                                status="RESOLVED",
                                emitted_handles=emitted_handles,
                                resolved_candidate_ids=candidate_ids,
                                resolved_source_ids=source_ids,
                            )
                        else:
                            meta["evidence_handle_resolution"].update(
                                status="ABSTAINED",
                                emitted_handles=emitted_handles,
                            )
                    meta["typed_contract"] = {
                        "enabled": True,
                        "status": typed.status,
                        "citations": list(typed.citations),
                        "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids),
                    }
                    if typed.status == TYPED_ANSWERED:
                        canonicalization = {
                            "name": "M15_I_L_GOLD_BLIND_EVIDENCE_CANONICALIZER",
                            "enabled": answer_canonicalization_enabled,
                            "changed": False,
                            "reason": "DISABLED",
                        }
                        if answer_canonicalization_enabled:
                            evidence_by_id = {str(item.candidate_id): item.text or "" for item in evidence}
                            cited_evidence = [
                                evidence_by_id[citation_id]
                                for citation_id in typed.citations
                                if citation_id in evidence_by_id
                            ]
                            normalized = canonicalize_answer(
                                typed.answer,
                                query,
                                cited_evidence,
                            )
                            canonicalization.update(
                                {
                                    "changed": normalized.changed,
                                    "reason": normalized.reason,
                                }
                            )
                            typed = type(typed)(
                                answer=normalized.answer,
                                status=typed.status,
                                citations=typed.citations,
                                contract=typed.contract,
                            )
                        if answer_canonicalization_enabled:
                            meta["answer_canonicalization"] = canonicalization
                        # Keep the value approved by the typed parser for the
                        # public answer field. Citation tokens remain on the
                        # internal verifier string until authorization passes.
                        meta["_canonical_answer_for_release"] = canonical_answer_for_release(typed)
                        token_by_id = {
                            str(item.candidate_id): str(item.citation_token or f"[{item.candidate_id}]")
                            for item in evidence
                        }
                        answer = attach_authorized_citations(typed, token_by_id)
                    else:
                        answer = ""
                except (TypedContractError, ValueError) as exc:
                    if m18b_handle_requested:
                        meta["evidence_handle_resolution"].update(
                            status="REJECTED",
                            error_code=getattr(exc, "code", None),
                            error_type=type(exc).__name__,
                        )
                    meta["typed_contract"] = {
                        "enabled": True,
                        "status": "INVALID",
                        "citations": [],
                        "schema_sha256": typed_schema_digest(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids),
                        "error_type": type(exc).__name__,
                    }
                    answer = ""
            elif prompt_kind == answer_prompts.TABLE:
                # The working line is scratch work; only the answer line is kept.
                table_answer = answer_prompts.final_answer(answer, complete=complete)
                outcome = apply_calculations(table_answer)
                answer = answer_prompts.tidy_answer(outcome.answer)
                meta["calculations"] = outcome.calculations
                meta["calculation_failures"] = outcome.failures
                source_context_table = prompt_kind == answer_prompts.TABLE and any(
                    bool((item.metadata or {}).get("source_context"))
                    and "Table (one row per line, cells separated by |):" in str(item.text or "")
                    for item in evidence
                )
                if (
                    source_context_table
                    and re.search(r"\bby\s+how\s+many\b", query or "", re.IGNORECASE)
                    and not declines_to_answer(answer)
                ):
                    source_text = "\n".join(
                        str(item.text or "")
                        for item in evidence
                        if bool((item.metadata or {}).get("source_context"))
                    )
                    valid_difference, difference_reason, computed_difference = validate_grounded_difference(
                        table_answer,
                        strip_citations(answer),
                        source_text,
                        outcome,
                        question=query,
                        allow_named_rows=os.environ.get(
                            "MMR_TABLE_NAMED_ROW_COMPARISONS", "0"
                        ).strip().lower() in {"1", "true", "yes", "on"},
                    )
                    meta["source_context_difference_validation"] = {
                        "status": "ACCEPTED" if valid_difference else "REJECTED",
                        "reason": difference_reason,
                        "computed_difference": computed_difference,
                    }
                    if not valid_difference:
                        # Preserve the existing citation verifier and abstention
                        # path; an unsupported numeric conclusion is never
                        # released merely because it names an authorized source.
                        answer = ""
                if source_context_table and answer:
                    if handles is not None:  # a bare label at the end, as for a bare ID
                        answer = handles.restore(bracket_terminal_known_citation(answer, handles.labels))
                    answer = bracket_terminal_known_citation(
                        answer,
                        [str(item.candidate_id) for item in evidence if item.candidate_id],
                    )
            _write_private_reader_record(answer, prompt_kind)
            return answer, meta

        def finish(raw_answer: str, meta: Dict[str, Any], complete: bool = True) -> Tuple[str, Dict[str, Any]]:
            handle = provider_attempt_handles[-1] if provider_attempt_handles else None
            try:
                released = finish_inner(raw_answer, meta, complete=complete)
            except BaseException as exc:
                if provider_receipt_hook is not None and handle is not None:
                    provider_receipt_hook.application_outcome(
                        handle,
                        status="APPLICATION_RELEASE_FAILED",
                        raw_answer=raw_answer,
                        error=exc,
                    )
                raise
            if provider_receipt_hook is not None and handle is not None:
                public_answer, public_meta = released
                contract = public_meta.get("typed_contract") or {}
                answer_status = contract.get("status") or (
                    "ABSTAINED" if declines_to_answer(public_answer) else "ANSWERED"
                )
                provider_receipt_hook.application_outcome(
                    handle,
                    status="RELEASED" if public_answer else "WITHHELD",
                    raw_answer=raw_answer,
                    public_answer=public_answer,
                    answer_status=str(answer_status),
                )
            return released

        # 1. MiniCPM Route (:8004)
        if minicpm_route:
            native_route_text_only = False
            if prompt_kind == answer_prompts.ATTACHMENT:
                minicpm_prompt = prompt_content
            else:
                minicpm_prompt = (
                    f"You are a multimodal search reasoner. Answer factually based on the evidence.\n\n"
                    f"{prompt_content}\n\n"
                    f"Allowed citation tokens: {allowed_token_text}. Output one short answer sentence. "
                    "The final characters of your answer must be one or more allowed citation tokens. "
                    "If uncertain, say insufficient evidence and still cite the audio or video evidence used. "
                    "Do not invent citation IDs."
                )
            audio_path = native.path if native.kind == "audio" else None
            if prefer_retrieved_audio_for_reader:
                # An audio attachment can be a CLAP search cue rather than
                # reader evidence.  In this explicitly opted-in mode, dispatch
                # only a selected corpus asset that passed the media-root gate.
                if not audio_path:
                    return "INSUFFICIENT_EVIDENCE", {
                        "audio_evidence_delivery": {
                            "status": "REFUSED",
                            "reason": "NO_SELECTED_AUTHORIZED_AUDIO_ASSET",
                        },
                        "reader_physical_dispatch_count": 0,
                        "dispatch_count": 0,
                    }
                if any(is_transcript(item) for item in evidence):
                    attached = next(item for item in evidence if str(item.candidate_id) in set(native.media_ids))
                    span = (f", {attached.start_timestamp:.1f}–{attached.end_timestamp:.1f} s"
                            if attached.start_timestamp is not None and attached.end_timestamp is not None else "")
                    minicpm_prompt += (
                        f"\n\nThe attached recording is {attached.source_name}{span}, "
                        f"cited as {handles.token(str(attached.candidate_id)) if handles else attached.citation_token}: "
                        "use it for how it sounds. "
                        "Speech passages in the evidence are recognised speech: use them for what was said. "
                        "Each names its own recording and time, which may not be the attached one."
                    )
                else:
                    minicpm_prompt += (
                        "\n\nThe attached recording is the selected, authorized corpus audio and is the answer evidence. "
                        "Do not use the separate audio search cue as answer evidence."
                    )
            speech = speech_evidence(query, audio_path, evidence) if audio_path else {}
            if speech.get("status") == NO_SPEECH:
                return "INSUFFICIENT_EVIDENCE", {
                    "speech_evidence": speech,
                    "reader_physical_dispatch_count": 0,
                    "dispatch_count": 0,
                }
            reader_video_path = native.path if native.kind == "video" else None
            if excerpt_clip is not None:
                reader_video_path = excerpt_clip.clip_path
                minicpm_prompt = (
                    f"{minicpm_prompt}\n\n"
                    "The attached video is a bounded temporal excerpt selected from the authorized evidence. "
                    "Use only this excerpt; do not infer unseen source content. "
                    + excerpt_note(Path(excerpt_clip.source_path).name, excerpt_clip.intervals,
                                   excerpt_clip.interval_frame_counts)
                )
            if reader_video_path and not joint_av_enabled:
                minicpm_prompt += (
                    "\n\nYou are shown frames only and hear no sound. What was said is known only from speech "
                    "passages in the evidence, if there are any."
                )
            if route == ProductionRoute.MINICPM_AUDIO and audio_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_audio(minicpm_prompt, audio_path=audio_path, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_audio", reason="authorized_audio_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(audio_path,))
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and joint_av_enabled and reader_video_path:
                generate_joint = getattr(self.minicpm, "generate_joint_video", None)
                if not callable(generate_joint):
                    raise ModelUnavailableError("native joint audio-visual client path is not available")
                intervals = []
                for item in evidence:
                    if str(item.modality).upper() not in {"VIDEO", "VIDEO_SEGMENT"}:
                        continue
                    if item.start_timestamp is not None and item.end_timestamp is not None:
                        intervals.append([float(item.start_timestamp), float(item.end_timestamp)])
                try:
                    res, _ = invoke_minicpm(
                        lambda: generate_joint(
                            minicpm_prompt,
                            video_path=reader_video_path,
                            max_frames=self.max_sampled_video_frames,
                            max_new_tokens=answer_tokens,
                            temperature=0.0,
                            intervals=intervals or None,
                            workdir=os.environ.get("MMR_NATIVE_JOINT_AV_WORKDIR") or None,
                        ),
                        step_id="minicpm_joint_av",
                        reason="authorized_native_joint_audio_visual_answer",
                        fingerprint_prompt=minicpm_prompt,
                        fingerprint_media=(reader_video_path,),
                    )
                    joint_av_meta = dict(res.get("joint_av_delivery") or {})
                    joint_av_meta["enabled"] = True
                except Exception:
                    # An explicit joint request must never silently degrade to
                    # video-only or text.  The outer controller converts this
                    # to a normal model-error abstention.
                    joint_av_meta = {
                        "enabled": True,
                        "status": "REFUSED",
                        "reason": "JOINT_AV_PREPARATION_OR_PROVIDER_ERROR",
                    }
                    raise
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and reader_video_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_video(minicpm_prompt, video_path=reader_video_path, max_frames=self.max_sampled_video_frames, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_video", reason="authorized_audio_visual_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(reader_video_path,))
            elif route in (ProductionRoute.MINICPM_AV, ProductionRoute.MULTIMODAL_TEMPORAL) and audio_path:
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_audio(minicpm_prompt, audio_path=audio_path, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_audio", reason="authorized_audio_visual_perception_or_answer", fingerprint_prompt=minicpm_prompt, fingerprint_media=(audio_path,))
            elif not any(str(item.text or "").strip() for item in evidence):
                # A native route with no approved recording and no text has
                # nothing to answer from.
                return "INSUFFICIENT_EVIDENCE", {
                    "native_evidence_delivery": {"status": "REFUSED", "reason": "NO_AUTHORIZED_NATIVE_MEDIA"},
                    "reader_physical_dispatch_count": 0,
                    "dispatch_count": 0,
                }
            else:
                native_route_text_only = True
                res, _ = invoke_minicpm(lambda: self.minicpm.generate_text(minicpm_prompt, max_new_tokens=answer_tokens, temperature=0.0), step_id="minicpm_text", reason="authorized_multimodal_text_fallback", fingerprint_prompt=minicpm_prompt)
            ans = res.get("text", "").strip()
            dur = time.time() - t0
            # Only measured values are reported.  The service does not return
            # token counts, so these are estimates and flagged as such; memory
            # use is not known here and is left at zero.
            meta = {
                "model": "openbmb/MiniCPM-o-4_5",
                "gpu": getattr(self.minicpm, "base_url", "minicpm-o service"),
                "input_tokens": len(minicpm_prompt) // 4,
                "output_tokens": len(ans) // 4,
                "evidence_tokens": len(ev_text) // 4,
                "tokens_estimated": True,
                "gpu_seconds": round(dur, 3),
                "vram_mb": 0,
                "audio_seconds": float(res.get("audio_seconds") or 0.0),
                "video_seconds": float(res.get("video_seconds") or 0.0),
                "video_frames": int(res.get("frames_sampled") or 0),
                "temporal_video_handoff": temporal_handoff_meta,
                "joint_av_delivery": joint_av_meta,
                "native_route_text_only": native_route_text_only,
                "speech_evidence": speech,
                "delivered_video": delivered_video,
                "media_delivery": self._media_delivery_record(
                    native, evidence, excerpt_clip,
                    attached=(input_audio, input_video), sound=joint_av_enabled and bool(reader_video_path),
                ),
            }
            return finish(ans, meta)

        # 2. Qwen Route (:8003)
        else:
            native_packaging_started = time.perf_counter()
            media = []
            image_candidate_ids: List[str] = []
            context_package = None
            if context_budget_mode != "E0_CURRENT":
                context_package = self.context_packager.pack(
                    [asdict(item) for item in evidence],
                    mode=context_budget_mode,
                    query=query,
                    include_images=context_budget_mode in {"bounded_visual", "text_plus_visual"},
                    image_only=context_budget_mode == "bounded_visual",
                )
                ev_text = context_package.serialized_text
                allowed_tokens = [item.citation_token for item in context_package.blocks]
                last_evidence_pack_observation = {
                    "mode": context_budget_mode,
                    "status": context_package.status,
                    "blocks": [
                        {
                            "candidate_id": item.candidate_id,
                            "source_text_chars": item.source_text_length,
                            "delivered_text_chars": item.serialized_text_length,
                            "truncated": bool(item.truncated),
                            "truncation_reason": item.truncation_reason,
                        }
                        for item in context_package.blocks
                    ],
                    "omitted_candidate_ids": list(context_package.omitted_candidate_ids),
                }
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                media = list(context_package.media_payloads)
                image_candidate_ids = [item.candidate_id for item in context_package.images]
                if context_package.status == "INSUFFICIENT_BUDGET":
                    raise ModelUnavailableError("P30G context packager rejected an oversized request before model delivery")
            # The deployed Qwen service has a finite multimodal context. Keep
            # all selected page references in CanonicalEvidence, but send at
            # most one visual asset to generation by default, preferring the
            # user image. M16-O's explicit opt-in packaging intervention sends
            # a bounded set of selected native images so a relevant image is
            # not replaced by the first visual distractor.
            if context_package is None:
                media = list(delivery.media) if delivery else []
                image_candidate_ids = list(delivery.media_ids) if delivery else []
            native_image_packaging_elapsed_ms = (time.perf_counter() - native_packaging_started) * 1000.0
            if m18b_handles_enabled:
                m18b_handle_registry = build_evidence_handle_registry(evidence, ev_text, media)
                handle_evidence_text = render_evidence_with_handles(ev_text, m18b_handle_registry)
                typed_allowed_ids = m18b_handle_registry.allowed_handles
                if not typed_allowed_ids:
                    raise ModelUnavailableError("M18-B produced no authorized, physically delivered evidence handles")
                typed_format = typed_response_format(CONTRACT_ANSWER_CITATIONS, typed_allowed_ids)
                prompt_content = answer_prompts.typed_answer_handle_prompt(
                    query,
                    handle_evidence_text,
                    typed_allowed_ids,
                )
            if prompt_kind == answer_prompts.ATTACHMENT and not media:
                # The image could not be handed over; fall back to the evidence wording.
                prompt_kind = answer_prompts.GROUNDED
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
            # Characters are not tokens: a page of figures with its image can
            # pass the reasoner's context limit at 12,000 characters.  The
            # service then names the input length, so shorten the evidence
            # text to fit and ask again (at most three times; a refused
            # request costs no model time).
            overflow_retries = 0
            lengthened = False
            attempts: List[Tuple[int, int]] = []  # (evidence chars, input tokens)
            while True:
                try:
                    if overflow_retries:
                        reader_step_id = f"context_retry_{overflow_retries}"
                        reader_step_reason = "explicit_context_overflow_repair"
                    elif lengthened:
                        reader_step_id = "completion_length_repair"
                        reader_step_reason = "explicit_completion_length_repair"
                    else:
                        reader_step_id = "primary_answer"
                        reader_step_reason = "authorized_final_reader_answer"
                    result, primary_record = invoke_reader(
                        prompt_content,
                        media[: self.max_image_pages],
                        answer_tokens,
                        step_id=reader_step_id,
                        reason=reader_step_reason,
                    )
                    clipped_at = _clipped_by_context(result, answer_tokens)
                    if (clipped_at is None or context_package is not None or overflow_retries >= 3
                            or prompt_kind == answer_prompts.ATTACHMENT):
                        if (
                            not m18b_handles_enabled
                            and
                            not lengthened and prompt_kind == answer_prompts.GROUNDED and context_package is None
                            and getattr(result, "finish_reason", "stop") == "length"
                            and (result.completion_tokens or 0) >= answer_tokens
                            and deadline_sec - (time.time() - t0) > 8.0
                        ):
                            # The reply ran out of tokens before its closing citation,
                            # which would withhold it: ask once more with room to finish.
                            lengthened = True
                            answer_tokens = LONG_REPLY_TOKENS
                            continue
                        break
                    raise _ReplyClipped(f"Input length ({clipped_at}) exceeds model's maximum context length")
                except ModelUnavailableError as exc:
                    if m18b_handles_enabled:
                        raise
                    input_tokens = _context_overflow_tokens(exc)
                    if (input_tokens is None or context_package is not None or overflow_retries >= 3
                            or prompt_kind == answer_prompts.ATTACHMENT):
                        raise
                    attempts.append((len(ev_text), input_tokens))
                    excess = input_tokens - (REASONER_CONTEXT_TOKENS - answer_tokens) + 64
                    if len(attempts) >= 2 and attempts[-2][0] > attempts[-1][0] and attempts[-2][1] > attempts[-1][1]:
                        tokens_per_char = (attempts[-2][1] - attempts[-1][1]) / (attempts[-2][0] - attempts[-1][0])
                    else:
                        tokens_per_char = 0.5  # dense figures; corrected on a second overflow
                    wanted = max(1000, int(len(ev_text) - max(excess, 1) / tokens_per_char))
                    if wanted >= len(ev_text):
                        if isinstance(exc, _ReplyClipped):
                            break  # nothing left to cut; the reply stands as it came
                        raise
                    low, high = 0, len(ev_text)  # largest budget whose packed text fits
                    while low < high:
                        mid = (low + high + 1) // 2
                        if len(pack_evidence(mid, floor_per_evidence=0)) <= wanted:
                            low = mid
                        else:
                            high = mid - 1
                    ev_text = pack_evidence(low, floor_per_evidence=0)
                    if prompt_kind == answer_prompts.TABLE:
                        prompt_content = answer_prompts.table_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                    else:
                        prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                    overflow_retries += 1
            ans = result.text.strip()
            reasked = False
            if (
                not m18b_handles_enabled
                and
                prompt_kind == answer_prompts.TABLE
                and not answer_prompts.final_answer(ans, complete=getattr(result, "finish_reason", "stop") != "length")
                and deadline_sec - (time.time() - t0) > 3.0
            ):
                # The reply had a working line and no answer.  Ask once more in
                # the plain form instead of withholding an answerable question.
                prompt_kind = answer_prompts.GROUNDED
                prompt_content = answer_prompts.grounded_prompt(query, ev_text, allowed_tokens, concise=concise_answer_contract)
                answer_tokens = self._answer_tokens(prompt_kind, canonical_tokens)
                result, repair_record = invoke_reader(
                    prompt_content,
                    media[: self.max_image_pages],
                    answer_tokens,
                    step_id="table_answer_repair",
                    reason="explicit_table_answer_repair",
                    parent_dispatch_id=primary_record.dispatch_id,
                )
                ans = result.text.strip()
                reasked = True

            dur = time.time() - t0
            provider = getattr(self.gateway, "provider", None)
            meta = {
                "model": getattr(result, "model", None) or os.environ.get("GENERATION_MODEL_ID", "Qwen/Qwen3.8-27B"),
                "gpu": (provider.vision_url if delivery is not None and delivery.handed_over
                        else getattr(provider, "generation_url", "generation service")),
                "input_tokens": result.prompt_tokens or len(prompt_content) // 4,
                "output_tokens": result.completion_tokens or len(ans) // 4,
                "evidence_tokens": len(ev_text) // 4,
                "tokens_estimated": not (result.prompt_tokens and result.completion_tokens),
                "gpu_seconds": round(dur, 3),
                "vram_mb": 0,
                "audio_seconds": 0.0,
                "video_seconds": 0.0,
                "video_frames": 0,
                "images_count": len(media),
                "context_overflow_retries": overflow_retries,
                "context_budget_status":context_package.status if context_package else "E0_CURRENT_DELIVERED",
                "context_model_limit": context_package.model_context_limit if context_package else 16384,
                "context_generation_reservation": context_package.generation_token_reservation if context_package else answer_tokens,
                "context_estimated_input_tokens": context_package.estimated_input_tokens if context_package else 0,
                "context_estimated_total_tokens": context_package.estimated_total_tokens if context_package else 0,
                "context_images_constructed": len(context_package.images) if context_package else len(media),
                "context_images_delivered": len(media),
                "context_images_rejected": 0,
                "evidence_text_packaging_elapsed_ms": round(evidence_text_packaging_elapsed_ms, 3),
                "native_image_packaging_elapsed_ms": round(native_image_packaging_elapsed_ms, 3),
                "context_image_candidate_ids": image_candidate_ids[: len(media)],
                "reader_native_image_parts_serialized": getattr(result, "native_image_parts_serialized", None),
                "context_truncated_candidate_ids": [item.candidate_id for item in context_package.blocks if item.truncated] if context_package else [],
                "context_omitted_candidate_ids": context_package.omitted_candidate_ids if context_package else [],
                "answer_reasked": reasked,
                "reply_incomplete": getattr(result, "finish_reason", "stop") == "length",
                "evidence_format": evidence_format,
                "native_evidence_packaging": {
                    "enabled": bool(native_evidence_packaging_enabled and context_package is None and route == ProductionRoute.QWEN_IMAGE),
                    "image_cap": native_image_cap if native_evidence_packaging_enabled and context_package is None and route == ProductionRoute.QWEN_IMAGE else 1,
                    "candidate_ids": list(image_candidate_ids),
                    "payload_count": len(media),
                    "provider_consumption": "UNOBSERVABLE",
                },
                "evidence_pack_observation": dict(last_evidence_pack_observation),
            }
            if m18b_handle_requested:
                meta["evidence_handle_resolution"] = {
                    "enabled": m18b_handles_enabled,
                    "status": "NOT_PARSED",
                    "registry": [dict(row) for row in m18b_handle_registry.entries]
                    if m18b_handle_registry is not None else [],
                }
            return finish(ans, meta, complete=getattr(result, "finish_reason", "stop") != "length")

    @staticmethod
    def _media_delivery_record(
        native: Optional["NativeDelivery"], evidence: Sequence[Any], clip: Optional["TemporalVideoHandoff"],
        attached: Tuple[Optional[str], Optional[str]], sound: bool,
    ) -> Dict[str, Any]:
        """Which recording or video went to the reader, in what form, and which speech went as text."""
        if native is None:
            return {}
        record: Dict[str, Any] = {}
        passages = [str(item.candidate_id) for item in evidence if is_transcript(item)]
        forms = [{"candidate_id": str(item.candidate_id), "form": item.metadata["delivered_as"]}
                 for item in evidence if (item.metadata or {}).get("delivered_as")]
        if forms:
            record["reader_inputs"] = forms
        if passages:
            record["speech_passages_as_text"] = passages
        if not native.path:
            return record
        sent = [item for item in evidence if str(item.candidate_id) in set(native.media_ids)]
        mine = str(native.path) in {str(path) for path in attached if path}
        files = sorted({str(item.source_name) for item in sent if not (item.metadata or {}).get("attachment")})
        spans = [[item.start_timestamp, item.end_timestamp] for item in sent
                 if item.start_timestamp is not None and item.end_timestamp is not None]
        if clip is not None:
            record.update(representation="VIDEO_EXCERPT", files=files, frames=len(clip.frame_times_s),
                          intervals_s=[list(interval) for interval in clip.intervals], sound=False)
        elif native.kind == "video":
            record.update(representation="ATTACHED_VIDEO" if mine else "WHOLE_VIDEO", files=files,
                          frames="CHOSEN_BY_THE_VIDEO_MODEL", sound=sound)
        else:
            record.update(representation="ATTACHED_AUDIO" if mine else "AUDIO_SEGMENT", files=files, sound=True)
            if not mine:
                record["intervals_s"] = spans
        return record

    @staticmethod
    def _remove_excerpts(clip_paths: Sequence[str]) -> None:
        """Delete video excerpts made for one request, and the folder each was written into."""
        for clip in clip_paths:
            try:
                Path(clip).unlink(missing_ok=True)
                Path(clip).parent.rmdir()
            except OSError as exc:
                logger.warning("Could not remove a temporary video excerpt: %s", exc)

    # =========================================================================
    # Grounding & Verification (Section 19)
    # =========================================================================

    def _verify_answer(
        self, answer: str, citations: List[EvidenceCitation], evidence: List[SearchEvidence]
    ) -> Tuple[bool, List[EvidenceCitation], str, str]:
        """Verify citation validity against delivered canonical candidate IDs.

        This is a runtime validity check only.  It does not consult benchmark
        gold and it never imputes a citation when the generator omitted one.
        """
        if not answer.strip():
            return False, [], "EMPTY_ANSWER", answer

        if not evidence:
            return False, [], "NO_EVIDENCE", answer

        by_id = {str(c.candidate_id or c.evidence_id): c for c in citations}
        parsed = parse_citations(answer, by_id.keys())
        if not parsed.attempted:
            return False, [], "NO_CITATIONS", answer

        valid: List[EvidenceCitation] = []
        seen = set()
        for cid in parsed.valid_ids:
            citation = by_id[cid]
            citation.citation_valid = True
            if citation.citation_id not in seen:
                seen.add(citation.citation_id)
                valid.append(citation)

        if not valid:
            return False, [], "INVALID_CITATIONS", parsed.cleaned_answer
        if parsed.invalid_tokens:
            # Keeping one authorized ID while dropping another unknown ID
            # would release the entire answer under a weaker citation set.
            # Citation cleanup is useful for display, but mixed valid/invalid
            # identifiers do not establish a safe response contract.
            return False, [], "INVALID_CITATIONS", parsed.cleaned_answer
        return True, valid, "VERIFIED", parsed.cleaned_answer
