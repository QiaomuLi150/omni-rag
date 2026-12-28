"""
src/gateway/production_controller.py

Milestone P24: Unified Production Multimodal Search Controller.
Integrates:
- Request capability check & deterministic L0 hard policy rules
- Route selection: QWEN_TEXT, QWEN_IMAGE, ASR_QWEN, MINICPM_AUDIO, MINICPM_AV, MULTIMODAL_TEMPORAL, ABSTAIN
- Selected channel retrieval & Reciprocal Rank Fusion (RRF k=60)
- Cross-encoder reranking (:8002) with graceful fallback to retrieval ranking
- Structured evidence assembly bounded by configurable ceilings
- Dual-model reasoning dispatch: Qwen3.8-27B (text) vs MiniCPM-o 4.5 (:8004)
- Strict grounding & citation verification
- Request lifecycle tracking & comprehensive telemetry (stage latencies, tokens, GPU compute)
- Standardized failure taxonomy (single primary failure reason)
"""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401  (re-exported: production_controller.X keeps working)
    ATTACHED_IMAGE_NOTE,
    AgentOutcome,
    AgentResponse,
    AgentTrace,
    AgentTraceStep,
    AnswerStatus,
    Any,
    AttachmentError,
    BM25Model,
    CACHE_DIR,
    COMPARISON_PATTERN,
    CONTRACT_ANSWER_CITATIONS,
    CanonicalEvidence,
    CitationHandles,
    ContextVar,
    CorpusRegistry,
    CorpusScopeError,
    Dict,
    DispatchFenceError,
    DispatchLedger,
    Enum,
    EvidenceCitation,
    EvidenceHandleError,
    ExecutionStopped,
    FailureType,
    GatewayError,
    HierarchicalRoute,
    HierarchicalRouter,
    INDICES_DIR,
    L0Class,
    L0DeterministicRouter,
    LONG_REPLY_TOKENS,
    List,
    M15F_DEPTH_ENV,
    M15F_MAX_CANDIDATE_DEPTH,
    M15F_TRACE_ENV,
    M16P_MAX_CHANNEL_K,
    M16P_RETRIEVAL_ENV,
    M16P_SOURCE_AWARE_SELECTOR_ENV,
    M16T_CROSS_SOURCE_SELECTOR_ENV,
    MEDIA_TOO_LONG,
    Mapping,
    MediaComputeTelemetry,
    MediaSettings,
    MiniCPMOClient,
    MiniCPMOError,
    MiniCPMOTimeoutError,
    ModelGateway,
    ModelUnavailableError,
    MultimodalInputItem,
    NO_SPEECH,
    NativeAudioRetriever,
    NativeAudioUnavailable,
    NativeDelivery,
    Optional,
    OrderedDict,
    PLAN_CHANNELS,
    PLAN_MODALITIES,
    Path,
    PersistentSearchEngine,
    PrimaryFailureReason,
    ProductionRoute,
    ProviderAttemptReceiptHook,
    QueryTranslator,
    REASONER_CONTEXT_TOKENS,
    ROOT,
    ReaderDelivery,
    ReceiptError,
    RequestLifecycleState,
    RequestMedia,
    RequestTelemetry,
    RetrievalUnavailableError,
    RoutingDecision,
    RoutingTier,
    SearchEvidence,
    SecurityValidationError,
    Sequence,
    StageTimings,
    StopReason,
    TRANSCRIPT_KIND,
    TYPED_ANSWERED,
    TemporalHandoffError,
    TemporalVideoHandoff,
    TokenAwareEvidencePackager,
    TokenUsageTelemetry,
    Tuple,
    TypedContractError,
    Union,
    _ACTIVE_REQUEST_MEDIA,
    _CARRIES,
    _CONTEXT_OVERFLOW,
    _FRAME_KEYS,
    _IMAGE_POOL,
    _IMAGE_SUFFIXES,
    _MEDIA_PATH_METADATA_KEYS,
    _NAMED_BY_FILE,
    _NO_ROOM_TO_ANSWER,
    _OWN_CORPUS_ROLES,
    _PICTURE_AND_TEXT_CORPORA,
    _PLAN_CHANNEL_CORPUS,
    _ReplyClipped,
    _SINGLE_MEDIA_KEYS,
    _TEXT_KEYS,
    _calc_evidence_redundancy,
    _clipped_by_context,
    _context_overflow_tokens,
    _is_own_corpus,
    _is_request_attachment,
    _jaccard_similarity,
    _m15f_flag,
    _m16o_native_image_cap,
    _m16p_modality_aware_flag,
    _m16p_source_aware_selector_flag,
    _m16t_cross_source_selector_flag,
    _media_problem,
    _modality_delivery,
    _pages_of_elements,
    _private_reader_record_target,
    _retrieval_trace_rows,
    _to_ms,
    _word_tokens,
    answer_prompts,
    apply_calculations,
    apply_failure_observation,
    arrange_pictured,
    arrange_spoken,
    array,
    as_delivered,
    asdict,
    attach_authorized_citations,
    base64,
    bracket_terminal_known_citation,
    build_evidence_handle_registry,
    build_text_selection_pool,
    candidate_milliseconds,
    candidate_modalities,
    canonical_answer_for_release,
    canonical_candidate_id,
    canonicalize_answer,
    check_numbers,
    dataclass,
    dataclass_replace,
    datetime,
    declines_to_answer,
    dispatching,
    evaluate_adaptive_evidence_budget,
    evaluate_audio_evidence_budget,
    excerpt_note,
    field,
    for_prompt,
    hashlib,
    held_ms,
    hmac,
    io,
    is_transcript,
    json,
    linked_source_for,
    logger,
    logging,
    m16p_retrieval_budget,
    math,
    media_candidate,
    media_duration_seconds,
    needs_handoff,
    os,
    overlap_ms,
    parse_citations,
    parse_endpoints,
    parse_typed_answer,
    passage_without_its_sound,
    plan_native_delivery,
    plan_reader_delivery,
    prepare_temporal_handoff_from_evidence,
    prioritize_required_modalities,
    re,
    registry_file,
    release_public_answer,
    render_evidence_with_handles,
    resolve_evidence_handles,
    runtime_indices_dir,
    select_cross_source,
    select_evidence,
    select_source_aware,
    shortened_rows,
    speech_dominates,
    speech_evidence,
    strip_citations,
    text_evidence_recovery_enabled,
    threading,
    time,
    timezone,
    transcript_candidates,
    typed_response_format,
    typed_schema_digest,
    urllib,
    uuid,
    validate_grounded_difference,
    video_duration,
    visual_candidate_depth,
    wants_transcription,
    without_excerpt,
    without_unseen,
)
from src.gateway.controller_routing import RoutingMixin
from src.gateway.controller_retrieval import RetrievalMixin
from src.gateway.controller_media import MediaAuthorizationMixin
from src.gateway.controller_ranking import RankingMixin
from src.gateway.controller_answering import AnsweringMixin
from src.gateway.controller_responses import ResponsesMixin


class ProductionMultimodalController(
    RoutingMixin,
    RetrievalMixin,
    MediaAuthorizationMixin,
    RankingMixin,
    AnsweringMixin,
    ResponsesMixin,
):
    """
    Unified Production Controller for Multimodal Search.
    Governs request capability checks, deterministic hard policy rules,
    two-model capability routing, controlled retrieval, cross-encoder reranking,
    grounded generation, citation checks, and comprehensive telemetry.
    """

    def __init__(
        self,
        model_gateway: Optional[ModelGateway] = None,
        minicpm_client: Optional[MiniCPMOClient] = None,
        search_agent: Optional[Any] = None,
        # Bounded expensive operations limits (Section 12)
        max_retrieval_candidates: int = 20,
        max_reranked_candidates: int = 20,
        max_evidence_segments: int = 5,
        max_image_pages: int = 10,
        max_video_duration_sec: float = 300.0,
        max_sampled_video_frames: int = 16,
        max_audio_duration_sec: float = 300.0,
        max_generation_tokens: int = 256,
        max_model_calls: int = 4,
        default_deadline_seconds: float = 60.0,
        enable_adaptive_k: bool = False,
        enable_page_expansion: bool = False,
        adaptive_k_base: int = 20,
        adaptive_k_target: int = 50,
        enable_adaptive_budget: bool = False,
        evidence_selector: str = "vanilla",
        mmr_lambda: float = 0.7,
        redundancy_threshold: float = 0.45,
        max_siblings_per_doc: int = 2,
        routing_mode: str = "R4",
        enable_context_budget: bool = False,
    ):
        # Service addresses come from the same settings the health checks read,
        # so what is reported healthy is what requests are sent to.
        # One or more MiniCPM-o instances (comma-separated); the client spreads
        # requests over them, the router and probes use the first.
        minicpm_urls = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
        self.minicpm_base_url = parse_endpoints(minicpm_urls)[0]
        self.gateway = model_gateway or ModelGateway(
            embedding_url=os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001"),
            reranker_url=os.environ.get("RERANKER_SERVICE_URL", "http://127.0.0.1:8002"),
            generation_url=os.environ.get("GENERATION_SERVICE_URL", "http://127.0.0.1:8003"),
            timeout_sec=default_deadline_seconds,
        )
        self.minicpm = minicpm_client or MiniCPMOClient(base_url=minicpm_urls, timeout=default_deadline_seconds)
        self.search_agent = search_agent
        self.enable_context_budget = bool(enable_context_budget) or os.environ.get("P30G_CONTEXT_BUDGET_ENABLED", "0") == "1"
        self.context_packager = TokenAwareEvidencePackager()
        self._init_caches()
        self._init_media_settings()

        # P30E-R finite corpus contract. Unknown or diagnostic-only scopes are
        # rejected before retrieval; the default scope preserves the existing
        # p11 alias behavior.
        self.corpus_registry = CorpusRegistry.from_default(ROOT)

        # Ceilings
        self.max_retrieval_candidates = max_retrieval_candidates
        self.max_reranked_candidates = max_reranked_candidates
        self.max_evidence_segments = max_evidence_segments
        self.max_image_pages = max_image_pages
        self.max_video_duration_sec = max_video_duration_sec
        self.max_sampled_video_frames = max_sampled_video_frames
        self.max_audio_duration_sec = max_audio_duration_sec
        self.max_generation_tokens = max_generation_tokens
        # M15-I-I uses this evaluation-only opt-in to fence the isolated
        # gateway at two application reader generations per request.  The
        # production default remains the constructor's existing value.
        evaluation_call_cap = os.environ.get("MMR_EVAL_MAX_MODEL_CALLS", "").strip()
        self.max_model_calls = int(evaluation_call_cap) if evaluation_call_cap else max_model_calls
        self.default_deadline_seconds = default_deadline_seconds
        # Longest attached recording or video accepted, in seconds (0 = no limit).
        self.max_attached_seconds = {
            "audio": float(os.environ.get("MMR_MAX_AUDIO_SECONDS", max_audio_duration_sec)),
            "video": float(os.environ.get("MMR_MAX_VIDEO_SECONDS", max_video_duration_sec)),
        }

        # P26 Adaptive & Multi-Page Configuration
        self.enable_adaptive_k = enable_adaptive_k
        self.enable_page_expansion = enable_page_expansion
        self.adaptive_k_base = adaptive_k_base
        self.adaptive_k_target = adaptive_k_target

        # P26-R Evidence Packaging & Diversity Configuration
        self.enable_adaptive_budget = enable_adaptive_budget
        self.evidence_selector = evidence_selector
        self.mmr_lambda = mmr_lambda
        self.redundancy_threshold = redundancy_threshold
        self.max_siblings_per_doc = max_siblings_per_doc

        # P27 Hierarchical Fast-Path Router (Default: R4 - L0 Deterministic + L2 MiniCPM Fallback)
        self.routing_mode = routing_mode
        try:
            self.hierarchical_router = HierarchicalRouter(
                mode=routing_mode,
                minicpm_url=f"{self.minicpm_base_url}/generate_text"
            )
        except Exception as e:
            logger.warning("Could not initialize HierarchicalRouter: %s", e)
            self.hierarchical_router = None

        # Keep the remote Qdrant client lazy. Attachment-only and supplied-
        # evidence requests do not need it, so constructing the controller
        # must not probe Qdrant on those paths. Retrieval initializes the
        # engine at its first actual database operation below.
        self.document_search_engine = None

        # In-memory index of certified media test items for deterministic retrieval
        self._media_manifest: Dict[str, Dict[str, Any]] = {}
        # The production default remains the certified P29A collection.  An
        # isolated evaluation gateway may point the same adapter at a
        # separately registered collection without changing the shared
        # production registry or the public scope authorization contract.
        native_audio_collection = os.environ.get(
            "MMR_NATIVE_AUDIO_COLLECTION", NativeAudioRetriever.COLLECTION
        ).strip() or NativeAudioRetriever.COLLECTION
        self.native_audio = NativeAudioRetriever(
            qdrant_url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"),
            collection=native_audio_collection,
        )
        self._load_certified_media_manifest()

    def _init_media_settings(self) -> None:
        """Read how attached media is handled.

        MMR_ATTACHMENT_EVIDENCE=0 restores the older behaviour in which an
        attachment only steers retrieval.  MMR_ATTACHMENT_CORPUS_RETRIEVAL
        decides whether a request with an attachment also searches a corpus:
        ``auto`` (only when the request names a corpus or documents),
        ``always`` or ``never``.
        """
        self.media_settings = MediaSettings.from_env()
        self.attachment_evidence_enabled = os.environ.get("MMR_ATTACHMENT_EVIDENCE", "1").strip().lower() not in ("0", "false", "no")
        mode = os.environ.get("MMR_ATTACHMENT_CORPUS_RETRIEVAL", "auto").strip().lower()
        self.attachment_corpus_retrieval = mode if mode in ("auto", "always", "never") else "auto"
        # Benchmark conveniences that a locked-down deployment should turn off:
        # a caller-chosen route (filters.p30c_task) and caller-supplied evidence
        # (source_context).  Both stay on by default for compatibility.
        self.allow_route_hints = os.environ.get("MMR_ALLOW_ROUTE_HINTS", "1").strip().lower() not in ("0", "false", "no")
        self.allow_source_context = os.environ.get("MMR_ALLOW_SOURCE_CONTEXT", "1").strip().lower() not in ("0", "false", "no")
        # A reply that opens by saying the evidence does not answer the
        # question is reported as an abstention, not as an answer.
        self.honor_model_abstention = os.environ.get("MMR_HONOR_MODEL_ABSTENTION", "1").strip().lower() not in ("0", "false", "no")
        # Answer prompts.  A question about an attachment is put to the model
        # directly (MMR_ATTACHMENT_PROMPT=0 restores the evidence-block
        # wording).  MMR_CALCULATION_PROMPT chooses when the reasoner may hand
        # arithmetic to the calculator: ``auto`` (evidence supplied with the
        # request, or a question about a quantity over evidence with figures),
        # ``always`` or ``never``.
        self.attachment_prompt_enabled = os.environ.get("MMR_ATTACHMENT_PROMPT", "1").strip().lower() not in ("0", "false", "no")
        calculation_mode = os.environ.get("MMR_CALCULATION_PROMPT", "auto").strip().lower()
        self.calculation_prompt = calculation_mode if calculation_mode in ("auto", "always", "never") else "auto"
        # Reranking pages that come with their text: judge the images of the
        # ``leaders`` only (default), of ``all`` candidates, or of ``none``.
        image_mode = os.environ.get("MMR_RERANK_IMAGES", "leaders").strip().lower()
        self.rerank_images = image_mode if image_mode in ("leaders", "all", "none") else "leaders"
        self.rerank_image_leaders = max(1, int(os.environ.get("MMR_RERANK_IMAGE_LEADERS", "5")))
        # When the routing probe already reranked exactly the pool the request
        # retrieves, use its ranking instead of reranking it again.
        self.route_probe_reuse = os.environ.get("MMR_ROUTE_PROBE_REUSE", "0").strip().lower() in ("1", "true", "yes")
        # Questions in another language than the corpus are searched with a
        # translation (registry "query_language"; MMR_QUERY_LANGUAGE overrides
        # it for every corpus, "off" disables it).
        self.query_translator = QueryTranslator(lambda: self.gateway)
        # "shadow": report whether the answer's figures are in the evidence it
        # cites (telemetry.claim_check); the answer is never changed.  "off".
        self.claim_check = "shadow" if os.environ.get("MMR_CLAIM_CHECK", "off").strip().lower() == "shadow" else "off"
        # Name evidence E1, E2, … in reader prompts.  Off only to rerun an
        # experiment that was defined on prompts carrying canonical IDs.
        self.citation_labels = True
        # Longest spoken recording the audio model is asked about in one piece;
        # a longer one is transcribed and answered from the transcript.
        self.audio_direct_seconds = max(1.0, float(os.environ.get("MMR_AUDIO_DIRECT_SECONDS", "30")))

    def _init_caches(self) -> None:
        """Create the small in-process caches; requests run on worker threads."""
        self._cache_lock = threading.Lock()
        self._bm25_cache: Dict[str, Tuple[int, BM25Model]] = {}
        self._query_vector_cache: "OrderedDict[Tuple[str, str], array]" = OrderedDict()
        self._query_vector_cache_size = max(0, int(os.environ.get("MMR_QUERY_EMBED_CACHE_SIZE", "2048")))
        self._m15g6_optimization = os.environ.get("MMR_M15G6_OPTIMIZATION", "off").strip().lower()
        try:
            configured_rerank_cache_size = int(os.environ.get("MMR_M15G6_RERANK_CACHE_SIZE", "128"))
        except ValueError:
            configured_rerank_cache_size = 128
        self._rerank_result_cache_size = max(0, configured_rerank_cache_size) if self._m15g6_optimization == "rerank_cache" else 0
        self._rerank_result_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _load_bm25(self, path: Path) -> BM25Model:
        """Load a BM25 model once per file version instead of once per request."""
        key = str(path)
        mtime = path.stat().st_mtime_ns
        with self._cache_lock:
            cached = self._bm25_cache.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        model = BM25Model.load(path)
        with self._cache_lock:
            self._bm25_cache[key] = (mtime, model)
        return model

    def _embed_query(self, query: str, instruction: Optional[str] = None) -> List[float]:
        """Embed a text query once and reuse the vector for identical queries.

        One request used to embed the same text once per retrieval channel.
        Vectors are kept as float32 (what the index stores) and the same
        rounded values are returned on a hit and on a miss.
        """
        key = (instruction or "", query)
        if self._query_vector_cache_size:
            with self._cache_lock:
                cached = self._query_vector_cache.get(key)
                if cached is not None:
                    self._query_vector_cache.move_to_end(key)
                    return cached.tolist()
        if instruction:
            raw = self.gateway.embed_text([query], instruction=instruction).vectors[0]
        else:
            raw = self.gateway.embed_text([query]).vectors[0]
        packed = array("f", raw)
        if self._query_vector_cache_size:
            with self._cache_lock:
                self._query_vector_cache[key] = packed
                while len(self._query_vector_cache) > self._query_vector_cache_size:
                    self._query_vector_cache.popitem(last=False)
        return packed.tolist()

    def _load_certified_media_manifest(self):
        """Loads certified Media-EN-P22-R2 manifest for media candidate matching."""
        # P22 query annotations are evaluation-only and must not drive serving.
        self._media_manifest.clear()
        return
        manifest_path = ROOT / "reports" / "P22_R2_test_evidence" / "test_manifest.json"
        if manifest_path.exists():
            try:
                with open(manifest_path, "r") as f:
                    data = json.load(f)
                    for q in data.get("queries", []):
                        self._media_manifest[q["query_id"]] = q
                        self._media_manifest[q["query_text"].lower().strip()] = q
            except Exception as e:
                logger.warning("Could not load P22_R2 test_manifest: %s", e)

    def execute(self, query: str, *args: Any, **kwargs: Any) -> AgentResponse:
        """
        Main execution entrypoint for a search request.
        Governed by the 10-state request lifecycle.

        Attached media is loaded into a per-request holder; files written for
        uploads are removed when the request ends, whatever its outcome.
        """
        self._refresh_corpus_registry()
        from src.gateway.minicpm_budget import budget_scope
        execution = kwargs.pop('execution', None)
        with budget_scope(kwargs.get('request_id') or f'minicpm_{uuid.uuid4().hex[:12]}',
                          execution=execution, deadline_seconds=kwargs.get('custom_deadline_seconds') or self.default_deadline_seconds) as budget:
            with RequestMedia(self.media_settings) as media:
                active_media = _ACTIVE_REQUEST_MEDIA.set(media)
                try:
                    response = self._execute_request(media, query, *args, **kwargs)
                finally:
                    _ACTIVE_REQUEST_MEDIA.reset(active_media)
        # Early terminal paths (validation failure, retrieval-only response,
        # or insufficient evidence) return before the request-local ledger is
        # copied into telemetry. A completed controller response on those
        # paths has not entered the reader stage, so expose an explicit zero
        # dispatch ledger instead of letting the public API fall back to an
        # ambiguous legacy counter.
        response_metrics = response.metrics if isinstance(response.metrics, dict) else None
        if response_metrics is not None and not response_metrics.get("inference_dispatches"):
            zero_dispatch_ledger = {
                "schema": "omni-rag-dispatch-ledger-v1",
                "physical_dispatches": [],
                "physical_dispatch_count": 0,
                "completed_generation_count": 0,
                "unresolved_generation_count": 0,
                "terminal_status": None,
                "cancellation_source": None,
                "remote_cancellation": "not_attempted",
                "authorized_logical_steps": [],
                "authorized_step_count": 0,
            }
            response_metrics["inference_dispatches"] = zero_dispatch_ledger
            if isinstance(response.signals, dict):
                response.signals["inference_dispatches"] = zero_dispatch_ledger
        observation = budget.snapshot()
        response.metrics['minicpm_request_budget'] = observation
        response.signals['minicpm_request_budget'] = observation
        return response

    def _refresh_corpus_registry(self) -> None:
        """Pick up corpora added to config/corpus_registry.json while running.

        The file is looked at no more than every two seconds; a registry that
        fails to load leaves the previous one in service.
        """
        now = time.time()
        if now - getattr(self, "_registry_checked_at", 0.0) < 2.0:
            return
        self._registry_checked_at = now
        path = registry_file(ROOT)
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return
        known = getattr(self, "_registry_mtime", None)
        self._registry_mtime = mtime
        if known is None or mtime == known:
            return
        try:
            self.corpus_registry = CorpusRegistry.from_default(ROOT)
            logger.info("Corpus registry reloaded: %d corpora", len(self.corpus_registry.scopes()))
        except Exception as exc:
            logger.error("Corpus registry changed but could not be loaded; keeping the previous one: %s", exc)

    def _execute_request(
        self,
        media: RequestMedia,
        query: str,
        document_ids: Optional[List[str]] = None,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        source_context: Optional[Dict[str, Any]] = None,
        retrieval_only: bool = False,
        custom_deadline_seconds: Optional[float] = None,
        request_id: Optional[str] = None,
        reranker_bypass_mode: str = "off",
        enable_adaptive_k: Optional[bool] = None,
        enable_page_expansion: Optional[bool] = None,
        retrieval_k: Optional[int] = None,
        max_evidence_segments: Optional[int] = None,
        enable_adaptive_budget: Optional[bool] = None,
        enable_audio_adaptive_budget: Optional[bool] = None,
        evidence_selector: Optional[str] = None,
        mmr_lambda: Optional[float] = None,
        redundancy_threshold: Optional[float] = None,
        max_siblings_per_doc: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        enable_context_budget: Optional[bool] = None,
        context_budget_mode: Optional[str] = None,
        chartqa_structured_ocr_enabled: bool = False,
        evidence_replay_ids: Optional[List[str]] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        prefer_retrieved_audio_for_reader: bool = False,
    ) -> AgentResponse:
        t0_total = time.time()
        req_id = request_id or f"req_{int(time.time()*1000)}"
        deadline_sec = custom_deadline_seconds or self.default_deadline_seconds
        t_deadline = t0_total + deadline_sec
        dispatch_ledger = DispatchLedger(req_id, total_budget=self.max_model_calls, deadline_at=t_deadline)
        reader_execution: Dict[str, Any] = {}
        selected_corpus = self.corpus_registry.resolve(corpus_scope)
        # A text question, or for retrieval alone an attached recording, on an
        # audio corpus: searched by sound, whether or not an answer is generated.
        audio_corpus_search = bool(
            corpus_scope
            and selected_corpus.modality == "audio"
            and not (image or video)
            and (not audio or retrieval_only)
            and not source_context
            and not multi_modal_plan
        )
        audio_corpus_qa = audio_corpus_search and not audio and not retrieval_only
        if audio_corpus_qa:
            # An explicit audio corpus plus a text question means retrieve an
            # audio segment with the CLAP text tower and answer from that
            # selected segment through the existing MiniCPM audio route.
            prefer_retrieved_audio_for_reader = True
        if prefer_retrieved_audio_for_reader:
            if (
                (not audio and not audio_corpus_qa)
                or not corpus_scope
                or selected_corpus.modality != "audio"
                or retrieval_only
                or source_context
                or multi_modal_plan
            ):
                raise CorpusScopeError(
                    "retrieved-audio reader mode requires an explicit audio corpus scope and either a text question or an audio search attachment",
                    "AUDIO_RAG_SCOPE_INVALID",
                )
        caller_supplied_evidence = bool(source_context)
        normalized_plan, plan_error = self._normalize_multimodal_plan(multi_modal_plan, self.corpus_registry)
        replay_ids = [str(value).strip() for value in (evidence_replay_ids or []) if str(value).strip()]
        if replay_ids:
            if os.environ.get("MMR_EVIDENCE_REPLAY", "0").strip().lower() not in {"1", "true", "yes", "on"}:
                raise CorpusScopeError(
                    "evidence_replay_ids is available only on an explicitly isolated evaluation gateway",
                    "EVIDENCE_REPLAY_DISABLED",
                )
            if len(replay_ids) != len(set(replay_ids)):
                raise CorpusScopeError(
                    "evidence_replay_ids must not contain duplicates",
                    "EVIDENCE_REPLAY_DUPLICATE_ID",
                )
            if len(replay_ids) > int(max_evidence_segments or self.max_evidence_segments):
                raise CorpusScopeError(
                    "evidence_replay_ids exceeds the request evidence budget",
                    "EVIDENCE_REPLAY_OVER_BUDGET",
                )
            if not normalized_plan or normalized_plan.get("linkage_mode") != "cross_source":
                raise CorpusScopeError(
                    "evidence replay requires the isolated cross-source evaluation plan",
                    "EVIDENCE_REPLAY_SCOPE_INVALID",
                )
            telemetry_replay = {
                "requested_ids": list(replay_ids),
                "status": "PENDING",
            }
        else:
            telemetry_replay = {}

        # Load and check attached media before anything reads it.  A problem
        # is reported at the validation step below; from here on ``image``,
        # ``audio`` and ``video`` are local file paths (or None).
        media_error: Optional[AttachmentError] = None
        try:
            for media_kind, media_value in (("image", image), ("audio", audio), ("video", video)):
                media.add(media_kind, media_value)
        except AttachmentError as exc:
            media_error = exc
        image = media.local_path("image")
        audio = media.local_path("audio")
        video = media.local_path("video")
        use_context_budget = self.enable_context_budget if enable_context_budget is None else bool(enable_context_budget)
        effective_context_mode = str(context_budget_mode or ("text_only" if use_context_budget else "E0_CURRENT"))

        # P30O-A: only an explicit ChartQA evaluation request may activate
        # structured OCR. This cannot alter unrelated visual traffic because
        # both the flag and the benchmark gate are required.
        chartqa_eval_request = str((filters or {}).get("benchmark_dataset") or "").strip().lower() == "chartqa"
        chartqa_ocr_active = bool(chartqa_structured_ocr_enabled and chartqa_eval_request and image and not source_context)
        chartqa_ocr_status = "DISABLED"
        chartqa_ocr_ms = 0.0
        if chartqa_structured_ocr_enabled and not chartqa_eval_request:
            chartqa_ocr_status = "REJECTED_NON_CHARTQA_SCOPE"
        elif chartqa_ocr_active:
            ocr_started = time.time()
            source_context, chartqa_ocr_status = self._build_chartqa_structured_ocr_context(image)
            chartqa_ocr_ms = (time.time() - ocr_started) * 1000.0

        # Resolve P26 per-request treatment options
        use_adaptive_k = self.enable_adaptive_k if enable_adaptive_k is None else enable_adaptive_k
        use_page_expansion = self.enable_page_expansion if enable_page_expansion is None else enable_page_expansion
        req_retrieval_k = self.max_retrieval_candidates if retrieval_k is None else retrieval_k
        req_evidence_segments = self.max_evidence_segments if max_evidence_segments is None else max_evidence_segments

        # Resolve P26-R evidence selection options
        use_adaptive_budget = self.enable_adaptive_budget if enable_adaptive_budget is None else enable_adaptive_budget
        use_audio_adaptive_budget = bool(enable_audio_adaptive_budget)
        eff_evidence_selector = self.evidence_selector if evidence_selector is None else evidence_selector
        eff_mmr_lambda = self.mmr_lambda if mmr_lambda is None else mmr_lambda
        eff_redundancy_thresh = self.redundancy_threshold if redundancy_threshold is None else redundancy_threshold
        eff_max_siblings = self.max_siblings_per_doc if max_siblings_per_doc is None else max_siblings_per_doc

        timings = StageTimings(ocr_ms=chartqa_ocr_ms)
        telemetry = RequestTelemetry(
            request_id=req_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            route_selected="UNSET",
            routing_reason="INITIAL",
            input_modality="TEXT",
            query_length=len(query),
            retrieval_channels=[],
            corpus_scope=selected_corpus.scope_id,
            corpus_collection=selected_corpus.collection_name,
            corpus_selection="default_omitted" if corpus_scope is None else "explicit_request",
            corpus_dense_vector=selected_corpus.dense_vector_name,
            corpus_bm25_enabled=bool(selected_corpus.sparse_vector_name) and selected_corpus.sparse_weight > 0,
            context_budget_mode=effective_context_mode,
        )
        if normalized_plan:
            telemetry.multimodal_plan = dict(normalized_plan)
            telemetry.multimodal_required_modalities = list(normalized_plan["requested_modalities"])
        telemetry.chartqa_structured_ocr_enabled = chartqa_ocr_active
        telemetry.chartqa_structured_ocr_status = chartqa_ocr_status
        telemetry.evidence_replay = telemetry_replay

        def record_state(state: RequestLifecycleState, details: Optional[Dict[str, Any]] = None):
            telemetry.lifecycle_states.append({
                "state": state.value,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_ms": round((time.time() - t0_total) * 1000, 2),
                "details": details or {},
            })

        def remaining_budget() -> float:
            return max(0.0, t_deadline - time.time())

        def check_deadline():
            if time.time() > t_deadline:
                telemetry.primary_failure_reason = PrimaryFailureReason.DEADLINE_EXCEEDED.value
                record_state(RequestLifecycleState.TIMED_OUT, {"reason": "Global request deadline exceeded"})
                raise TimeoutError(f"Request {req_id} exceeded deadline of {deadline_sec:.1f}s")

        def record_reader_delivery(record: Dict[str, Any]) -> None:
            if telemetry.reader_delivery:
                return
            telemetry.reader_delivery = record
            if record.get("handed_to_vision_reader"):
                telemetry.fallbacks.append("IMAGE_EVIDENCE_HANDED_TO_VISION_READER")
            if record.get("withheld"):
                telemetry.fallbacks.append("EVIDENCE_WITHHELD_FROM_READER")

        def sync_dispatch_telemetry() -> None:
            noted = reader_execution.pop("reader_delivery", None)  # not part of the dispatch observation
            if noted:
                record_reader_delivery(noted)
            telemetry.inference_dispatches = dispatch_ledger.snapshot()
            telemetry.reader_physical_dispatch_count = int(
                telemetry.inference_dispatches.get("physical_dispatch_count", 0) or 0
            )
            apply_failure_observation(telemetry, reader_execution)

        # ---------------------------------------------------------------------
        # 1. State: RECEIVED
        # ---------------------------------------------------------------------
        record_state(RequestLifecycleState.RECEIVED, {"query": query})

        # ---------------------------------------------------------------------
        # 2. State: VALIDATED & L0 Hard Policy Rules
        # ---------------------------------------------------------------------
        t_val = time.time()
        q_clean = query.strip()
        if not q_clean:
            telemetry.primary_failure_reason = PrimaryFailureReason.INVALID_REQUEST.value
            record_state(RequestLifecycleState.FAILED, {"reason": "Query is empty"})
            return self._build_abstention_response(
                req_id, query, "Query must contain at least one non-whitespace character.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.INVALID_REQUEST,
                telemetry, timings, t0_total
            )

        # Validate media properties
        if media_error is not None:
            telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_MEDIA.value
            record_state(RequestLifecycleState.FAILED, {"reason": media_error.message, "media_error_code": media_error.code})
            return self._build_abstention_response(
                req_id, query, media_error.message,
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.UNSUPPORTED_MEDIA,
                telemetry, timings, t0_total
            )
        if caller_supplied_evidence and not getattr(self, "allow_source_context", True):
            telemetry.primary_failure_reason = PrimaryFailureReason.INVALID_REQUEST.value
            record_state(RequestLifecycleState.FAILED, {"reason": "source_context is switched off"})
            return self._build_abstention_response(
                req_id, query, "This server does not accept evidence supplied in the request (source_context).",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.INVALID_REQUEST,
                telemetry, timings, t0_total
            )
        has_image = bool(image)
        has_audio = bool(audio)
        has_video = bool(video)

        # The length limit holds however the recording will be used (as
        # evidence, as a search cue, or beside supplied context).
        if has_audio or has_video:
            too_long = self._attachment_too_long(media)
            if too_long is not None:
                telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_MEDIA.value
                record_state(RequestLifecycleState.FAILED, {"reason": too_long.message, "media_error_code": too_long.code})
                return self._build_abstention_response(
                    req_id, query, too_long.message,
                    StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.UNSUPPORTED_MEDIA,
                    telemetry, timings, t0_total
                )

        # Set input modality
        if has_video:
            telemetry.input_modality = "VIDEO"
        elif has_audio and has_image:
            telemetry.input_modality = "AUDIO_VISUAL"
        elif has_audio:
            telemetry.input_modality = "AUDIO"
        elif has_image:
            telemetry.input_modality = "IMAGE"
        else:
            telemetry.input_modality = "TEXT"

        timings.preprocess_ms = (time.time() - t_val) * 1000.0
        record_state(RequestLifecycleState.VALIDATED, {"input_modality": telemetry.input_modality})
        check_deadline()

        # ---------------------------------------------------------------------
        # 3. State: ROUTED (Deterministic Policy + Ambiguity Resolution)
        # ---------------------------------------------------------------------
        t_route = time.time()
        # Attached media is evidence in its own right: the answer is produced
        # from the attachment (and its transcript), not from whatever a corpus
        # search for the question text happens to return.  What is attached
        # then also decides the route, so the keyword router is not consulted
        # (a benchmark route hint, or an image and audio together, still is).
        # A recording sent to search an audio corpus is a query, not evidence.
        attachment_mode = (
            bool(media.items) and self.attachment_evidence_enabled and not retrieval_only and not source_context
            and not prefer_retrieved_audio_for_reader
        )
        # A collection of recordings cannot be searched with a picture or a video.
        # Answering refuses that further on; a retrieval-only request would
        # instead fall through to the shared default collections.
        if (retrieval_only and corpus_scope is not None and not multi_modal_plan
                and selected_corpus.modality == "audio" and (has_image or has_video)):
            raise CorpusScopeError(
                self._unsearchable_corpus(selected_corpus, corpus_scope), "ATTACHMENT_CORPUS_UNSUPPORTED"
            )
        task_hint = self._task_hint(filters)
        route_by_attachment = attachment_mode and not task_hint and (has_video or not (has_image and has_audio))
        text_only = not (has_image or has_audio or has_video)
        scope_decides = corpus_scope is not None and selected_corpus.modality in (
            "text", "visual_document_page", "image", "audio", "video"
        )
        route_probe: Dict[str, Any] = {}  # this request's routing probe, if one runs
        # A text question is searched in the corpus's language; routing and
        # the answer use the question as asked.
        search_query = q_clean
        if text_only and not source_context and not attachment_mode:
            t_tr = time.time()
            search_query, telemetry.query_translation = self.query_translator.search_text(
                q_clean, self._query_language(selected_corpus)
            )
            timings.query_translation_ms = (time.time() - t_tr) * 1000.0
        if plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        elif prefer_retrieved_audio_for_reader or audio_corpus_search:
            route, route_reason, activated_channels = ProductionRoute.MINICPM_AUDIO, "AUTHORIZED_AUDIO_SCOPE", ["audio_dense"]
        elif route_by_attachment:
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "PENDING_ATTACHMENT_ROUTE", []
        elif text_only and not task_hint and (source_context or scope_decides):
            # What the request names (supplied evidence, a corpus of one kind)
            # fixes the route below; asking the router first only costs time,
            # and its model tier waits behind every audio request.
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "AUTHORIZED_DOCUMENT_SCOPE", ["text_dense", "bm25"]
        elif text_only and not task_hint and self._default_corpus_answers(
            search_query, corpus_scope, document_ids, filters, selected_corpus, remaining_budget(), keep=route_probe,
            routing_query=q_clean,
        ):
            # Keyword cues pointed at media (or were ambiguous), but the
            # document corpus holds evidence for the question.
            route, route_reason, activated_channels = ProductionRoute.QWEN_TEXT, "DEFAULT_CORPUS_RELEVANT", ["text_dense", "bm25"]
        else:
            route, route_reason, activated_channels = self._determine_route(
                q_clean, has_image, has_audio, has_video, filters, document_ids, remaining_budget()
            )
        # An explicitly selected text corpus is authoritative for text-only
        # requests.  This prevents the dynamic multimodal router from
        # selecting an incompatible route after corpus authorization.
        if plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            # The explicit plan is authoritative for this request only.  It
            # does not alter the legacy keyword router or any default scope.
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        elif selected_corpus.modality == "text" and not (has_image or has_audio or has_video):
            route = ProductionRoute.QWEN_TEXT
            route_reason = "AUTHORIZED_TEXT_CORPUS_SCOPE"
            activated_channels = ["text_dense", "bm25"]
        # Evidence supplied with the request is text.  Whatever words the
        # question contains ("say", "picture", "sound"), it is answered from
        # that text by the text reasoner.
        if source_context and not normalized_plan and not task_hint and not (has_image or has_audio or has_video):
            route = ProductionRoute.QWEN_TEXT
            route_reason = "REQUEST_SOURCE_CONTEXT"
            activated_channels = ["source_context"]
        # An explicitly authorized visual-document corpus is itself a
        # modality declaration.  This scope-local override lets blind
        # DocVQA questions (which often contain no visual keyword) use the
        # normal Qwen multimodal evidence path without changing default E0
        # routing or hardcoding benchmark question IDs.
        if (
            not normalized_plan
            and corpus_scope is not None
            and selected_corpus.modality == "visual_document_page"
            and not has_audio
            and not has_video
            and not retrieval_only
        ):
            route = ProductionRoute.QWEN_IMAGE
            route_reason = "AUTHORIZED_VISUAL_DOCUMENT_SCOPE"
            activated_channels = ["visual_dense", "text_dense"]
        # An explicitly selected image or video corpus declares its modality.
        # Serve it from that corpus alone, whatever keywords the query holds;
        # otherwise the text and audio channels mix in unrelated collections.
        if not normalized_plan and corpus_scope is not None and not has_audio:
            scoped_target = {
                "image": (ProductionRoute.QWEN_IMAGE, "AUTHORIZED_IMAGE_SCOPE"),
                "video": (ProductionRoute.MINICPM_AV, "AUTHORIZED_VIDEO_SCOPE"),
            }.get(selected_corpus.modality)
            if scoped_target and (route, activated_channels) != (scoped_target[0], ["visual_dense"]):
                route, route_reason = scoped_target
                activated_channels = ["visual_dense"]

        attachment_only = False
        transcription_request = False
        corpus_searched = False
        if attachment_mode:
            if has_audio or has_video:
                transcription_request = wants_transcription(q_clean)
            names_corpus = corpus_scope is not None or bool(document_ids)
            searches = self.attachment_corpus_retrieval == "always" or (
                self.attachment_corpus_retrieval == "auto" and names_corpus
            )
            corpus_channels: List[str] = []
            if searches:
                corpus_channels = [c for c in activated_channels if c != "asr"]
                # An explicitly selected text corpus is complementary context
                # for an attached image/audio/video. Search that authorized
                # scope; never substitute the unrelated shared p28f_text pool.
                if corpus_scope is not None and selected_corpus.modality == "text":
                    corpus_channels = ["scoped_text"]
            corpus_searched = any(c not in ("attachment", "asr") for c in corpus_channels)
            # Decided here, so that a refused request costs no model call.
            if names_corpus and not corpus_searched and route != ProductionRoute.ABSTAIN and not normalized_plan:
                if self.attachment_corpus_retrieval == "never" or transcription_request:
                    telemetry.warnings.append(
                        f"Corpus '{selected_corpus.scope_id}' was not searched: the request was answered from the attachment only."
                    )
                else:
                    raise CorpusScopeError(
                        self._unsearchable_corpus(selected_corpus, corpus_scope), "ATTACHMENT_CORPUS_UNSUPPORTED"
                    )
            speech_chunks: List[Any] = []
            if has_audio or has_video:
                try:
                    speech_chunks = self._inspect_attached_recording(media, transcription_request, query=q_clean)
                except Exception as exc:
                    sync_dispatch_telemetry()
                    telemetry.fallbacks.append('MINICPM_STAGE_PLAN_FAILED:' + str(getattr(exc, 'code', type(exc).__name__)))
                    record_state(RequestLifecycleState.FAILED, {'reason': 'Required MiniCPM stage plan could not complete', 'code': getattr(exc, 'code', type(exc).__name__)})
                    return self._build_abstention_response(
                        req_id, query, 'The required audio/video inference stages could not complete within the authorized allocation or deadline.',
                        StopReason.TOOL_FAILURE, AgentOutcome.FAILED, PrimaryFailureReason.ASR_FAILED,
                        telemetry, timings, t0_total,
                    )
            if transcription_request:
                route = ProductionRoute.ASR_QWEN
                route_reason = "ATTACHED_VIDEO_TRANSCRIPTION" if has_video else "ATTACHED_AUDIO_TRANSCRIPTION"
            elif route_by_attachment:
                route, route_reason = self._route_for_attachments(q_clean, media, route, route_reason)
            request_channels = ["attachment"] + (["asr"] if speech_chunks else [])
            if searches:
                activated_channels = list(dict.fromkeys(request_channels + corpus_channels))
            else:
                activated_channels = request_channels
                attachment_only = True
                telemetry.corpus_selection = "request_attachment_only"
                telemetry.corpus_collection = ""
        if normalized_plan and (has_image or has_audio or has_video or source_context):
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, "M15B_PLAN_REQUIRES_TEXT_QUERY_ONLY", []
        elif plan_error:
            route, route_reason, activated_channels = ProductionRoute.ABSTAIN, plan_error, []
        elif normalized_plan:
            route, route_reason, activated_channels = self._multimodal_route(normalized_plan)
        # A corpus built with transcripts is also searched by what was said,
        # except where an attached recording is itself the search query.
        if (
            not normalized_plan
            and corpus_scope is not None
            and selected_corpus.modality in ("audio", "video")
            and selected_corpus.transcript_vector_name
            and any(channel in ("audio_dense", "visual_dense") for channel in activated_channels)
            and not (selected_corpus.modality == "audio" and has_audio)
        ):
            activated_channels = activated_channels + ["transcript"]
        if (
            corpus_scope is not None
            and selected_corpus.untranscribed_files
            and any(channel in ("audio_dense", "visual_dense") for channel in activated_channels)
        ):
            names = ", ".join(selected_corpus.untranscribed_files[:5])
            telemetry.warnings.append(
                f"Speech in {names} was not fully transcribed, so parts of it can only be found by sound or picture."
            )
        timings.routing_ms = (time.time() - t_route) * 1000.0

        telemetry.route_selected = route.value
        telemetry.routing_reason = route_reason
        if prefer_retrieved_audio_for_reader and (
            route != ProductionRoute.MINICPM_AUDIO or "audio_dense" not in activated_channels
        ):
            raise CorpusScopeError(
                "retrieved-audio reader mode requires the native audio retrieval route",
                "AUDIO_RAG_ROUTE_INVALID",
            )
        scoped_text_attachment = (
            attachment_mode
            and not attachment_only
            and corpus_scope is not None
            and selected_corpus.modality == "text"
            and "scoped_text" in activated_channels
        )
        if (
            corpus_scope is not None
            and selected_corpus.modality == "text"
            and route != ProductionRoute.QWEN_TEXT
            and not normalized_plan
            and not scoped_text_attachment
            and not (attachment_mode and attachment_only)
        ):
            raise CorpusScopeError(
                f"Corpus scope '{selected_corpus.scope_id}' is text-only and cannot serve route '{route.value}'",
                "CORPUS_MODALITY_MISMATCH",
            )
        if route == ProductionRoute.ASR_QWEN and audio and not attachment_mode:
            activated_channels = list(dict.fromkeys([*activated_channels, "asr"]))
        telemetry.retrieval_channels = activated_channels
        record_state(RequestLifecycleState.ROUTED, {
            "route": route.value,
            "reason": route_reason,
            "channels": activated_channels
        })
        check_deadline()

        # Handle Immediate Safe Abstention (e.g. native acoustic requested but MiniCPM is offline)
        if route == ProductionRoute.ABSTAIN:
            telemetry.primary_failure_reason = PrimaryFailureReason.SAFE_ABSTENTION.value
            if route_reason == "M15B_UNSUPPORTED_READER_MODALITY_COMBINATION":
                telemetry.fallbacks.append("UNSUPPORTED_MODALITY_COMBINATION")
            record_state(RequestLifecycleState.ABSTAINED, {"reason": route_reason})
            return self._build_abstention_response(
                req_id, query, route_reason,
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.SAFE_ABSTENTION, telemetry, timings, t0_total
            )

        # ---------------------------------------------------------------------
        # 4. State: RETRIEVING (Selected Channel Retrieval)
        # ---------------------------------------------------------------------
        t_ret = time.time()
        record_state(RequestLifecycleState.RETRIEVING, {"channels": activated_channels})

        initial_k = self.adaptive_k_base if use_adaptive_k else req_retrieval_k
        telemetry.initial_K = initial_k
        telemetry.final_K = initial_k

        m27_text_recovery_active = bool(
            text_evidence_recovery_enabled()
            and route == ProductionRoute.QWEN_TEXT
            and selected_corpus.modality == "text"
            and not normalized_plan
            and not replay_ids
            and not use_adaptive_k
            and not use_page_expansion
        )

        candidates, retrieval_info = self._retrieve_candidates(
            search_query, route, activated_channels, document_ids, filters, remaining_budget(),
            image=image, audio=audio, video=video,
            retrieval_k=initial_k,
            corpus_scope=corpus_scope,
            source_context=source_context,
            media=media if attachment_mode else None,
            multi_modal_plan=normalized_plan,
            m27_full_fusion_pool=m27_text_recovery_active,
            exclude_request_media_candidates=prefer_retrieved_audio_for_reader,
        )
        t_ret_end = time.time()
        timings.retrieval_total_ms = (t_ret_end - t_ret) * 1000.0
        timings.retrieval_text_ms = retrieval_info.get("text_ms", 0.0)
        timings.retrieval_visual_ms = retrieval_info.get("visual_ms", 0.0)
        timings.retrieval_audio_ms = retrieval_info.get("audio_ms", 0.0)
        timings.asr_ms = retrieval_info.get("asr_ms", 0.0)
        telemetry.fallbacks.extend(retrieval_info.get("fallbacks", []))
        if any(c.get("channel") == "local_degraded" for c in candidates):
            telemetry.fallbacks.append("DOCUMENT_LOCAL_FALLBACK")
        timings.fusion_ms = retrieval_info.get("fusion_ms", 0.0)
        telemetry.retrieval_trace = dict(retrieval_info.get("retrieval_trace") or {})

        # Adaptive-K evaluation for document route
        if use_adaptive_k and route == ProductionRoute.QWEN_TEXT and candidates:
            trig_bool, trig_reason = self._evaluate_adaptive_k_trigger(candidates, search_query, remaining_budget())
            if trig_bool:
                t_esc = time.time()
                escalated_cands = self._retrieve_document_candidates(
                    search_query, document_ids, filters, top_k=self.adaptive_k_target,
                    corpus_scope=corpus_scope,
                )
                timings.second_stage_retrieval_ms = (time.time() - t_esc) * 1000.0
                telemetry.second_stage_retrieval_latency_ms = timings.second_stage_retrieval_ms
                telemetry.adaptive_k_triggered = True
                telemetry.adaptive_k_reason = trig_reason
                telemetry.final_K = self.adaptive_k_target
                candidates = escalated_cands
            else:
                telemetry.adaptive_k_triggered = False
                telemetry.adaptive_k_reason = trig_reason

        # Multi-page candidate expansion for document route
        # A linked multi-modal plan draws on several scopes, so there is no one
        # corpus whose neighbouring pages could be added.
        if use_page_expansion and route == ProductionRoute.QWEN_TEXT and candidates and not normalized_plan:
            t_exp = time.time()
            candidates, exp_meta = self._expand_document_page_neighbors(
                candidates, remaining_budget(), max_anchors=5,
                corpus_scope=corpus_scope, document_ids=document_ids, filters=filters,
            )
            timings.expansion_ms = (time.time() - t_exp) * 1000.0
            telemetry.expansion_latency_ms = timings.expansion_ms
            telemetry.anchor_pages = exp_meta.get("anchor_pages", [])
            telemetry.expanded_pages = exp_meta.get("expanded_pages", [])
            telemetry.expanded_candidate_count = exp_meta.get("expanded_candidate_count", 0)
            if exp_meta.get("status") == "EXPANSION_SKIPPED_DEADLINE":
                telemetry.fallbacks.append("EXPANSION_SKIPPED_DEADLINE")
            elif exp_meta.get("status") == "PAGE_EXPANSION_FAILED":
                telemetry.fallbacks.append("PAGE_EXPANSION_FAILED")

        # One media policy for everything that will be ranked or read, however
        # it was obtained.  What has neither approved media nor text left is not
        # evidence and is withheld.
        candidates = [self._authorize_candidate_media(c) for c in candidates]
        # When the answer must come from the selected recording, a refused one
        # keeps its rank so that the request abstains instead of moving on to
        # the next recording.
        usable = [c for c in candidates if not self._has_no_evidence_left(c)]
        if len(usable) != len(candidates) and not prefer_retrieved_audio_for_reader:
            telemetry.fallbacks.append("UNAVAILABLE_MEDIA_EVIDENCE_WITHHELD")
            candidates = usable

        telemetry.candidate_count_before_fusion = retrieval_info.get("raw_count", len(candidates))
        telemetry.candidate_count_after_fusion = len(candidates)
        if normalized_plan:
            telemetry.multimodal_channel_stats = dict(retrieval_info.get("multimodal_channel_stats") or {})
            telemetry.multimodal_linked_source_id = retrieval_info.get("multimodal_linked_source_id")
            telemetry.multimodal_required_modalities = list(normalized_plan["requested_modalities"])
            telemetry.multimodal_delivered_modalities = list(retrieval_info.get("multimodal_covered_modalities") or [])
            if normalized_plan.get("require_all_modalities", True) and retrieval_info.get("multimodal_missing_modalities"):
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                record_state(RequestLifecycleState.ABSTAINED, {
                    "reason": "linked evidence does not cover every requested modality",
                    "missing_modalities": retrieval_info["multimodal_missing_modalities"],
                })
                return self._build_abstention_response(
                    req_id, query,
                    "The requested modalities are not covered by one authorized linked evidence source.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.PARTIAL_RETRIEVAL_EVIDENCE,
                )
        telemetry.first_stage_score_summary = self._first_stage_score_summary(candidates)
        # Use one score per candidate for the headline margin. Some adapters
        # expose both an adapter-native and controller channel name for the
        # same hit; counting both would manufacture a zero margin.
        aggregate_scores = []
        for candidate in candidates:
            values = []
            for value in (candidate.get("first_stage_scores") or {}).values():
                try:
                    values.append(float(value))
                except (TypeError, ValueError):
                    continue
            if values:
                aggregate_scores.append(max(values))
        if aggregate_scores:
            telemetry.first_stage_top1_score = max(aggregate_scores)
            if len(aggregate_scores) > 1:
                telemetry.first_stage_top2_score = sorted(aggregate_scores, reverse=True)[1]
                telemetry.first_stage_top1_top2_margin = round(
                    telemetry.first_stage_top1_score - telemetry.first_stage_top2_score, 8
                )
        check_deadline()

        if not candidates:
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_EMPTY.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Zero retrieval candidates found"})
            return self._build_abstention_response(
                req_id, query, "No relevant documents or media segments found in corpus.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_EMPTY, telemetry, timings, t0_total
            )

        # A request for the transcript itself is answered with the recognised
        # words, in order and unedited; a language model would only paraphrase.
        if attachment_mode and transcription_request:
            return self._build_transcript_response(
                req_id, query, route, route_reason, media, telemetry, timings, t0_total, record_state
            )

        # ---------------------------------------------------------------------
        # 5. State: RERANKING (Cross-Encoder Scoring :8002)
        # ---------------------------------------------------------------------
        t_rerank = time.time()
        record_state(RequestLifecycleState.RERANKING)
        rerank_cache_observation: Dict[str, Any] = {}
        if m27_text_recovery_active:
            # Preserve the historical reranker request size. The selector-only
            # overflow remains in the same preselection pool and is never
            # submitted as an additional reranker request.
            rerank_pool_limit = min(max(1, int(req_retrieval_k)), self.max_reranked_candidates)
        else:
            rerank_pool_limit = 30 if (use_page_expansion or use_adaptive_k or req_retrieval_k > 20) else self.max_reranked_candidates
        telemetry.reranker_candidate_count = min(len(candidates), rerank_pool_limit)
        rerank_cache_context = {
            "corpus_scope": selected_corpus.scope_id,
            "collection": selected_corpus.collection_name,
            "source_revision": getattr(selected_corpus, "dense_revision", ""),
            "authorization_filters": filters or {},
            "rerank_config": {
                "image_mode": getattr(self, "rerank_images", "leaders"),
                "image_leaders": int(getattr(self, "rerank_image_leaders", 5)),
                "min_text_chars": int(self._RERANK_MIN_TEXT_CHARS),
                "limit": int(rerank_pool_limit),
                "bypass": reranker_bypass_mode,
            },
        }
        attachment_items = sum(1 for c in candidates if (c.get("metadata") or {}).get("attachment")) if attachment_mode else 0
        if len(candidates) <= 1 or (attachment_only and len(candidates) <= req_evidence_segments + attachment_items):
            # Every candidate will be delivered, so there is nothing to choose between.
            reranked_candidates = [dict(c) for c in candidates]
            for position, candidate in enumerate(reranked_candidates, start=1):
                candidate["rerank_rank"] = position
                candidate["rerank_status"] = "NOT_NEEDED"
            rerank_degraded, rerank_status = False, "NOT_NEEDED"
            telemetry.reranker_candidate_count = 0
        else:
            reused = None
            if route_probe:
                telemetry.route_probe = "COMPUTED"
                if getattr(self, "route_probe_reuse", False):
                    reused = self._reuse_route_probe(route_probe, candidates, rerank_pool_limit, reranker_bypass_mode)
            if reused is not None:
                reranked_candidates, rerank_degraded, rerank_status = reused, False, route_probe["status"]
                telemetry.route_probe = "REUSED"
            else:
                reranked_candidates, rerank_degraded, rerank_status = self._rerank_candidates(
                    search_query, candidates, reranker_bypass_mode, remaining_budget(), max_candidates=rerank_pool_limit,
                    cache_observation=rerank_cache_observation, cache_context=rerank_cache_context,
                )
        if attachment_items:
            # The attachment itself stays first, whatever the reranker made of it.
            reranked_candidates.sort(key=lambda c: 0 if (c.get("metadata") or {}).get("attachment") else 1)
        timings.reranking_ms = (time.time() - t_rerank) * 1000.0
        telemetry.candidate_count_after_reranking = len(reranked_candidates)
        telemetry.rerank_cache_status = str(rerank_cache_observation.get("status") or "DISABLED")
        telemetry.rerank_cache_key_sha256 = rerank_cache_observation.get("key_sha256")
        if rerank_degraded:
            telemetry.fallbacks.append("RERANKER_FALLBACK_TO_RRF")
        telemetry.rerank_status = rerank_status
        if telemetry.retrieval_trace:
            trace = telemetry.retrieval_trace
            trace["reranker"] = {
                "status": rerank_status,
                "input_candidate_ids": [canonical_candidate_id(c) for c in candidates[:rerank_pool_limit]],
                "input_count": min(len(candidates), rerank_pool_limit),
                "truncated_before_reranker_ids": [
                    canonical_candidate_id(c) for c in candidates[rerank_pool_limit:]
                ],
                "output_candidate_ids": [canonical_candidate_id(c) for c in reranked_candidates],
                "output_ranks": {
                    canonical_candidate_id(c): int(c.get("rerank_rank") or index)
                    for index, c in enumerate(reranked_candidates, start=1)
                },
                "output_scores": {
                    canonical_candidate_id(c): {
                        "rerank_score": round(float(c.get("rerank_score", 0.0)), 8),
                        "rerank_text_score": (
                            round(float(c["rerank_text_score"]), 8)
                            if c.get("rerank_text_score") is not None else None
                        ),
                    }
                    for c in reranked_candidates
                },
            }
        check_deadline()

        if normalized_plan:
            reranked_candidates = prioritize_required_modalities(
                reranked_candidates,
                normalized_plan["requested_modalities"],
                normalized_plan["max_candidates"],
            )

        selection_candidates = (
            build_text_selection_pool(reranked_candidates, candidates)
            if m27_text_recovery_active
            else reranked_candidates
        )

        if replay_ids:
            available_ids = {canonical_candidate_id(candidate) for candidate in reranked_candidates}
            missing_ids = [candidate_id for candidate_id in replay_ids if candidate_id not in available_ids]
            if missing_ids:
                telemetry.evidence_replay = {
                    **telemetry_replay,
                    "status": "REJECTED_MISSING_CANDIDATE",
                    "missing_ids": missing_ids,
                }
                raise CorpusScopeError(
                    f"evidence replay candidate(s) are absent from this arm's authorized reranked pool: {missing_ids}",
                    "EVIDENCE_REPLAY_CANDIDATE_MISSING",
                )
            telemetry.evidence_replay = {
                **telemetry_replay,
                "status": "APPLIED",
                "available_candidate_count": len(available_ids),
            }

        # A question the searched corpus has nothing for is declined here
        # rather than answered from whatever items scored highest.
        floor = self._relevance_floor(selected_corpus, route, corpus_scope, attachment_mode, source_context, retrieval_only)
        if floor is not None and rerank_status in ("APPLIED", "APPLIED_PARTIAL"):
            # The image pass rescales the leaders' scores; either judgement counts.
            best = max(
                (max(float(c.get("rerank_score") or 0.0), float(c.get("rerank_text_score") or 0.0)) for c in reranked_candidates),
                default=0.0,
            )
            telemetry.best_relevance = round(best, 4)
            if best < floor:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                telemetry.citation_verifier_status = "NOT_RELEVANT_TO_CORPUS"
                record_state(RequestLifecycleState.ABSTAINED, {"reason": "No relevant evidence", "best_relevance": best, "floor": floor})
                return self._build_abstention_response(
                    req_id, query,
                    f"Nothing in the searched collection ({selected_corpus.scope_id}) is relevant to this question.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.NO_RETRIEVAL_EVIDENCE,
                )

        # ---------------------------------------------------------------------
        # 6. State: ASSEMBLING_EVIDENCE (Bounded Diversity Packaging)
        # ---------------------------------------------------------------------
        t_ev = time.time()
        record_state(RequestLifecycleState.ASSEMBLING_EVIDENCE)

        # Determine effective evidence budget
        if use_audio_adaptive_budget and route == ProductionRoute.MINICPM_AUDIO:
            computed_budget, budget_reason = evaluate_audio_evidence_budget(
                reranked_candidates,
                default_budget=req_evidence_segments,
                expanded_budget=min(10, self.max_evidence_segments * 2),
            )
            target_evidence_budget = computed_budget
            telemetry.adaptive_budget_triggered = computed_budget > req_evidence_segments
            telemetry.adaptive_budget_reason = budget_reason
        elif use_adaptive_budget and route == ProductionRoute.QWEN_TEXT:
            computed_budget, budget_reason = evaluate_adaptive_evidence_budget(search_query, reranked_candidates)
            target_evidence_budget = computed_budget
            telemetry.adaptive_budget_triggered = (computed_budget > 5)
            telemetry.adaptive_budget_reason = budget_reason
        else:
            target_evidence_budget = req_evidence_segments
            telemetry.adaptive_budget_triggered = False
            telemetry.adaptive_budget_reason = "DISABLED"

        target_evidence_budget += attachment_items
        source_aware_selector_active = bool(
            _m16p_source_aware_selector_flag()
            and normalized_plan
            and route == ProductionRoute.QWEN_IMAGE
        )
        cross_source_selector_active = bool(
            _m16t_cross_source_selector_flag()
            and normalized_plan
            and route == ProductionRoute.QWEN_IMAGE
        )
        m27_text_selector_active = bool(m27_text_recovery_active and len(selection_candidates) > len(reranked_candidates))
        if source_aware_selector_active:
            # The intervention is intentionally request-process scoped and
            # cannot activate on ordinary traffic or on replay-fixed IDs.
            eff_evidence_selector = "source_aware"
        elif cross_source_selector_active:
            # M16-T is isolated and default-off; it only changes selection
            # after the existing fused/reranked pool has been produced.
            eff_evidence_selector = "cross_source"
        elif m27_text_selector_active:
            # M27 keeps the original retrieval channels and reranker request,
            # then exposes the bounded fusion overflow to the existing
            # deterministic source-relationship selector.
            eff_evidence_selector = "m27_cross_source_text"
        telemetry.evidence_selector = eff_evidence_selector
        telemetry.evidence_budget_requested = req_evidence_segments
        telemetry.evidence_budget_used = target_evidence_budget

        selection_diagnostics: Dict[str, Any] = {}
        if "transcript" in activated_channels and not replay_ids:
            if selected_corpus.modality == "audio":
                selection_candidates = self._add_spoken_window(selection_candidates, selected_corpus)
            selection_candidates = arrange_spoken(selection_candidates, target_evidence_budget)
        elif not normalized_plan and not replay_ids and any(c.get("mixed_corpus") for c in selection_candidates):
            selection_candidates = arrange_pictured(selection_candidates, target_evidence_budget)
        evidence_items, citations = self._assemble_evidence(
            selection_candidates,
            route,
            max_segments=(normalized_plan["reader_evidence_budget"] if normalized_plan else target_evidence_budget),
            query=search_query,
            evidence_selector=eff_evidence_selector,
            mmr_lambda=eff_mmr_lambda,
            redundancy_threshold=eff_redundancy_thresh,
            max_siblings_per_doc=eff_max_siblings,
            fixed_candidate_ids=replay_ids or None,
            required_modalities=(normalized_plan or {}).get("requested_modalities") if normalized_plan else None,
            native_image_limit=(
                _m16o_native_image_cap(self.max_image_pages)
                if os.environ.get("MMR_M16O_NATIVE_EVIDENCE_PACKAGING", "0").strip().lower()
                in {"1", "true", "yes", "on"}
                else 1
            ),
            selection_diagnostics=selection_diagnostics,
        )
        timings.evidence_assembly_ms = (time.time() - t_ev) * 1000.0
        timings.selection_latency_ms = timings.evidence_assembly_ms
        telemetry.selection_latency_ms = timings.evidence_assembly_ms
        telemetry.evidence_budget_used = len(evidence_items)
        if selection_diagnostics:
            telemetry.evidence_selection_diagnostics = dict(selection_diagnostics)
        telemetry.evidence_candidate_ids = [str(e.candidate_id) for e in evidence_items]
        media_status_counts: Dict[str, Dict[str, int]] = {}
        for item in evidence_items:
            observed = (item.metadata or {}).get("media_integrity") or {}
            for modality_name in ("image", "audio", "video", "frames"):
                state = observed.get(modality_name) or {}
                authorization = str(state.get("authorization", "NOT_DECLARED"))
                availability = str(state.get("availability", "NOT_PRESENT"))
                if authorization == "DENIED" or availability == "MISSING":
                    reason = str(state.get("reason_code") or (
                        "MEDIA_OUTSIDE_ALLOWED_ROOTS" if authorization == "DENIED" else "MEDIA_FILE_MISSING"
                    ))
                    media_status_counts.setdefault(modality_name, {}).setdefault(reason, 0)
                    media_status_counts[modality_name][reason] += 1
        telemetry.media_integrity = {
            "schema": "omni-media-integrity-summary-v1",
            "selected_evidence_count": len(evidence_items),
            "selected_media_failures": media_status_counts,
            "reader_boundary": {"status": "NOT_DISPATCHED", "provider_consumption": "UNOBSERVABLE"},
        }
        if telemetry.retrieval_trace:
            selected_ids = [str(e.candidate_id) for e in evidence_items]
            selected_set = set(selected_ids)
            reason_by_id = {
                str(item.get("candidate_id")): str(item.get("reason") or "selected")
                for item in selection_diagnostics.get("selected", [])
                if item.get("candidate_id")
            }
            excluded_reason_by_id = {
                str(item.get("candidate_id")): str(item.get("reason") or "excluded")
                for item in selection_diagnostics.get("excluded", [])
                if item.get("candidate_id")
            }
            removed = []
            for candidate in selection_candidates:
                cid = canonical_candidate_id(candidate)
                if cid in selected_set:
                    continue
                removed.append({
                    "candidate_id": cid,
                    "reason": excluded_reason_by_id.get(cid, "evidence_budget_or_selector"),
                })
            telemetry.retrieval_trace["evidence_selection"] = {
                "selector": eff_evidence_selector,
                "budget": int(target_evidence_budget),
                "selected_ids": selected_ids,
                "delivered_ids": selected_ids,
                "selected_reasons": reason_by_id,
                "removed": removed,
                "capacity_refusals": list(selection_diagnostics.get("capacity_refusals") or []),
            }
        if normalized_plan:
            delivered = set()
            for item in evidence_items:
                delivered.update(candidate_modalities({
                    "candidate_id": item.candidate_id,
                    "source_id": item.source_id,
                    "modality": item.modality,
                    "content": item.text,
                    "metadata": item.metadata,
                    "channel": (item.metadata or {}).get("m15b_channel"),
                }))
            telemetry.multimodal_delivered_modalities = sorted(delivered)
            missing_delivered = sorted(set(normalized_plan["requested_modalities"]) - delivered)
            if normalized_plan.get("require_all_modalities", True) and missing_delivered:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                record_state(RequestLifecycleState.ABSTAINED, {
                    "reason": "evidence selection did not preserve requested modalities",
                    "missing_modalities": missing_delivered,
                })
                return self._build_abstention_response(
                    req_id, query,
                    "The selected evidence did not preserve every requested modality.",
                    StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                    failure_type=FailureType.PARTIAL_RETRIEVAL_EVIDENCE,
                )
        telemetry.final_evidence_pages = [
            e.page_number for e in evidence_items if e.page_number is not None
        ]
        telemetry.distinct_selected_pages = len(set(e.page_number for e in evidence_items if e.page_number is not None))
        telemetry.distinct_selected_documents = len(set(str(e.source_id) for e in evidence_items if e.source_id))
        telemetry.expanded_neighbors_selected = sum(1 for e in evidence_items if e.metadata.get("expanded"))
        telemetry.mean_selected_pairwise_similarity = round(_calc_evidence_redundancy(evidence_items), 4)
        check_deadline()

        if prefer_retrieved_audio_for_reader:
            # In audio-RAG mode the attachment is a retrieval cue, never QA
            # evidence.  Only a selected corpus recording that survived the
            # existing media-root gate may be sent to MiniCPM.
            selected_audio_paths = [
                str(item.metadata.get("audio_path"))
                for item in evidence_items
                if str(item.modality).upper() == "AUDIO"
                and item.metadata.get("audio_path")
                and Path(str(item.metadata["audio_path"])).is_file()
                and self._media_in_roots(str(item.metadata["audio_path"]))
            ]
            if not selected_audio_paths:
                telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
                telemetry.citation_verifier_status = "NOT_DISPATCHED_NO_AUTHORIZED_RETRIEVED_AUDIO"
                record_state(RequestLifecycleState.ABSTAINED, {"reason": "No selected authorized corpus audio"})
                return self._build_abstention_response(
                    req_id,
                    query,
                    "No selected, authorized corpus recording was available to the audio reader.",
                    StopReason.ABSTENTION_REQUESTED,
                    AgentOutcome.ABSTAINED_NO_EVIDENCE,
                    PrimaryFailureReason.RETRIEVAL_INSUFFICIENT,
                    telemetry,
                    timings,
                    t0_total,
                )

        # If retrieval_only is set, bypass generation
        if retrieval_only:
            telemetry.rerank_status = rerank_status
            telemetry.citation_verifier_status = "NOT_APPLICABLE_RETRIEVAL_ONLY"
            telemetry.stage_ledger = self._build_stage_ledger(
                evidence_items,
                reranked_candidates,
                {c.candidate_id or c.evidence_id for c in citations},
                citation_valid=True,
            )
            record_state(RequestLifecycleState.COMPLETED, {"mode": "retrieval_only"})
            timings.request_total_ms = (time.time() - t0_total) * 1000.0
            return self._build_retrieval_only_response(
                req_id, query, evidence_items, citations, telemetry, timings, t0_total
            )

        # ---------------------------------------------------------------------
        # 7. State: GENERATING (Dispatched Reasoner :8003 vs :8004)
        # ---------------------------------------------------------------------
        t_gen = time.time()
        record_state(RequestLifecycleState.GENERATING, {"route": route.value})

        temporary_files: List[str] = []  # video excerpts, removed once the reader has answered
        try:
            answer_text, reasoner_meta = self._generate_answer(
                q_clean, route, evidence_items, remaining_budget(),
                input_image=image, input_audio=audio, input_video=video,
                prefer_retrieved_audio_for_reader=prefer_retrieved_audio_for_reader,
                context_budget_mode=effective_context_mode if use_context_budget else "E0_CURRENT",
                dispatch_ledger=dispatch_ledger,
                execution_observation=reader_execution,
                temporary_files=temporary_files,
            )
        except DispatchFenceError as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append(f"INFERENCE_DISPATCH_FENCED:{exc.code}")
            record_state(RequestLifecycleState.FAILED, {"reason": "Inference dispatch policy blocked an additional model call", "dispatch_code": exc.code})
            logger.warning("Inference dispatch fenced for request %s: %s", req_id, exc)
            # The refused call may be the second try of a reply that ran out of tokens.  Say so: nothing is wrong
            # with the model, and the incomplete reply is not released.
            cut = bool(reader_execution.get("completion_length_exhausted"))
            if cut:
                telemetry.fallbacks.append("REPLY_CUT_AT_OUTPUT_LIMIT")
            return self._build_abstention_response(
                req_id, query,
                "The reader's reply reached its length limit and the request allows no further model call, "
                "so no answer is released."
                if cut else "The request reached its authorized inference budget before a supported answer was produced.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )
        except (MiniCPMOTimeoutError, TimeoutError) as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_TIMEOUT.value
            telemetry.fallbacks.append("REASONER_TIMEOUT")
            record_state(RequestLifecycleState.TIMED_OUT, {"reason": "Reasoner timed out"})
            logger.warning("Reasoner timeout for request %s: %s", req_id, exc)
            return self._build_abstention_response(
                req_id, query, "The selected reasoner timed out before producing a grounded answer.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_TIMEOUT, telemetry, timings, t0_total,
            )
        except (MiniCPMOError, ModelUnavailableError, ConnectionError) as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append("REASONER_UNAVAILABLE")
            record_state(RequestLifecycleState.FAILED, {"reason": "Reasoner request failed"})
            logger.warning("Reasoner failure for request %s: %s", req_id, exc)
            return self._build_abstention_response(
                req_id, query, "The selected reasoner was unavailable or returned an invalid response.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )
        except Exception as exc:
            sync_dispatch_telemetry()
            timings.generation_ms = (time.time() - t_gen) * 1000.0
            telemetry.timings = timings
            telemetry.primary_failure_reason = PrimaryFailureReason.INTERNAL_ERROR.value
            telemetry.fallbacks.append("REASONER_INTERNAL_ERROR")
            record_state(RequestLifecycleState.FAILED, {"reason": "Unexpected reasoner error"})
            logger.exception("Unexpected reasoner failure for request %s", req_id)
            return self._build_abstention_response(
                req_id, query, "The reasoner failed before producing a grounded answer.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.INTERNAL_ERROR, telemetry, timings, t0_total,
            )
        finally:
            self._remove_excerpts(temporary_files)
        timings.generation_ms = (time.time() - t_gen) * 1000.0
        sync_dispatch_telemetry()

        # Only evidence the reader was given can support or be cited.
        delivery_record = dict(reasoner_meta.get("reader_delivery") or {})
        withheld = {row["candidate_id"]: row["reason"] for row in delivery_record.get("withheld", [])}
        if delivery_record:
            record_reader_delivery(delivery_record)
            for item in evidence_items:
                if item.candidate_id in withheld:
                    item.metadata["reader_delivery"] = {"status": "WITHHELD", "reason": withheld[item.candidate_id]}
        unsent: Dict[str, List[str]] = {}
        causes: Dict[str, str] = {}
        for row in delivery_record.get("partial", []):
            unsent.setdefault(row["candidate_id"], []).append(row["reason"])
            causes.setdefault(row["candidate_id"], row["cause"])
        shortened = {row["candidate_id"]: row for row in delivery_record.get("truncated", [])}
        for item in evidence_items:
            note: Dict[str, Any] = {}
            if item.candidate_id in unsent:
                note.update(not_sent=unsent[item.candidate_id], cause=causes[item.candidate_id])
            if item.candidate_id in shortened:
                row = shortened[item.candidate_id]
                note["text_truncated"] = True
                note.update({k: row[k] for k in ("source_text_chars", "delivered_text_chars") if k in row})
            if note:
                item.metadata["reader_delivery"] = {"status": "PARTIAL", **note}
        video_items = (reasoner_meta.get("delivered_video") or {}).get("items") or []
        if video_items:
            # The retrieved segments give way to the intervals the reader was shown.
            replaced = set(reasoner_meta["delivered_video"]["replaced"])
            at = next((i for i, e in enumerate(evidence_items) if e.candidate_id in replaced), len(evidence_items))
            evidence_items = [e for e in evidence_items if e.candidate_id not in replaced]
            evidence_items[at:at] = video_items
            template = next((c for c in citations if str(c.candidate_id or c.evidence_id) in replaced), None)
            citations = [c for c in citations if str(c.candidate_id or c.evidence_id) not in replaced]
            if template is not None:
                citations += [dataclass_replace(
                    template, citation_id=item.candidate_id, evidence_id=item.evidence_id,
                    candidate_id=item.candidate_id, citation_token=item.citation_token,
                    start_timestamp=item.start_timestamp, end_timestamp=item.end_timestamp,
                ) for item in video_items]
            telemetry.evidence_candidate_ids = [str(e.candidate_id) for e in evidence_items]
        delivered_items = [e for e in evidence_items if e.candidate_id not in withheld]
        citations = [c for c in citations if str(c.candidate_id or c.evidence_id) not in withheld]
        if (
            attachment_mode and (corpus_scope is not None or document_ids) and corpus_searched
            and all(str(e.source_id) == "request_attachment" for e in delivered_items)
        ):
            telemetry.warnings.append(
                f"Nothing from corpus '{selected_corpus.scope_id}' was given to the reader; only the attachment was."
            )
        never_dispatched = answer_text == "INSUFFICIENT_EVIDENCE" and reasoner_meta.get("dispatch_count") == 0
        if reasoner_meta.get("no_readable_evidence") or never_dispatched:
            telemetry.temporal_video_handoff = dict(reasoner_meta.get("temporal_video_handoff") or {})
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "No selected evidence could be given to the reader"})
            telemetry.speech_evidence = dict(reasoner_meta.get("speech_evidence") or {})
            return self._build_abstention_response(
                req_id, query,
                "No speech was detected in the recording, so what is said in it cannot be reported."
                if telemetry.speech_evidence.get("status") == NO_SPEECH
                else "The selected evidence could not be presented to the reader.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
            )

        if reasoner_meta.get("reader_reply_empty"):
            # A reader that returned nothing failed; that is not a statement about the evidence.
            telemetry.primary_failure_reason = PrimaryFailureReason.MODEL_ERROR.value
            telemetry.fallbacks.append("REASONER_EMPTY_REPLY")
            record_state(RequestLifecycleState.FAILED, {"reason": "Reasoner returned an empty reply"})
            return self._build_abstention_response(
                req_id, query, "The selected reasoner returned an empty response.",
                StopReason.TOOL_FAILURE, AgentOutcome.FAILED,
                PrimaryFailureReason.MODEL_ERROR, telemetry, timings, t0_total,
            )

        telemetry.reasoner_model = reasoner_meta.get("model", "unknown")
        telemetry.reasoner_gpu = reasoner_meta.get("gpu", "unknown")
        telemetry.reader_input_fingerprint = reasoner_meta.get("reader_input_fingerprint")
        telemetry.reader_input_fingerprint_status = str(reasoner_meta.get("reader_input_fingerprint_status", "UNAVAILABLE"))
        telemetry.reader_input_fingerprint_dispatch_count = int(reasoner_meta.get("reader_input_fingerprint_dispatch_count", 0) or 0)
        telemetry.reader_dispatches = list(reasoner_meta.get("reader_dispatches") or [])
        telemetry.temporal_video_handoff = dict(reasoner_meta.get("temporal_video_handoff") or {})
        telemetry.joint_av_delivery = dict(reasoner_meta.get("joint_av_delivery") or {})
        telemetry.media_delivery = dict(reasoner_meta.get("media_delivery") or {})
        telemetry.speech_evidence = dict(reasoner_meta.get("speech_evidence") or {})
        telemetry.reader_provider_call_count = sum(
            int(item.get("provider_call_count", 0) or 0)
            for item in telemetry.reader_dispatches
        )
        if not reader_execution.get('dispatches'):
            telemetry.tokens.input_tokens = reasoner_meta.get("input_tokens", 0)
            telemetry.tokens.output_tokens = reasoner_meta.get("output_tokens", 0)
            telemetry.tokens.total_tokens = telemetry.tokens.input_tokens + telemetry.tokens.output_tokens
            if telemetry.reader_physical_dispatch_count:
                telemetry.tokens.usage_status = 'ESTIMATED' if reasoner_meta.get('tokens_estimated') else 'AVAILABLE'
        telemetry.tokens.evidence_tokens = reasoner_meta.get("evidence_tokens", 0)
        telemetry.tokens.estimated = bool(reasoner_meta.get("tokens_estimated", False))
        telemetry.gpu_seconds = reasoner_meta.get("gpu_seconds", round(timings.generation_ms / 1000.0, 3))
        telemetry.vram_process_mb = reasoner_meta.get("vram_mb", 0)
        telemetry.answer_prompt = str(reasoner_meta.get("answer_prompt") or "")
        telemetry.typed_contract = dict(reasoner_meta.get("typed_contract") or {})
        telemetry.answer_canonicalization = dict(reasoner_meta.get("answer_canonicalization") or {})
        telemetry.native_evidence_packaging = dict(reasoner_meta.get("native_evidence_packaging") or {})
        telemetry.evidence_pack_observation = dict(reasoner_meta.get("evidence_pack_observation") or {})
        serialized_image_parts = reasoner_meta.get("reader_native_image_parts_serialized")
        if reasoner_meta.get("native_route_text_only"):
            telemetry.fallbacks.append("NATIVE_ROUTE_TEXT_ONLY_FALLBACK")
            reader_boundary_status = "TEXT_ONLY"
        elif serialized_image_parts is None:
            reader_boundary_status = "PROVIDER_SERIALIZATION_UNOBSERVED"
        elif int(serialized_image_parts) == int(reasoner_meta.get("images_count", 0) or 0):
            reader_boundary_status = "NATIVE_MEDIA_SERIALIZED" if int(serialized_image_parts) else "TEXT_ONLY"
        else:
            reader_boundary_status = "PARTIAL_NATIVE_MEDIA_SERIALIZATION"
        telemetry.media_integrity["reader_boundary"] = {
            "status": reader_boundary_status,
            "application_image_parts": int(reasoner_meta.get("images_count", 0) or 0),
            "provider_bound_image_parts": serialized_image_parts,
            "candidate_ids": list(reasoner_meta.get("context_image_candidate_ids", []) or []),
            "provider_consumption": "UNOBSERVABLE",
        }
        typed_release_answer = reasoner_meta.get("_canonical_answer_for_release")
        telemetry.calculations = [
            {"expression": item["expression"], "value": item["value"]} for item in reasoner_meta.get("calculations") or []
        ]
        if reasoner_meta.get("calculation_failures"):
            # The expression could not be computed and stands in the answer as written.
            telemetry.fallbacks.append("CALCULATION_NOT_COMPUTED")
        if reasoner_meta.get("answer_reasked"):
            telemetry.fallbacks.append("ANSWER_REASKED_PLAIN")
        reply_incomplete = bool(reasoner_meta.get("reply_incomplete"))
        if reply_incomplete:
            telemetry.fallbacks.append("REPLY_CUT_AT_OUTPUT_LIMIT")
        if reasoner_meta.get("context_overflow_retries"):
            telemetry.fallbacks.append("EVIDENCE_SHORTENED_TO_FIT_CONTEXT")

        # Media telemetry
        attached_recording = media.cache.get("transcript") or {}
        telemetry.media.audio_seconds = float(attached_recording.get("duration") or reasoner_meta.get("audio_seconds", 0.0) or 0.0)
        telemetry.media.video_seconds = float(media.cache.get("video_seconds") or reasoner_meta.get("video_seconds", 0.0) or 0.0)
        telemetry.media.video_frames = reasoner_meta.get("video_frames", 0)
        telemetry.media.images_count = int(
            reasoner_meta.get("images_count", reasoner_meta.get("context_images_delivered", 0)) or 0
        )
        telemetry.context_budget_status = reasoner_meta.get("context_budget_status", telemetry.context_budget_status)
        telemetry.context_model_limit = int(reasoner_meta.get("context_model_limit", telemetry.context_model_limit) or telemetry.context_model_limit)
        telemetry.context_generation_reservation = int(reasoner_meta.get("context_generation_reservation", telemetry.context_generation_reservation) or telemetry.context_generation_reservation)
        telemetry.context_estimated_input_tokens = int(reasoner_meta.get("context_estimated_input_tokens", 0) or 0)
        telemetry.context_estimated_total_tokens = int(reasoner_meta.get("context_estimated_total_tokens", 0) or 0)
        telemetry.context_images_constructed = int(reasoner_meta.get("context_images_constructed", 0) or 0)
        telemetry.context_images_delivered = int(reasoner_meta.get("context_images_delivered", 0) or 0)
        telemetry.context_images_rejected = int(reasoner_meta.get("context_images_rejected", 0) or 0)
        telemetry.context_image_candidate_ids = list(reasoner_meta.get("context_image_candidate_ids", []) or [])
        telemetry.context_truncated_candidate_ids = list(reasoner_meta.get("context_truncated_candidate_ids", []) or [])
        telemetry.context_omitted_candidate_ids = list(reasoner_meta.get("context_omitted_candidate_ids", []) or [])
        if telemetry.reader_physical_dispatch_count and not telemetry.media_delivery:
            # Text and image routes: what the application put into the request, not what the model used.  Kept on
            # the evidence, which only an answer releases, so that an abstention names no item.
            images = {str(i) for i in telemetry.context_image_candidate_ids}
            omitted = {str(i) for i in telemetry.context_omitted_candidate_ids}
            for item in delivered_items:
                if str(item.candidate_id) not in omitted:
                    forms = [form for form, sent in (("NATIVE_IMAGE", str(item.candidate_id) in images),
                                                     ("TEXT", bool(str(item.text or "").strip()))) if sent]
                    if forms:
                        item.metadata["delivered_as"] = "+".join(forms)
        if normalized_plan:
            telemetry.modality_delivery = _modality_delivery(normalized_plan["requested_modalities"], delivered_items)
            if telemetry.modality_delivery["missing"]:
                telemetry.fallbacks.append(
                    "MODALITY_NOT_DELIVERED:" + ",".join(telemetry.modality_delivery["missing"])
                )
        check_deadline()

        # ---------------------------------------------------------------------
        # 8. State: VERIFYING (Grounding & Citation Checking)
        # ---------------------------------------------------------------------
        t_ver = time.time()
        record_state(RequestLifecycleState.VERIFYING)
        is_supported, verified_citations, ver_reason, answer_text = self._verify_answer(
            answer_text, citations, delivered_items
        )
        timings.verification_ms = (time.time() - t_ver) * 1000.0
        telemetry.citation_verifier_status = ver_reason
        cited_candidate_ids = {c.candidate_id or c.evidence_id for c in verified_citations}
        if is_supported and getattr(self, "claim_check", "off") == "shadow":
            # Reported only: are the answer's figures in the evidence it cites?
            telemetry.claim_check = check_numbers(
                answer_text,
                [e.text or "" for e in delivered_items if e.candidate_id in cited_candidate_ids],
                computed=[float(c["value"]) for c in telemetry.calculations if c.get("value") is not None],
                question=q_clean,
            )
        telemetry.stage_ledger = self._build_stage_ledger(
            evidence_items, reranked_candidates, cited_candidate_ids,
            citation_valid=is_supported,
        )
        check_deadline()

        # ---------------------------------------------------------------------
        # 9. State: COMPLETED or ABSTAINED
        # ---------------------------------------------------------------------
        timings.request_total_ms = (time.time() - t0_total) * 1000.0
        telemetry.timings = timings

        declined = self.honor_model_abstention and declines_to_answer(answer_text, q_clean)
        if declined:
            # The reasoner looked at the evidence and reported that it does not
            # answer the question.  Pass its explanation on as an abstention.
            telemetry.primary_failure_reason = PrimaryFailureReason.RETRIEVAL_INSUFFICIENT.value
            telemetry.citation_verifier_status = f"{ver_reason}_MODEL_DECLINED"
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Reasoner reported insufficient evidence"})
            return self._build_abstention_response(
                req_id, query, strip_citations(answer_text) or "The evidence does not answer the question.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.RETRIEVAL_INSUFFICIENT, telemetry, timings, t0_total,
                failure_type=FailureType.EVIDENCE_PRESENT_BUT_NOT_ENTAILING_REQUIREMENT,
            )
        if not is_supported:
            # Kept in the server log only: an answer that cites nothing must not reach the client.
            logger.info("Request %s: answer withheld (%s): %r", req_id, ver_reason, answer_text[:500])
            telemetry.primary_failure_reason = PrimaryFailureReason.UNSUPPORTED_ANSWER.value
            record_state(RequestLifecycleState.ABSTAINED, {"reason": "Answer unsupported by evidence"})
            return self._build_abstention_response(
                req_id, query,
                "The reader's reply reached its length limit before it was complete, so no answer is released."
                if reply_incomplete else "The retrieved evidence was insufficient to verify an exact answer.",
                StopReason.ABSTENTION_REQUESTED, AgentOutcome.ABSTAINED_NO_EVIDENCE,
                PrimaryFailureReason.UNSUPPORTED_ANSWER, telemetry, timings, t0_total
            )

        record_state(RequestLifecycleState.COMPLETED)
        telemetry.final_status = "ok"
        public_answer = release_public_answer(answer_text, telemetry.typed_contract, typed_release_answer)
        if public_answer != answer_text and telemetry.typed_contract.get("enabled") is True:
            telemetry.answer_release = {
                "mode": "TYPED_CANONICAL_VALUE",
                "citations_separate": True,
                "changed": public_answer != answer_text,
            }

        # Build Public Trace Step
        trace_step = AgentTraceStep(
            step=1,
            action=f"ROUTE_{route.value}",
            reason_code=route_reason,
            latency_ms=timings.request_total_ms,
            candidates_returned=len(candidates),
            new_evidence_count=len(evidence_items),
            degraded=rerank_degraded,
        )
        trace = AgentTrace(
            agent_run_id=req_id,
            original_query=query,
            steps=[trace_step],
            stop_reason=StopReason.EVIDENCE_SUFFICIENT.value,
            total_latency_ms=timings.request_total_ms,
        )

        return AgentResponse(
            agent_run_id=req_id,
            query=query,
            status=AnswerStatus.ANSWERED,
            answer=public_answer,
            citations=verified_citations,
            evidence=evidence_items,
            stop_reason=StopReason.EVIDENCE_SUFFICIENT,
            trace=trace,
            metrics=telemetry.to_dict(),
            outcome=AgentOutcome.ANSWERED_SUPPORTED,
            controller_sufficient=True,
            failure_type=FailureType.NONE,
            signals=telemetry.to_dict(),
        )

    _blocked_media: set = set()

    # =========================================================================
    # Cross-Encoder Reranking (:8002) (Section 10 & 13)
    # =========================================================================

    # Text shorter than this does not stand in for a page image when reranking.
    _RERANK_MIN_TEXT_CHARS = 200


# Global singleton instance
_controller_instance: Optional[ProductionMultimodalController] = None

def get_production_controller() -> ProductionMultimodalController:
    global _controller_instance
    if _controller_instance is None:
        _controller_instance = ProductionMultimodalController()
    return _controller_instance

def set_production_controller(controller: ProductionMultimodalController):
    global _controller_instance
    _controller_instance = controller
