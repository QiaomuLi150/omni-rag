"""Route selection: which reader and channels a request uses, and when to answer without retrieval.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    Any,
    AttachmentError,
    CorpusRegistry,
    Dict,
    L0Class,
    L0DeterministicRouter,
    List,
    MEDIA_TOO_LONG,
    Optional,
    PLAN_CHANNELS,
    PLAN_MODALITIES,
    ProductionRoute,
    RequestMedia,
    Sequence,
    Tuple,
    _is_own_corpus,
    answer_prompts,
    canonical_candidate_id,
    json,
    logger,
    math,
    media_duration_seconds,
    os,
    re,
    speech_dominates,
    time,
    urllib,
)


class RoutingMixin:
    """Route selection: which reader and channels a request uses, and when to answer without retrieval."""

    def _task_hint(self, filters: Optional[Dict[str, Any]]) -> str:
        """The caller's route hint, or an empty string when hints are switched off."""
        if not getattr(self, "allow_route_hints", True):
            return ""
        return str((filters or {}).get("p30c_task") or "").strip().lower()

    @staticmethod
    def _normalize_multimodal_plan(
        plan: Optional[Dict[str, Any]], registry: Optional[CorpusRegistry] = None
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Validate the controller-facing form of the M15-B opt-in plan.

        API requests are already Pydantic-validated, but the controller is
        also used directly by deterministic tests and internal callers.  The
        second validation layer keeps those callers on the same fail-closed
        contract and prevents arbitrary collection names from becoming a
        serving-side query surface.
        """
        if plan is None:
            return None, None
        if hasattr(plan, "model_dump"):
            plan = plan.model_dump(exclude_none=True)
        if not isinstance(plan, dict):
            return None, "M15B_INVALID_PLAN"
        if not bool(plan.get("enabled", True)):
            return None, None

        requested = [str(x).lower() for x in (plan.get("requested_modalities") or [])]
        channels = [str(x).lower() for x in (plan.get("retrieval_channels") or [])]
        if len(requested) < 2 or len(requested) > 4 or len(set(requested)) != len(requested):
            return None, "M15B_INVALID_REQUIRED_MODALITIES"
        if not set(requested) <= PLAN_MODALITIES or not channels or not set(channels) <= PLAN_CHANNELS:
            return None, "M15B_INVALID_CHANNELS_OR_MODALITIES"
        if len(set(channels)) != len(channels):
            return None, "M15B_DUPLICATE_CHANNELS"
        try:
            per_channel_k = max(1, min(20, int(plan.get("per_channel_k", 5))))
            max_candidates = max(2, min(40, int(plan.get("max_candidates", 12))))
            reader_budget = max(2, min(10, int(plan.get("reader_evidence_budget", 5))))
        except (TypeError, ValueError):
            return None, "M15B_INVALID_BUDGET"
        if reader_budget > max_candidates:
            return None, "M15B_READER_BUDGET_EXCEEDS_CANDIDATE_BUDGET"
        linkage_mode = str(plan.get("linkage_mode", "linked_source")).lower()
        if linkage_mode not in {"linked_source", "cross_source"}:
            return None, "M15B_INVALID_LINKAGE_MODE"
        if linkage_mode == "cross_source" and os.environ.get("MMR_M16J_EVAL", "0").strip().lower() not in {"1", "true", "yes"}:
            return None, "M16J_CROSS_SOURCE_EVAL_ONLY"

        scopes = dict(plan.get("scopes") or {})
        allowed_scopes = {
            "text": {"nfcorpus_dev_p30c", "fiqa_dev", "scifact_dev"},
            "visual": {"vidore_dev", "docvqa_cert", "coco_dev"},
            "video": {"msrvtt_dev"},
            # This is an internal channel path, not a request-selectable API
            # corpus.  It remains non-selectable in corpus_registry.json.
            "audio": {"p29a_native_audio"},
        }
        # M16-J uses a copied registry and isolated Qdrant collections.  These
        # scope names are admitted only when the evaluation process explicitly
        # opts in; production traffic cannot discover or activate them.
        if os.environ.get("MMR_M16J_EVAL", "0").strip().lower() in {"1", "true", "yes"}:
            for channel, env_name in (("text", "MMR_M16J_TEXT_SCOPE"), ("visual", "MMR_M16J_VISUAL_SCOPE")):
                evaluation_scope = os.environ.get(env_name, "").strip()
                if evaluation_scope:
                    allowed_scopes[channel].add(evaluation_scope)
        own_corpora = False
        for channel, scope in scopes.items():
            if channel not in PLAN_CHANNELS or channel not in channels:
                return None, "M15B_SCOPE_CHANNEL_MISMATCH"
            if scope not in allowed_scopes[channel]:
                if not _is_own_corpus(registry, scope, channel):
                    return None, "M15B_UNAUTHORIZED_SCOPE"
                own_corpora = True
        # A channel without a scope searches a shared collection, which has no
        # place among the operator's own corpora.
        if own_corpora and set(scopes) != set(channels):
            return None, "M15B_OWN_CORPUS_PLAN_NEEDS_EVERY_SCOPE"

        source_filters = dict(plan.get("source_filters") or {})
        forbidden = {"gold", "ground_truth", "relevant_corpus_ids", "qrels", "answer", "answer_aliases"}
        serialized = json.dumps(source_filters, ensure_ascii=False, sort_keys=True, default=str).lower()
        if any(token in serialized for token in forbidden):
            return None, "M15B_EVALUATION_DATA_IN_REQUEST"

        normalized = {
            "enabled": True,
            "requested_modalities": requested,
            "retrieval_channels": channels,
            "scopes": scopes,
            "source_filters": source_filters,
            "per_channel_k": per_channel_k,
            "max_candidates": max_candidates,
            "reader_evidence_budget": reader_budget,
            "require_all_modalities": bool(plan.get("require_all_modalities", True)),
            "linkage_mode": linkage_mode,
            "rerank": bool(plan.get("rerank", True)),
        }
        return normalized, None

    @staticmethod
    def _multimodal_route(plan: Dict[str, Any]) -> Tuple[ProductionRoute, str, List[str]]:
        modalities = frozenset(plan.get("requested_modalities") or ())
        supported = {
            frozenset(("text", "visual")): (ProductionRoute.QWEN_IMAGE, "M15B_EXPLICIT_TEXT_VISUAL_PLAN"),
            frozenset(("text", "video")): (ProductionRoute.MINICPM_AV, "M15B_EXPLICIT_TEXT_VIDEO_PLAN"),
            frozenset(("text", "audio")): (ProductionRoute.MINICPM_AUDIO, "M15B_EXPLICIT_TEXT_AUDIO_PLAN"),
        }
        selected = supported.get(modalities)
        if selected is None:
            return ProductionRoute.ABSTAIN, "M15B_UNSUPPORTED_READER_MODALITY_COMBINATION", []
        return selected[0], selected[1], list(plan.get("retrieval_channels") or [])

    # =========================================================================
    # Routing Logic (Section 5 & 6)
    # =========================================================================

    def _determine_route(
        self,
        query: str,
        has_image: bool,
        has_audio: bool,
        has_video: bool,
        filters: Optional[Dict[str, Any]],
        document_ids: Optional[List[str]],
        deadline_sec: float,
    ) -> Tuple[ProductionRoute, str, List[str]]:
        """
        Determines execution route and activated retrieval channels using the
        promoted HierarchicalRouter (R4: L0 deterministic safe fast-path with L2 MiniCPM-o fallback),
        preserving full backward compatibility.
        """
        # Public task hints are used only for benchmark requests whose query
        # text is intentionally ambiguous. They carry no gold IDs, labels, or
        # ranking information and are ignored for ordinary requests.
        task_hint = self._task_hint(filters)
        hinted_routes = {
            "text_retrieval": (ProductionRoute.QWEN_TEXT, "P30C_TEXT_RETRIEVAL_HINT", ["text_dense", "bm25"]),
            "financial_table_qa": (ProductionRoute.QWEN_TEXT, "P30C_FINANCIAL_TABLE_QA_HINT", ["text_dense", "bm25"]),
            "table_qa": (ProductionRoute.QWEN_TEXT, "P30C_TABLE_QA_HINT", ["text_dense", "bm25"]),
            "visual_document_retrieval": (ProductionRoute.QWEN_IMAGE, "P30C_VISUAL_DOCUMENT_RETRIEVAL_HINT", ["visual_dense", "text_dense"]),
            "visual_document_qa": (ProductionRoute.QWEN_IMAGE, "P30C_VISUAL_DOCUMENT_QA_HINT", ["visual_dense", "text_dense"]),
            "chart_qa": (ProductionRoute.QWEN_IMAGE, "P30C_CHART_QA_HINT", ["visual_dense", "text_dense"]),
            "audio_qa": (ProductionRoute.MINICPM_AUDIO, "P30C_AUDIO_QA_HINT", ["audio_dense"]),
            "speech_asr": (ProductionRoute.ASR_QWEN, "P30C_PUBLIC_SPEECH_ASR_HINT", ["asr"]),
            "image_retrieval": (ProductionRoute.QWEN_IMAGE, "P30C_PUBLIC_IMAGE_RETRIEVAL_HINT", ["visual_dense"]),
            "native_audio_retrieval": (ProductionRoute.MINICPM_AUDIO, "P30C_PUBLIC_NATIVE_AUDIO_HINT", ["audio_dense"]),
            "video_retrieval": (ProductionRoute.MINICPM_AV, "P30C_PUBLIC_VIDEO_RETRIEVAL_HINT", ["visual_dense"]),
            "temporal_localization": (ProductionRoute.MINICPM_AV, "P30C_PUBLIC_TEMPORAL_HINT", ["visual_dense"]),
        }
        if task_hint in hinted_routes:
            return hinted_routes[task_hint]
        if getattr(self, "hierarchical_router", None) is not None:
            dec = self.hierarchical_router.route_request(
                query=query,
                has_image=has_image,
                has_audio=has_audio,
                has_video=has_video,
                document_ids=document_ids,
                filters=filters,
                remaining_deadline_sec=deadline_sec,
            )
            try:
                route_enum = ProductionRoute(dec.route.value)
            except (ValueError, KeyError):
                route_enum = ProductionRoute.QWEN_TEXT
            return route_enum, dec.reason, dec.retrieval_channels

        q_lower = query.lower()

        # Acoustic keyword patterns
        acoustic_keywords = [
            "applause", "cheering", "clapping", "alarm", "siren", "bell", "chime",
            "knocking", "door knock", "engine", "motor", "horn", "honk", "whistle",
            "screech", "music", "techno", "electronic", "melody", "soundtrack", "koto",
            "acoustic", "sound effect", "audio event", "barking", "explosion", "bang", "noise"
        ]
        # Speech semantic keyword patterns
        speech_keywords = [
            "say", "said", "saying", "speak", "speaker", "discussed", "discussion",
            "talk", "talked", "talking", "transcript", "dialogue", "speech", "mention",
            "lecture", "interview", "podcast", "comment", "announcement"
        ]
        # Visual keyword patterns
        visual_keywords = [
            "look like", "color", "appearance", "wearing", "shown", "visual", "screen",
            "clothing", "background", "visible", "display", "graphic", "chart", "table",
            "diagram", "slide", "image", "photo", "face", "gesture", "action"
        ]

        is_acoustic = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in acoustic_keywords)
        is_speech = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in speech_keywords)
        is_visual = any(re.search(r"\b" + re.escape(w) + r"\b", q_lower) for w in visual_keywords) or has_image

        # 1. Document / Structured Table route
        if document_ids or (filters and filters.get("source_dataset") in ("beir_nfcorpus", "vidore", "finance_en")):
            return ProductionRoute.QWEN_TEXT, "DOCUMENT_CORPUS_TARGETED", ["text_dense", "bm25"]

        # 2. Combined Audio-Visual / Temporal query (has both visual and audio/speech/video)
        if (has_video or (is_visual and (is_acoustic or is_speech))) and not document_ids:
            if not self._check_minicpm_ready():
                # Fallback to Qwen visual+ASR if MiniCPM down
                return ProductionRoute.ASR_QWEN, "FALLBACK_QWEN_AV_DEGRADED", ["visual_dense", "text_dense"]
            return ProductionRoute.MINICPM_AV, "AUDIO_VISUAL_TEMPORAL_DISPATCH", ["visual_dense", "audio_dense", "text_dense"]

        # 3. Pure Image / Visual route
        if (has_image or is_visual) and not has_audio and not has_video and not is_acoustic and not is_speech:
            return ProductionRoute.QWEN_IMAGE, "IMAGE_MEDIA_ATTACHED", ["visual_dense", "text_dense"]

        # 4. Native Audio / Acoustic query
        if is_acoustic and not is_speech and not is_visual:
            # Check MiniCPM availability
            if not self._check_minicpm_ready():
                # L0 Rule: Unsupported native acoustic with MiniCPM unavailable -> safe abstention
                return ProductionRoute.ABSTAIN, "Native acoustic reasoning is unavailable as MiniCPM-o service (:8004) is offline.", []
            return ProductionRoute.MINICPM_AUDIO, "ACOUSTIC_EVENT_DISPATCH", ["audio_dense"]

        # 5. Speech semantic query
        if is_speech and not is_acoustic and not is_visual:
            return ProductionRoute.ASR_QWEN, "SPEECH_SEMANTIC_ASR_QWEN_DISPATCH", ["text_dense"]

        # 6. Ambiguity Resolution: Query MiniCPM-o router on :8004
        if self._check_minicpm_ready() and deadline_sec > 2.0:
            try:
                router_route, channels = self._call_minicpm_router(query)
                return router_route, "MINICPM_DYNAMIC_QUERY_ROUTING", channels
            except Exception as e:
                logger.warning("Dynamic router call failed: %s, falling back to deterministic QWEN_TEXT", e)

        # Default: Pure text search
        return ProductionRoute.QWEN_TEXT, "DETERMINISTIC_TEXT_FALLBACK", ["text_dense", "bm25"]

    def _call_minicpm_router(self, query: str) -> Tuple[ProductionRoute, List[str]]:
        """Invokes MiniCPM-o query-only routing prompt certified in P23A-1R."""
        prompt = (
            "You are a multimodal search query router. Analyze the user query and determine which modalities are strictly required.\n"
            "Respond ONLY with a JSON object with keys: text_required, visual_required, speech_required, native_audio_required (booleans).\n\n"
            f'Query: "{query}"\nJSON:'
        )
        res = self.minicpm.generate_text(prompt, max_new_tokens=64, temperature=0.0)
        raw_text = res.get("text", "")
        m = re.search(r"\{.*?\}", raw_text, re.DOTALL)
        if m:
            data = json.loads(m.group(0))
            is_t = bool(data.get("text_required", False))
            is_v = bool(data.get("visual_required", False))
            is_s = bool(data.get("speech_required", False))
            is_a = bool(data.get("native_audio_required", False))

            channels = []
            if is_t:
                channels.append("text_dense")
            if is_v:
                channels.append("visual_dense")
            if is_a:
                channels.append("audio_dense")
            if not channels:
                channels = ["text_dense"]

            if is_a and not is_s and not is_v:
                return ProductionRoute.MINICPM_AUDIO, channels
            elif is_v and (is_a or is_s):
                return ProductionRoute.MINICPM_AV, channels
            elif is_s and not is_a:
                return ProductionRoute.ASR_QWEN, channels
            elif is_v:
                return ProductionRoute.QWEN_IMAGE, channels

        return ProductionRoute.QWEN_TEXT, ["text_dense", "bm25"]

    def _check_minicpm_ready(self) -> bool:
        """Fast check if MiniCPM-o service is responsive."""
        try:
            base_url = getattr(self, "minicpm_base_url", "http://127.0.0.1:8004")
            req = urllib.request.Request(f"{base_url}/health", headers={"User-Agent": "HealthProbe"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    # =========================================================================
    # Retrieval & RRF Fusion (Section 10)
    # =========================================================================

    # =========================================================================
    # Attached media as evidence
    # =========================================================================

    def _default_corpus_answers(
        self, query: str, corpus_scope: Optional[str], document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]], corpus: Any, deadline_sec: float,
        keep: Optional[Dict[str, Any]] = None, routing_query: Optional[str] = None,
    ) -> bool:
        """For a text-only question the keyword rules would send away from the
        document corpus (or cannot place): does that corpus hold evidence?

        Checked only when the corpus has a relevance floor.  One search and a
        text-only rerank (about 0.3 s) instead of the model router, which waits
        behind every audio request.  MMR_ROUTE_BY_RELEVANCE=0 turns it off.
        ``keep`` (request-local) receives the pool and its ranking so the
        request can use them instead of reranking the same pool again.
        ``query`` is the search text; ``routing_query`` (default: the same)
        is what the keyword rules read.
        """
        if os.environ.get("MMR_ROUTE_BY_RELEVANCE", "1").strip().lower() in ("0", "false", "no"):
            return False
        floor = getattr(corpus, "min_relevance", None)
        keyword_rules = getattr(getattr(self, "hierarchical_router", None), "l0", None)
        if floor is None or keyword_rules is None or document_ids:
            return False
        l0_class = keyword_rules.evaluate(query=routing_query or query, filters=filters)[0]
        if l0_class == L0Class.L0_TEXT_ONLY:
            return False  # already routed to the documents
        try:
            pool = self._retrieve_document_candidates(query, None, filters, top_k=self.max_retrieval_candidates, corpus_scope=corpus_scope)
            ranked, degraded, status = self._rerank_candidates(query, pool, "off", min(deadline_sec, 10.0), image_mode="none")
        except Exception as exc:
            logger.warning("Corpus relevance check failed: %s", exc)
            return False
        if degraded or status not in ("APPLIED", "APPLIED_PARTIAL"):
            return False
        if keep is not None:
            keep.update({
                "pool_ids": [canonical_candidate_id(c) for c in pool[: self.max_reranked_candidates]],
                "ranked": ranked, "status": status, "limit": self.max_reranked_candidates,
            })
        return max((float(c.get("rerank_score") or 0.0) for c in ranked), default=0.0) >= floor

    def _answer_tokens(self, prompt_kind: str, citation_tokens: Sequence[str]) -> int:
        """Longest reply the reasoner may write for this prompt.

        The cap is for the answer.  A reply is withheld when it is cut off
        before its closing citation, and a long citation ID takes tokens that
        the answer then lacks; so the cap grows by the tokens two citations
        need beyond a 12-character ID (``vidore_10``), which costs nothing for
        IDs that short.
        """
        cap = answer_prompts.MAX_TOKENS[prompt_kind]
        if citation_tokens:
            average = sum(len(t) for t in citation_tokens) / len(citation_tokens)
            cap += min(48, max(0, math.ceil(2 * (average - 14) / 3)))  # 14 = the ID plus its brackets
        return min(self.max_generation_tokens, cap)

    @staticmethod
    def _query_language(corpus: Any) -> Optional[str]:
        """The language a question is searched in for this corpus, or None to search it as asked."""
        override = os.environ.get("MMR_QUERY_LANGUAGE", "").strip().lower()
        if override:
            return None if override in ("off", "0", "none") else override
        return getattr(corpus, "query_language", None)

    def _reuse_route_probe(
        self, probe: Dict[str, Any], candidates: List[Dict[str, Any]], pool_limit: int, reranker_bypass_mode: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """The routing probe's ranking, when this request would rerank exactly the same pool the same way.

        Reused only when the pool holds the same candidates in the same order,
        the pool size and bypass mode match, and the request's rerank would
        also be text-only.  Otherwise None and the request reranks as usual.
        """
        if (
            not probe or reranker_bypass_mode != "off" or pool_limit != probe.get("limit")
            or getattr(self, "rerank_images", "leaders") != "none"
            or [canonical_candidate_id(c) for c in candidates[:pool_limit]] != probe.get("pool_ids")
        ):
            return None
        by_id = {canonical_candidate_id(c): c for c in candidates[:pool_limit]}
        reused = []
        for ranked in probe["ranked"]:
            candidate = dict(by_id[canonical_candidate_id(ranked)])
            candidate.update({k: v for k, v in ranked.items() if k.startswith("rerank_")})
            reused.append(candidate)
        return reused

    def _relevance_floor(
        self, corpus: Any, route: "ProductionRoute", corpus_scope: Optional[str],
        attachment_mode: bool, source_context: Optional[Dict[str, Any]], retrieval_only: bool,
    ) -> Optional[float]:
        """The reranker score a candidate must reach for the corpus to count as answering.

        Applies only when the evidence comes from the corpus itself: not to
        attachments, caller-supplied evidence or retrieval-only requests, and
        only on the routes that search the document corpus.
        MMR_RELEVANCE_FLOOR overrides the registry for every corpus; 0 turns
        the check off.
        """
        if attachment_mode or source_context or retrieval_only:
            return None
        searches_corpus = route == ProductionRoute.QWEN_TEXT or (
            corpus_scope is not None and route == ProductionRoute.QWEN_IMAGE
            and corpus.modality in ("visual_document_page", "text_and_visual_documents")
        )
        if not searches_corpus:
            return None
        override = os.environ.get("MMR_RELEVANCE_FLOOR", "").strip()
        if override:
            value = float(override)
            return value if value > 0 else None
        return getattr(corpus, "min_relevance", None)

    def _attachment_too_long(self, media: RequestMedia) -> Optional[AttachmentError]:
        """The reason an attached recording or video is refused for its length, if it is.

        The length is read from the file header, before anything is decoded.
        """
        limits = getattr(self, "max_attached_seconds", None) or {}
        for kind in ("audio", "video"):
            limit = float(limits.get(kind) or 0.0)
            if limit <= 0 or media.get(kind) is None:
                continue
            seconds = media_duration_seconds(media.local_path(kind))
            media.cache[f"{kind}_seconds"] = seconds
            if seconds is not None and seconds > limit:
                return AttachmentError(
                    MEDIA_TOO_LONG,
                    f"The attached {kind} is {seconds:.0f} s long; this server accepts up to {limit:.0f} s per request.",
                )
        return None

    def _inspect_attached_recording(self, media: RequestMedia, transcription_request: bool, query: str = "") -> List[Any]:
        """Measure the attached recording and transcribe it when that is needed.

        A cheap probe gives its length and how much of it is speech.  It is
        transcribed when the caller asked for the transcript, when it is a
        long spoken recording (too long for the audio model to hear in one
        piece), or when it is the spoken soundtrack of a video (the video
        model is only shown frames).  Returns the transcript chunks to use as
        evidence; details are kept on ``media.cache["transcript"]``.
        """
        kind = "audio" if media.get("audio") is not None else "video"
        path = media.local_path(kind)
        started = time.time()
        duration = speech_seconds = None
        try:
            from src.audio import probe_speech

            probe = probe_speech(path)
            duration, speech_seconds = probe.get("duration"), probe.get("speech_seconds")
        except Exception as exc:
            logger.warning("Could not inspect the attached %s: %s", kind, exc)
        dominant = speech_dominates(duration, speech_seconds)
        long_recording = bool(duration and duration > getattr(self, "audio_direct_seconds", 30.0))

        from src.gateway.minicpm_budget import current_budget
        budget = current_budget()
        asks_about_sound = bool(L0DeterministicRouter.ACOUSTIC_PATTERN.search(query)) and not bool(L0DeterministicRouter.SPEECH_PATTERN.search(query))
        # Reserve the possible native fallback as well: empty ASR can route
        # long spoken audio back to the native reader. Never spend that slot
        # before the branch is known. Qwen-only release cancels it unused.
        if budget is not None and not transcription_request:
            endpoint = '/generate_audio'
            if kind == 'video':
                endpoint = '/v1/chat/completions' if os.environ.get('MMR_NATIVE_JOINT_AV', '0').lower() in {'1','true','yes','on'} else '/generate_video'
            conditional = kind == 'audio' and dominant and long_recording and not asks_about_sound
            budget.final(endpoint, kind='conditional_native_fallback' if conditional else 'native_reader')

        chunks: List[Any] = []
        status = "NOT_TRANSCRIBED"
        if transcription_request or (dominant and (long_recording or kind == "video")):
            try:
                from src.audio import transcribe_audio_path

                chunks, status = transcribe_audio_path(
                    path, media.get(kind).name, retry_without_vad=transcription_request,
                )
            except Exception as exc:
                if budget is not None:
                    raise
                status = f"ASR failed: {exc}"
                logger.warning("Transcription of the attached %s failed: %s", kind, exc)
        spoken = [
            chunk for chunk in chunks
            if (getattr(chunk, "metadata", None) or {}).get("chunker") != "audio_status_fallback"
            and str(getattr(chunk, "text", "") or "").strip()
        ]
        media.cache["transcript"] = {
            "kind": kind,
            "chunks": spoken,
            "status": status,
            "duration": duration,
            "speech_seconds": speech_seconds,
            "speech_dominant": dominant,
            "long_recording": long_recording,
            "asr_ms": (time.time() - started) * 1000.0,
        }
        return spoken

    @staticmethod
    def _unsearchable_corpus(corpus: Any, corpus_scope: Optional[str]) -> str:
        """Why a request with an attachment cannot search the collection it names, and what to do instead."""
        if corpus_scope is None:
            return ("document_ids cannot be searched beside an attachment: select the corpus with corpus_scope, "
                    "or leave out document_ids")
        if corpus.modality == "audio":
            return (f"corpus '{corpus.scope_id}' holds recordings: set request_options.prefer_retrieved_audio_for_reader "
                    "to search it with an attached recording, or leave out corpus_scope to ask about the attachment")
        return (f"corpus '{corpus.scope_id}' ({corpus.modality}) cannot be searched with this attachment: leave out "
                "the attachment to ask the corpus, or corpus_scope to ask about the attachment")

    def _route_for_attachments(
        self,
        query: str,
        media: RequestMedia,
        route: ProductionRoute,
        reason: str,
    ) -> Tuple[ProductionRoute, str]:
        """Choose the route from what is attached rather than from query keywords."""
        has_image = media.get("image") is not None
        has_audio = media.get("audio") is not None
        has_video = media.get("video") is not None
        if has_video:
            return ProductionRoute.MINICPM_AV, "ATTACHED_VIDEO"
        if has_audio and not has_image:
            # The audio model hears speech and other sounds alike, so a
            # recording it can take in one piece goes straight to it.  A long
            # spoken recording is answered from its transcript instead, unless
            # the question is about the sounds rather than the words.
            transcript = media.cache.get("transcript") or {}
            asks_about_sound = bool(L0DeterministicRouter.ACOUSTIC_PATTERN.search(query)) and not bool(
                L0DeterministicRouter.SPEECH_PATTERN.search(query)
            )
            if transcript.get("chunks") and transcript.get("long_recording") and not asks_about_sound:
                return ProductionRoute.ASR_QWEN, "ATTACHED_AUDIO_LONG_SPEECH"
            return ProductionRoute.MINICPM_AUDIO, "ATTACHED_AUDIO"
        if has_image and not has_audio:
            return ProductionRoute.QWEN_IMAGE, "ATTACHED_IMAGE"
        return route, reason
