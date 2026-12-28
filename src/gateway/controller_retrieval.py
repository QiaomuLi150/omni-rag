"""Retrieval: dense, sparse and media channels, fusion, and turning stored items into candidates.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    Any,
    COMPARISON_PATTERN,
    CorpusScopeError,
    Dict,
    ExecutionStopped,
    INDICES_DIR,
    List,
    M15F_DEPTH_ENV,
    M15F_TRACE_ENV,
    MultimodalInputItem,
    NativeAudioRetriever,
    Optional,
    Path,
    PersistentSearchEngine,
    ProductionRoute,
    ROOT,
    RequestMedia,
    RetrievalUnavailableError,
    TRANSCRIPT_KIND,
    Tuple,
    _IMAGE_POOL,
    _IMAGE_SUFFIXES,
    _MEDIA_PATH_METADATA_KEYS,
    _PICTURE_AND_TEXT_CORPORA,
    _m15f_flag,
    _pages_of_elements,
    _retrieval_trace_rows,
    _to_ms,
    base64,
    candidate_milliseconds,
    candidate_modalities,
    canonical_candidate_id,
    hashlib,
    held_ms,
    hmac,
    io,
    json,
    linked_source_for,
    logger,
    m16p_retrieval_budget,
    media_candidate,
    os,
    overlap_ms,
    passage_without_its_sound,
    re,
    runtime_indices_dir,
    text_evidence_recovery_enabled,
    time,
    transcript_candidates,
    visual_candidate_depth,
)


class RetrievalMixin:
    """Retrieval: dense, sparse and media channels, fusion, and turning stored items into candidates."""

    # =========================================================================
    # P26 Adaptive-K and Multi-Page Completion Logic
    # =========================================================================

    def _evaluate_adaptive_k_trigger(
        self, candidates: List[Dict[str, Any]], query: str, remaining_budget_sec: float
    ) -> Tuple[bool, str]:
        """
        P26 Adaptive-K trigger evaluation.
        Evaluates cheap observable signals from initial K=20 candidates:
        - top1_score < 0.585
        - distinct_sources_10 >= 4 and has_comparison_terms
        """
        if not candidates:
            return False, "NO_CANDIDATES"

        if remaining_budget_sec < 2.0:
            return False, "ESCALATION_SKIPPED_DEADLINE"

        top1_score = float(candidates[0].get("score", 0.0))
        sources_10 = set()
        for c in candidates[:10]:
            src = c.get("source_id") or "doc"
            sources_10.add(src)
        distinct_sources_10 = len(sources_10)

        has_comparison = bool(COMPARISON_PATTERN.search(query))

        if top1_score < 0.585:
            return True, f"LOW_TOP1_CONFIDENCE(score={top1_score:.4f}<0.585)"

        if distinct_sources_10 >= 4 and has_comparison:
            return True, f"MULTI_DOC_SCATTER(sources={distinct_sources_10}>=4,comp=True)"

        return False, "CONFIDENT_FAST_PATH"

    def _expand_document_page_neighbors(
        self,
        candidates: List[Dict[str, Any]],
        remaining_budget_sec: float,
        max_anchors: int = 5,
        corpus_scope: Optional[str] = None,
        document_ids: Optional[List[str]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        P26 Multi-Page Evidence Completion:
        For top anchor pages (up to max_anchors), inspects adjacent pages p-1 and p+1
        from the exact same source document. Never crosses document boundaries.
        Deduplicates against already present candidates.
        Returns: (merged_candidates, expansion_meta)
        """
        expansion_meta: Dict[str, Any] = {
            "anchor_pages": [],
            "expanded_pages": [],
            "expanded_candidate_count": 0,
            "status": "OK",
            "provenance_records": [],
        }

        if remaining_budget_sec < 1.5:
            expansion_meta["status"] = "EXPANSION_SKIPPED_DEADLINE"
            return candidates, expansion_meta

        if self.document_search_engine is None or self.document_search_engine.client is None:
            expansion_meta["status"] = "PAGE_EXPANSION_FAILED_NO_ENGINE"
            return candidates, expansion_meta

        client = self.document_search_engine.client
        from qdrant_client import models

        # Neighbours come from the corpus that was searched and pass the same
        # restrictions as the search, so expansion adds nothing the request
        # could not have retrieved.
        collection, restrictions, pages_only = "p11_vidore_v3_current", [], False
        excluded = None
        registry = getattr(self, "corpus_registry", None)
        if registry is not None:
            scope = registry.resolve(corpus_scope)
            collection = scope.collection_alias if scope.uses_persistent_engine else scope.collection_name
            limits = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
            if document_ids:
                limits["item_id"] = document_ids
            pages_only = bool(scope.collapse_by)
            if pages_only and "item_id" in limits:
                limits[scope.collapse_by] = limits.pop("item_id")
            if limits:
                base = self.document_search_engine._build_filter(limits)
                restrictions = list(getattr(base, "must", None) or [])
                excluded = getattr(base, "must_not", None)

        seen_doc_pages = set()
        existing_ids = set()
        for idx, c in enumerate(candidates):
            cid = str(c.get("id"))
            existing_ids.add(cid)
            src = c.get("source_id")
            pg = c.get("page")
            if src and pg is not None:
                try:
                    seen_doc_pages.add((src, int(pg)))
                except (ValueError, TypeError):
                    pass
            # Tag initial candidates with provenance
            c["anchor_page"] = pg
            c["expansion_relation"] = "SELF"
            c["expanded"] = False
            c["original_rank"] = idx + 1

        anchors = []
        for c in candidates:
            src = c.get("source_id")
            pg = c.get("page")
            if src and pg is not None:
                try:
                    pg_int = int(pg)
                    if (src, pg_int) not in [(a[0], a[1]) for a in anchors]:
                        anchors.append((src, pg_int, c))
                        if len(anchors) >= max_anchors:
                            break
                except (ValueError, TypeError):
                    pass

        expansion_meta["anchor_pages"] = [a[1] for a in anchors]
        expanded_items: List[Dict[str, Any]] = []

        try:
            for src, pg, anchor_c in anchors:
                if remaining_budget_sec < 0.5:
                    break
                for offset, rel in [(-1, "PREV_PAGE"), (1, "NEXT_PAGE")]:
                    target_page = pg + offset
                    if target_page < 1 or (src, target_page) in seen_doc_pages:
                        continue
                    seen_doc_pages.add((src, target_page))

                    neighbour_filter = models.Filter(must=restrictions + [
                        models.FieldCondition(key="source_id", match=models.MatchValue(value=src)),
                        models.FieldCondition(key="page_number", match=models.MatchValue(value=target_page))
                    ], must_not=excluded)
                    pts, _ = client.scroll(
                        collection_name=collection,
                        scroll_filter=self._with_element_type(neighbour_filter, "page" if pages_only else None),
                        limit=1,
                        with_payload=True
                    )
                    if pts:
                        pt = pts[0]
                        payload = pt.payload or {}
                        cand_id = payload.get("item_id") or str(pt.id)
                        if cand_id in existing_ids:
                            continue
                        existing_ids.add(cand_id)

                        # The same fields a retrieved page is read from.
                        item_text = (payload.get("text") or payload.get("content_text") or payload.get("ocr_text")
                                     or payload.get("asr_transcript") or "")
                        meta = dict(payload.get("metadata") or {})
                        meta["source_id"] = src
                        meta["page_number"] = target_page

                        new_cand = {
                            "id": cand_id,
                            "source_id": src,
                            "content": item_text,
                            "page": target_page,
                            "modality": "DOCUMENT_TEXT",
                            "score": float(anchor_c.get("score", 0.0)) * 0.95,
                            "image_path": payload.get("image_path"),
                            "metadata": meta,
                            "anchor_page": pg,
                            "expansion_relation": rel,
                            "expanded": True,
                            "original_rank": None,
                        }
                        expanded_items.append(self._authorize_candidate_media(new_cand))
                        expansion_meta["expanded_pages"].append(target_page)
        except Exception as e:
            logger.warning("Document page expansion exception: %s", e)
            expansion_meta["status"] = "PAGE_EXPANSION_FAILED"

        expansion_meta["expanded_candidate_count"] = len(expanded_items)
        merged = list(candidates) + expanded_items
        return merged, expansion_meta

    def _request_candidates(self, media: RequestMedia, channels: List[str]) -> List[Dict[str, Any]]:
        """Evidence candidates that come from the request itself."""
        candidates: List[Dict[str, Any]] = []
        if "attachment" in channels:
            for kind in ("image", "audio", "video"):
                item = media.get(kind)
                if item is not None:
                    candidates.append(media_candidate(item, media.local_path(kind), rank=len(candidates) + 1))
        transcript = media.cache.get("transcript") or {}
        if "asr" in channels and transcript.get("chunks"):
            kind = str(transcript.get("kind") or "audio")
            candidates.extend(transcript_candidates(transcript["chunks"], kind, media.get(kind).name))
        return candidates

    def _retrieve_candidates(
        self,
        query: str,
        route: ProductionRoute,
        channels: List[str],
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        retrieval_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        source_context: Optional[Dict[str, Any]] = None,
        media: Optional[RequestMedia] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        m27_full_fusion_pool: bool = False,
        exclude_request_media_candidates: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Collect evidence candidates from the request's attachments and from the corpus.

        ``media`` is passed only when attachments act as evidence.  Their
        candidates come first; corpus candidates follow when any corpus
        channel is active.
        """
        request_candidates = (
            self._request_candidates(media, channels)
            if media is not None and not exclude_request_media_candidates
            else []
        )
        if media is None:
            corpus_channels = list(channels)
        else:
            corpus_channels = [channel for channel in channels if channel not in ("attachment", "asr")]
        asr_ms = float(((media.cache.get("transcript") or {}).get("asr_ms") or 0.0)) if media is not None else 0.0

        if media is not None and not corpus_channels:
            return request_candidates, {"raw_count": len(request_candidates), "asr_ms": asr_ms}

        candidates, retrieval_info = self._retrieve_corpus_candidates(
            query, route, corpus_channels, document_ids, filters, deadline_sec,
            image=image, audio=audio, video=video, retrieval_k=retrieval_k,
            corpus_scope=corpus_scope, source_context=source_context,
            multi_modal_plan=multi_modal_plan,
            m27_full_fusion_pool=m27_full_fusion_pool,
        )
        if request_candidates:
            taken = {canonical_candidate_id(c) for c in request_candidates}
            candidates = request_candidates + [c for c in candidates if canonical_candidate_id(c) not in taken]
            retrieval_info["raw_count"] = retrieval_info.get("raw_count", 0) + len(request_candidates)
            retrieval_info["asr_ms"] = asr_ms
        return candidates, retrieval_info

    def _retrieve_corpus_candidates(
        self,
        query: str,
        route: ProductionRoute,
        channels: List[str],
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
        retrieval_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        source_context: Optional[Dict[str, Any]] = None,
        multi_modal_plan: Optional[Dict[str, Any]] = None,
        m27_full_fusion_pool: bool = False,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes selected channel retrieval and fuses results via Reciprocal Rank Fusion (RRF k=60).
        """
        t0 = time.time()
        retrieval_info: Dict[str, Any] = {}
        target_k = retrieval_k or self.max_retrieval_candidates

        # Structured/table QA supplies the authorized source representation
        # directly.  Convert it to a bounded evidence candidate so the
        # reasoner receives the actual table/paragraph context without
        # requiring evaluator IDs or qrels in the request.
        if source_context:
            context_text = self._serialize_source_context(source_context)
            if context_text:
                digest = hashlib.sha256(context_text.encode("utf-8")).hexdigest()[:16]
                return [{
                    "id": f"request_context_{digest}",
                    "candidate_id": f"request_context_{digest}",
                    "source_id": "authorized_request_context",
                    "content": context_text,
                    "modality": "TEXT",
                    "score": 1.0,
                    "first_stage_rank": 1,
                    "first_stage_ranks": {"source_context": 1},
                    "first_stage_scores": {"source_context": 1.0},
                    "retrieval_tracks": ["source_context"],
                    "channel": "source_context",
                    "metadata": {
                        "source_context": True,
                        "source_context_component_summary": self._source_context_component_summary(source_context),
                    },
                }], {"text_ms": (time.time() - t0) * 1000.0, "raw_count": 1}

        if multi_modal_plan:
            return self._retrieve_multimodal_plan(
                query=query,
                plan=multi_modal_plan,
                filters=filters,
                deadline_sec=deadline_sec,
                image=image,
                audio=audio,
                video=video,
            )

        # An explicitly authorized visual-document scope uses the normal
        # document hybrid retrieval machinery, then dispatches the selected
        # page image to Qwen.  It remains isolated from the media benchmark
        # collections used by the default multimodal router.
        scoped_visual = False
        if corpus_scope is not None:
            scoped_visual = self.corpus_registry.resolve(corpus_scope).modality == "visual_document_page"
        if scoped_visual:
            t_t0 = time.time()
            candidates = self._retrieve_document_candidates(
                query, document_ids, filters, top_k=target_k, corpus_scope=corpus_scope,
                m27_full_fusion_pool=m27_full_fusion_pool,
            )
            retrieval_info["visual_ms"] = (time.time() - t_t0) * 1000.0
            retrieval_info["raw_count"] = len(candidates)
            retrieval_info["retrieval_trace"] = dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
            return candidates, retrieval_info

        # If document query on existing index
        if route == ProductionRoute.QWEN_TEXT:
            # Document retrieval path over certified collection
            t_t0 = time.time()
            candidates = self._retrieve_document_candidates(
                query, document_ids, filters, top_k=target_k, corpus_scope=corpus_scope,
                m27_full_fusion_pool=m27_full_fusion_pool,
            )
            retrieval_info["text_ms"] = (time.time() - t_t0) * 1000.0
            retrieval_info["raw_count"] = len(candidates)
            retrieval_info["retrieval_trace"] = dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
            return candidates, retrieval_info

        # Multimodal media retrieval path
        channel_hits: Dict[str, List[Dict[str, Any]]] = {}

        # 1. Text / Transcript Channel
        if "scoped_text" in channels:
            if corpus_scope is None:
                raise CorpusScopeError("scoped text retrieval requires an explicit text corpus scope", "CORPUS_MODALITY_MISMATCH")
            t_t = time.time()
            channel_hits["scoped_text"] = self._retrieve_scoped_text_channel(
                query,
                corpus_scope,
                filters=filters,
                top_k=target_k,
                document_ids=document_ids,
            )
            retrieval_info["text_ms"] = (time.time() - t_t) * 1000.0

        if "text_dense" in channels or "bm25" in channels:
            t_t = time.time()
            channel_hits["text"] = self._retrieve_media_text_channel(query, top_k=target_k)
            retrieval_info["text_ms"] = (time.time() - t_t) * 1000.0

        # Attached speech audio uses the existing Whisper adapter. Native
        # acoustic queries intentionally remain on the P29A CLAP path.
        if "asr" in channels and audio:
            t_asr = time.time()
            channel_hits["asr"] = self._retrieve_asr_candidates(audio, query, top_k=target_k, retrieval_info=retrieval_info)
            retrieval_info["asr_ms"] = (time.time() - t_asr) * 1000.0

        # 2. Visual Channel
        if "visual_dense" in channels:
            t_v = time.time()
            channel_hits["visual"] = self._retrieve_media_visual_channel(
                query, image=image, video=video, filters=filters, corpus_scope=corpus_scope, top_k=target_k
            )
            retrieval_info["visual_ms"] = (time.time() - t_v) * 1000.0

        # 3. Native Audio Channel
        if "audio_dense" in channels:
            t_a = time.time()
            channel_hits["audio"] = self._retrieve_media_audio_channel(
                query, audio=audio, top_k=target_k, filters=filters, corpus_scope=corpus_scope,
                retrieval_info=retrieval_info,
            )
            retrieval_info["audio_ms"] = (time.time() - t_a) * 1000.0

        # 4. Speech passages.  Last, so that sound or picture wins a tie in rank.
        if "transcript" in channels and corpus_scope is not None:
            t_s = time.time()
            channel_hits["transcript"] = self._retrieve_transcript_channel(
                query, corpus_scope, filters=filters, top_k=target_k
            )
            retrieval_info["text_ms"] = (time.time() - t_s) * 1000.0

        # 5. RRF Fusion across activated channels (k=60)
        t_f = time.time()
        fused_candidates = self._rrf_fusion(channel_hits, k=60)
        retrieval_info["fusion_ms"] = (time.time() - t_f) * 1000.0

        total_raw = sum(len(hits) for hits in channel_hits.values())
        retrieval_info["raw_count"] = total_raw

        return fused_candidates[:target_k], retrieval_info

    @staticmethod
    def _multimodal_filters(
        filters: Optional[Dict[str, Any]], plan: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merge ordinary source filters without forwarding route hints."""
        merged = dict(filters or {})
        merged.update(plan.get("source_filters") or {})
        merged.pop("p30c_task", None)
        return merged

    @staticmethod
    def _annotate_multimodal_candidate(
        candidate: Dict[str, Any], channel: str, collection: str
    ) -> Dict[str, Any]:
        """Attach M15-B provenance and explicit evidence modality coverage."""
        item = dict(candidate)
        metadata = dict(item.get("metadata") or {})
        metadata["m15b_channel"] = channel
        metadata["m15b_collection"] = collection
        metadata.setdefault("evidence_reference", str(item.get("candidate_id") or item.get("id") or ""))
        metadata.setdefault("acl_status", metadata.get("acl_status") or "inherited_from_authorized_channel")
        metadata.setdefault("license_status", metadata.get("license_status") or "preserved_from_index_or_scope")
        metadata.setdefault(
            "content_origin",
            "model_derived" if item.get("asr_transcript") and not item.get("content") else "indexed_content_origin_unverified",
        )

        modalities = {channel}
        has_text = bool(str(item.get("content") or item.get("ocr_text") or item.get("asr_transcript") or "").strip())
        has_visual = bool(item.get("image_path") or item.get("frame_paths"))
        has_video = bool(item.get("video_path") or item.get("frame_paths"))
        if channel == "visual" and has_text and has_visual:
            modalities.update(("text", "visual"))
        elif channel == "video" and has_text and has_video:
            modalities.update(("text", "video"))
        metadata["evidence_modalities"] = sorted(modalities)
        item["metadata"] = metadata
        item["channel"] = channel
        item.setdefault("retrieval_tracks", [])
        item["retrieval_tracks"] = list(dict.fromkeys([*item["retrieval_tracks"], channel]))
        return item

    def _retrieve_multimodal_plan(
        self,
        query: str,
        plan: Dict[str, Any],
        filters: Optional[Dict[str, Any]],
        deadline_sec: float,
        image: Optional[str] = None,
        audio: Optional[str] = None,
        video: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run bounded existing channels and fuse only authenticated linkage.

        This is deliberately sequential: it respects the gateway's one-request
        budget, makes the call graph auditable, and avoids introducing a new
        concurrency or score-calibration policy.
        """
        started = time.time()
        channel_hits: Dict[str, List[Dict[str, Any]]] = {}
        channel_stats: Dict[str, Any] = {}
        merged_filters = self._multimodal_filters(filters, plan)
        scopes = plan.get("scopes") or {}
        default_collections = {
            "text": "p28f_text",
            "visual": "p28f_visual_docs",
            "audio": "p29a_native_audio_v1",
            "video": "eval_p3_video_v0001",
        }

        for channel in plan.get("retrieval_channels") or []:
            elapsed = time.time() - started
            if elapsed >= max(0.0, float(deadline_sec)):
                channel_stats[channel] = {"status": "SKIPPED_DEADLINE", "count": 0}
                continue
            t_channel = time.time()
            channel_k, fusion_k, m16p_enabled = m16p_retrieval_budget(plan, channel)
            try:
                scope = scopes.get(channel)
                if channel == "text":
                    if scope:
                        hits = self._retrieve_scoped_text_channel(
                            query, scope, filters=merged_filters, top_k=channel_k,
                        )
                    else:
                        hits = self._retrieve_media_text_channel(query, filters=merged_filters, top_k=channel_k)
                elif channel == "visual":
                    hits = self._retrieve_media_visual_channel(
                        query, image=image, filters=merged_filters, corpus_scope=scope, top_k=channel_k
                    )
                elif channel == "video":
                    hits = self._retrieve_media_visual_channel(
                        query, video=video or "m15b_video_query", filters=merged_filters,
                        corpus_scope=scope, top_k=channel_k,
                    )
                elif channel == "audio":
                    hits = self._retrieve_media_audio_channel(query, audio=audio, filters=merged_filters, top_k=channel_k, corpus_scope=scope)
                else:  # guarded by _normalize_multimodal_plan
                    hits = []
                collection = default_collections[channel]
                if scope:
                    try:
                        collection = self.corpus_registry.resolve(scope).collection_name
                    except Exception:
                        collection = scope
                normalized = [self._annotate_multimodal_candidate(c, channel, collection) for c in hits]
                channel_hits[channel] = normalized
                stage_trace = (
                    dict(getattr(self, "_m15f_last_retrieval_trace", {}) or {})
                    if channel == "text" and _m15f_flag(M15F_TRACE_ENV)
                    else {}
                )
                channel_stats[channel] = {
                    "status": "OK",
                    "count": len(normalized),
                    "collection": collection,
                    "requested_k": int(plan.get("per_channel_k", 5)),
                    "effective_k": channel_k,
                    "m16p_modality_aware": m16p_enabled,
                    "latency_ms": round((time.time() - t_channel) * 1000.0, 2),
                    # M16-J audit-only identity trace.  Candidate IDs and
                    # ranks distinguish channel retrieval from later RRF and
                    # evidence selection without exposing source text.
                    "candidate_ids": [canonical_candidate_id(candidate) for candidate in normalized],
                    "candidate_ranks": {
                        canonical_candidate_id(candidate): index
                        for index, candidate in enumerate(normalized, start=1)
                    },
                    "candidate_scores": {
                        canonical_candidate_id(candidate): {
                            "score": round(float(candidate.get("score", 0.0)), 8),
                            "first_stage_scores": {
                                str(track): round(float(value), 8)
                                for track, value in (candidate.get("first_stage_scores") or {}).items()
                                if isinstance(value, (int, float))
                            },
                        }
                        for candidate in normalized
                    },
                    "dense_sparse_trace": stage_trace,
                }
            except (RetrievalUnavailableError, CorpusScopeError, ExecutionStopped):
                raise
            except Exception as exc:
                logger.warning("M15-B channel %s failed closed: %s", channel, exc)
                channel_hits[channel] = []
                channel_stats[channel] = {
                    "status": "FAILED_CLOSED",
                    "count": 0,
                    "error_type": type(exc).__name__,
                    "latency_ms": round((time.time() - t_channel) * 1000.0, 2),
                }

        fusion_started = time.time()
        fused = self._rrf_fusion(channel_hits, k=60)
        # RRF is rank-only.  Tie ordering is made explicit for an auditable
        # cross-channel plan without changing the historical default path.
        fused.sort(key=lambda c: (-float(c.get("rrf_score", 0.0)), canonical_candidate_id(c)))
        _, fusion_k, m16p_enabled = m16p_retrieval_budget(plan, "visual")
        fused = fused[:fusion_k]
        channel_stats["_fusion"] = {
            "status": "OK",
            "count": len(fused),
            "requested_k": int(plan.get("max_candidates", 12)),
            "effective_k": fusion_k,
            "m16p_modality_aware": m16p_enabled,
            "candidate_ids": [canonical_candidate_id(candidate) for candidate in fused],
            "candidate_ranks": {
                canonical_candidate_id(candidate): index
                for index, candidate in enumerate(fused, start=1)
            },
            "candidate_scores": {
                canonical_candidate_id(candidate): {
                    "rrf_score": round(float(candidate.get("rrf_score", 0.0)), 8),
                    "first_stage_scores": {
                        str(track): round(float(value), 8)
                        for track, value in (candidate.get("first_stage_scores") or {}).items()
                        if isinstance(value, (int, float))
                    },
                }
                for candidate in fused
            },
        }
        required = set(plan.get("requested_modalities") or ())
        covered: set[str] = set()
        for candidate in fused:
            covered.update(candidate_modalities(candidate, candidate.get("channel")))
        linked_source = linked_source_for(fused, required)
        missing = sorted(required - covered)
        if (
            bool(plan.get("require_all_modalities", True))
            and linked_source is None
            and str(plan.get("linkage_mode", "linked_source")) != "cross_source"
        ):
            missing = missing or ["linked_source"]
        info: Dict[str, Any] = {
            "fallbacks": [f"RETRIEVAL_CHANNEL_FAILED:{name}" for name, stats in channel_stats.items()
                          if stats.get("status") in ("FAILED_CLOSED", "SKIPPED_DEADLINE")],
            "raw_count": sum(len(values) for values in channel_hits.values()),
            "fusion_ms": round((time.time() - fusion_started) * 1000.0, 2),
            "multimodal_channel_stats": channel_stats,
            "multimodal_effective_fusion_k": fusion_k,
            "multimodal_covered_modalities": sorted(covered),
            "multimodal_missing_modalities": missing,
            "multimodal_linked_source_id": linked_source,
        }
        if _m15f_flag(M15F_TRACE_ENV):
            info["retrieval_trace"] = {
                "schema": "m16p-cross-source-retrieval-v1",
                "channels": {
                    channel: _retrieval_trace_rows(values)
                    for channel, values in channel_hits.items()
                },
                "fusion": _retrieval_trace_rows(fused),
            }
        return fused, info

    @staticmethod
    def _source_context_component_summary(source_context: Dict[str, Any]) -> Dict[str, Any]:
        """Return privacy-safe identities for caller-supplied context parts.

        HotpotQA's oracle request intentionally combines two supporting
        passages into one ``source_context`` candidate.  The reader contract
        must therefore expose the component count and keyed component
        identities, without copying the passages into public telemetry.
        """
        serialized = RetrievalMixin._serialize_source_context(source_context)
        if not serialized:
            return {"count": 0, "components": [], "identity_status": "EMPTY"}
        parts = [part.strip() for part in re.split(r"\n\n(?=Source title:\s*)", serialized) if part.strip()]
        # ``title`` is a wrapper for the supplied context, not a supporting
        # passage. The HotpotQA oracle payload then contributes one part per
        # ``Source title:`` block.
        if len(parts) > 1 and not parts[0].startswith("Source title:"):
            parts = parts[1:]
        key = os.environ.get("MMR_READER_FINGERPRINT_KEY")
        components = []
        for index, part in enumerate(parts):
            components.append({
                "index": index,
                "chars": len(part),
                "hmac_sha256": hmac.new(key.encode(), part.encode("utf-8"), hashlib.sha256).hexdigest() if key else None,
            })
        return {
            "count": len(components),
            "components": components,
            "identity_status": "RECORDED" if key else "KEY_UNCONFIGURED",
        }

    @staticmethod
    def _serialize_source_context(source_context: Dict[str, Any]) -> str:
        """Write caller-supplied evidence as plain text; drop answer-bearing metadata.

        Text before the table, the table with one row per line, then the text
        after it: the order a person reads the document in.  (A JSON dump with
        sorted keys put the closing notes first and made rows hard to follow.)
        """

        def lines(value: Any) -> List[str]:
            if value is None:
                return []
            if isinstance(value, str):
                return [value.strip()] if value.strip() else []
            if isinstance(value, dict):
                return lines(value["text"]) if "text" in value else [json.dumps(value, ensure_ascii=False)]
            if isinstance(value, (list, tuple)):
                items = list(value)
                if items and all(isinstance(item, dict) and "order" in item for item in items):
                    items = sorted(items, key=lambda item: item.get("order") or 0)
                collected: List[str] = []
                for item in items:
                    collected.extend(lines(item))
                return collected
            return [str(value)]

        def rows(value: Any) -> List[str]:
            if isinstance(value, dict) and "table" in value:
                value = value["table"]
            if not isinstance(value, (list, tuple)):
                return lines(value)
            return [
                " | ".join(str(cell).strip() for cell in row) if isinstance(row, (list, tuple)) else str(row).strip()
                for row in value
            ]

        parts: List[str] = []
        for key in ("title", "pre_text", "text", "document_text", "source_document"):
            found = lines(source_context.get(key))
            if found:
                parts.append("\n".join(found))
        table = rows(source_context.get("table")) if source_context.get("table") else []
        if table:
            parts.append("Table (one row per line, cells separated by |):\n" + "\n".join(table))
        for key in ("paragraphs", "post_text"):
            found = lines(source_context.get(key))
            if found:
                parts.append("\n".join(found))
        return "\n\n".join(parts)[:24000]

    @staticmethod
    def _build_chartqa_structured_ocr_context(image: str) -> Tuple[Optional[Dict[str, Any]], str]:
        """Build the P30O ChartQA evidence representation inside the controller.

        This is deliberately evaluation-gated by the caller. It uses the
        repository OCR adapter and returns only OCR text; no answer, qrel, or
        target identity is introduced into the runtime request.
        """
        try:
            from PIL import Image
            from src.ocr import extract_image_text

            if image.startswith("data:"):
                _, encoded = image.split(",", 1)
                image_obj = Image.open(io.BytesIO(base64.b64decode(encoded)))
            else:
                image_obj = Image.open(image)
            with image_obj:
                text, status = extract_image_text(image_obj)
            lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
            if not lines:
                # Preserve the P30N structured-OCR source-context contract even
                # when OCR returns no text.  Returning None here would let the
                # request fall through to unrelated corpus retrieval, changing
                # the generator evidence semantics under the evaluation-only
                # ChartQA flag.
                return {"text": "CHART OCR EVIDENCE:\n"}, f"OCR_EMPTY:{status}"
            structured = "CHART OCR EVIDENCE:\n" + "\n".join(f"- {line}" for line in lines)
            return {"text": structured[:18000]}, f"ENABLED:{status}"
        except Exception as exc:
            return None, f"OCR_ERROR:{type(exc).__name__}:{exc}"

    def _retrieve_asr_candidates(
        self,
        audio_path: str,
        query: str,
        top_k: int = 20,
        retrieval_info: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Transcribe attached speech audio into stable, auditable candidates."""
        try:
            from src.audio import transcribe_audio_bytes

            chunks, status = transcribe_audio_bytes(
                Path(audio_path).read_bytes(), Path(audio_path).name
            )
            candidates: List[Dict[str, Any]] = []
            for rank, chunk in enumerate(chunks, start=1):
                metadata = dict(getattr(chunk, "metadata", {}) or {})
                if metadata.get("chunker") == "audio_status_fallback":
                    logger.warning("ASR unavailable for %s: %s", audio_path, status)
                    if retrieval_info is not None:
                        retrieval_info.setdefault("fallbacks", []).append("ASR_UNAVAILABLE")
                    return []
                cid = str(getattr(chunk, "chunk_id", "") or "").strip()
                if not cid:
                    # faster-whisper chunks created by the audio adapter do
                    # not always receive a chunk_id. Preserve the transcript
                    # instead of dropping the entire ASR result; this ID is
                    # deterministic for the request asset, segment rank, and
                    # transcript text and carries no benchmark gold.
                    digest = hashlib.sha256(
                        f"{Path(audio_path).name}|{rank}|{getattr(chunk, 'text', '')}".encode("utf-8")
                    ).hexdigest()[:16]
                    cid = f"asr_{digest}"
                score = 1.0 / rank
                candidates.append({
                    "id": cid,
                    "candidate_id": cid,
                    "source_id": Path(audio_path).name,
                    "content": getattr(chunk, "text", "") or "",
                    "modality": "AUDIO_TRANSCRIPT",
                    "score": score,
                    "first_stage_rank": rank,
                    "first_stage_ranks": {"asr": rank},
                    "first_stage_scores": {"asr": score},
                    "retrieval_tracks": ["asr"],
                    "channel": "asr",
                    "metadata": {
                        **metadata,
                        "asr_status": status,
                        "query": query,
                        "transcript_text": getattr(chunk, "text", "") or "",
                    },
                })
            return candidates[:max(1, int(top_k))]
        except Exception as exc:
            logger.warning("ASR track unavailable; preserving text fallback: %s", exc)
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("ASR_UNAVAILABLE")
            return []

    def _retrieve_document_candidates(
        self,
        query: str,
        document_ids: Optional[List[str]],
        filters: Optional[Dict[str, Any]],
        top_k: Optional[int] = None,
        corpus_scope: Optional[str] = None,
        m27_full_fusion_pool: bool = False,
        search_images: bool = True,
    ) -> List[Dict[str, Any]]:
        """Query the real Qwen dense + BM25 Qdrant document index.

        The Qwen embedding service is the production dense query encoder.  A
        local MiniLM search is retained only as an explicit degraded fallback
        when the external embedding service is unavailable.
        """
        # The public helper historically returns only candidates. Keep that
        # contract intact while allowing the opt-in M15-F funnel trace to be
        # transferred to the enclosing retrieval-info object.
        self._m15f_last_retrieval_trace = {}
        scope = self.corpus_registry.resolve(corpus_scope)
        self._ensure_document_search_engine(scope.collection_name)

        # Public task hints select the route but are not corpus metadata
        # filters.  Applying ``p30c_task`` to Qdrant would exclude every
        # benchmark document because authorized text/video payloads do not
        # carry evaluator routing hints.
        search_filters = {
            key: value for key, value in (filters or {}).items()
            if key != "p30c_task"
        }
        if document_ids:
            search_filters["item_id"] = document_ids

        k_limit = top_k or self.max_retrieval_candidates
        m27_full_fusion_pool = bool(
            m27_full_fusion_pool
            and text_evidence_recovery_enabled()
            and scope.modality == "text"
            and not scope.collapse_by
        )
        trace_enabled = _m15f_flag(M15F_TRACE_ENV) or _m15f_flag(M15F_DEPTH_ENV)
        depth_enabled = _m15f_flag(M15F_DEPTH_ENV) and scope.modality == "visual_document_page"
        query_limit = visual_candidate_depth(k_limit, enabled=depth_enabled)
        retrieval_info: Dict[str, Any] = {}
        trace: Dict[str, Any] = {
            "schema": "m15-f-retrieval-funnel-v1",
            "optimization": "candidate_depth_20" if depth_enabled else "baseline",
            "requested_final_k": int(k_limit),
            "channel_limits": {
                "dense": int(query_limit),
                "sparse": int(query_limit),
                "elements": int(query_limit * 3),
                "final_fusion": int(query_limit),
            },
            "scope": str(scope.scope_id),
            "collection": str(scope.collection_name),
            "dense_vector": str(scope.dense_vector_name),
            "sparse_vector": str(scope.sparse_vector_name or ""),
            "sparse_weight": float(scope.sparse_weight),
            "filtering": {
                "filter_active": bool(search_filters),
                "filter_fields": sorted(str(key) for key in search_filters),
                "authorization_mode": str(scope.authorization_mode),
                "returned_candidates_are_post_filter": True,
                "filtered_out_count": "not_observable_from_qdrant_response",
            },
        }
        stage_latency: Dict[str, float] = {}
        if scope.collapse_by and "item_id" in search_filters:
            # the items of a page-and-elements corpus are filtered by the page they belong to
            search_filters[scope.collapse_by] = search_filters.pop("item_id")
        use_sparse = bool(scope.sparse_vector_name) and scope.sparse_weight > 0
        try:
            query_vector = self._embed_query(query, instruction=scope.query_instruction)
            if scope.uses_persistent_engine:
                active = self.document_search_engine.get_active_collection()
                if active != scope.collection_name:
                    raise CorpusScopeError(
                        f"Authorized scope '{scope.scope_id}' resolved alias '{scope.collection_alias}' "
                        f"to incompatible collection '{active}' (expected '{scope.collection_name}')",
                        "CORPUS_COLLECTION_MISMATCH",
                    )
                bm25 = self.document_search_engine.get_bm25_model() if use_sparse else None
            else:
                active = scope.collection_name
                bm25 = None
                if use_sparse:
                    if scope.bm25_path is None or not scope.bm25_path.exists():
                        raise CorpusScopeError(
                            f"Corpus scope '{scope.scope_id}' has no usable BM25 artifact",
                            "CORPUS_INDEX_UNAVAILABLE",
                        )
                    bm25 = self._load_bm25(scope.bm25_path)

            # A corpus of pages and their elements (tables, figures, passages) is
            # searched as two rankings, the pages and the elements, because a
            # short fragment matches a question better than a whole page does
            # and would fill the pool.  An element brings its page forward.
            kind = "page" if scope.collapse_by else None
            query_started = time.time()
            dense = self._query_qdrant(
                active, query_vector, scope.dense_vector_name, query_limit, search_filters, "dense", element_type=kind
            )
            stage_latency["dense_ms"] = round((time.time() - query_started) * 1000.0, 2)
            sparse = []
            if use_sparse:
                sparse_vec = bm25.transform_query(query)
                if sparse_vec.indices:
                    query_started = time.time()
                    sparse = self._query_qdrant(
                        active,
                        {"indices": sparse_vec.indices, "values": sparse_vec.values},
                        scope.sparse_vector_name,
                        query_limit,
                        search_filters,
                        "sparse",
                        element_type=kind,
                    )
                    stage_latency["sparse_ms"] = round((time.time() - query_started) * 1000.0, 2)
            channels: Dict[str, List[Dict[str, Any]]] = {"dense": dense, "sparse": sparse}
            weights = {"sparse": scope.sparse_weight}
            if scope.collapse_by:
                query_started = time.time()
                parts = self._query_qdrant(
                    active, query_vector, scope.dense_vector_name, query_limit * 3, search_filters, "elements", element_type="element"
                )
                channels["elements"] = _pages_of_elements(parts, scope.collapse_by)
                weights["elements"] = scope.element_weight
                stage_latency["elements_ms"] = round((time.time() - query_started) * 1000.0, 2)
            if trace_enabled:
                trace["dense"] = {
                    "enabled": True,
                    "limit": int(query_limit),
                    "candidates": _retrieval_trace_rows(dense),
                }
                trace["sparse"] = {
                    "enabled": bool(use_sparse),
                    "limit": int(query_limit),
                    "candidates": _retrieval_trace_rows(sparse),
                    "disabled_reason": None if use_sparse else "scope_sparse_weight_zero",
                }
                if scope.collapse_by:
                    trace["elements"] = {
                        "enabled": True,
                        "limit": int(query_limit * 3),
                        "candidates": _retrieval_trace_rows(parts),
                    }
            fusion_started = time.time()
            fused = self._rrf_fusion(channels, k=60, weights=weights)
            stage_latency["fusion_ms"] = round((time.time() - fusion_started) * 1000.0, 2)
            if trace_enabled:
                trace["fusion"] = {
                    "candidate_count_before_final_cutoff": len(fused),
                    "candidates": _retrieval_trace_rows(fused),
                    "truncated_candidate_ids": [
                        str(row.get("candidate_id") or row.get("id") or "") for row in fused[k_limit:]
                    ],
                }
                if m27_full_fusion_pool:
                    trace["m27_selection_pool"] = {
                        "policy": "full_existing_fusion_pool_v1",
                        "candidate_count": min(20, len(fused)),
                        "candidate_ids": [
                            str(row.get("candidate_id") or row.get("id") or "")
                            for row in fused[:20]
                        ],
                    }
            if scope.collapse_by:
                resolve_started = time.time()
                fused = self._resolve_to_parents(fused[:query_limit], active, search_filters)
                stage_latency["parent_resolution_ms"] = round((time.time() - resolve_started) * 1000.0, 2)
            # M27 retains only the candidates already present in the existing
            # top-10 dense/sparse channel union. It adds no search channel or
            # query and leaves the default final-K cut unchanged.
            final = fused[:20] if m27_full_fusion_pool else fused[:query_limit]
            if search_images and not scope.collapse_by and scope.modality in _PICTURE_AND_TEXT_CORPORA:
                final = self._add_image_candidates(final, active, query_vector, scope, search_filters)
            if trace_enabled:
                trace["stage_latency_ms"] = stage_latency
                trace["final_retrieval"] = {
                    "candidate_count": len(final),
                    "candidates": _retrieval_trace_rows(final),
                }
                self._m15f_last_retrieval_trace = trace
                retrieval_info["retrieval_trace"] = trace
            return final
        except ExecutionStopped:
            raise
        except Exception as exc:
            # A contract/authorization/index mismatch is never allowed to
            # silently fall back to another corpus, even for the historical
            # default path.  Only transport/model failures may use the legacy
            # degraded MiniLM fallback where the scope explicitly permits it.
            if isinstance(exc, CorpusScopeError) or not scope.allow_degraded_fallback:
                logger.error("Scoped corpus retrieval failed without fallback: %s", exc)
                raise
            logger.warning("Qwen document retrieval unavailable; using explicit degraded local fallback: %s", exc)
            try:
                hits = self.document_search_engine.search_hybrid(
                    query=query, top_k=k_limit, filters=search_filters if search_filters else None
                )
                return [self._chunk_to_candidate(h.chunk, float(h.score), "local_degraded") for h in hits]
            except Exception as fallback_exc:
                logger.error("Document retrieval fallback failed: %s", fallback_exc)
                raise RetrievalUnavailableError.from_exception(fallback_exc, "document_fallback", scope.collection_name) from fallback_exc

    def _retrieve_media_text_channel(
        self, query: str, top_k: int = 20, filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        index_filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        return self._retrieve_qdrant_media(query, "p28f_text", "text_dense", top_k=top_k, filters=index_filters)

    def _retrieve_scoped_text_channel(
        self,
        query: str,
        corpus_scope: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
        document_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve a text/table channel from an explicitly authorized scope.

        This is used only by an opt-in M16-J evaluation plan. It reuses the
        production document dense+sparse retrieval implementation and keeps
        the scope's Qdrant collection and payload authorization contract; the
        historical default text channel remains ``p28f_text``.
        """
        scope = self.corpus_registry.resolve(corpus_scope)
        if scope.modality not in {"text", "text_and_visual_documents"}:
            raise CorpusScopeError(
                f"scope '{corpus_scope}' is not a text/table retrieval scope",
                "CORPUS_MODALITY_MISMATCH",
            )
        index_filters = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
        candidates = self._retrieve_document_candidates(
            query,
            document_ids,
            index_filters,
            top_k=top_k,
            corpus_scope=corpus_scope,
            search_images=False,  # this is a plan's text channel; pictures have a channel of their own
        )
        normalized: List[Dict[str, Any]] = []
        for candidate in candidates:
            item = dict(candidate)
            metadata = dict(item.get("metadata") or {})
            metadata["m15b_channel"] = "text"
            metadata["m15b_collection"] = scope.collection_name
            metadata["evidence_modalities"] = ["text"]
            metadata.setdefault("evidence_reference", str(item.get("candidate_id") or item.get("id") or ""))
            metadata.setdefault("acl_status", "inherited_from_authorized_channel")
            metadata.setdefault("license_status", "preserved_from_index_or_scope")
            item["metadata"] = metadata
            item["channel"] = "text"
            item["retrieval_tracks"] = list(dict.fromkeys([*(item.get("retrieval_tracks") or []), "text"]))
            normalized.append(item)
        return normalized

    def _retrieve_transcript_channel(
        self,
        query: str,
        corpus_scope: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """The recognised speech of one audio or video corpus, searched as text."""
        scope = self.corpus_registry.resolve(corpus_scope)
        if not scope.transcript_vector_name:
            return []
        index_filters = {key: value for key, value in (filters or {}).items() if key != "p30c_task"}
        return self._retrieve_qdrant_media(
            query, scope.collection_name, "transcript", top_k=top_k,
            vector_name=scope.transcript_vector_name, filters=index_filters,
        )

    def _retrieve_media_visual_channel(
        self,
        query: str,
        image: Optional[str] = None,
        video: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
        corpus_scope: Optional[str] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        task_hint = self._task_hint(filters)
        index_filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        if corpus_scope:
            scoped = self.corpus_registry.resolve(corpus_scope)
            if scoped.modality in {"image", "video"}:
                return self._retrieve_qdrant_media(
                    query, scoped.collection_name, "scoped_visual", image=image,
                    top_k=top_k, vector_name=scoped.dense_vector_name, filters=index_filters,
                    instruction=scoped.query_instruction,
                )
        if video or task_hint in {"video_retrieval", "temporal_localization"}:
            collection = "eval_p3_video_v0001"
            return self._retrieve_qdrant_media(query, collection, "video_dense", top_k=top_k, filters=index_filters)
        if task_hint == "image_retrieval":
            collection = "eval_p3_images_v0001"
        else:
            collection = "p28f_general_multimodal" if image else "p28f_visual_docs"
        return self._retrieve_qdrant_media(query, collection, "visual_dense", image=image, top_k=top_k, filters=index_filters)

    def _retrieve_media_audio_channel(
        self,
        query: str,
        audio: Optional[str] = None,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        corpus_scope: Optional[str] = None,
        retrieval_info: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        filters = {k: v for k, v in (filters or {}).items() if k != "p30c_task"}
        selected_collection = self.native_audio.collection
        # Validate the selected scope outside the availability fallback.  A
        # mismatched isolated scope must never silently query p28f_audio (a
        # different vector contract and authorization surface).
        if corpus_scope is not None:
            scoped = self.corpus_registry.resolve(corpus_scope)
            if scoped.modality != "audio":
                raise CorpusScopeError(f"corpus scope '{corpus_scope}' is not an audio scope", "CORPUS_MODALITY_MISMATCH")
            prototype_audio_scope = scoped.serving_role == "prototype_ingested_corpus"
            if scoped.collection_name != self.native_audio.collection and not prototype_audio_scope:
                raise CorpusScopeError(
                    "selected audio scope does not match the configured native audio collection", "CORPUS_COLLECTION_MISMATCH"
                )
            if getattr(scoped, "dense_vector_name", None) != "audio_native" or getattr(scoped, "dense_dim", None) != 512:
                raise CorpusScopeError(
                    "selected audio scope does not match the native audio vector contract", "CORPUS_COLLECTION_MISMATCH"
                )
            # Equal dimensions do not make vectors comparable: the scope must
            # declare the encoder and revision that serve the query.
            if (
                getattr(scoped, "dense_model", None) != NativeAudioRetriever.MODEL_ID
                or getattr(scoped, "dense_revision", None) != NativeAudioRetriever.MODEL_REVISION
            ):
                raise CorpusScopeError(
                    f"audio scope '{corpus_scope}' does not match the configured native audio encoder",
                    "CORPUS_AUDIO_CONTRACT_UNSUPPORTED",
                )
            selected_collection = scoped.collection_name
            if filters:
                raise CorpusScopeError("Native audio cannot enforce the requested source filters", "CORPUS_FILTER_UNSUPPORTED")
        # Only the historical unscoped path permits the indexed fallback.
        # Keep it outside the native try: failure here must not dispatch twice.
        if filters:
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("LEGACY_AUDIO_FILTERED_SCOPE:p28f_audio")
            return self._retrieve_qdrant_media(query, "p28f_audio", "audio_dense", top_k=top_k, filters=filters)
        try:
            collection = selected_collection
            if audio and not audio.startswith("data:") and Path(audio).exists():
                if collection == self.native_audio.collection:
                    return self.native_audio.search_audio(audio, top_k=top_k)
                return self.native_audio.search_audio(audio, top_k=top_k, collection_name=collection)
            if collection == self.native_audio.collection:
                return self.native_audio.search_text(query, top_k=top_k)
            return self.native_audio.search_text(query, top_k=top_k, collection_name=collection)
        except ExecutionStopped:
            raise
        except Exception as exc:
            if corpus_scope is not None:
                raise RetrievalUnavailableError.from_exception(exc, "NativeAudio", selected_collection) from exc
            logger.warning("Native audio retrieval unavailable; using indexed multimodal audio fallback: %s", exc)
            if retrieval_info is not None:
                retrieval_info.setdefault("fallbacks", []).append("LEGACY_AUDIO_SCOPE_FALLBACK:p28f_audio")
            return self._retrieve_qdrant_media(query, "p28f_audio", "audio_dense", top_k=top_k, filters=filters)

    def _retrieve_qdrant_media(
        self,
        query: str,
        collection: str,
        channel: str,
        image: Optional[str] = None,
        top_k: int = 20,
        vector_name: str = "dense_multimodal",
        instruction: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        try:
            if image:
                vector = self._embed_multimodal_query(query, image)
            else:
                vector = self._embed_query(query, instruction=instruction)
            return self._query_qdrant(collection, vector, vector_name, top_k, filters, channel)
        except ExecutionStopped:
            raise
        except Exception as exc:
            logger.warning("Qdrant media retrieval failed for %s: %s", collection, exc)
            raise RetrievalUnavailableError.from_exception(exc, "media_retrieval", collection) from exc

    def _query_qdrant(
        self,
        collection: str,
        vector: Any,
        vector_name: str,
        top_k: int,
        filters: Optional[Dict[str, Any]],
        channel: str,
        element_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search one vector of ``collection``; ``element_type`` "page" or "element" restricts a corpus of pages and their elements."""
        engine = self._ensure_document_search_engine(collection)
        if isinstance(vector, dict) and "indices" in vector and "values" in vector:
            from qdrant_client import models

            vector = models.SparseVector(
                indices=list(vector["indices"]),
                values=list(vector["values"]),
            )
        q_filter = self._with_element_type(engine._build_filter(filters), element_type)
        try:
            response = engine.client.query_points(
                collection_name=collection, query=vector, using=vector_name,
                query_filter=q_filter, limit=max(1, int(top_k)),
                with_payload=True, with_vectors=False,
            )
        except Exception as exc:
            raise RetrievalUnavailableError.from_exception(exc, "Qdrant", collection) from exc
        rows = []
        for rank, point in enumerate(getattr(response, "points", response), start=1):
            row = self._payload_to_candidate(
                dict(point.payload or {}), float(point.score), channel, rank,
                point_id=point.id, collection=collection,
            )
            rows.append(row)
        return rows

    def _add_image_candidates(
        self, candidates: List[Dict[str, Any]], collection: str, query_vector: Any, scope: Any,
        filters: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Give the images of a corpus that mixes them with text a bounded place in the candidate pool.

        One vector for a short passage matches a written question better than one for an image does, so passages
        and tables can fill the whole pool.  The best few images are searched on their own and put before the
        reranker, which judges them; ``arrange_pictured`` then decides whether one of them is evidence.
        """
        written = [c for c in candidates if str(c.get("modality") or "").upper() in ("TEXT", "TABLE")]
        pictured = sum(str(c.get("modality") or "").upper() == "IMAGE" for c in candidates)
        if not written or "modality" in filters:
            return candidates
        if pictured < _IMAGE_POOL:
            found = self._query_qdrant(
                collection, query_vector, scope.dense_vector_name, _IMAGE_POOL, {**filters, "modality": "IMAGE"}, "dense"
            )
            known = {canonical_candidate_id(c) for c in candidates}
            new = [c for c in found if canonical_candidate_id(c) not in known]
            if new:  # the pool stays within what the reranker reads; the lowest ranked passages make room
                candidates = candidates[: max(0, self.max_reranked_candidates - len(new))] + new
        for candidate in candidates:
            candidate["mixed_corpus"] = True
        return candidates

    def _add_spoken_window(self, candidates: List[Dict[str, Any]], scope: Any) -> List[Dict[str, Any]]:
        """Fetch the sound segment that holds most of the most relevant speech passage, when the search did not.

        One filtered read by file and time: no vector search and no model call.  If it fails the candidates are
        returned as they were.
        """
        passage = passage_without_its_sound(candidates)
        if passage is None:
            return candidates
        start, end = (value / 1000.0 for value in candidate_milliseconds(passage))
        collection = scope.collection_name
        try:
            from qdrant_client import models

            def equals(key: str, value: Any) -> Any:
                return models.FieldCondition(key=key, match=models.MatchValue(value=value))

            wanted = models.Filter(
                must=[
                    *(equals(key, value) for key, value in (getattr(scope, "required_payload", None) or {}).items()),
                    equals("source_id", passage.get("source_id")),
                    models.FieldCondition(key="start_timestamp", range=models.Range(lt=end)),
                    models.FieldCondition(key="end_timestamp", range=models.Range(gt=start)),
                ],
                must_not=[equals("evidence_kind", TRANSCRIPT_KIND)],
            )
            points, _ = self._ensure_document_search_engine(collection).client.scroll(
                collection_name=collection, scroll_filter=wanted, limit=8, with_payload=True, with_vectors=False,
            )
            windows = [
                self._payload_to_candidate(
                    dict(point.payload or {}), 0.0, "spoken_window", len(candidates) + 1,
                    point_id=point.id, collection=collection,
                )
                for point in points
            ]
        except ExecutionStopped:
            raise
        except Exception as exc:
            logger.warning("The recording segment of a speech passage could not be read: %s", exc)
            return candidates
        known = {canonical_candidate_id(c) for c in candidates}
        fuller = [w for w in windows if canonical_candidate_id(w) not in known
                  and overlap_ms(w, passage) > held_ms(candidates, passage)]
        return [*candidates, max(fuller, key=lambda w: overlap_ms(w, passage))] if fuller else candidates

    def _ensure_document_search_engine(self, collection: Optional[str] = None) -> Any:
        """Create the Qdrant-backed engine only when a retrieval path needs it."""
        engine = getattr(self, "document_search_engine", None)
        if engine is not None:
            return engine
        try:
            engine = PersistentSearchEngine(
                alias_name="p11_vidore_v3_current",
                indices_dir=runtime_indices_dir(INDICES_DIR),
            )
        except Exception as exc:
            logger.error("PersistentSearchEngine initialization failed: %s", exc)
            raise RetrievalUnavailableError.from_exception(
                exc, "Qdrant", collection or "document_search_engine"
            ) from exc
        self.document_search_engine = engine
        return engine

    @staticmethod
    def _with_element_type(q_filter: Any, element_type: Optional[str]) -> Any:
        """``q_filter`` narrowed to pages ("page") or to what is not a page ("element")."""
        if element_type is None:
            return q_filter
        from qdrant_client import models

        condition = models.FieldCondition(key="element_type", match=models.MatchValue(value="page"))
        must = list(getattr(q_filter, "must", None) or [])
        must_not = list(getattr(q_filter, "must_not", None) or [])
        if element_type == "page":
            must.append(condition)
        else:
            must_not.append(condition)
        return models.Filter(must=must or None, must_not=must_not or None)

    def _resolve_to_parents(self, candidates: List[Dict[str, Any]], collection: str,
                            filters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Fill in the page of each candidate that stands for one (an element that matched).

        Elements are searched so that a figure, a table or a sentence in a long
        page can bring its page forward; what is reranked, shown to the
        reasoner and cited is the whole page.  The page is read with the same
        filters as the search (document, access scope), and a candidate whose
        page those filters exclude is dropped: expanding from an element never
        reaches what the request may not see.
        """
        missing = {str(c.get("metadata", {}).get("parent_id")): c for c in candidates
                   if not c.get("content") and c.get("metadata", {}).get("parent_id")}
        if not missing:
            return candidates
        from qdrant_client import models

        engine = self.document_search_engine
        base = engine._build_filter({k: v for k, v in (filters or {}).items() if k != "parent_id"})
        must = list(getattr(base, "must", None) or []) + [
            models.FieldCondition(key="item_id", match=models.MatchAny(any=list(missing)))
        ]
        if filters and "parent_id" in filters:  # the restriction by document, applied to the page itself
            allowed = filters["parent_id"] if isinstance(filters["parent_id"], list) else [filters["parent_id"]]
            must.append(models.FieldCondition(key="item_id", match=models.MatchAny(any=allowed)))
        try:
            points, _ = engine.client.scroll(
                collection_name=collection, scroll_filter=models.Filter(must=must, must_not=getattr(base, "must_not", None)),
                limit=len(missing), with_payload=True, with_vectors=False,
            )
        except Exception as exc:  # without the pages, only what already has content is used
            logger.warning("Could not load the pages of matched elements (%s)", exc)
            return [c for c in candidates if c.get("content")]
        pages = {str((point.payload or {}).get("item_id")): point for point in points}
        resolved = []
        for candidate in candidates:
            parent = str(candidate.get("metadata", {}).get("parent_id") or "")
            if candidate.get("content") or parent not in missing:
                resolved.append(candidate)
                continue
            point = pages.get(parent)
            if point is None:
                continue  # not readable under the request's filters
            page = self._payload_to_candidate(
                dict(point.payload or {}), float(candidate.get("score", 0.0)), str(candidate.get("channel", "dense")),
                int(candidate.get("first_stage_rank") or 1), point_id=point.id, collection=collection,
            )
            for key in ("score", "first_stage_rank", "first_stage_scores", "first_stage_ranks", "retrieval_tracks", "channel",
                        "rrf_score", "rrf_rank", "dense_score", "sparse_score"):
                if key in candidate:
                    page[key] = candidate[key]
            page["metadata"] = {**page.get("metadata", {}), **{k: v for k, v in candidate["metadata"].items() if k.startswith("matched_")}}
            resolved.append(page)
        return resolved

    def _payload_to_candidate(
        self,
        payload: Dict[str, Any],
        score: float,
        channel: str,
        rank: int,
        point_id: Any = None,
        collection: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload_id = str(payload.get("item_id") or payload.get("candidate_id") or "").strip()
        # p28f_text contains repeated MED-* payload IDs for distinct text
        # points. Use the persistent Qdrant point identity for that collection
        # so RRF cannot collapse unrelated text candidates.
        if collection == "p28f_text" and point_id is not None:
            cid = f"p28f_text_point_{point_id}"
        else:
            cid = payload_id or str(point_id or "").strip()
        if not cid:
            raise ValueError("Qdrant payload has no persistent item_id/candidate_id")
        modality = str(payload.get("modality") or "TEXT").upper()
        source = payload.get("source_id") or payload.get("source_name") or payload.get("dataset") or cid
        metadata = dict(payload.get("metadata") or {})
        # Payload-level and nested metadata path strings are untrusted aliases.
        # Resolve them once under the configured media roots, then retain only
        # the checked top-level candidate paths below.
        nested_path_values = {key: metadata.pop(key, None) for key in _MEDIA_PATH_METADATA_KEYS}
        if payload_id and payload_id != cid:
            metadata["payload_item_id"] = payload_id
        metadata.update({
            k: v for k, v in payload.items()
            if k not in {"text", "content_text", "ocr_text", "asr_transcript", "metadata"}
            and k not in _MEDIA_PATH_METADATA_KEYS
        })
        image_refs = [("image_path", payload.get("image_path") or nested_path_values.get("image_path"))]
        for field_name, value in (("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
                                  ("media_path", payload.get("media_path") or nested_path_values.get("media_path"))):
            if value and Path(str(value)).suffix.lower() in _IMAGE_SUFFIXES:
                image_refs.append((field_name, value))
        image_path, image_state = self._choose_checked_media_reference(image_refs)
        if not image_path and cid.startswith("vidore_"):
            fallback_image, fallback_state = self._choose_checked_media_reference([
                ("internal_cache", str(ROOT / "data" / "vidore_cache" / "images" / f"{cid}.jpg"))
            ])
            if fallback_image:
                image_path, image_state = fallback_image, fallback_state
            elif image_state.get("authorization") == "NOT_DECLARED":
                image_state = fallback_state
        audio_path = None
        audio_state = {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"}
        if modality == "AUDIO":
            audio_path, audio_state = self._choose_checked_media_reference([
                ("audio_path", payload.get("audio_path") or nested_path_values.get("audio_path")),
                ("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
            ])
        video_path = None
        video_state = {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"}
        if modality in {"VIDEO", "VIDEO_SEGMENT"}:
            video_path, video_state = self._choose_checked_media_reference([
                ("video_path", payload.get("video_path") or nested_path_values.get("video_path")),
                ("asset_path", payload.get("asset_path") or nested_path_values.get("asset_path")),
            ])
        raw_frames = payload.get("frame_paths") or nested_path_values.get("frame_paths") or nested_path_values.get("frame_references") or []
        frame_paths: List[str] = []
        frame_states: List[Dict[str, str]] = []
        for frame in raw_frames:
            approved_frame, frame_state = self._choose_checked_media_reference([("frame_path", str(frame))])
            if approved_frame:
                frame_paths.append(approved_frame)
            frame_states.append(frame_state)
        frames_state = {
            "authorization": "ALLOWED" if frame_paths else (
                "DENIED" if any(item.get("authorization") == "DENIED" for item in frame_states) else "NOT_DECLARED"
            ),
            "availability": "PRESENT" if frame_paths else (
                "MISSING" if any(item.get("availability") == "MISSING" for item in frame_states) else "NOT_PRESENT"
            ),
            "available_count": str(len(frame_paths)),
            "rejected_count": str(sum(item.get("authorization") == "DENIED" for item in frame_states)),
        }
        media_integrity = {
            "image": image_state,
            "audio": audio_state,
            "video": video_state,
            "frames": frames_state,
            "provider_consumption": "UNOBSERVABLE",
        }
        metadata["media_integrity"] = media_integrity
        # Segment indexes persist frames and timestamps, while the temporal
        # reasoner needs the source video. Recover it from the stable video ID
        # only; evaluation annotations are never consulted at serving time.
        if modality == "VIDEO_SEGMENT" and (not video_path or not Path(video_path).exists()):
            video_id = str(payload.get("video_id") or cid.split("_seg_", 1)[0])
            source_video = ROOT / "eval" / "benchmarks" / "msrvtt_video" / "videos" / f"{video_id}.mp4"
            authorized_video, fallback_state = self._choose_checked_media_reference([("internal_video_cache", str(source_video))])
            if authorized_video:
                video_path = authorized_video
                video_state = fallback_state
            elif video_state.get("authorization") == "NOT_DECLARED":
                video_state = fallback_state
            metadata["media_integrity"]["video"] = video_state
        row = {
            "id": cid,
            "candidate_id": cid,
            "source_id": source,
            "content": payload.get("text") or payload.get("content_text") or payload.get("ocr_text") or payload.get("asr_transcript") or "",
            "page": payload.get("page_number"),
            "start_ms": _to_ms(payload.get("start_timestamp")),
            "end_ms": _to_ms(payload.get("end_timestamp")),
            "modality": modality,
            "image_path": image_path,
            "audio_path": audio_path,
            "video_path": video_path,
            "frame_paths": frame_paths,
            "ocr_text": payload.get("ocr_text") or "",
            "asr_transcript": payload.get("asr_transcript") or "",
            "score": score,
            "first_stage_rank": rank,
            "first_stage_scores": {channel: score},
            "first_stage_ranks": {channel: rank},
            "retrieval_tracks": [channel],
            "channel": channel,
            "metadata": metadata,
        }
        return row

    def _chunk_to_candidate(self, chunk: Any, score: float, channel: str) -> Dict[str, Any]:
        metadata = dict(getattr(chunk, "metadata", {}) or {})
        cid = str(getattr(chunk, "id", "") or metadata.get("item_id") or "").strip()
        if not cid:
            raise ValueError("degraded local retrieval candidate has no stable ID")
        raw_paths = {key: metadata.pop(key, None) for key in _MEDIA_PATH_METADATA_KEYS}
        modality = str(getattr(chunk, "modality", "TEXT")).upper()
        image_path, image_state = self._choose_checked_media_reference([
            ("image_path", raw_paths.get("image_path")),
            ("asset_path", raw_paths.get("asset_path"))
            if raw_paths.get("asset_path") and Path(str(raw_paths["asset_path"])).suffix.lower() in _IMAGE_SUFFIXES
            else ("asset_path", None),
        ])
        audio_path, audio_state = (None, {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"})
        if modality == "AUDIO":
            audio_path, audio_state = self._choose_checked_media_reference([
                ("audio_path", raw_paths.get("audio_path")), ("asset_path", raw_paths.get("asset_path"))
            ])
        video_path, video_state = (None, {"authorization": "NOT_DECLARED", "availability": "NOT_PRESENT", "reason_code": "NO_MEDIA_REFERENCE"})
        if modality in {"VIDEO", "VIDEO_SEGMENT"}:
            video_path, video_state = self._choose_checked_media_reference([
                ("video_path", raw_paths.get("video_path")), ("asset_path", raw_paths.get("asset_path"))
            ])
        frame_paths = []
        frame_states = []
        for frame in raw_paths.get("frame_paths") or raw_paths.get("frame_references") or []:
            approved_frame, frame_state = self._choose_checked_media_reference([("frame_path", str(frame))])
            if approved_frame:
                frame_paths.append(approved_frame)
            frame_states.append(frame_state)
        metadata["media_integrity"] = {
            "image": image_state,
            "audio": audio_state,
            "video": video_state,
            "frames": {
                "authorization": "ALLOWED" if frame_paths else (
                    "DENIED" if any(item.get("authorization") == "DENIED" for item in frame_states) else "NOT_DECLARED"
                ),
                "availability": "PRESENT" if frame_paths else (
                    "MISSING" if any(item.get("availability") == "MISSING" for item in frame_states) else "NOT_PRESENT"
                ),
                "available_count": str(len(frame_paths)),
                "rejected_count": str(sum(item.get("authorization") == "DENIED" for item in frame_states)),
            },
            "provider_consumption": "UNOBSERVABLE",
        }
        return {
            "id": cid,
            "candidate_id": cid,
            "source_id": metadata.get("source_id") or getattr(chunk, "source_name", cid),
            "content": getattr(chunk, "text", "") or "",
            "page": metadata.get("page_number"),
            "modality": modality,
            "image_path": image_path,
            "audio_path": audio_path,
            "video_path": video_path,
            "frame_paths": frame_paths,
            "score": score,
            "first_stage_rank": 1,
            "first_stage_scores": {channel: score},
            "first_stage_ranks": {channel: 1},
            "retrieval_tracks": [channel],
            "channel": channel,
            "metadata": metadata,
        }

    def _embed_multimodal_query(self, query: str, image: str) -> List[float]:
        if image.startswith("data:"):
            _, encoded = image.split(",", 1)
            item = MultimodalInputItem(text=query, image_base64=encoded, mime_type=image.split(";", 1)[0][5:] or "image/png")
        else:
            item = MultimodalInputItem(text=query, image_path=image)
        return self.gateway.embed_multimodal([item]).vectors[0]

    @staticmethod
    def _resolve_media_path(value: Any) -> Optional[str]:
        if not value:
            return None
        path = Path(str(value))
        if path.exists():
            return str(path)
        if not path.is_absolute():
            candidate = ROOT / path
            if candidate.exists():
                return str(candidate)
        return str(value)

    def _rrf_fusion(
        self,
        channel_hits: Dict[str, List[Dict[str, Any]]],
        k: int = 60,
        weights: Optional[Dict[str, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Combines channel hit rankings via Reciprocal Rank Fusion (RRF).

        ``weights`` scales a channel's contribution (default 1.0 each); a
        channel with weight 0 is left out.
        """
        rrf_scores: Dict[str, float] = {}
        candidate_map: Dict[str, Dict[str, Any]] = {}

        for ch_name, hits in channel_hits.items():
            weight = float((weights or {}).get(ch_name, 1.0))
            if weight <= 0:
                continue
            for rank_0, hit in enumerate(hits):
                cid = canonical_candidate_id(hit)
                if cid not in candidate_map:
                    candidate_map[cid] = dict(hit)
                    candidate_map[cid]["id"] = cid
                    candidate_map[cid]["candidate_id"] = cid
                else:
                    # Merge provenance and retain the richest media/text
                    # representation when multiple tracks return one asset.
                    current = candidate_map[cid]
                    for key in ("content", "image_path", "audio_path", "video_path", "frame_paths", "ocr_text", "asr_transcript"):
                        if not current.get(key) and hit.get(key):
                            current[key] = hit[key]
                    current.setdefault("metadata", {}).update(hit.get("metadata") or {})
                current = candidate_map[cid]
                current.setdefault("retrieval_tracks", [])
                current["retrieval_tracks"] = list(dict.fromkeys(current["retrieval_tracks"] + [ch_name]))
                current.setdefault("first_stage_ranks", {})[ch_name] = rank_0 + 1
                current.setdefault("first_stage_scores", {})[ch_name] = float(hit.get("score", 0.0))
                rank = rank_0 + 1
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (weight / (k + rank))

        # Sort descending
        sorted_cids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        results = []
        for rank_0, cid in enumerate(sorted_cids):
            item = dict(candidate_map[cid])
            item["rrf_score"] = round(rrf_scores[cid], 6)
            item["rrf_rank"] = rank_0 + 1
            item["first_stage_rank"] = rank_0 + 1
            item["dense_score"] = item.get("first_stage_scores", {}).get("dense")
            item["sparse_score"] = item.get("first_stage_scores", {}).get("sparse")
            results.append(item)
        return results

    @staticmethod
    def _first_stage_score_summary(
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Optional[float]]]:
        """Summarize raw first-stage scores by retrieval track for telemetry."""
        scores_by_track: Dict[str, List[float]] = {}
        for candidate in candidates:
            for track, raw_score in (candidate.get("first_stage_scores") or {}).items():
                try:
                    scores_by_track.setdefault(str(track), []).append(float(raw_score))
                except (TypeError, ValueError):
                    continue
        summary: Dict[str, Dict[str, Optional[float]]] = {}
        for track, values in scores_by_track.items():
            ordered = sorted(values, reverse=True)
            top1 = ordered[0] if ordered else None
            top2 = ordered[1] if len(ordered) > 1 else None
            summary[track] = {
                "top1": round(top1, 8) if top1 is not None else None,
                "top2": round(top2, 8) if top2 is not None else None,
                "margin": round(top1 - top2, 8) if top1 is not None and top2 is not None else None,
                "candidate_count": float(len(values)),
            }
        return summary
