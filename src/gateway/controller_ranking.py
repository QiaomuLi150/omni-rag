"""Reranking, its opt-in cache, and selecting the evidence that goes forward.

Part of ``ProductionMultimodalController`` (src/gateway/production_controller.py)."""

from __future__ import annotations

from src.gateway.controller_support import (  # noqa: F401
    Any,
    CanonicalEvidence,
    Dict,
    EvidenceCitation,
    List,
    Mapping,
    Optional,
    Path,
    ProductionRoute,
    SearchEvidence,
    Sequence,
    Tuple,
    _NAMED_BY_FILE,
    canonical_candidate_id,
    hashlib,
    json,
    logger,
    os,
    select_cross_source,
    select_evidence,
    select_source_aware,
    time,
)


class RankingMixin:
    """Reranking, its opt-in cache, and selecting the evidence that goes forward."""

    def _rerank_cache_enabled(self, image_mode: str, reranker_bypass_mode: str) -> bool:
        """Return whether the isolated M15-G6 cache may serve this request.

        The first G6 candidate is intentionally narrow: it applies only to
        text-only reranker payloads.  This keeps media bytes out of the cache
        and makes the cache key a complete representation of the model input.
        The historical path remains unchanged unless the explicit G6 flag is
        enabled.
        """
        return bool(
            getattr(self, "_m15g6_optimization", "off") == "rerank_cache"
            and getattr(self, "_rerank_result_cache_size", 0) > 0
            and image_mode == "none"
            and reranker_bypass_mode == "off"
        )

    @staticmethod
    def _rerank_cache_key(
        query: str,
        payload: Sequence[Mapping[str, Any]],
        image_mode: str,
        limit: int,
        cache_context: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Hash the complete text reranker input and serving identity.

        Candidate text/metadata and the authorized candidate IDs are included;
        a changed source revision or ACL-filtered candidate set therefore does
        not reuse an old score.  Model identity/revision are included when the
        deployment exposes them.  The digest is telemetry only.
        """
        model_identity = {
            "model": os.environ.get("RERANKER_MODEL_ID", "Qwen/Qwen3-VL-Reranker-2B"),
            "revision": os.environ.get("RERANKER_MODEL_REVISION", ""),
        }
        body = {
            "schema": "omni-rag-m15-g7-rerank-cache-key-v2",
            "query": query,
            "payload": list(payload),
            "image_mode": image_mode,
            "limit": int(limit),
            "model": model_identity,
            # A corpus revision or request ACL can change while candidate IDs
            # happen to remain equal, so bind those values explicitly.
            "context": dict(cache_context or {}),
        }
        return hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _rerank_cache_lookup(
        self,
        key: str,
        target_candidates: Sequence[Mapping[str, Any]],
    ) -> Optional[Tuple[List[Dict[str, Any]], str]]:
        with self._cache_lock:
            entry = self._rerank_result_cache.get(key)
            if entry is None:
                return None
            self._rerank_result_cache.move_to_end(key)
        current_ids = {canonical_candidate_id(candidate) for candidate in target_candidates}
        ordered_ids = [str(value) for value in entry.get("ordered_ids") or []]
        if set(ordered_ids) != current_ids:
            # Defensive collision/invalidation guard.  The full payload is in
            # the key, but a mismatched entry must never alter ranking.
            with self._cache_lock:
                self._rerank_result_cache.pop(key, None)
            return None
        by_id = {canonical_candidate_id(candidate): dict(candidate) for candidate in target_candidates}
        for candidate_id, fields in (entry.get("fields") or {}).items():
            if candidate_id in by_id:
                by_id[candidate_id].update(dict(fields))
        return [by_id[candidate_id] for candidate_id in ordered_ids], str(entry.get("status") or "APPLIED")

    def _rerank_cache_store(
        self,
        key: str,
        ranked: Sequence[Mapping[str, Any]],
        status: str,
    ) -> None:
        fields = {}
        for candidate in ranked:
            candidate_id = canonical_candidate_id(candidate)
            fields[candidate_id] = {
                name: candidate[name]
                for name in ("rerank_score", "rerank_text_score", "rerank_image_pass", "rerank_status", "rerank_rank")
                if name in candidate
            }
        entry = {
            "ordered_ids": [canonical_candidate_id(candidate) for candidate in ranked],
            "fields": fields,
            "status": status,
        }
        with self._cache_lock:
            self._rerank_result_cache[key] = entry
            self._rerank_result_cache.move_to_end(key)
            while len(self._rerank_result_cache) > self._rerank_result_cache_size:
                self._rerank_result_cache.popitem(last=False)

    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        reranker_bypass_mode: str,
        deadline_sec: float,
        max_candidates: Optional[int] = None,
        image_mode: Optional[str] = None,
        cache_observation: Optional[Dict[str, Any]] = None,
        cache_context: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], bool, str]:
        """
        Calls Qwen3-VL-Reranker-2B on :8002.
        If service unavailable or fails, gracefully falls back to RRF ranking.

        The reranker judges text and images.  A candidate it cannot judge (an
        audio clip with no text, a video segment with no frames and no text)
        keeps its first-stage position while the others are reordered around
        it, instead of disabling reranking for the whole pool.

        Page images are costly to judge (about 0.14 s each against 0.025 s for
        a page's text).  A page that comes with its text is therefore judged
        on the text first, and only the leaders are judged again with their
        images.  On the DEV document pages this ranks as well as judging every
        image (hit@1 0.52, hit@5 0.75 against 0.52, 0.74) in 1.2 s instead of
        2.8 s.  MMR_RERANK_IMAGES: ``leaders`` (default), ``all`` or ``none``.
        """
        limit = max_candidates or self.max_reranked_candidates
        candidates = [self._authorize_candidate_media(c) for c in candidates]
        if reranker_bypass_mode == "active" or not candidates:
            return candidates[:limit], False, "BYPASS_ACTIVE"

        image_mode = image_mode or getattr(self, "rerank_images", "leaders")
        leader_count = max(1, int(getattr(self, "rerank_image_leaders", 5)))
        target_candidates = [dict(c) for c in candidates[:limit]]
        unsupported: set = set()
        image_withheld: set = set()
        full_payload: Dict[str, Dict[str, Any]] = {}
        rerank_payload = []
        for candidate in target_candidates:
            cid = canonical_candidate_id(candidate)
            modality = str(candidate.get("modality") or "TEXT").upper()
            has_visual = bool(candidate.get("image_path") and Path(str(candidate["image_path"])).exists())
            has_video = bool(candidate.get("frame_paths"))
            if modality == "AUDIO" and not candidate.get("content"):
                unsupported.add(cid)
                continue
            if modality in {"VIDEO", "VIDEO_SEGMENT"} and not has_video and not candidate.get("content"):
                unsupported.add(cid)
                continue
            payload = dict(candidate)
            payload["id"] = cid
            payload["candidate_id"] = cid
            if has_visual:
                payload["modality"] = "PDF_PAGE" if modality in {"PDF_PAGE", "DOCUMENT_PAGE", "DOCUMENT_TEXT"} else "IMAGE"
            full_payload[cid] = payload
            text = str(candidate.get("ocr_text") or candidate.get("content") or candidate.get("text") or "")
            if (
                image_mode != "all" and has_visual and not has_video
                and len(text.strip()) >= self._RERANK_MIN_TEXT_CHARS
                and (image_mode == "none" or len(target_candidates) > leader_count)
            ):
                # Judged on its text first; the image is looked at only if it leads.
                payload = {k: v for k, v in payload.items() if k not in ("image_path", "media_path")}
                payload["modality"] = "TEXT"
                image_withheld.add(cid)
            rerank_payload.append(payload)

        if not rerank_payload:
            logger.info("Reranker input unsupported for all %d candidates; preserving RRF order", len(unsupported))
            for candidate in target_candidates:
                candidate["rerank_status"] = "NOT_RERANKABLE"
            # No candidate has text or a picture the reranker can judge, so none is asked and nothing failed.
            return target_candidates, False, "NOT_RERANKABLE"

        cache_key = None
        if self._rerank_cache_enabled(image_mode, reranker_bypass_mode):
            # Hash the complete authorized candidate set, not only the subset
            # accepted by the reranker. An unsupported candidate can still
            # carry ACL/source metadata whose change must invalidate reuse.
            cache_key = self._rerank_cache_key(query, target_candidates, image_mode, limit, cache_context)
            if cache_observation is not None:
                cache_observation.update({"status": "MISS", "key_sha256": cache_key})
            cached = self._rerank_cache_lookup(cache_key, target_candidates)
            if cached is not None:
                cached_ranked, cached_status = cached
                if cache_observation is not None:
                    cache_observation["status"] = "HIT"
                return cached_ranked[:limit], False, cached_status
        elif cache_observation is not None:
            cache_observation["status"] = "DISABLED"

        started = time.time()
        try:
            result = self.gateway.rerank(
                query=query,
                candidates=rerank_payload,
                top_k=len(rerank_payload),
                allow_fallback=True,
                timeout_sec=min(deadline_sec, 10.0),
            )
        except Exception as exc:
            logger.warning("Reranker :8002 call failed (%s); falling back gracefully to RRF order", exc)
            from src.gateway.native_media_integrity import runtime_gate
            gate = runtime_gate()
            if gate and gate['modes']['native_reranker']:
                raise
            for candidate in target_candidates:
                candidate["rerank_score"] = candidate.get("rrf_score", candidate.get("score", 0.0))
                candidate["rerank_status"] = "FALLBACK_SERVICE_ERROR"
                if str(candidate.get("modality") or "").upper() in {"IMAGE", "PDF_PAGE", "DOCUMENT_PAGE", "VIDEO", "VIDEO_SEGMENT"}:
                    candidate.setdefault("metadata", {}).setdefault("media_integrity", {})["reranker"] = {
                        "status": "PROVIDER_ERROR",
                        "reason_code": "RERANKER_UNAVAILABLE",
                        "provider_consumption": "UNOBSERVABLE",
                    }
            return target_candidates, True, "FALLBACK_SERVICE_ERROR"

        service_status = "FALLBACK_SERVICE_ERROR" if result.degraded else "APPLIED"
        from src.gateway.native_media_integrity import runtime_gate, require
        gate = runtime_gate()
        if gate and gate['modes']['native_reranker']:
            require(not result.degraded, 'required_native_reranker_fallback')
        original_by_id = {canonical_candidate_id(c): c for c in target_candidates}
        ordered_supported: List[Dict[str, Any]] = []
        returned_ids: set = set()
        for scored in result.candidates:
            cid = str(scored.id)
            original = original_by_id.get(cid)
            if original is None or cid in unsupported or cid in returned_ids:
                logger.warning("Reranker returned unexpected candidate ID %s; ignoring it", cid)
                continue
            original["rerank_score"] = float(scored.score)
            original["rerank_status"] = service_status
            provider_media = (getattr(scored, "metadata", None) or {}).get("provider_native_media_serialization")
            integrity = original.setdefault("metadata", {}).setdefault("media_integrity", {})
            if provider_media is not None:
                observed = dict(provider_media)
                if cid in image_withheld and int(observed.get("count", 0) or 0) == 0:
                    observed["status"] = "TEXT_ONLY_BY_POLICY"
                integrity["reranker"] = observed
            elif str(original.get("modality") or "").upper() in {"IMAGE", "PDF_PAGE", "DOCUMENT_PAGE"}:
                integrity["reranker"] = {
                    "status": "PROVIDER_OBSERVATION_UNAVAILABLE",
                    "provider_consumption": "UNOBSERVABLE",
                }
            ordered_supported.append(original)
            returned_ids.add(cid)
        # Anything the service did not score keeps its first-stage order, after the scored ones.
        for candidate in target_candidates:
            cid = canonical_candidate_id(candidate)
            if cid not in returned_ids and cid not in unsupported:
                candidate["rerank_score"] = candidate.get("rrf_score", candidate.get("score", 0.0))
                candidate["rerank_status"] = "FALLBACK_SERVICE_ERROR"
                ordered_supported.append(candidate)

        # Second look at the leaders, this time with their page images.
        leaders = ordered_supported[:leader_count]
        if (
            image_mode == "leaders" and not result.degraded
            and any(canonical_candidate_id(c) in image_withheld for c in leaders)
        ):
            remaining = deadline_sec - (time.time() - started)
            try:
                if remaining <= 0.5:
                    raise TimeoutError("no time left for the image pass")
                second = self.gateway.rerank(
                    query=query,
                    candidates=[full_payload[canonical_candidate_id(c)] for c in leaders],
                    top_k=len(leaders),
                    allow_fallback=True,
                    timeout_sec=min(remaining, 10.0),
                )
                if second.degraded:
                    raise RuntimeError("degraded reranker response")
                by_id = {canonical_candidate_id(c): c for c in leaders}
                rescored: List[Dict[str, Any]] = []
                for scored in second.candidates:
                    leader = by_id.pop(str(scored.id), None)
                    if leader is not None:
                        leader["rerank_text_score"] = leader.get("rerank_score")
                        leader["rerank_score"] = float(scored.score)
                        leader["rerank_image_pass"] = True
                        provider_media = (getattr(scored, "metadata", None) or {}).get("provider_native_media_serialization")
                        if provider_media is not None:
                            leader.setdefault("metadata", {}).setdefault("media_integrity", {})["reranker"] = dict(provider_media)
                        rescored.append(leader)
                rescored.extend(by_id.values())
                ordered_supported = rescored + ordered_supported[len(leaders):]
            except Exception as exc:
                # The text ranking stands; it is nearly as good.
                logger.warning("Image pass of the reranker skipped (%s); keeping the text ranking", exc)

        # Unjudged candidates stay in their slots; reranked ones fill the rest in order.
        supported_iter = iter(ordered_supported)
        merged: List[Dict[str, Any]] = []
        for candidate in target_candidates:
            if canonical_candidate_id(candidate) in unsupported:
                candidate["rerank_status"] = "NOT_RERANKABLE"
                merged.append(candidate)
            else:
                merged.append(next(supported_iter))
        for rank, candidate in enumerate(merged, start=1):
            candidate["rerank_rank"] = rank

        if result.degraded:
            return merged[:limit], True, "FALLBACK_SERVICE_ERROR"
        status = "APPLIED_PARTIAL" if unsupported else "APPLIED"
        if cache_key is not None:
            self._rerank_cache_store(cache_key, merged[:limit], status)
        return merged[:limit], False, status

    # =========================================================================
    # Evidence Assembly & Bounding (Section 12)
    # =========================================================================

    def _assemble_evidence(
        self,
        candidates: List[Dict[str, Any]],
        route: ProductionRoute,
        max_segments: Optional[int] = None,
        query: str = "",
        evidence_selector: str = "vanilla",
        mmr_lambda: float = 0.7,
        redundancy_threshold: float = 0.45,
        max_siblings_per_doc: int = 2,
        fixed_candidate_ids: Optional[Sequence[str]] = None,
        required_modalities: Optional[Sequence[str]] = None,
        native_image_limit: int = 1,
        selection_diagnostics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[SearchEvidence], List[EvidenceCitation]]:
        """Builds structured SearchEvidence and EvidenceCitation items bounded by max_evidence_segments."""
        evidence_items: List[SearchEvidence] = []
        citations: List[EvidenceCitation] = []
        limit = max_segments or self.max_evidence_segments
        candidates = [self._authorize_candidate_media(c) for c in candidates]

        # Apply diversity selector if configured for document route
        if fixed_candidate_ids:
            by_id = {canonical_candidate_id(candidate): candidate for candidate in candidates}
            top_candidates = [by_id[str(candidate_id)] for candidate_id in fixed_candidate_ids]
            if selection_diagnostics is not None:
                selection_diagnostics.update({
                    "policy": "fixed_replay_ids",
                    "budget": min(int(limit), 5),
                    "selected": [
                        {"candidate_id": str(candidate_id), "reason": "fixed_replay_id"}
                        for candidate_id in fixed_candidate_ids
                    ],
                    "excluded": [],
                    "capacity_refusals": [],
                })
        elif evidence_selector == "source_aware":
            top_candidates, diagnostics = select_source_aware(
                candidates=candidates,
                query=query,
                limit=limit,
                required_modalities={str(value).lower() for value in (required_modalities or [])},
                native_image_limit=native_image_limit,
            )
            if selection_diagnostics is not None:
                selection_diagnostics.update(diagnostics)
        elif evidence_selector in {"cross_source", "m27_cross_source_text"}:
            top_candidates, diagnostics = select_cross_source(
                candidates=candidates,
                query=query,
                limit=limit,
                required_modalities={str(value).lower() for value in (required_modalities or [])},
                native_image_limit=native_image_limit,
            )
            if selection_diagnostics is not None:
                selection_diagnostics.update(diagnostics)
        elif route == ProductionRoute.QWEN_TEXT and evidence_selector != "vanilla":
            top_candidates = select_evidence(
                candidates=candidates,
                query=query,
                selector_type=evidence_selector,
                limit=limit,
                mmr_lambda=mmr_lambda,
                redundancy_threshold=redundancy_threshold,
                max_siblings_per_doc=max_siblings_per_doc,
            )
        else:
            top_candidates = candidates[:limit]

        for idx, c in enumerate(top_candidates):
            canonical = CanonicalEvidence.from_candidate(c, fallback_rank=idx + 1)
            ev_id = canonical.candidate_id
            source = canonical.source_document_id or canonical.candidate_id
            page = canonical.page_number
            file_name = None
            if canonical.modality in _NAMED_BY_FILE:
                # A recording or video is named by its file; its ID says nothing to a reader of the citation.
                named = (c.get("source_name") or canonical.metadata.get("source_name")
                         or canonical.metadata.get("asset_filename"))
                file_name = Path(str(named)).name if named else None
            start_ts = canonical.start_ms / 1000.0 if canonical.start_ms is not None else None
            end_ts = canonical.end_ms / 1000.0 if canonical.end_ms is not None else None

            meta_dict = dict(canonical.metadata)
            meta_dict.update({
                "source_id": source,
                "page": page,
                "start_timestamp": start_ts,
                "end_timestamp": end_ts,
                "modality": canonical.modality,
                "route": route.value,
                "anchor_page": c.get("anchor_page", page),
                "expansion_relation": c.get("expansion_relation", "SELF"),
                "expanded": bool(c.get("expanded", False)),
                "original_rank": c.get("original_rank"),
                "citation_token": canonical.citation_token,
                "image_path": canonical.image_path,
                "audio_path": canonical.audio_path,
                "video_path": canonical.video_path,
                "frame_paths": canonical.frame_references,
                "dense_score": canonical.dense_score,
                "sparse_score": canonical.sparse_score,
                "rrf_score": canonical.rrf_score,
                "first_stage_ranks": canonical.first_stage_ranks,
                "first_stage_scores": canonical.first_stage_scores,
                "retrieval_tracks": canonical.retrieval_tracks,
                "rerank_rank": c.get("rerank_rank"),
                "rerank_status": c.get("rerank_status", "UNKNOWN"),
            })

            if os.environ.get('MMR_M16W_SOURCE_BINDING', '0').lower() in {'1', 'true', 'yes', 'on'}:
                # Preserve the retrieval-provided title separately from the
                # stable source identity used by citation authorization.
                meta_dict['reader_source_title'] = str(c.get('source_name') or c.get('title') or '')
            ev = SearchEvidence(
                evidence_id=ev_id,
                candidate_id=canonical.candidate_id,
                source_id=source,
                source_name=file_name or source,
                modality=canonical.modality,
                text=canonical.text or "",
                page_number=page,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                image_path=canonical.image_path,
                frame_references=canonical.frame_references,
                first_stage_rank=canonical.first_stage_rank or idx + 1,
                reranker_score=float(canonical.reranker_score if canonical.reranker_score is not None else canonical.rrf_score or c.get("score", 0.0)),
                citation_token=canonical.citation_token,
                dense_score=canonical.dense_score,
                sparse_score=canonical.sparse_score,
                rrf_score=canonical.rrf_score,
                retrieval_tracks=canonical.retrieval_tracks,
                metadata=meta_dict,
            )
            evidence_items.append(ev)

            cit = EvidenceCitation(
                citation_id=canonical.candidate_id,
                evidence_id=ev_id,
                source_name=file_name or source,
                stable_source_id=source if file_name else None,
                page=page,
                start_timestamp=start_ts,
                end_timestamp=end_ts,
                modality=canonical.modality,
                candidate_id=canonical.candidate_id,
                citation_token=canonical.citation_token,
                citation_valid=None,
            )
            citations.append(cit)

        return evidence_items, citations
