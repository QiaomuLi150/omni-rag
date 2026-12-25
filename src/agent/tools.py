from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.gateway.base import encode_image_to_data_uri, validate_media_url_security
from src.gateway.model_gateway import ModelGateway
from src.search.bm25 import BM25Model
from src.search.engine import PersistentSearchEngine
from src.search.qdrant_service import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, PersistentQdrantService

from .schemas import AgentActionType, CorpusCapabilities, InspectionObservation, InspectionStatus, SearchEvidence
from .signals import (
    FusionFeatures,
    RerankFeatures,
    RetrievalFeatures,
    compute_jaccard_at_k,
    compute_normalized_entropy,
    compute_overlap_at_k,
    compute_rank_movements,
    compute_rbo,
    safe_coefficient_of_variation,
    safe_margin,
    safe_mean,
    safe_spread,
    safe_std,
)
from .state import AgentState

logger = logging.getLogger("agent_tools")

ROOT = Path(__file__).resolve().parent.parent.parent


class ToolExecutionError(RuntimeError):
    """Raised when a search or inspection tool encounters an unrecoverable failure."""
    pass


class ToolRegistry:
    """
    Typed registry of bounded search and inspection tools.
    Provides strict argument validation, input bounds checking, and security enforcement.
    """

    def __init__(
        self,
        gateway: Optional[ModelGateway] = None,
        search_engine: Optional[PersistentSearchEngine] = None,
        qdrant_client: Optional[QdrantClient] = None,
        record_signals: bool = False,
    ):
        self.gateway = gateway or ModelGateway()
        self.search_engine = search_engine or PersistentSearchEngine()
        self.qdrant_client = qdrant_client or self.search_engine.client
        self.record_signals: bool = record_signals
        self.first_stage_k_override: Optional[int] = None
        self.rerank_k_override: Optional[int] = None
        self.last_search_signals: Optional[Dict[str, Any]] = None

        # Descriptions of enabled tools
        self.tool_definitions = {
            "search_text": {
                "action": AgentActionType.SEARCH_TEXT,
                "description": "Hybrid dense MiniLM + BM25 RRF search followed by Qwen3-VL reranking on text corpus.",
                "parameters": {"query": "str", "top_k": "int (optional, default 20)", "filters": "dict (optional)"},
            },
            "search_lexical": {
                "action": AgentActionType.SEARCH_LEXICAL,
                "description": "Pure BM25 keyword search for rare acronyms, codes, exact identifiers, and literal terms.",
                "parameters": {"query": "str", "top_k": "int (optional, default 10)", "filters": "dict (optional)"},
            },
            "search_multimodal": {
                "action": AgentActionType.SEARCH_MULTIMODAL,
                "description": "Multimodal retrieval across images and PDF pages using Qwen dense + MiniLM + BM25 RRF.",
                "parameters": {"query": "str", "top_k": "int (optional, default 10)", "allowed_modalities": "list (optional)"},
            },
            "search_video": {
                "action": AgentActionType.SEARCH_VIDEO,
                "description": "Temporal video segment retrieval preserving timestamps, frame references, and ASR transcript.",
                "parameters": {"query": "str", "top_k": "int (optional, default 20)"},
            },
            "inspect_image": {
                "action": AgentActionType.INSPECT_IMAGE,
                "description": "Visual VLM inspection of a candidate image already present in state candidate_evidence.",
                "parameters": {"candidate_id": "str", "question": "str"},
            },
            "inspect_page": {
                "action": AgentActionType.INSPECT_PAGE,
                "description": "Visual VLM inspection of a rendered document page candidate already present in state candidate_evidence.",
                "parameters": {"candidate_id": "str", "question": "str"},
            },
            "inspect_video_segment": {
                "action": AgentActionType.INSPECT_VIDEO_SEGMENT,
                "description": "Temporal VLM inspection of video segment frames and transcript already present in state.",
                "parameters": {"candidate_id": "str", "question": "str"},
            },
        }

    def get_capabilities(self) -> CorpusCapabilities:
        """
        Expose available modalities and search tools from this environment's registry.
        Environment-level capability manifest completely free of benchmark labels.
        """
        return CorpusCapabilities(
            available_modalities=["TEXT", "PDF_PAGE", "IMAGE", "VIDEO_SEGMENT"],
            available_search_tools=list(self.tool_definitions.keys()),
            has_visual_pages=True,
            has_images=True,
            has_video=True,
            corpus_description="Multimodal knowledge repository with text, PDF document pages, images, and video segments.",
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {"name": name, **info}
            for name, info in self.tool_definitions.items()
        ]

    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate tool name and inputs against bounds and type schemas."""
        if tool_name not in self.tool_definitions:
            return False, f"Unknown tool '{tool_name}'. Allowed tools: {list(self.tool_definitions.keys())}"

        if not isinstance(arguments, dict):
            return False, f"Tool arguments must be a dictionary, got {type(arguments)}"

        # Common input bounds
        query = arguments.get("query")
        if query is not None:
            if not isinstance(query, str):
                return False, f"Query must be a string, got {type(query)}"
            if len(query.strip()) == 0:
                return False, "Query string cannot be empty"
            if len(query) > 2000:
                return False, f"Query length ({len(query)}) exceeds maximum allowed (2000 chars)"

        top_k = arguments.get("top_k")
        if top_k is not None:
            if not isinstance(top_k, int) or top_k < 1 or top_k > 100:
                return False, f"top_k must be an integer between 1 and 100, got {top_k}"

        candidate_id = arguments.get("candidate_id")
        if tool_name.startswith("inspect_"):
            if not candidate_id or not isinstance(candidate_id, str):
                return False, f"Inspection tool '{tool_name}' requires non-empty candidate_id string"
            question = arguments.get("question")
            if not question or not isinstance(question, str) or len(question.strip()) == 0:
                return False, f"Inspection tool '{tool_name}' requires non-empty question string"

        return True, None

    # =========================================================================
    # TOOL A: search_text
    # =========================================================================
    def search_text(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        timeout_sec: Optional[float] = None,
        return_signals: bool = False,
        first_stage_k_override: Optional[int] = None,
        rerank_k_override: Optional[int] = None,
    ) -> Any:
        """
        Text corpus search adhering to frozen P3.5/P4 policy:
        MiniLM + BM25 RRF (K=50 candidates) -> Qwen3-VL Reranking (top_k=20).
        When return_signals=True or self.record_signals=True, captures non-intrusive
        P10B uncertainty and agreement telemetry.
        """
        t0 = time.time()
        fs_k = first_stage_k_override or self.first_stage_k_override or 50
        rrk_k = rerank_k_override if rerank_k_override is not None else (
            self.rerank_k_override if self.rerank_k_override is not None else top_k
        )
        should_record = return_signals or self.record_signals

        # 1. First stage hybrid retrieval
        if should_record:
            fs_results, dense_results, sparse_results = self.search_engine.search_hybrid_with_signals(
                query=query,
                top_k=fs_k,
                filters=filters,
            )
        else:
            fs_results = self.search_engine.search_hybrid(
                query=query,
                top_k=fs_k,
                filters=filters,
            )
            dense_results, sparse_results = [], []

        if not fs_results:
            empty_signals = {
                "retrieval": RetrievalFeatures(),
                "fusion": FusionFeatures(),
                "rerank": RerankFeatures(),
            }
            if should_record:
                self.last_search_signals = empty_signals
            if return_signals:
                return [], empty_signals
            return []

        # Calculate pre-rerank signals if recording
        retrieval_features = RetrievalFeatures()
        fusion_features = FusionFeatures()
        if should_record:
            dense_scores = [r.score for r in dense_results]
            dense_ids = [r.chunk.chunk_id for r in dense_results]
            dense_top1 = dense_scores[0] if dense_scores else None
            dense_top2 = dense_scores[1] if len(dense_scores) > 1 else None

            sparse_scores = [r.score for r in sparse_results]
            sparse_ids = [r.chunk.chunk_id for r in sparse_results]
            sparse_top1 = sparse_scores[0] if sparse_scores else None
            sparse_top2 = sparse_scores[1] if len(sparse_scores) > 1 else None

            retrieval_features = RetrievalFeatures(
                dense_candidate_count=len(dense_results),
                sparse_candidate_count=len(sparse_results),
                dense_top1_score=dense_top1,
                dense_top2_score=dense_top2,
                dense_top1_top2_margin=safe_margin(dense_top1, dense_top2),
                dense_score_mean=safe_mean(dense_scores),
                dense_score_std=safe_std(dense_scores),
                sparse_top1_score=sparse_top1,
                sparse_top2_score=sparse_top2,
                sparse_top1_top2_margin=safe_margin(sparse_top1, sparse_top2),
                sparse_score_mean=safe_mean(sparse_scores),
                sparse_score_std=safe_std(sparse_scores),
                overlap_at_5=compute_overlap_at_k(dense_ids, sparse_ids, 5),
                overlap_at_10=compute_overlap_at_k(dense_ids, sparse_ids, 10),
                jaccard_at_5=compute_jaccard_at_k(dense_ids, sparse_ids, 5),
                jaccard_at_10=compute_jaccard_at_k(dense_ids, sparse_ids, 10),
                top1_agreement=bool(dense_ids and sparse_ids and dense_ids[0] == sparse_ids[0]),
                top3_overlap=compute_overlap_at_k(dense_ids, sparse_ids, 3),
                rank_biased_overlap_p08=compute_rbo(dense_ids, sparse_ids, p=0.8),
            )

            fused_scores = [r.score for r in fs_results]
            fused_ids = [r.chunk.chunk_id for r in fs_results]
            fused_top1 = fused_scores[0] if fused_scores else None
            fused_top2 = fused_scores[1] if len(fused_scores) > 1 else None
            fused_mean = safe_mean(fused_scores)
            fused_std = safe_std(fused_scores)

            top_in_dense = bool(fused_ids and dense_ids and fused_ids[0] in set(dense_ids))
            top_in_sparse = bool(fused_ids and sparse_ids and fused_ids[0] in set(sparse_ids))
            dual_support_count = len(set(dense_ids) & set(sparse_ids) & set(fused_ids))
            dual_support_frac = float(dual_support_count / len(fused_ids)) if fused_ids else 0.0

            fusion_features = FusionFeatures(
                fused_candidate_count=len(fs_results),
                fused_top1_score=fused_top1,
                fused_top2_score=fused_top2,
                fused_margin=safe_margin(fused_top1, fused_top2),
                fused_score_mean=fused_mean,
                fused_score_std=fused_std,
                top_candidate_supported_by_dense=top_in_dense,
                top_candidate_supported_by_sparse=top_in_sparse,
                top_candidate_supported_by_both=bool(top_in_dense and top_in_sparse),
                dual_retriever_support_fraction=round(dual_support_frac, 4),
                source_diversity=len({getattr(r.chunk, "source_name", "document") for r in fs_results}),
                modality_diversity=len({getattr(r.chunk, "modality", "TEXT") for r in fs_results}),
                normalized_score_entropy=round(compute_normalized_entropy(fused_scores), 4),
                top1_top5_spread=safe_spread(fused_top1, fused_scores[4] if len(fused_scores) > 4 else None),
                coefficient_of_variation=safe_coefficient_of_variation(fused_mean, fused_std),
            )

        # 2. Check for Profile E0 (Bypass cross-encoder reranking entirely)
        if rrk_k == 0:
            evidence_list: List[SearchEvidence] = []
            for rank_idx, res in enumerate(fs_results[:top_k], start=1):
                ev = SearchEvidence(
                    evidence_id=f"ev_txt_{uuid.uuid4().hex[:8]}",
                    candidate_id=res.chunk.chunk_id,
                    source_id=getattr(res.chunk, "source_name", "document"),
                    source_name=res.chunk.metadata.get("source_name", getattr(res.chunk, "source_name", "nfcorpus_document")),
                    modality="TEXT",
                    text=res.chunk.text,
                    retrieval_method="hybrid_minilm_bm25_rrf_unreranked",
                    first_stage_rank=rank_idx,
                    reranker_score=float(res.score),
                    metadata=res.chunk.metadata,
                    request_ids=[],
                    degraded=False,
                )
                evidence_list.append(ev)

            rerank_features = RerankFeatures(
                reranked_candidate_count=0,
                rerank_top1_score=None,
                rerank_top2_score=None,
                rerank_margin=None,
                rerank_score_mean=None,
                rerank_score_std=None,
                rerank_top5_spread=None,
                top1_changed_after_rerank=False,
                top3_set_change=0,
                rank_movement_mean=0.0,
                rank_movement_max=0,
            )
            signal_bundle = {
                "retrieval": retrieval_features,
                "fusion": fusion_features,
                "rerank": rerank_features,
            }
            if should_record:
                self.last_search_signals = signal_bundle
            if return_signals:
                return evidence_list, signal_bundle
            return evidence_list

        # 3. Standard Rerank Path via ModelGateway
        candidates_payload = []
        for rank_idx, res in enumerate(fs_results, start=1):
            candidates_payload.append({
                "candidate_id": res.chunk.chunk_id,
                "text": res.chunk.text,
                "source_id": getattr(res.chunk, "source_name", "document"),
                "source_name": res.chunk.metadata.get("source_name", getattr(res.chunk, "source_name", "nfcorpus_document")),
                "modality": "TEXT",
                "first_stage_rank": rank_idx,
                "first_stage_score": float(res.score),
                "metadata": res.chunk.metadata,
            })

        rerank_res = self.gateway.rerank(
            query=query,
            candidates=candidates_payload,
            top_k=rrk_k,
            allow_fallback=True,
            timeout_sec=timeout_sec,
        )

        rerank_features = RerankFeatures()
        if should_record:
            rrk_scores = [c.score for c in rerank_res.candidates]
            rrk_ids = [c.id for c in rerank_res.candidates]
            rrk_top1 = rrk_scores[0] if rrk_scores else None
            rrk_top2 = rrk_scores[1] if len(rrk_scores) > 1 else None
            fused_ids = [r.chunk.chunk_id for r in fs_results]
            top1_chg, top3_chg, mean_mov, max_mov = compute_rank_movements(fused_ids, rrk_ids)

            rerank_features = RerankFeatures(
                reranked_candidate_count=len(rerank_res.candidates),
                rerank_top1_score=rrk_top1,
                rerank_top2_score=rrk_top2,
                rerank_margin=safe_margin(rrk_top1, rrk_top2),
                rerank_score_mean=safe_mean(rrk_scores),
                rerank_score_std=safe_std(rrk_scores),
                rerank_top5_spread=safe_spread(rrk_top1, rrk_scores[4] if len(rrk_scores) > 4 else None),
                top1_changed_after_rerank=top1_chg,
                top3_set_change=top3_chg,
                rank_movement_mean=mean_mov,
                rank_movement_max=max_mov,
            )

        # 4. Normalize to SearchEvidence
        evidence_list: List[SearchEvidence] = []
        for scored in rerank_res.candidates:
            ev = SearchEvidence(
                evidence_id=f"ev_txt_{uuid.uuid4().hex[:8]}",
                candidate_id=scored.id,
                source_id=scored.metadata.get("source_id", scored.id),
                source_name=scored.metadata.get("source_name", "nfcorpus_document"),
                modality="TEXT",
                text=scored.content,
                retrieval_method="hybrid_minilm_bm25_rrf+qwen_rerank",
                first_stage_rank=int(scored.metadata.get("first_stage_rank", 1)),
                reranker_score=float(scored.score),
                metadata=scored.metadata,
                request_ids=[rerank_res.request_id],
                degraded=rerank_res.degraded,
            )
            evidence_list.append(ev)

        # 5. Page-Neighborhood Expansion (P17 Intervention A)
        enable_expansion = os.environ.get("ENABLE_PAGE_EXPANSION", "0") in ("1", "true", "True")
        expansion_budget = int(os.environ.get("PAGE_EXPANSION_BUDGET", "2"))
        if enable_expansion and evidence_list and expansion_budget > 0:
            evidence_list = self._expand_page_neighborhoods(
                evidence_list=evidence_list,
                query=query,
                max_additional_pages=expansion_budget,
            )

        signal_bundle = {
            "retrieval": retrieval_features,
            "fusion": fusion_features,
            "rerank": rerank_features,
        }
        if should_record:
            self.last_search_signals = signal_bundle
        if return_signals:
            return evidence_list, signal_bundle
        return evidence_list

    def _expand_page_neighborhoods(
        self,
        evidence_list: List[SearchEvidence],
        query: str,
        max_additional_pages: int = 2,
    ) -> List[SearchEvidence]:
        """
        Milestone P17 Intervention A: Bounded deterministic page-neighborhood expansion.
        When high-ranking candidate pages belong to paginated multi-page documents (e.g. financial schedules),
        deterministically expand to adjacent pages (p-1, p+1) subject to valid document boundaries.
        Preserves candidate provenance and adheres to strict page budgets.
        """
        if not evidence_list or max_additional_pages <= 0:
            return evidence_list

        clean_q = query.lower()
        is_multi_evidence = any(w in clean_q for w in [
            "compare", "difference", "across", "between", "both", "statement of", "net income",
            "consolidated", "schedule", "workforce", "repurchase", "commitments", "ratio"
        ])

        expanded_cands: List[SearchEvidence] = []
        existing_ids = {e.candidate_id for e in evidence_list}
        active_col = self.search_engine.get_active_collection()

        anchors_to_check = evidence_list[:2]
        for anchor_rank, anchor in enumerate(anchors_to_check, start=1):
            if len(expanded_cands) >= max_additional_pages:
                break

            anchor_text_lower = anchor.text.lower()
            has_continuation_signal = is_multi_evidence or any(
                w in anchor_text_lower for w in [
                    "continued", "schedule", "consolidated statement", "note ", "table", "exhibit",
                    "balance sheet", "income statement", "cash flow"
                ]
            )
            if not has_continuation_signal:
                continue

            anchor_doc = anchor.metadata.get("source_id") or anchor.source_id
            anchor_page = anchor.metadata.get("page_number")
            cid = anchor.candidate_id
            page_idx = anchor_page if isinstance(anchor_page, int) else None
            prefix = ""
            if page_idx is None and "_" in cid:
                parts = cid.rsplit("_", 1)
                if parts[1].isdigit():
                    prefix = parts[0] + "_"
                    page_idx = int(parts[1])

            if page_idx is None:
                continue

            offsets = [1, -1]
            for offset in offsets:
                if len(expanded_cands) >= max_additional_pages:
                    break
                target_page = page_idx + offset
                if target_page < 0:
                    continue
                neighbor_id = f"{prefix}{target_page}" if prefix else None

                try:
                    pts = []
                    if anchor_doc and target_page:
                        doc_filter = models.Filter(
                            must=[
                                models.FieldCondition(key="source_id", match=models.MatchValue(value=anchor_doc)),
                                models.FieldCondition(key="page_number", match=models.MatchValue(value=target_page)),
                            ]
                        )
                        pts, _ = self.qdrant_client.scroll(collection_name=active_col, scroll_filter=doc_filter, limit=1)
                    if not pts and neighbor_id:
                        id_filter = models.Filter(
                            must=[models.FieldCondition(key="item_id", match=models.MatchValue(value=neighbor_id))]
                        )
                        pts, _ = self.qdrant_client.scroll(collection_name=active_col, scroll_filter=id_filter, limit=1)
                    if pts:
                        pt = pts[0]
                        pl = pt.payload or {}
                        actual_cand_id = pl.get("item_id") or neighbor_id or str(pt.id)
                        if actual_cand_id in existing_ids:
                            continue

                        expanded_ev = SearchEvidence(
                            evidence_id=f"ev_exp_{uuid.uuid4().hex[:8]}",
                            candidate_id=actual_cand_id,
                            source_id=pl.get("source_name", anchor.source_name),
                            source_name=pl.get("source_name", anchor.source_name),
                            modality=pl.get("modality", "TEXT"),
                            text=pl.get("text", ""),
                            retrieval_method="adjacent_page_expansion",
                            first_stage_rank=anchor.first_stage_rank,
                            reranker_score=anchor.reranker_score * 0.95,
                            metadata={
                                **pl,
                                "retrieval_origin": "ADJACENT_PAGE_EXPANSION",
                                "anchor_candidate_id": anchor.candidate_id,
                                "anchor_rank": anchor_rank,
                                "document_id": pl.get("source_name", anchor.source_name),
                                "page_number": target_page,
                                "page_offset": offset,
                            },
                            request_ids=list(anchor.request_ids),
                            degraded=False,
                        )
                        expanded_cands.append(expanded_ev)
                        existing_ids.add(actual_cand_id)
                except Exception as exc:
                    logger.debug("Adjacent page expansion lookup failed for %s: %s", neighbor_id, exc)

        return evidence_list + expanded_cands

    # =========================================================================
    # TOOL B: search_lexical
    # =========================================================================
    def search_lexical(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchEvidence]:
        """
        Exact keyword / identifier recovery mechanism using genuine P1 BM25.
        """
        fs_results = self.search_engine.search_sparse(
            query=query,
            top_k=top_k,
            filters=filters,
        )

        evidence_list: List[SearchEvidence] = []
        for rank_idx, res in enumerate(fs_results, start=1):
            ev = SearchEvidence(
                evidence_id=f"ev_lex_{uuid.uuid4().hex[:8]}",
                candidate_id=res.chunk.chunk_id,
                source_id=getattr(res.chunk, "source_name", "document"),
                source_name=res.chunk.metadata.get("source_name", getattr(res.chunk, "source_name", "nfcorpus_document")),
                modality="TEXT",
                text=res.chunk.text,
                retrieval_method="bm25_sparse_lexical",
                first_stage_rank=rank_idx,
                reranker_score=float(res.score),
                metadata=res.chunk.metadata,
                request_ids=[],
                degraded=False,
            )
            evidence_list.append(ev)

        # If BM25 vocabulary did not contain the exact identifier token (e.g. "MED-3380"),
        # check exact chunk_id / item_id in active collection as part of lexical recovery
        clean_q = query.strip()
        if len(evidence_list) == 0 and ("-" in clean_q or "_" in clean_q or clean_q.isalnum()):
            active_col = self.search_engine.get_active_collection()
            try:
                id_filter = models.Filter(
                    must=[models.FieldCondition(key="chunk_id", match=models.MatchValue(value=clean_q))]
                )
                pts, _ = self.qdrant_client.scroll(collection_name=active_col, scroll_filter=id_filter, limit=top_k)
                for rank_idx, pt in enumerate(pts, start=1):
                    pl = pt.payload or {}
                    ev = SearchEvidence(
                        evidence_id=f"ev_lex_id_{uuid.uuid4().hex[:8]}",
                        candidate_id=pl.get("chunk_id", str(pt.id)),
                        source_id=pl.get("source_name", "document"),
                        source_name=pl.get("source_name", "nfcorpus_document"),
                        modality=pl.get("modality", "TEXT"),
                        text=pl.get("text", ""),
                        retrieval_method="exact_id_lexical_recovery",
                        first_stage_rank=rank_idx,
                        reranker_score=1.0,
                        metadata=pl,
                        request_ids=[],
                        degraded=False,
                    )
                    evidence_list.append(ev)
            except Exception as exc:
                logger.debug("Exact ID lexical lookup exception: %s", exc)

        return evidence_list

    # =========================================================================
    # TOOL C: search_multimodal
    # =========================================================================
    def search_multimodal(
        self,
        query: str,
        allowed_modalities: Optional[List[str]] = None,
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchEvidence]:
        """
        Multimodal search querying multimodal collections using Qwen multimodal vector + reranking.
        """
        # Determine collection
        alias = "search_multimodal_current"
        try:
            aliases = self.qdrant_client.get_aliases()
            target_col = next((a.collection_name for a in aliases.aliases if a.alias_name == alias), None)
            if not target_col:
                target_col = "eval_p3_images_v0001"
        except Exception:
            target_col = "eval_p3_images_v0001"

        # 1. Embed query with Qwen multimodal embedding model via gateway
        emb_res = self.gateway.embed_text([query])
        q_vec = emb_res.vectors[0]

        # 2. First stage retrieval (K=20)
        first_stage_k = 20
        must_conditions = []
        if allowed_modalities:
            must_conditions.append(
                models.FieldCondition(key="modality", match=models.MatchAny(any=allowed_modalities))
            )
        if filters:
            for k, v in filters.items():
                must_conditions.append(models.FieldCondition(key=k, match=models.MatchValue(value=v)))
        q_filter = models.Filter(must=must_conditions) if must_conditions else None

        # Check vectors available in collection
        points = []
        try:
            hits = self.qdrant_client.query_points(
                collection_name=target_col,
                query=q_vec,
                using="dense_multimodal",
                query_filter=q_filter,
                limit=first_stage_k,
                with_payload=True,
            )
            points = getattr(hits, "points", hits)
        except Exception as exc:
            # Fallback to standard query if named vector not configured
            logger.warning("query_points using dense_multimodal failed (%s), querying default vector", exc)
            hits = self.qdrant_client.query_points(
                collection_name=target_col,
                query=q_vec,
                query_filter=q_filter,
                limit=first_stage_k,
                with_payload=True,
            )
            points = getattr(hits, "points", hits)

        if not points:
            return []

        # 3. Format candidate payloads for reranker
        candidates_payload = []
        for rank_idx, pt in enumerate(points, start=1):
            pl = pt.payload or {}
            cid = str(pl.get("item_id") or pl.get("candidate_id") or pt.id)
            mod = pl.get("modality", "IMAGE")
            img_p = pl.get("image_path") or pl.get("media_path")
            ocr = pl.get("ocr_text") or pl.get("text") or ""
            candidates_payload.append({
                "candidate_id": cid,
                "modality": mod,
                "image_path": img_p,
                "ocr_text": ocr,
                "text": ocr,
                "first_stage_rank": rank_idx,
                "first_stage_score": float(pt.score),
                "source_id": pl.get("source_id", cid),
                "page_number": pl.get("page_number"),
                "metadata": pl,
            })

        # 4. Rerank via ModelGateway
        rerank_res = self.gateway.rerank(
            query=query,
            candidates=candidates_payload,
            top_k=top_k,
            allow_fallback=True,
        )

        evidence_list: List[SearchEvidence] = []
        for scored in rerank_res.candidates:
            ev = SearchEvidence(
                evidence_id=f"ev_mm_{uuid.uuid4().hex[:8]}",
                candidate_id=scored.id,
                source_id=scored.metadata.get("source_id", scored.id),
                source_name=scored.metadata.get("source_name", "multimodal_item"),
                modality=scored.metadata.get("modality", "IMAGE"),
                text=scored.content,
                page_number=scored.metadata.get("page_number"),
                image_path=scored.media_path,
                retrieval_method="qwen_multimodal+qwen_rerank",
                first_stage_rank=int(scored.metadata.get("first_stage_rank", 1)),
                reranker_score=float(scored.score),
                metadata=scored.metadata,
                request_ids=[rerank_res.request_id],
                degraded=rerank_res.degraded,
            )
            evidence_list.append(ev)

        return evidence_list

    # =========================================================================
    # TOOL D: search_video
    # =========================================================================
    def search_video(
        self,
        query: str,
        top_k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchEvidence]:
        """
        Video search querying video segments preserving start_timestamp, end_timestamp, frame_paths, and ASR.
        """
        target_col = "eval_p3_video_v0001"
        try:
            if not self.qdrant_client.collection_exists(target_col):
                target_col = "search_multimodal_current"
        except Exception:
            target_col = "search_multimodal_current"

        emb_res = self.gateway.embed_text([query])
        q_vec = emb_res.vectors[0]

        first_stage_k = 50
        must_conditions = [models.FieldCondition(key="modality", match=models.MatchValue(value="VIDEO_SEGMENT"))]
        if filters:
            for k, v in filters.items():
                must_conditions.append(models.FieldCondition(key=k, match=models.MatchValue(value=v)))
        q_filter = models.Filter(must=must_conditions)

        points = []
        try:
            hits = self.qdrant_client.query_points(
                collection_name=target_col,
                query=q_vec,
                using="dense_multimodal",
                query_filter=q_filter,
                limit=first_stage_k,
                with_payload=True,
            )
            points = getattr(hits, "points", hits)
        except Exception:
            hits = self.qdrant_client.query_points(
                collection_name=target_col,
                query=q_vec,
                query_filter=q_filter,
                limit=first_stage_k,
                with_payload=True,
            )
            points = getattr(hits, "points", hits)

        if not points:
            return []

        candidates_payload = []
        for rank_idx, pt in enumerate(points, start=1):
            pl = pt.payload or {}
            cid = str(pl.get("candidate_id") or pl.get("segment_id") or pt.id)
            frames = pl.get("frame_paths", [])
            asr = pl.get("asr_transcript") or pl.get("text", "")
            candidates_payload.append({
                "candidate_id": cid,
                "video_id": pl.get("video_id", cid.split("_seg_")[0]),
                "modality": "VIDEO_SEGMENT",
                "frame_paths": frames,
                "asr_transcript": asr,
                "text": asr,
                "start_timestamp": pl.get("start_timestamp", 0.0),
                "end_timestamp": pl.get("end_timestamp", 0.0),
                "first_stage_rank": rank_idx,
                "first_stage_score": float(pt.score),
                "metadata": pl,
            })

        rerank_res = self.gateway.rerank(
            query=query,
            candidates=candidates_payload,
            top_k=top_k,
            allow_fallback=True,
        )

        evidence_list: List[SearchEvidence] = []
        for scored in rerank_res.candidates:
            ev = SearchEvidence(
                evidence_id=f"ev_vid_{uuid.uuid4().hex[:8]}",
                candidate_id=scored.id,
                source_id=scored.metadata.get("video_id", scored.id),
                source_name=f"{scored.metadata.get('video_id', 'video')}.mp4",
                modality="VIDEO_SEGMENT",
                text=scored.content,
                start_timestamp=scored.metadata.get("start_timestamp"),
                end_timestamp=scored.metadata.get("end_timestamp"),
                frame_references=scored.metadata.get("frame_paths", []),
                retrieval_method="video_segment_qwen+rerank",
                first_stage_rank=int(scored.metadata.get("first_stage_rank", 1)),
                reranker_score=float(scored.score),
                metadata=scored.metadata,
                request_ids=[rerank_res.request_id],
                degraded=rerank_res.degraded,
            )
            evidence_list.append(ev)

        return evidence_list

    # =========================================================================
    # TOOL E: inspect_image
    # =========================================================================
    def inspect_image(
        self,
        candidate_id: str,
        question: str,
        state: AgentState,
    ) -> Dict[str, Any]:
        """
        Inspect a retrieved candidate image using ModelGateway VLM.
        Candidate ID must resolve to an existing item in state.candidate_evidence.
        Arbitrary file path arguments are strictly prohibited.
        """
        t0 = time.time()
        if candidate_id not in state.candidate_evidence:
            raise ToolExecutionError(
                f"Candidate '{candidate_id}' has not been retrieved into state. "
                "Inspection is permitted only on previously retrieved candidates."
            )

        ev = state.candidate_evidence[candidate_id]
        img_path = ev.image_path
        if not img_path or not Path(img_path).exists():
            raise ToolExecutionError(f"No valid local image found for candidate '{candidate_id}'")

        # Security check on path
        p = Path(img_path).resolve()
        try:
            p.relative_to(ROOT)
        except ValueError:
            raise ToolExecutionError(f"Security error: image path {p} is outside allowed repository root")

        prompt = (
            f"You are inspecting candidate image '{candidate_id}'.\n"
            f"Question: {question}\n"
            "Provide an objective, concise observation based strictly on visible content."
        )

        gen_res = self.gateway.generate(
            prompt=prompt,
            media=[str(p)],
            max_tokens=256,
            temperature=0.0,
        )
        lat = (time.time() - t0) * 1000.0

        return InspectionObservation(
            candidate_id=candidate_id,
            observation=gen_res.text.strip(),
            request_id=gen_res.request_id,
            latency_ms=round(lat, 2),
            media_type="IMAGE",
            source_file=str(p.relative_to(ROOT)),
        )

    # =========================================================================
    # TOOL F: inspect_page
    # =========================================================================
    def inspect_page(
        self,
        candidate_id: str,
        question: str,
        state: AgentState,
    ) -> InspectionObservation:
        """
        Inspect a retrieved document page candidate using ModelGateway VLM.
        """
        t0 = time.time()
        if candidate_id not in state.candidate_evidence:
            raise ToolExecutionError(f"Candidate '{candidate_id}' not found in state candidate_evidence.")

        ev = state.candidate_evidence[candidate_id]
        img_path = ev.image_path
        if not img_path or not Path(img_path).exists():
            raise ToolExecutionError(f"No rendered page image found for candidate '{candidate_id}'")

        p = Path(img_path).resolve()
        prompt = (
            f"You are inspecting document page candidate '{candidate_id}' (page {ev.page_number or 1}).\n"
            f"Question: {question}\n"
            "Transcribe or extract the relevant tables, text, or visual details accurately."
        )

        gen_res = self.gateway.generate(
            prompt=prompt,
            media=[str(p)],
            max_tokens=256,
            temperature=0.0,
        )
        lat = (time.time() - t0) * 1000.0

        return InspectionObservation(
            candidate_id=candidate_id,
            page_number=ev.page_number,
            observation=gen_res.text.strip(),
            request_id=gen_res.request_id,
            latency_ms=round(lat, 2),
            media_type="PDF_PAGE",
        )

    # =========================================================================
    # TOOL G: inspect_video_segment
    # =========================================================================
    def inspect_video_segment(
        self,
        candidate_id: str,
        question: str,
        state: AgentState,
    ) -> InspectionObservation:
        """
        Inspect video segment candidate using ModelGateway VLM on sampled frame paths.
        """
        t0 = time.time()
        if candidate_id not in state.candidate_evidence:
            raise ToolExecutionError(f"Candidate '{candidate_id}' not found in state candidate_evidence.")

        ev = state.candidate_evidence[candidate_id]
        frames = ev.frame_references or ([ev.image_path] if ev.image_path else [])
        valid_frames = [f for f in frames if f and Path(f).exists()]
        if not valid_frames:
            raise ToolExecutionError(f"No valid frame paths found for video segment '{candidate_id}'")

        # Sample up to 4 frames
        sampled = valid_frames[:4]
        prompt = (
            f"You are inspecting video segment candidate '{candidate_id}' "
            f"({ev.start_timestamp}s - {ev.end_timestamp}s).\n"
            f"ASR Transcript: {ev.text}\n"
            f"Question: {question}\n"
            "Describe the visible visual actions and temporal details concisely."
        )

        gen_res = self.gateway.generate(
            prompt=prompt,
            media=[str(Path(f).resolve()) for f in sampled],
            max_tokens=256,
            temperature=0.0,
        )
        lat = (time.time() - t0) * 1000.0

        return InspectionObservation(
            candidate_id=candidate_id,
            start_timestamp=ev.start_timestamp,
            end_timestamp=ev.end_timestamp,
            observation=gen_res.text.strip(),
            request_id=gen_res.request_id,
            latency_ms=round(lat, 2),
            media_type="VIDEO_SEGMENT",
        )
