"""Explicit production corpus/index contract for the serving gateway.

The registry deliberately separates *which corpus* is queried from the
modality router.  A request may select only a named, authorized scope; an
unknown scope or a diagnostic/evaluation-only scope fails closed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class CorpusScopeError(ValueError):
    """Raised when a request asks for an unknown or unauthorized corpus."""

    def __init__(self, message: str, code: str = "UNKNOWN_CORPUS_SCOPE") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class CorpusSpec:
    scope_id: str
    collection_name: str
    collection_alias: str | None
    serving_role: str
    request_selectable: bool
    authorization_mode: str
    modality: str
    dense_vector_name: str
    dense_dim: int
    dense_model: str
    dense_revision: str
    sparse_vector_name: str | None
    bm25_path: Path | None
    identity_field: str
    uses_persistent_engine: bool
    allow_degraded_fallback: bool
    required_payload: Mapping[str, Any]
    # How a text query is embedded for this corpus, and how much the keyword
    # (BM25) ranking counts next to the dense one when the two are fused:
    # 1.0 = equally, 0.0 = dense ranking only.
    query_instruction: str | None = None
    sparse_weight: float = 1.0
    # Lowest reranker score (0 to 1) at which the corpus is taken to hold
    # evidence for a question; below it the request is declined instead of
    # answered from unrelated items.  None turns the check off.
    min_relevance: float | None = None
    # Audio and video collections built with speech transcripts: the vector they are
    # searched by, and the files whose speech was not (fully) transcribed.
    transcript_vector_name: str | None = None
    untranscribed_files: tuple[str, ...] = ()
    # Language the corpus is written in ("en").  A question in another
    # language is searched with its translation into this one; the answer is
    # still written for the question as asked.  None: searched as asked.
    query_language: str | None = None
    # Payload field naming the source an item belongs to (a page for the
    # elements of a page).  When set, retrieval keeps only the best-ranked
    # item of each source, so one page cannot fill several pool slots.
    collapse_by: str | None = None
    # How much the ranking of elements counts next to the ranking of pages when
    # the two are fused (pages 1.0): elements bring a page forward, they do not outvote it.
    element_weight: float = 0.5


# Defaults for the two settings above, by kind of corpus; a registry entry may
# override either with "query_instruction" (null for none) or "sparse_weight".
#
# The embedding model is told what a query is looking for; documents were
# indexed without such an instruction.  On the project's DEV queries this
# raised first-stage hit@5 for document pages from 0.572 to 0.696, for images
# from 0.848 to 0.866 and for videos from 0.888 to 0.905, and made no
# consistent difference for plain-text corpora, which therefore get none.
#
# Keyword matching over the recognised text of page images is weak (hit@20
# 0.35 against 0.85 for the dense ranking), so fusing the two equally pushes
# good pages out of the candidate pool; document-page corpora use the dense
# ranking alone unless the registry says otherwise.
MODALITY_RETRIEVAL_DEFAULTS: dict[str, tuple[str | None, float]] = {
    "visual_document_page": ("Find a document page that answers the given question.", 0.0),
    "text_and_visual_documents": ("Find a document page that answers the given question.", 0.0),
    "image": ("Find an image that matches the given description.", 1.0),
    "video": ("Find a video that matches the given description.", 1.0),
}

# Default relevance floor by kind of corpus.  For document pages the
# reranker's best score separates questions the pages answer (5th percentile
# 0.55 on the DEV page questions) from questions they do not (95th
# percentile 0.46 to 0.51 for captions, sound questions, medical questions
# and general knowledge).  Plain-text corpora score lower for short keyword
# queries (NFCorpus 5th percentile 0.38), so they get no default floor.
MODALITY_MIN_RELEVANCE: dict[str, float] = {
    "visual_document_page": 0.5,
    "text_and_visual_documents": 0.5,
}


def registry_file(root: Path) -> Path:
    """The registry in use: MMR_CORPUS_REGISTRY, or config/corpus_registry.json under ``root``.

    Relative index paths in the registry are resolved against ``root`` either
    way, so a copy of the registry kept elsewhere (an experiment's own
    corpora) still finds the project's index files.
    """
    override = os.environ.get("MMR_CORPUS_REGISTRY", "").strip()
    return Path(override) if override else root / "config" / "corpus_registry.json"


class CorpusRegistry:
    """Loads and validates the finite set of serving corpus scopes."""

    def __init__(self, config: Mapping[str, Any], root: Path) -> None:
        self.root = root
        self.version = str(config.get("version", "unknown"))
        self.default_scope = str(config.get("default_scope", "default"))
        raw_scopes = config.get("scopes")
        if not isinstance(raw_scopes, Mapping) or not raw_scopes:
            raise CorpusScopeError("Corpus registry contains no scopes", "CORPUS_REGISTRY_INVALID")
        self._scopes: dict[str, CorpusSpec] = {}
        for scope_id, raw in raw_scopes.items():
            if not isinstance(raw, Mapping):
                raise CorpusScopeError(f"Corpus scope '{scope_id}' is not an object", "CORPUS_REGISTRY_INVALID")
            bm25_raw = raw.get("bm25_path")
            bm25_path = (root / str(bm25_raw)).resolve() if bm25_raw else None
            modality = str(raw.get("modality", "unknown"))
            default_instruction, default_weight = MODALITY_RETRIEVAL_DEFAULTS.get(modality, (None, 1.0))
            instruction = raw.get("query_instruction", default_instruction)
            try:
                sparse_weight = float(raw.get("sparse_weight", default_weight))
            except (TypeError, ValueError) as exc:
                raise CorpusScopeError(f"Corpus scope '{scope_id}' has an invalid sparse_weight", "CORPUS_REGISTRY_INVALID") from exc
            if sparse_weight < 0:
                raise CorpusScopeError(f"Corpus scope '{scope_id}' has a negative sparse_weight", "CORPUS_REGISTRY_INVALID")
            min_relevance = raw.get("min_relevance", MODALITY_MIN_RELEVANCE.get(modality))
            if min_relevance is not None:
                try:
                    min_relevance = float(min_relevance)
                except (TypeError, ValueError) as exc:
                    raise CorpusScopeError(f"Corpus scope '{scope_id}' has an invalid min_relevance", "CORPUS_REGISTRY_INVALID") from exc
                if not 0.0 <= min_relevance <= 1.0:
                    raise CorpusScopeError(f"Corpus scope '{scope_id}' has min_relevance outside 0..1", "CORPUS_REGISTRY_INVALID")
            self._scopes[str(scope_id)] = CorpusSpec(
                scope_id=str(scope_id),
                collection_name=str(raw["collection_name"]),
                collection_alias=(str(raw["collection_alias"]) if raw.get("collection_alias") else None),
                serving_role=str(raw.get("serving_role", "unspecified")),
                request_selectable=bool(raw.get("request_selectable", False)),
                authorization_mode=str(raw.get("authorization_mode", "deny")),
                modality=modality,
                dense_vector_name=str(raw["dense_vector_name"]),
                dense_dim=int(raw["dense_dim"]),
                dense_model=str(raw["dense_model"]),
                dense_revision=str(raw.get("dense_revision", "unknown")),
                sparse_vector_name=(str(raw["sparse_vector_name"]) if raw.get("sparse_vector_name") else None),
                bm25_path=bm25_path,
                identity_field=str(raw.get("identity_field", "item_id")),
                uses_persistent_engine=bool(raw.get("uses_persistent_engine", False)),
                allow_degraded_fallback=bool(raw.get("allow_degraded_fallback", False)),
                required_payload=dict(raw.get("required_payload") or {}),
                query_instruction=(str(instruction).strip() or None) if instruction else None,
                sparse_weight=sparse_weight,
                min_relevance=min_relevance,
                transcript_vector_name=(str(raw["transcript_vector_name"]) if raw.get("transcript_vector_name") else None),
                untranscribed_files=tuple(str(name) for name in (raw.get("transcripts") or {}).get("files_not_fully_transcribed") or ()),
                query_language=(str(raw["query_language"]).strip().lower() or None) if raw.get("query_language") else None,
                collapse_by=(str(raw["collapse_by"]).strip() or None) if raw.get("collapse_by") else None,
                element_weight=float(raw.get("element_weight", 0.5)),
            )
        if self.default_scope not in self._scopes:
            raise CorpusScopeError("Default corpus scope is not registered", "CORPUS_REGISTRY_INVALID")
        self._validate()

    @classmethod
    def from_file(cls, path: Path | str, root: Path | None = None) -> "CorpusRegistry":
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        return cls(config, root or config_path.parent.parent)

    @classmethod
    def from_default(cls, root: Path | None = None) -> "CorpusRegistry":
        repo_root = root or Path(__file__).resolve().parents[2]
        return cls.from_file(registry_file(repo_root), root=repo_root)

    def _validate(self) -> None:
        for spec in self._scopes.values():
            if spec.dense_dim <= 0 or not spec.collection_name:
                raise CorpusScopeError(f"Invalid vector contract for '{spec.scope_id}'", "CORPUS_REGISTRY_INVALID")
            if spec.uses_persistent_engine and not spec.collection_alias:
                raise CorpusScopeError(f"Persistent scope '{spec.scope_id}' has no alias", "CORPUS_REGISTRY_INVALID")
            if spec.sparse_vector_name and spec.bm25_path is None and spec.scope_id == "nfcorpus_dev":
                raise CorpusScopeError("Qwen NFCorpus scope has no BM25 path", "CORPUS_REGISTRY_INVALID")

    def scopes(self) -> dict[str, CorpusSpec]:
        return dict(self._scopes)

    def resolve(self, scope_id: str | None) -> CorpusSpec:
        """Resolve a request selector; omitted selector means the default scope."""
        requested = self.default_scope if scope_id is None or not str(scope_id).strip() else str(scope_id).strip()
        spec = self._scopes.get(requested)
        if spec is None:
            raise CorpusScopeError(
                f"Corpus scope '{requested}' is not registered; no fallback is permitted",
                "UNKNOWN_CORPUS_SCOPE",
            )
        if not spec.request_selectable:
            raise CorpusScopeError(
                f"Corpus scope '{requested}' is not authorized for public serving",
                "UNAUTHORIZED_CORPUS_SCOPE",
            )
        return spec

    def get_registered(self, scope_id: str) -> CorpusSpec:
        """Read-only access for audits, including non-public reference scopes."""
        try:
            return self._scopes[scope_id]
        except KeyError as exc:
            raise CorpusScopeError(f"Corpus scope '{scope_id}' is not registered", "UNKNOWN_CORPUS_SCOPE") from exc

