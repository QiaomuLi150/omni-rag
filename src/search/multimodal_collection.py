from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http import models

logger = logging.getLogger(__name__)

MULTIMODAL_ALIAS_CURRENT = "search_multimodal_current"
DENSE_TEXT_DIM = 384
DENSE_MULTIMODAL_DIM = 2048


def create_multimodal_collection(
    client: QdrantClient,
    collection_name: str,
    recreate: bool = False,
    m: int = 16,
    ef_construct: int = 100,
    full_scan_threshold: int = 100,
) -> None:
    """Create a persistent Qdrant collection with dense_text (384d), dense_multimodal (2048d), and sparse_bm25."""
    exists = client.collection_exists(collection_name)
    if exists:
        if recreate:
            logger.info("Recreating multimodal collection %s", collection_name)
            client.delete_collection(collection_name)
        else:
            logger.info("Multimodal collection %s already exists", collection_name)
            return

    logger.info("Creating multimodal collection %s", collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense_text": models.VectorParams(
                size=DENSE_TEXT_DIM,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(
                    m=m,
                    ef_construct=ef_construct,
                    full_scan_threshold=full_scan_threshold,
                ),
            ),
            "dense_multimodal": models.VectorParams(
                size=DENSE_MULTIMODAL_DIM,
                distance=models.Distance.COSINE,
                hnsw_config=models.HnswConfigDiff(
                    m=m,
                    ef_construct=ef_construct,
                    full_scan_threshold=full_scan_threshold,
                ),
            ),
        },
        sparse_vectors_config={
            "sparse_bm25": models.SparseVectorParams(
                index=models.SparseIndexParams(
                    on_disk=True,
                )
            )
        },
        optimizers_config=models.OptimizersConfigDiff(
            indexing_threshold=full_scan_threshold,
        ),
    )

    # Create payload indexes for metadata filtering
    for field_name in ["modality", "source_name", "item_id", "source_id"]:
        try:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception as exc:
            logger.warning("Could not create payload index for %s: %exc", field_name, exc)


def promote_multimodal_alias(
    client: QdrantClient,
    target_collection: str,
    alias_name: str = MULTIMODAL_ALIAS_CURRENT,
) -> None:
    """Atomically route search_multimodal_current to target_collection."""
    aliases = client.get_aliases()
    actions = []
    for a in aliases.aliases:
        if a.alias_name == alias_name:
            actions.append(
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=alias_name)
                )
            )
    actions.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(
                collection_name=target_collection,
                alias_name=alias_name,
            )
        )
    )
    client.update_collection_aliases(change_aliases_operations=actions)
    logger.info("Promoted alias %s -> %s", alias_name, target_collection)


def get_multimodal_collection_info(client: QdrantClient, collection_name: str) -> Dict[str, Any]:
    """Retrieve collection details including vector configs, status, points count."""
    info = client.get_collection(collection_name)
    vectors_cfg = {}
    if hasattr(info.config.params, "vectors") and isinstance(info.config.params.vectors, dict):
        for k, v in info.config.params.vectors.items():
            vectors_cfg[k] = {
                "size": getattr(v, "size", None),
                "distance": str(getattr(v, "distance", "")),
            }
    return {
        "status": str(info.status),
        "optimizer_status": str(info.optimizer_status),
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "vectors_config": vectors_cfg,
    }
