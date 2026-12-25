from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from src.search.multimodal_collection import (
    create_multimodal_collection,
    promote_multimodal_alias,
    get_multimodal_collection_info,
    DENSE_TEXT_DIM,
    DENSE_MULTIMODAL_DIM,
    MULTIMODAL_ALIAS_CURRENT,
)


# These tests create/delete collections and aliases in the shared Qdrant
# service.  They are integration checks, not CPU-safe deterministic tests.
pytestmark = pytest.mark.serving


def test_multimodal_collection_creation_and_info():
    client = QdrantClient(url="http://127.0.0.1:6333")
    test_col = "test_multimodal_col_schema"

    create_multimodal_collection(client, collection_name=test_col, recreate=True)
    info = get_multimodal_collection_info(client, test_col)

    assert "dense_text" in info["vectors_config"]
    assert info["vectors_config"]["dense_text"]["size"] == DENSE_TEXT_DIM
    assert "dense_multimodal" in info["vectors_config"]
    assert info["vectors_config"]["dense_multimodal"]["size"] == DENSE_MULTIMODAL_DIM

    # Clean up
    client.delete_collection(test_col)


def test_promote_multimodal_alias():
    client = QdrantClient(url="http://127.0.0.1:6333")
    col_a = "test_alias_col_a"
    col_b = "test_alias_col_b"

    create_multimodal_collection(client, collection_name=col_a, recreate=True)
    create_multimodal_collection(client, collection_name=col_b, recreate=True)

    test_alias = "test_multimodal_alias"
    promote_multimodal_alias(client, target_collection=col_a, alias_name=test_alias)
    aliases = client.get_aliases().aliases
    matching = [a for a in aliases if a.alias_name == test_alias]
    assert len(matching) == 1
    assert matching[0].collection_name == col_a

    promote_multimodal_alias(client, target_collection=col_b, alias_name=test_alias)
    aliases = client.get_aliases().aliases
    matching = [a for a in aliases if a.alias_name == test_alias]
    assert len(matching) == 1
    assert matching[0].collection_name == col_b

    # Clean up
    client.delete_collection(col_a)
    client.delete_collection(col_b)
