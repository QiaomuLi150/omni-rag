from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest
import torch

from src.gpu_launcher import select_best_gpu
from src.embeddings.qwen3_vl_embedder import Qwen3VLMultimodalEmbedder, EMBEDDING_DIM
from src.search.engine import PersistentSearchEngine


@pytest.mark.gpu
def test_qwen_multimodal_embedder_local_inference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Pick dynamic GPU
    gpu = select_best_gpu(min_free_memory_mb=8000)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu.index)

    embedder = Qwen3VLMultimodalEmbedder(device="cuda:0", local_files_only=True)
    meta = embedder.get_metadata()
    assert meta["model_id"] == "Qwen/Qwen3-VL-Embedding-2B"
    assert meta["embedding_dim"] == 2048
    assert meta["license"] == "Apache-2.0"

    # Test text encoding
    text = "Overview of deep learning multimodal search systems"
    text_emb = embedder.encode_text(text)
    assert text_emb.shape == (2048,)
    assert np.all(np.isfinite(text_emb))
    assert np.isclose(np.linalg.norm(text_emb), 1.0, atol=1e-2)

    # Test image encoding
    img_path = Path("assets/Demo_image.jpg")
    if img_path.exists():
        img_emb = embedder.encode_image(img_path)
        assert img_emb.shape == (2048,)
        assert np.all(np.isfinite(img_emb))
        assert np.isclose(np.linalg.norm(img_emb), 1.0, atol=1e-2)

    # Test online search_multimodal API
    engine = PersistentSearchEngine()
    hits = engine.search_multimodal("architecture", top_k=2, embedder=embedder)
    assert isinstance(hits, list)
    assert len(hits) > 0
    assert hits[0].score > 0.0

    gpu.release_lock()
