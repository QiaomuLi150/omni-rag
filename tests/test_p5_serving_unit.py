from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.gateway.base import (
    EmbeddingResult,
    GenerationResult,
    ModelUnavailableError,
    MultimodalInputItem,
    RerankResult,
    ScoredGatewayCandidate,
    SecurityValidationError,
    encode_image_to_data_uri,
    validate_media_url_security,
)
from src.gateway.model_gateway import ModelGateway
from src.gateway.vllm_provider import VLLMProvider
from src.serving.gpu_manager import (
    GPULease,
    GPUResourceManager,
    GPUSpec,
    NoEligibleGPUError,
)
from src.serving.service_manager import (
    ModelServiceManager,
    PortCollisionError,
    ServiceRuntimeRecord,
)


_NVIDIA_SMI_GPUS = (
    "0, GPU-aaaa, Test GPU, 81920, 1000, 80920, 0\n"
    "1, GPU-bbbb, Test GPU, 81920, 70000, 11920, 90\n"
)


@pytest.fixture
def fake_nvidia_smi(monkeypatch):
    """Two GPUs as ``nvidia-smi`` reports them, so the parsing and selection logic runs without a GPU."""
    real_run = subprocess.run

    def run(cmd, *args, **kwargs):
        if not (isinstance(cmd, list) and cmd and cmd[0] == "nvidia-smi"):
            return real_run(cmd, *args, **kwargs)
        out = _NVIDIA_SMI_GPUS if any(part.startswith("--query-gpu") for part in cmd) else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", run)

class TestGPUResourceManager:
    def test_scheduler_detection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = GPUResourceManager(lock_dir=tmpdir)
            det = mgr.detect_scheduler()
            assert "mode" in det
            assert det["mode"] in ("UNMANAGED_SHARED_NODE", "SLURM_MANAGED", "ENVIRONMENT_PINNED")

    def test_list_physical_gpus(self, fake_nvidia_smi):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = GPUResourceManager(lock_dir=tmpdir)
            gpus = mgr.list_physical_gpus()
            assert len(gpus) > 0
            for g in gpus:
                assert isinstance(g.index, int)
                assert isinstance(g.uuid, str)
                assert g.total_memory_mb > 0
                assert g.free_memory_mb >= 0

    def test_lease_acquisition_and_release(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = GPUResourceManager(lock_dir=tmpdir)
            # Fake GPU spec
            fake_gpu = GPUSpec(
                index=99,
                uuid="GPU-fake-99",
                name="NVIDIA Fake",
                total_memory_mb=80000,
                used_memory_mb=1000,
                free_memory_mb=79000,
                utilization_gpu_pct=0,
                process_count=0,
            )
            with patch.object(mgr, "list_physical_gpus", return_value=[fake_gpu]):
                lease = mgr.acquire_lease(
                    profile="embedding",
                    pid=os.getpid(),
                    port=8001,
                    min_free_vram_mb=10000,
                    preferred_gpu_index=99,
                )
                assert lease.gpu_index == 99
                assert lease.profile == "embedding"
                assert Path(lease.lock_file).exists()
                assert Path(lease.metadata_file).exists()

                # Verify heartbeat
                hb = mgr.heartbeat(99)
                assert hb is not None

                # Verify clean release
                ok = mgr.release_lease(99)
                assert ok is True
                assert not Path(lease.metadata_file).exists()

    def test_stale_lease_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = GPUResourceManager(lock_dir=tmpdir)
            meta_path = Path(tmpdir) / "agy_gpu_lease_88.json"
            lock_path = Path(tmpdir) / "agy_gpu_lease_88.lock"
            
            # Write a lease with a non-existent dead PID (e.g. 9999999)
            dead_pid = 9999999
            lease_data = {
                "gpu_index": 88,
                "gpu_uuid": "GPU-dead",
                "profile": "reranker",
                "pid": dead_pid,
                "port": 8002,
                "acquired_at": "2026-01-01T00:00:00Z",
                "last_heartbeat": "2026-01-01T00:00:00Z",
                "lock_file": str(lock_path),
                "metadata_file": str(meta_path),
            }
            meta_path.write_text(json.dumps(lease_data))
            lock_path.touch()

            cleaned = mgr.clean_stale_leases()
            assert 88 in cleaned
            assert not meta_path.exists()

    def test_no_eligible_gpu_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = GPUResourceManager(lock_dir=tmpdir)
            fake_gpu = GPUSpec(
                index=0,
                uuid="GPU-low",
                name="NVIDIA Low",
                total_memory_mb=80000,
                used_memory_mb=75000,
                free_memory_mb=5000,  # Below threshold
                utilization_gpu_pct=90,
                process_count=5,
            )
            with patch.object(mgr, "list_physical_gpus", return_value=[fake_gpu]):
                with pytest.raises(NoEligibleGPUError):
                    mgr.acquire_lease(
                        profile="generation",
                        pid=os.getpid(),
                        port=8003,
                        min_free_vram_mb=24000,
                    )


class TestServiceManager:
    def test_port_collision_detection(self):
        # Bind a temporary port
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.listen(1)

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                cfg_path = Path(tmpdir) / "cfg.yaml"
                cfg_path.write_text(f"""
version: "1.0"
services:
  test_prof:
    model_id: "test/model"
    default_port: {port}
    min_free_vram_mb: 1000
""")
                mgr = ModelServiceManager(
                    config_path=str(cfg_path),
                    runtime_dir=str(Path(tmpdir) / "runtime"),
                    logs_dir=str(Path(tmpdir) / "logs"),
                )
                assert mgr.is_port_in_use(port) is True

                with pytest.raises(PortCollisionError):
                    mgr.start("test_prof", port_override=port)
        finally:
            s.close()


class TestModelGatewayContracts:
    def test_embedding_failure_contract(self):
        mock_provider = MagicMock(spec=VLLMProvider)
        mock_provider.embed_text.side_effect = ConnectionError("Endpoint unreachable")

        gw = ModelGateway(provider=mock_provider)
        with pytest.raises(ModelUnavailableError) as exc_info:
            gw.embed_text(["test text"])
        assert "Embedding service failure" in str(exc_info.value)

        metrics = gw.get_metrics()
        assert metrics["requests_failed"] == 1

    def test_reranker_fallback_contract(self):
        mock_provider = MagicMock(spec=VLLMProvider)
        mock_provider.rerank.side_effect = ConnectionError("Endpoint unreachable")

        gw = ModelGateway(provider=mock_provider)
        candidates = [
            {"id": "doc1", "content": "alpha content", "score": 0.9},
            {"id": "doc2", "content": "beta content", "score": 0.8},
        ]

        # Case 1: allow_fallback=True -> safe graceful degradation
        res = gw.rerank(query="test", candidates=candidates, allow_fallback=True)
        assert res.degraded is True
        assert res.model == "fallback-first-stage"
        assert len(res.candidates) == 2
        assert res.candidates[0].id == "doc1"
        assert res.candidates[1].id == "doc2"

        # Case 2: allow_fallback=False -> explicit error
        with pytest.raises(ModelUnavailableError):
            gw.rerank(query="test", candidates=candidates, allow_fallback=False)

    def test_generation_failure_contract(self):
        mock_provider = MagicMock(spec=VLLMProvider)
        mock_provider.generate.side_effect = ConnectionError("Endpoint unreachable")

        gw = ModelGateway(provider=mock_provider)
        with pytest.raises(ModelUnavailableError):
            gw.generate(prompt="What is the answer?")

    def test_ssrf_validation(self):
        # Forbidden schemes
        with pytest.raises(SecurityValidationError):
            validate_media_url_security("file:///etc/passwd")

        # Forbidden local loopback
        with pytest.raises(SecurityValidationError):
            validate_media_url_security("http://127.0.0.1:8080/admin")

        with pytest.raises(SecurityValidationError):
            validate_media_url_security("http://localhost/secret")

        # Allowed data URI
        validate_media_url_security("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
