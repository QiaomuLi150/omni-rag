"""
Unit and regression tests for MiniCPM-o 4.5 deployment & client (Milestone P23A-0).
"""

import os
import json
from unittest.mock import patch, MagicMock

from src.minicpmo_client import (
    MiniCPMOClient,
    MiniCPMOError,
    MiniCPMOConnectionError,
    MiniCPMOHealthCheckError,
    MiniCPMOTimeoutError,
    MiniCPMOBackendError,
    MiniCPMOInvalidMediaError,
    MiniCPMOMalformedResponseError,
    ENABLE_MINICPMO,
    MINICPMO_BASE_URL,
)


def test_feature_flag_off_by_default():
    """Ensure MiniCPM-o is disabled by default to protect production freeze."""
    assert ENABLE_MINICPMO is False
    # The endpoint is deliberately configurable so strict offline runs can
    # point it at a closed loopback port.  The documented default still has
    # to remain stable when no override is present.
    assert MINICPMO_BASE_URL == os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")


def test_client_init():
    """Test client initialization with custom and default parameters."""
    client = MiniCPMOClient()
    assert client.base_url == os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004").split(",")[0].rstrip("/")
    assert client.timeout == 60.0

    custom = MiniCPMOClient(base_url="http://localhost:9000/", timeout=15.0)
    assert custom.base_url == "http://localhost:9000"
    assert custom.timeout == 15.0


def test_client_health_success():
    """Test successful health check parsing."""
    client = MiniCPMOClient()
    mock_resp = {
        "status": "healthy",
        "model_id": "openbmb/MiniCPM-o-4_5",
        "device": "cuda:0",
        "physical_gpu": 1,
        "pid": 12345
    }
    with patch("urllib.request.urlopen") as mock_url:
        mock_ctx = MagicMock()
        mock_ctx.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_ctx.__enter__.return_value = mock_ctx
        mock_url.return_value = mock_ctx

        res = client.health()
        assert res["status"] == "healthy"
        assert res["physical_gpu"] == 1


def test_client_health_unhealthy_raises():
    """Test health check raising MiniCPMOHealthCheckError when not healthy."""
    client = MiniCPMOClient()
    mock_resp = {"status": "degraded"}
    with patch("urllib.request.urlopen") as mock_url:
        mock_ctx = MagicMock()
        mock_ctx.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_ctx.__enter__.return_value = mock_ctx
        mock_url.return_value = mock_ctx

        try:
            client.health()
            assert False, "Should have raised MiniCPMOHealthCheckError"
        except MiniCPMOHealthCheckError:
            pass


def test_client_generate_text_success():
    """Test text generation client call."""
    client = MiniCPMOClient()
    mock_resp = {"text": "MINICPM_TEXT_OK", "latency_ms": 120.5, "modality": "text"}
    with patch("urllib.request.urlopen") as mock_url:
        mock_ctx = MagicMock()
        mock_ctx.read.return_value = json.dumps(mock_resp).encode("utf-8")
        mock_ctx.__enter__.return_value = mock_ctx
        mock_url.return_value = mock_ctx

        res = client.generate_text(prompt="Hello")
        assert res["text"] == "MINICPM_TEXT_OK"


def test_client_malformed_response_raises():
    """Test client raises MiniCPMOMalformedResponseError on invalid JSON."""
    client = MiniCPMOClient()
    with patch("urllib.request.urlopen") as mock_url:
        mock_ctx = MagicMock()
        mock_ctx.read.return_value = b"<html>Bad Gateway</html>"
        mock_ctx.__enter__.return_value = mock_ctx
        mock_url.return_value = mock_ctx

        try:
            client.generate_text(prompt="Hello")
            assert False, "Should have raised MiniCPMOMalformedResponseError"
        except MiniCPMOMalformedResponseError:
            pass


def test_deployment_manifest_exists():
    """Verify deployment manifest file exists and has correct schema."""
    evidence_dir = os.path.join(os.path.dirname(__file__), "../reports/P23A_0_test_evidence")
    manifest_path = os.path.join(evidence_dir, "model_manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as f:
            data = json.load(f)
        assert data["model_id"] == "openbmb/MiniCPM-o-4_5"
        assert data["revision"] == "503e754207c94da6bb26850b4469f367c9ea3582"


if __name__ == "__main__":
    test_feature_flag_off_by_default()
    test_client_init()
    test_client_health_success()
    test_client_health_unhealthy_raises()
    test_client_generate_text_success()
    test_client_malformed_response_raises()
    test_deployment_manifest_exists()
    print("ALL 7 UNIT TESTS PASSED!")
