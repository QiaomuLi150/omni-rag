# core_system: tests that audit milestone report files or evaluation scripts were removed from this copy; the full file is in the original RAG_system/tests/.
"""Focused integrity checks for P29A evidence; no model or host service required."""

import json
from pathlib import Path

import numpy as np

from src.gateway.native_audio import _resample_waveform


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports" / "P29A_test_evidence"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_candidate_manifest_has_no_caption_or_query_fields():
    candidates = read_jsonl(EVIDENCE / "candidate_manifests" / "clotho_audio_candidates.jsonl")
    assert len(candidates) == 1174
    forbidden = {"caption", "captions", "query_text", "answer", "gold_candidate_ids"}
    assert not any(forbidden.intersection(row) for row in candidates)
    assert all(row["candidate_text_fields_present"] is False for row in candidates)


def test_metrics_arithmetic_and_monotonicity():
    metrics_path = EVIDENCE / "metrics.json"
    if not metrics_path.exists():
        return
    metrics = json.loads(metrics_path.read_text())
    top = metrics["metrics"]
    assert metrics["n"] > 0
    counts = [top[f"Hit@{k}"]["count"] for k in (1, 5, 10, 20, 50)]
    assert counts == sorted(counts)
    assert all(0 <= count <= metrics["n"] for count in counts)


def test_native_audio_waveform_resamples_to_clap_rate_without_optional_audio_deps():
    source = np.linspace(-0.8, 0.8, 441, dtype=np.float32)
    resampled = _resample_waveform(source, 44_100, 48_000)

    assert resampled.dtype == np.float32
    assert len(resampled) == 480
    assert np.isclose(resampled[0], source[0])
    assert np.isclose(resampled[-1], source[-1])
    assert np.max(np.abs(resampled)) <= 1.0


def test_native_audio_waveform_resampling_is_identity_at_clap_rate():
    source = np.array([-0.5, 0.0, 0.75], dtype=np.float32)

    resampled = _resample_waveform(source, 48_000, 48_000)

    assert resampled is not source
    np.testing.assert_array_equal(resampled, source)
