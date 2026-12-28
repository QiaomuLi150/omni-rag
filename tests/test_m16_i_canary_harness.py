"""Offline invariants for the M16-I bounded direct-provider canary harness."""

from pathlib import Path

from research.experiments.m16i_run_joint_av_canary import _media_summary, _visual_payload


def test_visual_arm_preserves_exact_images_and_removes_audio():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "[t=0:00]"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
                    {"type": "audio_url", "audio_url": {"url": "/unused.wav"}},
                ],
            }
        ],
        "max_tokens": 96,
    }
    visual = _visual_payload(payload)
    assert visual["messages"][0]["content"] == [payload["messages"][0]["content"][0], payload["messages"][0]["content"][1]]
    assert all(part["type"] != "audio_url" for part in visual["messages"][0]["content"])
    assert payload["messages"][0]["content"][2]["type"] == "audio_url"


def test_media_summary_hashes_data_uri_images(tmp_path: Path):
    payload = {
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}}]}]
    }
    summary = _media_summary(payload)
    assert summary["parts"][0]["bytes"] == 1
    assert summary["parts"][0]["sha256"] == "6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d"
