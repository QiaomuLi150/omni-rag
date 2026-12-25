"""Options the MiniCPM-o client adds to its requests."""

from src.minicpmo_client import MiniCPMOClient


def _recording_client(**kwargs):
    client = MiniCPMOClient(base_url="http://minicpm.test", **kwargs)
    sent = []

    def fake_post(endpoint, payload):
        sent.append((endpoint, dict(payload)))
        return {"text": "ok"}

    client._post = fake_post
    return client, sent


def test_beam_width_is_left_to_the_server_by_default(monkeypatch):
    monkeypatch.delenv("MMR_MINICPM_NUM_BEAMS", raising=False)
    client, sent = _recording_client()
    client.generate_text("p")
    client.generate_audio("p", audio_base64="AAAA")
    assert all("num_beams" not in payload for _endpoint, payload in sent)


def test_beam_width_can_be_set_per_call_per_client_or_by_environment(monkeypatch):
    monkeypatch.delenv("MMR_MINICPM_NUM_BEAMS", raising=False)
    client, sent = _recording_client()
    client.generate_audio("p", audio_base64="AAAA", num_beams=1)
    assert sent[-1] == ("/generate_audio", {**sent[-1][1], "num_beams": 1})

    client, sent = _recording_client(num_beams=2)
    client.generate_video("p", video_path="/tmp/v.mp4")
    client.generate_image("p", image_base64="AAAA", num_beams=4)
    assert [payload["num_beams"] for _endpoint, payload in sent] == [2, 4], "a per-call value wins over the client's"

    monkeypatch.setenv("MMR_MINICPM_NUM_BEAMS", "1")
    client, sent = _recording_client()
    client.generate_text("p")
    assert sent[-1][1]["num_beams"] == 1
