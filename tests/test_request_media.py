"""Loading and validating media attached to a request."""

import base64
import io
import os
from pathlib import Path

import pytest
from PIL import Image

from src.gateway.request_media import (
    MEDIA_NOT_ALLOWED,
    MEDIA_NOT_FOUND,
    MEDIA_REMOTE_URL,
    MEDIA_TOO_LARGE,
    MEDIA_UNREADABLE,
    MEDIA_WRONG_TYPE,
    AttachmentError,
    MediaSettings,
    RequestMedia,
    sniff_kind,
)
from tests.real_media import mp4_bytes

MB = 1024 * 1024


def _png_bytes(size=(4, 4)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, format="PNG")
    return buffer.getvalue()


def _jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.effect_noise((96, 96), 64).convert("RGB").save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def _wav_bytes() -> bytes:
    return b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + b"\x00" * 24


def _settings(root: Path, **limits) -> MediaSettings:
    max_bytes = {"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB}
    max_bytes.update(limits)
    return MediaSettings(roots=[root.resolve()], max_bytes=max_bytes)


def _code(excinfo) -> str:
    return excinfo.value.code


def test_absent_values_add_nothing(tmp_path):
    media = RequestMedia(_settings(tmp_path))
    assert media.add("image", None) is None
    assert media.add("audio", "   ") is None
    assert media.items == {}
    assert media.local_path("image") is None


def test_data_uri_upload_is_decoded_and_materialised(tmp_path):
    payload = _png_bytes()
    uri = "data:image/png;base64," + base64.b64encode(payload).decode()
    with RequestMedia(_settings(tmp_path)) as media:
        item = media.add("image", uri)
        assert (item.kind, item.origin, item.size, item.mime_type) == ("image", "upload", len(payload), "image/png")
        assert item.candidate_id == "user_image"
        local = Path(media.local_path("image"))
        assert local.suffix == ".png" and local.read_bytes() == payload
        assert media.local_path("image") == str(local), "the temp file is written once"
    assert not local.exists(), "temp files are removed when the request ends"


def test_bare_base64_jpeg_is_treated_as_an_upload_not_a_path(tmp_path):
    payload = _jpeg_bytes()
    encoded = base64.b64encode(payload).decode()
    assert encoded.startswith("/9j/") and len(encoded) > 1024  # looks like an absolute path
    with RequestMedia(_settings(tmp_path)) as media:
        item = media.add("image", encoded)
        assert item.origin == "upload" and item.read_bytes() == payload


def test_server_path_inside_an_allowed_folder(tmp_path):
    picture = tmp_path / "docs" / "page.png"
    picture.parent.mkdir()
    picture.write_bytes(_png_bytes())
    media = RequestMedia(_settings(tmp_path))
    item = media.add("image", str(picture))
    assert (item.origin, item.name) == ("path", "page.png")
    assert media.local_path("image") == str(picture.resolve())
    media.close()
    assert picture.exists(), "close() must never delete a server file"


def test_server_path_outside_the_allowed_folders_is_refused(tmp_path):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(), outside.mkdir()
    secret = outside / "secret.png"
    secret.write_bytes(_png_bytes())
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(allowed)).add("image", str(secret))
    assert _code(excinfo) == MEDIA_NOT_ALLOWED
    assert str(secret) not in excinfo.value.message, "the refusal must not echo the server path"


def test_symlink_cannot_escape_the_allowed_folder(tmp_path):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(), outside.mkdir()
    secret = outside / "secret.png"
    secret.write_bytes(_png_bytes())
    link = allowed / "innocent.png"
    os.symlink(secret, link)
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(allowed)).add("image", str(link))
    assert _code(excinfo) == MEDIA_NOT_ALLOWED


def test_parent_directory_segments_cannot_escape_the_allowed_folder(tmp_path):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir(), outside.mkdir()
    (outside / "secret.png").write_bytes(_png_bytes())
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(allowed)).add("image", str(allowed / ".." / "outside" / "secret.png"))
    assert _code(excinfo) == MEDIA_NOT_ALLOWED


def test_missing_file_reports_not_found(tmp_path):
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("audio", str(tmp_path / "missing" / "audio.wav"))
    assert _code(excinfo) == MEDIA_NOT_FOUND
    assert "not found" in excinfo.value.message.lower()


def test_directory_is_not_a_media_file(tmp_path):
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("image", str(tmp_path))
    assert _code(excinfo) == MEDIA_NOT_FOUND


def test_empty_file_is_unreadable(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("image", str(empty))
    assert _code(excinfo) == MEDIA_UNREADABLE


def test_size_limit_applies_to_paths_and_uploads(tmp_path):
    payload = _png_bytes((64, 64))
    picture = tmp_path / "big.png"
    picture.write_bytes(payload)
    settings = _settings(tmp_path, image=len(payload) - 1)
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(settings).add("image", str(picture))
    assert _code(excinfo) == MEDIA_TOO_LARGE
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(settings).add("image", "data:image/png;base64," + base64.b64encode(payload).decode())
    assert _code(excinfo) == MEDIA_TOO_LARGE


def test_remote_urls_are_rejected_not_ignored(tmp_path):
    for url in ("http://127.0.0.1:6333/collections", "https://example.com/a.png"):
        with pytest.raises(AttachmentError) as excinfo:
            RequestMedia(_settings(tmp_path)).add("image", url)
        assert _code(excinfo) == MEDIA_REMOTE_URL


def test_content_must_match_the_declared_kind(tmp_path):
    uri = "data:audio/wav;base64," + base64.b64encode(_png_bytes()).decode()
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("audio", uri)
    assert _code(excinfo) == MEDIA_WRONG_TYPE


def test_mp4_container_is_accepted_as_audio_or_video(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(mp4_bytes(sound=True))
    assert RequestMedia(_settings(tmp_path)).add("video", str(clip)).kind == "video"
    assert RequestMedia(_settings(tmp_path)).add("audio", str(clip)).kind == "audio"


def test_unrecognised_bytes_are_left_to_the_decoder(tmp_path):
    """A format the signature list does not know (Sun AU) is the decoder's to judge, before any model sees it."""
    clip = tmp_path / "clip.au"
    header = b".snd" + b"".join(n.to_bytes(4, "big") for n in (24, 3200, 3, 16000, 1))
    clip.write_bytes(header + b"\x00" * 3200)
    assert RequestMedia(_settings(tmp_path)).add("audio", str(clip)).size == 3224

    junk = tmp_path / "junk.opus"
    junk.write_bytes(b"\x01\x02\x03\x04" * 8)
    with pytest.raises(AttachmentError) as refused:
        RequestMedia(_settings(tmp_path)).add("audio", str(junk))
    assert _code(refused) == MEDIA_WRONG_TYPE


def test_invalid_base64_upload(tmp_path):
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("image", "data:image/png;base64,@@not-base64@@")
    assert _code(excinfo) == MEDIA_UNREADABLE
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(_settings(tmp_path)).add("image", "data:image/png,rawtext")
    assert _code(excinfo) == MEDIA_UNREADABLE


@pytest.mark.parametrize(
    "head,expected",
    [
        (_png_bytes()[:16], "image"),
        (b"\xff\xd8\xff\xe0" + b"\x00" * 12, "image"),
        (b"GIF89a" + b"\x00" * 10, "image"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image"),
        (b"RIFF\x00\x00\x00\x00WAVEfmt ", "audio"),
        (b"ID3\x03" + b"\x00" * 12, "audio"),
        (b"\xff\xfb\x90\x00" + b"\x00" * 12, "audio"),
        (b"fLaC" + b"\x00" * 12, "audio"),
        (b"OggS" + b"\x00" * 12, "audio"),
        (b"\x00\x00\x00\x18ftypM4A " + b"\x00" * 4, "audio"),
        (b"\x00\x00\x00\x18ftypisom" + b"\x00" * 4, "video"),
        (b"\x1a\x45\xdf\xa3" + b"\x00" * 12, "video"),
        (b"RIFF\x00\x00\x00\x00AVI LIST", "video"),
        (b"plain text file.", None),
    ],
)
def test_sniff_kind(head, expected):
    assert sniff_kind(head) == expected


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_MEDIA_ROOTS", os.pathsep.join([str(tmp_path / "a"), str(tmp_path / "b")]))
    monkeypatch.setenv("MMR_MAX_IMAGE_MB", "2")
    settings = MediaSettings.from_env()
    assert settings.roots == [(tmp_path / "a").resolve(), (tmp_path / "b").resolve()]
    assert settings.max_bytes["image"] == 2 * MB
    assert settings.max_bytes["audio"] == 100 * MB


def test_empty_roots_setting_turns_server_paths_off(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_MEDIA_ROOTS", "")
    picture = tmp_path / "page.png"
    picture.write_bytes(_png_bytes())
    with pytest.raises(AttachmentError) as excinfo:
        RequestMedia(MediaSettings.from_env()).add("image", str(picture))
    assert _code(excinfo) == MEDIA_NOT_ALLOWED
    # uploads are unaffected
    uri = "data:image/png;base64," + base64.b64encode(_png_bytes()).decode()
    assert RequestMedia(MediaSettings.from_env()).add("image", uri).origin == "upload"
