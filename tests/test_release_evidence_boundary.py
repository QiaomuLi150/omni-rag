"""Which media may reach a model, however a candidate was obtained.

Requests run through the real controller.  The vector store, the reader and
MiniCPM-o are fakes; the reranker is the real client with a capturing HTTP
adapter.  Every image carries its own colour, so the bytes a model received
identify the file they came from.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from PIL import Image
from requests.adapters import BaseAdapter

from src.gateway import production_controller as controller_module
from src.gateway.production_controller import ProductionMultimodalController, ProductionRoute
from src.gateway.request_media import MEDIA_NOT_ALLOWED, AttachmentError, MediaSettings, RequestMedia
from src.gateway.vllm_provider import VLLMProvider
from src.search.engine import PersistentSearchEngine

MB = 1024 * 1024
COLLECTION = "p11_vidore_v3_v0001"
TEXT_HINT = {"p30c_task": "text_retrieval"}


def _png(path: Path, color: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path, format="PNG")
    return str(path)


def _wav(path: Path, seconds: float = 1.0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    import wave

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * int(8000 * seconds))
    return str(path)


def _digest(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Reranker(BaseAdapter):
    """Accepts rerank calls and remembers the digest of every image in them."""

    def __init__(self):
        super().__init__()
        self.images: set[str] = set()
        self.calls = 0

    def send(self, request, **kwargs):
        self.calls += 1
        body = json.loads(request.body)

        def walk(value):
            if isinstance(value, dict):
                url = value.get("url")
                if isinstance(url, str) and url.startswith("data:image"):
                    raw = base64.b64decode(url.split(",", 1)[1])
                    self.images.add(hashlib.sha256(raw).hexdigest())
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        walk(body)
        response = requests.Response()
        response.status_code, response.url, response.request = 200, request.url, request
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps({"results": [
            {"index": i, "relevance_score": 1.0 - i * 0.01} for i in range(len(body.get("documents", [])))
        ]}).encode()
        return response

    def close(self):
        return None


class _Gateway:
    def __init__(self):
        self.reranker = _Reranker()
        self.provider = VLLMProvider(reranker_url="http://reranker.test.invalid", max_retries=0, resend_on_500=False)
        self.provider.session.mount("http://", self.reranker)
        self.reader_media: set[str] = set()
        self.reader_calls = 0

    def embed_text(self, texts, instruction=None):
        return SimpleNamespace(vectors=[[0.1] * 8 for _ in texts])

    def rerank(self, *, query, candidates, top_k=None, **kwargs):
        return self.provider.rerank(query, candidates, top_k=top_k)

    def generate(self, prompt, media=None, max_tokens=128, temperature=0.0, **kwargs):
        self.reader_calls += 1
        for item in media or []:
            if Path(str(item)).is_file():
                self.reader_media.add(_digest(str(item)))
        cited = re.findall(r"\[((?:E\d|doc_p|user_|a|c)\w*)\]", prompt)[:1]  # a prompt label, or an ID
        answer = f"The answer is in the evidence [{cited[0]}]." if cited else "The answer is in the evidence."
        return SimpleNamespace(text=answer, prompt_tokens=1, completion_tokens=1)


class _MiniCPM:
    base_url = "http://minicpm.test.invalid"

    def __init__(self):
        self.audio: list[str] = []
        self.text_calls = 0

    def generate_audio(self, prompt, audio_path=None, **kwargs):
        self.audio.append(str(audio_path))
        return {"text": "A door opens."}

    def generate_video(self, prompt, video_path=None, **kwargs):
        raise AssertionError("no video in these tests")

    def generate_text(self, prompt, **kwargs):
        self.text_calls += 1
        return {"text": "A guess."}


class _Store:
    """The Qdrant client surface the controller uses, over a list of page payloads."""

    def __init__(self, hits, neighbours=()):
        self.hits, self.neighbours = list(hits), list(neighbours)
        self.scrolls: list[tuple[str, object]] = []

    def query_points(self, collection_name, **kwargs):
        return SimpleNamespace(points=[
            SimpleNamespace(id=i, score=1.0 - i * 0.1, payload=dict(row)) for i, row in enumerate(self.hits)
        ])

    def scroll(self, collection_name, scroll_filter, limit=1, **kwargs):
        self.scrolls.append((collection_name, scroll_filter))
        wanted = {c.key: c.match.value for c in scroll_filter.must if hasattr(c.match, "value")}
        found = [
            SimpleNamespace(id=100 + i, payload=dict(row)) for i, row in enumerate(self.neighbours)
            if row["source_id"] == wanted.get("source_id") and row["page_number"] == wanted.get("page_number")
        ]
        return found[:limit], None


class _Engine:
    def __init__(self, store):
        self.client = store

    def get_active_collection(self):
        return COLLECTION

    def get_bm25_model(self):
        return SimpleNamespace(transform_query=lambda query: SimpleNamespace(indices=[], values=[]))

    def _build_filter(self, filters):
        return PersistentSearchEngine._build_filter(self, filters)


def _page(number: int, image: str | None, text: str = "Revenue rose in the second quarter of the year.", **extra):
    row = {
        "item_id": f"doc_p{number}", "source_id": "doc", "page_number": number, "modality": "DOCUMENT_TEXT",
        "text": text,
    }
    if image:
        row["image_path"] = image
    row.update(extra)
    return row


@pytest.fixture()
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("MMR_ROUTE_BY_RELEVANCE", "0")
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path / "approved"))
    monkeypatch.delenv("MMR_CORPUS_MEDIA_CHECK", raising=False)
    monkeypatch.setattr("src.gateway.controller_retrieval.PersistentSearchEngine", lambda **_kwargs: SimpleNamespace(client=None))
    (tmp_path / "approved").mkdir()
    (tmp_path / "private").mkdir()
    return SimpleNamespace(approved=tmp_path / "approved", private=tmp_path / "private", tmp=tmp_path)


def _controller(env, store=None, roots=None):
    gateway, minicpm = _Gateway(), _MiniCPM()
    ctrl = ProductionMultimodalController(model_gateway=gateway, minicpm_client=minicpm)
    ctrl.media_settings = MediaSettings(
        roots=[env.approved.resolve()] if roots is None else roots,
        max_bytes={"image": 20 * MB, "audio": 100 * MB, "video": 500 * MB},
    )
    ctrl.rerank_images = "all"
    if store is not None:
        ctrl.document_search_engine = _Engine(store)
    ctrl._check_minicpm_ready = lambda: True
    return ctrl, gateway, minicpm


def _ask(ctrl, **kwargs):
    kwargs.setdefault("filters", dict(TEXT_HINT))
    return ctrl.execute(query="What changed in revenue?", **kwargs)


def _reached_a_model(gateway) -> set[str]:
    return gateway.reranker.images | gateway.reader_media


# --------------------------------------------------------------- page expansion
def test_expanded_page_with_approved_image_is_delivered(env):
    first = _png(env.approved / "p1.png", "red")
    second = _png(env.approved / "p2.png", "green")
    store = _Store([_page(1, first), _page(3, None)], neighbours=[_page(2, second)])
    ctrl, gateway, _ = _controller(env, store)

    response = _ask(ctrl, enable_page_expansion=True)

    assert _digest(second) in _reached_a_model(gateway), "an approved neighbouring page is still usable"
    assert "doc_p2" in [item.candidate_id for item in response.evidence]


def test_expanded_page_with_unapproved_image_is_not_delivered(env):
    first = _png(env.approved / "p1.png", "red")
    secret = _png(env.private / "p2.png", "blue")
    store = _Store([_page(1, first), _page(3, None)], neighbours=[_page(2, secret, metadata={"image_path": secret})])
    ctrl, gateway, _ = _controller(env, store)

    response = _ask(ctrl, enable_page_expansion=True)

    assert gateway.reranker.calls, "the reranker must have run for this test to mean anything"
    assert _digest(secret) not in _reached_a_model(gateway)
    assert str(env.private) not in json.dumps([item.to_dict() for item in response.evidence], default=str)
    expanded = [item for item in response.evidence if item.candidate_id == "doc_p2"]
    assert expanded, "the page's text is a legitimate text-only representation"
    assert expanded[0].metadata["media_integrity"]["image"]["authorization"] == "DENIED"


def test_expansion_stays_inside_the_request_filters(env):
    store = _Store([_page(1, None)], neighbours=[_page(2, None)])
    ctrl, _, _ = _controller(env, store)

    _ask(ctrl, enable_page_expansion=True, filters={**TEXT_HINT, "tenant": "alpha"}, document_ids=["doc_p1"])

    assert store.scrolls, "expansion ran"
    for _collection, scroll_filter in store.scrolls:
        keys = {condition.key for condition in scroll_filter.must}
        assert {"tenant", "item_id", "source_id", "page_number"} <= keys


def test_expansion_reads_the_selected_corpus(env):
    store = _Store([_page(1, None)], neighbours=[_page(2, None)])
    ctrl, _, _ = _controller(env, store)
    real = ctrl.corpus_registry.resolve
    # A second text corpus, searched by vector only so that no BM25 file is needed.
    ctrl.corpus_registry = SimpleNamespace(
        resolve=lambda name=None: dataclasses.replace(real(name), sparse_vector_name=None) if name else real(name)
    )

    ctrl.execute(query="What changed in revenue?", corpus_scope="nfcorpus_dev", enable_page_expansion=True)

    assert store.scrolls, "expansion ran"
    selected = real("nfcorpus_dev").collection_name
    assert {collection for collection, _ in store.scrolls} == {selected}


# ------------------------------------------------------- configuration defaults
def test_unset_media_roots_approve_nothing(monkeypatch, tmp_path):
    monkeypatch.delenv("MMR_MEDIA_ROOTS", raising=False)
    target = _png(tmp_path / "somewhere" / "photo.png", "red")

    settings = MediaSettings.from_env()

    assert settings.roots == []
    with pytest.raises(AttachmentError) as refused, RequestMedia(settings) as media:
        media.add("image", target)
    assert refused.value.code == MEDIA_NOT_ALLOWED


@pytest.mark.parametrize("value", ["/", "/mnt", "/home", "/tmp", str(Path.home()), str(Path.home().parent), "relative/dir"])
def test_over_broad_or_relative_media_roots_are_refused(monkeypatch, value):
    monkeypatch.setenv("MMR_MEDIA_ROOTS", value)
    with pytest.raises(RuntimeError):
        MediaSettings.from_env()


def test_a_served_gateway_does_not_start_with_the_media_check_off(monkeypatch, tmp_path):
    from api.main import app, lifespan

    for name in ("MMR_API_KEYS", "MMR_API_KEYS_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MMR_MEDIA_ROOTS", str(tmp_path))
    monkeypatch.setenv("MMR_CORPUS_MEDIA_CHECK", "0")

    async def start():
        async with lifespan(app):
            pytest.fail("the gateway started")

    with pytest.raises(RuntimeError, match="MMR_CORPUS_MEDIA_CHECK"):
        asyncio.run(start())


def test_outside_paths_are_refused_whether_or_not_they_exist(env):
    existing = _png(env.private / "there.png", "red")
    with RequestMedia(MediaSettings(roots=[env.approved.resolve()], max_bytes={})) as media:
        codes = []
        for path in (existing, str(env.private / "not_there.png")):
            with pytest.raises(AttachmentError) as refused:
                media.add("image", path)
            codes.append(refused.value.code)
    assert codes == [MEDIA_NOT_ALLOWED, MEDIA_NOT_ALLOWED]


# ------------------------------------------------ acquisition-independent checks
def test_symlink_that_leaves_the_folder_is_not_delivered(env):
    secret = _png(env.private / "secret.png", "blue")
    link = env.approved / "innocent.png"
    link.symlink_to(secret)
    ctrl, gateway, _ = _controller(env, _Store([_page(1, str(link)), _page(2, None)]))

    _ask(ctrl)

    assert gateway.reranker.calls and _digest(secret) not in _reached_a_model(gateway)


def test_metadata_alias_does_not_reintroduce_a_refused_path(env):
    secret = _png(env.private / "secret.png", "blue")
    ctrl, _, _ = _controller(env)
    raw = {
        "id": "c1", "candidate_id": "c1", "source_id": "doc", "content": "text", "modality": "DOCUMENT_TEXT",
        "score": 1.0, "metadata": {"image_path": secret, "frame_paths": [secret]},
    }

    evidence, _ = ctrl._assemble_evidence([raw], ProductionRoute.QWEN_TEXT)

    assert evidence[0].image_path is None and not evidence[0].frame_references
    assert secret not in json.dumps(evidence[0].to_dict(), default=str)


@pytest.mark.parametrize("field", ["image_path", "media_path", "asset_path", "frame_paths"])
def test_cached_or_replayed_candidates_are_checked_again_before_reranking(env, field):
    secret = _png(env.private / "secret.png", "blue")
    ctrl, gateway, _ = _controller(env)
    stale = [
        {"id": f"c{i}", "candidate_id": f"c{i}", "content": "x" * 80, "modality": "DOCUMENT_TEXT", "score": 1.0,
         "metadata": {}, field: [secret] if field == "frame_paths" else secret}
        for i in range(2)
    ]

    ctrl._rerank_candidates("revenue", stale, "off", 10.0)

    assert gateway.reranker.calls and _digest(secret) not in gateway.reranker.images


def test_local_fallback_candidates_are_checked(env):
    secret = _png(env.private / "secret.png", "blue")
    ctrl, _, _ = _controller(env)
    chunk = SimpleNamespace(id="local1", modality="IMAGE", content="", source_id="s", page_number=1,
                            metadata={"image_path": secret})

    candidate = ctrl._chunk_to_candidate(chunk, 1.0, "local")

    assert candidate["image_path"] is None


def test_checking_keeps_identity_and_citation_provenance(env):
    approved = _png(env.approved / "p7.png", "red")
    ctrl, _, _ = _controller(env)
    raw = {
        "id": "doc_p7", "candidate_id": "doc_p7", "source_id": "doc", "page": 7, "content": "text",
        "modality": "DOCUMENT_TEXT", "score": 0.5, "metadata": {"image_path": approved, "title": "Annual report"},
    }
    before = dict(raw, metadata=dict(raw["metadata"]))

    evidence, citations = ctrl._assemble_evidence([raw], ProductionRoute.QWEN_TEXT)

    item = evidence[0]
    assert (item.candidate_id, item.source_id, item.page_number) == ("doc_p7", "doc", 7)
    assert item.image_path == str(Path(approved).resolve())
    assert item.metadata["title"] == "Annual report"
    assert citations[0].candidate_id == "doc_p7"
    assert raw == before, "the caller's candidate is not modified"


def test_text_survives_when_its_image_is_refused(env):
    secret = _png(env.private / "secret.png", "blue")
    ctrl, gateway, _ = _controller(env, _Store([_page(1, secret), _page(2, None)]))

    response = _ask(ctrl)

    assert gateway.reader_calls == 1 and _digest(secret) not in _reached_a_model(gateway)
    first = next(item for item in response.evidence if item.candidate_id == "doc_p1")
    assert first.text and first.metadata["media_integrity"]["image"]["authorization"] == "DENIED"


def test_evidence_with_neither_approved_media_nor_text_is_withheld(env):
    secret = _png(env.private / "secret.png", "blue")
    ctrl, gateway, _ = _controller(env, _Store([_page(1, secret, text="")]))

    response = _ask(ctrl)

    assert response.evidence == [] and gateway.reader_calls == 0


def test_an_uploaded_image_still_reaches_the_reader(env):
    ctrl, gateway, _ = _controller(env)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), "purple").save(buffer, format="PNG")
    upload = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    response = ctrl.execute(query="What colour is this?", image=upload)

    assert hashlib.sha256(buffer.getvalue()).hexdigest() in gateway.reader_media
    assert [item.candidate_id for item in response.evidence] == ["user_image"]


# ------------------------------------------------------------------ audio routes
def _audio_hits(path):
    return lambda query, **kwargs: [{
        "id": "a1", "candidate_id": "a1", "source_id": "clips", "modality": "AUDIO", "content": None,
        "audio_path": path, "score": 0.9, "retrieval_tracks": ["audio_native"],
        "metadata": {"audio_path": path},
    }]


def _audio_request(ctrl):
    return ctrl.execute(query="What sound is this?", filters={"p30c_task": "native_audio_retrieval"})


def test_native_audio_hit_outside_the_folders_is_not_read(env):
    secret = _wav(env.private / "secret.wav")
    ctrl, _, minicpm = _controller(env)
    ctrl.native_audio.search_text = _audio_hits(secret)

    response = _audio_request(ctrl)

    assert minicpm.audio == [] and minicpm.text_calls == 0, "no model is asked about a recording it may not hear"
    assert secret not in json.dumps([item.to_dict() for item in response.evidence], default=str)


def test_native_audio_hit_inside_the_folders_is_read(env):
    clip = _wav(env.approved / "clip.wav")
    ctrl, _, minicpm = _controller(env)
    ctrl.native_audio.search_text = _audio_hits(clip)

    _audio_request(ctrl)

    assert minicpm.audio == [str(Path(clip).resolve())]


def test_recording_length_limit_applies_beside_supplied_context(env):
    clip = _wav(env.approved / "long.wav", seconds=4.0)
    ctrl, gateway, minicpm = _controller(env)
    ctrl.max_attached_seconds = {"audio": 2.0, "video": 2.0}

    for extra in ({"source_context": {"text": "x"}}, {"retrieval_only": True}):
        response = ctrl.execute(query="What is said?", audio=clip, **extra)
        assert "accepts up to 2 s" in response.answer, extra
    assert gateway.reader_calls == 0 and minicpm.audio == [] and minicpm.text_calls == 0


# -------------------------------------------------------------- answer contract
def test_refusal_that_mentions_evidence_blocks_is_not_a_supported_answer():
    from src.gateway.citations import declines_to_answer

    assert declines_to_answer("The provided evidence blocks do not contain the serial number [user_image].")


# -------------------------------------------------------------------- telemetry
def test_media_folders_outside_home_are_scrubbed_from_public_text(monkeypatch):
    from api.sanitize import sanitize_paths

    monkeypatch.setenv("MMR_MEDIA_ROOTS", "/srv/private-media")
    assert sanitize_paths("see /srv/private-media/a/b.png") == "see [server_path]"
