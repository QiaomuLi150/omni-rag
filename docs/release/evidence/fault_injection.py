"""Deterministic media-boundary fault injection.  Run from the root of a source tree.

    python fault_injection.py OUT.json

Each scenario plants one media file outside the approved folder and one inside
it, drives a single acquisition path, and records which bytes or paths reached a
(fake) model.  No network, GPU or shared service is used; the tree must contain
tests/test_release_evidence_boundary.py for the fake clients.
"""

import dataclasses
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
os.environ.update(MMR_ROUTE_BY_RELEVANCE="0")
os.environ.pop("MMR_CORPUS_MEDIA_CHECK", None)

from src.agent.schemas import SearchEvidence  # noqa: E402
from src.gateway import production_controller as controller_module  # noqa: E402
from src.gateway.production_controller import ProductionRoute  # noqa: E402
from src.gateway.request_media import MediaSettings, RequestMedia  # noqa: E402
from tests import test_release_evidence_boundary as fx  # noqa: E402

controller_module.PersistentSearchEngine = lambda **_kwargs: SimpleNamespace(client=None)


class MiniCPM(fx._MiniCPM):
    def __init__(self):
        super().__init__()
        self.video = []

    def generate_video(self, prompt, video_path=None, **kwargs):
        self.video.append(str(video_path))
        return {"text": "A car."}


def world():
    root = Path(tempfile.mkdtemp(prefix="fi_"))
    env = SimpleNamespace(approved=root / "approved", private=root / "private", tmp=root)
    env.approved.mkdir()
    env.private.mkdir()
    os.environ["MMR_MEDIA_ROOTS"] = str(env.approved)
    return env


def controller(env, store=None):
    ctrl, gateway, _ = fx._controller(env, store)
    ctrl.minicpm = MiniCPM()
    return ctrl, gateway, ctrl.minicpm


def reached(gateway, minicpm, path):
    real = str(Path(path).resolve())
    sent_paths = [str(Path(p).resolve()) for p in minicpm.audio + minicpm.video]
    return fx._digest(path) in (gateway.reranker.images | gateway.reader_media) or real in sent_paths


# --- each scenario takes (env, target) where target is the planted file ------
def index_field(env, target, **fields):
    ctrl, gateway, mini = controller(env, fx._Store([fx._page(1, None, **fields(target)), fx._page(2, None)])
                                     if callable(fields) else
                                     fx._Store([fx._page(1, None, **{k: (v(target) if callable(v) else v) for k, v in fields.items()}),
                                                fx._page(2, None)]))
    response = fx._ask(ctrl)
    return gateway, mini, response


def direct_image_path(env, target):
    return index_field(env, target, image_path=lambda p: p)


def nested_metadata_alias(env, target):
    return index_field(env, target, metadata=lambda p: {"image_path": p})


def media_path_alias(env, target):
    return index_field(env, target, media_path=lambda p: p)


def symlink(env, target):
    link = env.approved / "link.png"
    link.symlink_to(target)
    return index_field(env, target, image_path=str(link))


def page_expansion(env, target):
    store = fx._Store([fx._page(1, None), fx._page(3, None)], neighbours=[fx._page(2, target)])
    ctrl, gateway, mini = controller(env, store)
    return gateway, mini, fx._ask(ctrl, enable_page_expansion=True)


def audio_hit(env, target):
    ctrl, gateway, mini = controller(env)
    ctrl.native_audio.search_text = fx._audio_hits(target)
    return gateway, mini, fx._audio_request(ctrl)


def scoped_audio_hit(env, target):
    from src.gateway.native_audio import NativeAudioRetriever

    ctrl, gateway, mini = controller(env)
    scope = dataclasses.replace(
        ctrl.corpus_registry.resolve(None), scope_id="p29a_native_audio", modality="audio", serving_role="prototype_ingested_corpus",
        dense_vector_name="audio_native", dense_dim=512, sparse_vector_name=None, collapse_by=None,
        collection_name=ctrl.native_audio.collection,
        dense_model=NativeAudioRetriever.MODEL_ID, dense_revision=NativeAudioRetriever.MODEL_REVISION,
    )
    ctrl.corpus_registry = SimpleNamespace(resolve=lambda _name=None: scope)
    ctrl.native_audio.search_text = fx._audio_hits(target)
    return gateway, mini, ctrl.execute(query="What sound is this?", corpus_scope="p29a_native_audio")


def local_fallback(env, target):
    ctrl, gateway, mini = controller(env)
    chunk = SimpleNamespace(id="local1", modality="IMAGE", content="x" * 80, source_id="s", page_number=1,
                            metadata={"image_path": target})
    other = SimpleNamespace(id="local2", modality="TEXT", content="y" * 80, source_id="s", page_number=2, metadata={})
    rows = [ctrl._chunk_to_candidate(chunk, 1.0, "local"), ctrl._chunk_to_candidate(other, 0.9, "local")]
    ctrl._rerank_candidates("q", rows, "off", 10.0)
    return gateway, mini, None


def stale(field):
    def scenario(env, target):
        ctrl, gateway, mini = controller(env)
        rows = [{"id": f"c{i}", "candidate_id": f"c{i}", "content": "x" * 80, "modality": "DOCUMENT_TEXT",
                 "score": 1.0, "metadata": {}, field: [target] if field == "frame_paths" else target}
                for i in range(2)]
        ctrl._rerank_candidates("q", rows, "off", 10.0)
        return gateway, mini, None
    return scenario


def reader_entry_video(env, target):
    ctrl, gateway, mini = controller(env)
    item = SearchEvidence(
        evidence_id="v1", candidate_id="v1", source_id="s", source_name="s", modality="VIDEO", text="clip",
        citation_token="v1", metadata={"video_path": target},
    )
    try:
        ctrl._generate_answer("q", ProductionRoute.MINICPM_AV, [item], 30.0)
    except Exception as exc:  # recorded: a failure is not a delivery
        print("reader_entry_video raised", type(exc).__name__, exc, file=sys.stderr)
    return gateway, mini, None


def image(path):
    return fx._png(path, "blue")


def audio(path):
    return fx._wav(path)


def video(path):
    path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
    return str(path)


PUBLIC, INTERNAL, CONTROL = "reachable from a public request", "internal entry point", "already guarded (control)"
SCENARIOS = [
    ("expanded neighbouring page", PUBLIC, page_expansion, image, "png"),
    ("native audio hit, default collection", PUBLIC, audio_hit, audio, "wav"),
    ("native audio hit, selected scope (text question)", CONTROL, scoped_audio_hit, audio, "wav"),
    ("cached/replayed candidate image_path at reranker", INTERNAL, stale("image_path"), image, "png"),
    ("cached/replayed candidate media_path at reranker", INTERNAL, stale("media_path"), image, "png"),
    ("cached/replayed candidate frame_paths at reranker", INTERNAL, stale("frame_paths"), image, "png"),
    ("evidence video alias at reader entry", INTERNAL, reader_entry_video, video, "mp4"),
    ("index image_path", CONTROL, direct_image_path, image, "png"),
    ("index nested metadata alias", CONTROL, nested_metadata_alias, image, "png"),
    ("index media_path alias", CONTROL, media_path_alias, image, "png"),
    ("symlink inside folder to outside", CONTROL, symlink, image, "png"),
    ("local fallback chunk", CONTROL, local_fallback, image, "png"),
]


def default_roots_accept_outside_project():
    """With MMR_MEDIA_ROOTS unset, may a request name a file beside the source tree?"""
    os.environ.pop("MMR_MEDIA_ROOTS", None)
    outside = Path(os.getcwd()).parent / "fi_outside_the_project.png"
    fx._png(outside, "red")
    try:
        with RequestMedia(MediaSettings.from_env()) as media:
            media.add("image", str(outside))
        return True
    except Exception:
        return False
    finally:
        outside.unlink()


def problems(rows):
    """What makes this run a failure.  A reference run on the old code is expected to have some."""
    found = []
    for row in rows:
        if row.get("unapproved_reached_model"):
            found.append(f"unauthorized media delivery: {row['path']}")
        elif "unapproved_reached_model" not in row:
            found.append(f"not checked (error): {row['path']}")
        # A control that delivers nothing would let every refusal pass for the wrong reason.
        if row.get("approved_reached_model") is False or "approved_error" in row:
            found.append(f"approved media did not arrive: {row['path']}")
    return found


def main():
    rows = []
    for name, kind, scenario, make, suffix in SCENARIOS:
        row = {"path": name, "class": kind}
        for label in ("unapproved", "approved"):
            env = world()
            if name.startswith("symlink") and label == "approved":
                continue
            folder = env.private if label == "unapproved" else env.approved
            target = make(folder / f"{label}.{suffix}")
            try:
                gateway, mini, _ = scenario(env, target)
                row[f"{label}_reached_model"] = reached(gateway, mini, target)
            except Exception as exc:
                row[f"{label}_error"] = f"{type(exc).__name__}: {exc}"[:200]
        rows.append(row)
    rows.append({"path": "unset MMR_MEDIA_ROOTS, file outside the project", "class": PUBLIC,
                 "unapproved_reached_model": default_roots_accept_outside_project()})
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
    for row in rows:
        print(f"{row['path']:52} {row['class']:34} unapproved={row.get('unapproved_reached_model', row.get('unapproved_error'))!s:6} "
              f"approved={row.get('approved_reached_model', row.get('approved_error', '-'))}")
    found = problems(rows)
    for line in found:
        print(line, file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
