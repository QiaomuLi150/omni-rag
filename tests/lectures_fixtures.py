"""A tiny synthetic course (video, captions, notes PDF, provenance manifest, bundle) for tests of the lecture modules."""

import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from src.lectures.bundle import bundle_from_manifest
from src.lectures.provenance import Asset, CorpusManifest, sha256_file

TOPICS = [("hashing", "hash table collision chaining bucket load factor universal function"),
          ("sorting", "merge sort recursion recurrence subproblem divide conquer comparison")]


def make_video(path: Path, seconds: int = 60, fps: int = 10, size=(160, 90)) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(seconds * fps):
        scene = (i // (fps * 15)) % 4                      # a new picture every 15 s
        img = np.full((size[1], size[0], 3), 30, np.uint8)
        rng = np.random.RandomState(scene + 1)
        for _ in range(6):
            x, y = rng.randint(0, size[0] - 30), rng.randint(0, size[1] - 20)
            cv2.rectangle(img, (x, y), (x + 28, y + 16), tuple(int(c) for c in rng.randint(80, 255, 3)), -1)
        writer.write(img)
    writer.release()


def make_vtt(path: Path, seconds: int = 60) -> None:
    lines = ["WEBVTT", ""]
    for i in range(0, seconds, 3):
        topic = TOPICS[0 if i < seconds // 2 else 1][1].split()
        words = " ".join(topic[(i // 3 + k) % len(topic)] for k in range(6))
        lines += [f"00:{i // 60:02d}:{i % 60:02d}.000 --> 00:{(i + 3) // 60:02d}:{(i + 3) % 60:02d}.000", f"we look at {words}.", ""]
    path.write_text("\n".join(lines))


def make_notes(path: Path) -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "Lecture", fontsize=12, fontname="helv")
    y = 110
    for size, bold, text in [(18, True, "Lecture 9: Test")] + [item for title, body in TOPICS for item in [(14, True, title.title()), (12, False, body), (12, False, body + " again and again")]]:
        page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")
        y += size * 1.8
    doc.save(str(path))
    doc.close()


def make_corpus(root: Path, lectures=("L1",), captions_for=None, seconds: int = 60) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    assets = []
    for lec in lectures:
        (root / lec).mkdir(exist_ok=True)
        make_video(root / lec / "lecture.mp4", seconds)
        make_notes(root / lec / "notes.pdf")
        files = {"video": "lecture.mp4", "notes_pdf": "notes.pdf"}
        if captions_for is None or lec in captions_for:
            make_vtt(root / lec / "captions.vtt", seconds)
            files["transcript_vtt"] = "captions.vtt"
        for role, name in files.items():
            p = root / lec / name
            assets.append(Asset(asset_id=f"{lec}:{role}", lecture_id=lec, role=role, path=f"{lec}/{name}", source_url="https://example.org/" + name, source_page="https://example.org/",
                                retrieved_utc="2026-01-01T00:00:00Z", bytes=p.stat().st_size, sha256=sha256_file(p), license="CC-BY-NC-SA-4.0",
                                attribution=f'"{lec}", by Example, CC BY-NC-SA 4.0, https://example.org/'))
    manifest = CorpusManifest(corpus_id="fixture", title="fixture", description="synthetic", purpose="noncommercial research", assets=assets, created_utc="2026-01-01T00:00:00Z")
    manifest.write(root / "manifest.json")
    bundle = bundle_from_manifest(manifest, "fixturecourse", "Fixture", {lec: "blackboard" for lec in lectures})
    (root / "bundle.json").write_text(json.dumps(bundle.to_dict(), indent=1, sort_keys=True))
    return root
