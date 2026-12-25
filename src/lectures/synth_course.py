"""An original, rights-free synthetic educational lecture: video with changing diagrams, **synchronized narration audio**, captions and typed notes.

It exists to test the omni pipeline offline without any MIT frame: four ten-second segments (binary search tree, hash table, merge sort, stack), each with
* a **diagram** whose label carries a fact that appears only on the board (``n = 7 nodes``, ``m = 5 slots``, ``levels = 3``, ``top = 4``),
* a **spoken sentence** (in the captions, and as audio) with a fact that appears only in speech,
* a **notes** section with a definition.
The narration audio is *not speech*: it is a tone per segment (carrier 300 + 150 i Hz, amplitude-modulated at 4 Hz like syllables), so the audio track can be checked
against the picture sample by sample (``segment_of_audio``) but no recogniser or model can be validated with it.  Its captions say what "is said".

``SimConcept`` gives **simulated** embeddings (a vector per concept; text by its keywords, frames by their segment, queries by their keywords): the cross-modal alignment
is built in, so results from it are labelled *simulated* and say nothing about the real embedder.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SEG_S = 10
FPS = 10
SIZE = (640, 360)
SR = 16000
COURSE_ID = "syncourse"
LECTURE_ID = "SYN1"
ACL_SCOPE = f"course:{COURSE_ID}"


@dataclass(frozen=True)
class Segment:
    key: str
    title: str
    board_fact: str          # drawn on the board only
    speech: str              # said (captions + audio), contains the speech-only fact
    speech_fact: str
    notes: str
    keywords: Tuple[str, ...]


SEGMENTS: Tuple[Segment, ...] = (
    Segment("bst", "Binary search tree", "n = 7 nodes", "A binary search tree keeps smaller keys on the left and larger keys on the right, so every lookup halves the remaining search.",
            "halves the remaining search", "A binary search tree orders keys: left subtree smaller, right subtree larger.", ("tree", "binary", "search", "left", "right", "nodes", "lookup")),
    Segment("hash", "Hash table", "m = 5 slots", "Keeping the load factor below one keeps every chain short, so a lookup takes constant expected time.",
            "load factor below one", "A hash table maps keys to slots; collisions are chained.", ("hash", "table", "slots", "chain", "collision", "load", "factor")),
    Segment("merge", "Merge sort", "levels = 3", "Merging two sorted halves takes linear time at every level, which gives n log n in total.",
            "linear time at every level", "Merge sort splits the array in halves, sorts them and merges.", ("merge", "sort", "halves", "levels", "sorted", "array", "linear")),
    Segment("stack", "Stack", "top = 4", "Push and pop only touch the top, so each of them takes constant time.",
            "only touch the top", "A stack is last in, first out: push and pop at the top.", ("stack", "push", "pop", "top", "last", "first")),
)


def carrier_hz(i: int) -> float:
    return 300.0 + 150.0 * i


def draw_frame(i: int, t_in_seg: float) -> np.ndarray:
    """The diagram of segment ``i`` (BGR); a small marker moves with time so successive frames differ slightly."""
    import cv2

    img = np.full((SIZE[1], SIZE[0], 3), (38, 52, 44), np.uint8)
    white, yellow = (235, 235, 225), (120, 220, 235)
    seg = SEGMENTS[i]
    cv2.putText(img, seg.title, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, white, 2)
    cv2.putText(img, seg.board_fact, (24, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.9, yellow, 2)
    if seg.key == "bst":
        pts = {0: (320, 110), 1: (200, 190), 2: (440, 190), 3: (140, 270), 4: (260, 270), 5: (380, 270), 6: (500, 270)}
        for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
            cv2.line(img, pts[a], pts[b], white, 2)
        for k, p in pts.items():
            cv2.circle(img, p, 22, white, 2)
    elif seg.key == "hash":
        for s in range(5):
            cv2.rectangle(img, (60 + s * 110, 120), (140 + s * 110, 170), white, 2)
        cv2.rectangle(img, (170, 190), (250, 235), white, 2)
        cv2.line(img, (210, 170), (210, 190), white, 2)
    elif seg.key == "merge":
        for lvl in range(3):
            n = 2 ** lvl
            w = 560 // n
            for k in range(n):
                cv2.rectangle(img, (40 + k * w + 4, 90 + lvl * 70), (40 + (k + 1) * w - 4, 130 + lvl * 70), white, 2)
    else:
        for b in range(4):
            cv2.rectangle(img, (240, 250 - b * 50), (400, 295 - b * 50), white, 2)
        cv2.arrowedLine(img, (470, 120), (410, 210), yellow, 2)
    cv2.circle(img, (24 + int(t_in_seg / SEG_S * 590), 62), 5, yellow, -1)
    return img


def narration_audio(seconds: int) -> np.ndarray:
    t = np.arange(seconds * SR) / SR
    seg = np.minimum((t // SEG_S).astype(int), len(SEGMENTS) - 1)
    carrier = np.sin(2 * np.pi * (300.0 + 150.0 * seg) * t)
    am = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t) ** 2
    return (0.35 * carrier * am).astype(np.float32)


def segment_of_audio(samples: np.ndarray, sr: int = SR) -> int:
    """Which segment an audio snippet belongs to, from its dominant frequency (the sync check: audio second t must match the diagram at t)."""
    spec = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    f = float(np.argmax(spec[1:]) + 1) * sr / len(samples)
    return int(round((f - 300.0) / 150.0))


def write_av(path: Path, seconds: int = SEG_S * len(SEGMENTS)) -> None:
    """An mp4 (mpeg4 video + aac audio) in which picture and audio are in step."""
    import av

    audio = narration_audio(seconds)
    with av.open(str(path), "w") as out:
        v = out.add_stream("mpeg4", rate=FPS)
        v.width, v.height, v.pix_fmt = SIZE[0], SIZE[1], "yuv420p"
        a = out.add_stream("aac", rate=SR)
        a.layout = "mono"
        for n in range(seconds * FPS):
            i, tin = min(n // (SEG_S * FPS), len(SEGMENTS) - 1), (n / FPS) % SEG_S
            frame = av.VideoFrame.from_ndarray(draw_frame(i, tin), format="bgr24")
            frame.pts = n
            for p in v.encode(frame):
                out.mux(p)
        for p in v.encode():
            out.mux(p)
        pcm = (audio * 32767).astype(np.int16)
        for s in range(0, len(pcm), 1024):
            chunk = pcm[s:s + 1024].reshape(1, -1)
            af = av.AudioFrame.from_ndarray(chunk, format="s16", layout="mono")
            af.sample_rate = SR
            af.pts = s
            for p in a.encode(af):
                out.mux(p)
        for p in a.encode():
            out.mux(p)


def _vtt_time(t: float) -> str:
    return f"00:{int(t) // 60:02d}:{int(t) % 60:02d}.000"


def write_vtt(path: Path) -> None:
    lines = ["WEBVTT", ""]
    for i, seg in enumerate(SEGMENTS):
        words = seg.speech.split()
        half = len(words) // 2
        for k, part in enumerate((" ".join(words[:half]), " ".join(words[half:]))):
            a = i * SEG_S + k * SEG_S / 2
            lines += [f"{_vtt_time(a)} --> {_vtt_time(a + SEG_S / 2)}", part, ""]
    path.write_text("\n".join(lines))


def write_notes(path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 70), "Lecture", fontsize=12, fontname="helv")
    y = 110
    rows = [(18, True, "Lecture S1: Data structures")]
    for seg in SEGMENTS:
        rows += [(14, True, seg.title), (12, False, seg.notes), (12, False, "Terms: " + ", ".join(seg.keywords) + ".")]
    for size, bold, text in rows:
        page.insert_text((72, y), text, fontsize=size, fontname="hebo" if bold else "helv")
        y += size * 1.8
    doc.save(str(path))
    doc.close()


def register(root: Path, lecture_id: str, course_id: str, title: str) -> None:
    """Write the manifest and bundle for the files ``<root>/<lecture_id>/{lecture.mp4, notes.pdf, captions.vtt}`` (original, generated here)."""
    from src.lectures.bundle import bundle_from_manifest
    from src.lectures.provenance import Asset, CorpusManifest, sha256_file

    root = Path(root)
    lec = root / lecture_id
    assets = []
    for role, name in (("video", "lecture.mp4"), ("notes_pdf", "notes.pdf"), ("transcript_vtt", "captions.vtt")):
        p = lec / name
        assets.append(Asset(asset_id=f"{lecture_id}:{role}", lecture_id=lecture_id, role=role, path=f"{lecture_id}/{name}", source_url="https://example.org/synthetic/" + name,
                            source_page="https://example.org/synthetic/", retrieved_utc="2026-01-01T00:00:00Z", bytes=p.stat().st_size, sha256=sha256_file(p), license="CC-BY-NC-SA-4.0",
                            attribution=f'"{title}", generated by this project for tests, CC BY-NC-SA 4.0, https://example.org/synthetic/'))
    manifest = CorpusManifest(corpus_id=f"synthetic_{course_id}", title=title, description="original generated lecture (no third-party material)", purpose="noncommercial research",
                              assets=assets, created_utc="2026-01-01T00:00:00Z")
    manifest.write(root / "manifest.json")
    from src.lectures.licensecheck import write_fixture_provenance

    write_fixture_provenance(root, __name__ if __name__ != "__main__" else "src.lectures.synth_course")
    bundle = bundle_from_manifest(manifest, course_id, title, {lecture_id: "blackboard"})
    (root / "bundle.json").write_text(json.dumps(bundle.to_dict(), indent=1, sort_keys=True))


def build(root: Path) -> Path:
    """Write the course folder (video, captions, notes, manifest, bundle) and run the CPU ingestion; returns the root.  Everything is original and generated here."""
    from src.lectures.ingest_cpu import IngestConfig, ingest

    root = Path(root)
    lec = root / LECTURE_ID
    lec.mkdir(parents=True, exist_ok=True)
    write_av(lec / "lecture.mp4")
    write_vtt(lec / "captions.vtt")
    write_notes(lec / "notes.pdf")
    register(root, LECTURE_ID, COURSE_ID, "Synthetic lecture S1")
    ingest(root, cfg=IngestConfig(window_target_s=8.0, window_max_s=12.0, window_overlap_s=2.0))     # short windows: the course is only 40 s long
    return root


# ---------------------------------------------------------------------------
# simulated embeddings with the cross-modal alignment built in (labelled SIMULATED everywhere)
# ---------------------------------------------------------------------------

class SimConcept:
    DIM = 2048

    def __init__(self, noise: float = 0.35):
        self.noise = noise
        self.axes = [self._unit(f"concept:{s.key}") for s in SEGMENTS]

    def _unit(self, key: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")
        v = np.random.RandomState(seed).randn(self.DIM)
        return v / np.linalg.norm(v)

    def _noisy(self, base: np.ndarray, key: str) -> np.ndarray:
        v = base + self.noise * self._unit("noise:" + key)
        return v / np.linalg.norm(v)

    def text(self, text: str, key: str = "") -> np.ndarray:
        words = set(re.findall(r"[a-z]+", text.lower()))
        score = [len(words & set(s.keywords)) for s in SEGMENTS]
        base = sum((c * self.axes[i] for i, c in enumerate(score)), np.zeros(self.DIM))
        if not np.any(base):
            base = self._unit("none:" + text)
        return self._noisy(base / np.linalg.norm(base), key or text)

    def frame(self, t: float, key: str) -> np.ndarray:
        return self._noisy(self.axes[min(int(t // SEG_S), len(SEGMENTS) - 1)], key)

    def vectors_for(self, units: List[Any]) -> Dict[str, np.ndarray]:
        out = {}
        for u in units:
            if u.kind.value == "keyframe":
                out[u.item_id] = self.frame(u.start_timestamp, u.item_id)
            elif u.kind.value in ("transcript_window", "notes_section"):
                out[u.item_id] = self.text(u.searchable_text, u.item_id)
        return out
