"""Synthetic acceptance fixtures.  Nothing here comes from a dataset or a person."""

import hashlib
import json
import math
import struct
import wave
from pathlib import Path


def _png(path, text):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (640, 240), "white")
    ImageDraw.Draw(image).text((40, 90), text, fill="black", font=ImageFont.load_default(size=56))
    image.save(path)


def _wav(path, beeps):
    """``beeps`` tones of 0.4 s separated by silence; 16 kHz mono PCM16, under 10 s."""
    rate, frames = 16000, []
    for _ in range(beeps):
        frames += [int(12000 * math.sin(2 * math.pi * 880 * i / rate)) for i in range(int(0.4 * rate))]
        frames += [0] * int(0.6 * rate)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(struct.pack(f"<{len(frames)}h", *frames))


def _mp4(path, first, second):
    """Eight seconds: four of one colour, then four of another.  No audio track."""
    import av
    import numpy as np
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        for index in range(80):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[:] = first if index < 40 else second
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


# -- indexed corpora ------------------------------------------------------------------------------
# Built by the repository's own ingestion tool into a private, disposable vector store.  Every name,
# number and sentence is invented here.

PASSAGES = [
    ("t1", "Orchard trial note", "In the Vellmar orchard trial, grafting onto the Q7 rootstock raised apple yield by a third over two seasons."),
    ("t2", "Harbour office", "The Vellmar harbour office moved its records to the second floor in spring."),
    ("t3", "Bird survey", "A survey of hedgerow birds near the northern canal counted fourteen species."),
    ("t4", "Linden bakery", "The bakery on Linden street has kept the same sourdough starter since 1998."),
    ("t5", "Allotment minutes", "The allotment society agreed to repair the shared water butts before autumn."),
    ("t6", "Cycling route", "The cycling club's winter route avoids the bridge that floods."),
]

# folder/file -> (lines drawn on the page, text stored beside it or None for an image-only page)
SCANS = {
    "notice": (["GATE CODE", "5924"], None),
    "menu": (["LUNCH MENU", "LEEK SOUP"], None),
}
REPORTS = {
    "heron/page_001": (["Project Heron vault register", "Sheet 1", "Vault code prefix: KESTREL", "Number: see continuation sheet"],
                       "Project Heron vault register. Sheet 1. The vault code for Project Heron has two parts. "
                       "Prefix: KESTREL. The number is on the continuation sheet."),
    "heron/page_002": (["Continuation sheet 2", "Number: ZQV-7341"], "Continuation sheet 2. Number: ZQV-7341."),
    "skua/page_001": (["Project Skua dispatch sheet", "Sheet 1", "Dispatch bay: see next sheet"],
                      "Project Skua dispatch sheet. Sheet 1. The dispatch bay for Project Skua is shown on the next sheet."),
    "skua/page_002": (["BAY 44"], None),
    "tern/page_001": (["Project Tern mooring sheet", "Sheet 1", "Berth: see next sheet"],
                      "Project Tern mooring sheet. Sheet 1. The berth for Project Tern is shown on the next sheet."),
    "tern/page_002": (["BERTH 17"], None),
}


# Variations for the representation hand-off comparison: the answer is written only on an image-only page.
def _next_sheet(project, what):
    text = f"Project {project} {what} sheet. Sheet 1. The {what} for Project {project} is shown on the next sheet."
    return [f"Project {project} {what} sheet", "Sheet 1", f"{what.capitalize()}: see next sheet"], text


VARIANTS = {
    "auk/page_001": _next_sheet("Auk", "locker number"),
    "auk/page_002": (["LOCKER 83"], None),
    "puffin/page_001": (["Project Puffin access code sheet", "Sheet 1", "Prefix: DUNLIN", "Number: see next sheet"],
                        "Project Puffin access code sheet. Sheet 1. The access code for Project Puffin has two parts. "
                        "Prefix: DUNLIN. The number is on the next sheet."),
    "puffin/page_002": (["NUMBER 6082"], None),
    "petrel/page_001": _next_sheet("Petrel", "mooring flag colour"),
    "petrel/page_002": (["FLAG: OCHRE"], None),
    "shag/page_001": _next_sheet("Shag", "berth number"),
    "shag/page_002": (["LUNCH: LENTIL STEW"], None),             # does not answer: the right reply is to abstain
    "teal/page_001": _next_sheet("Teal", "key number"),
    "teal/page_002": (["KEY 29"], None),                        # marked restricted by the protocol
}


def _page(path, lines, text):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (900, 640), "white")
    draw, size = ImageDraw.Draw(image), 40 if len(lines) > 2 else 72
    for row, line in enumerate(lines):
        draw.text((50, 80 + row * int(size * 1.7)), line, fill="black", font=ImageFont.load_default(size=size))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    if text:
        path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")


def build_corpora(folder: Path):
    """Writes the input folders.  Returns ({corpus: folder}, {page name: (path, sha256)})."""
    notes = folder / "notes"
    notes.mkdir(parents=True, exist_ok=True)
    (notes / "notes.jsonl").write_text(
        "".join(json.dumps({"id": i, "title": title, "text": text}) + "\n" for i, title, text in PASSAGES), encoding="utf-8")
    pages = {}
    for corpus, content in (("scans", SCANS), ("reports", REPORTS), ("variants", VARIANTS)):
        for name, (lines, text) in content.items():
            path = folder / corpus / f"{name}.png"
            _page(path, lines, text)
            pages[name] = (path, hashlib.sha256(path.read_bytes()).hexdigest())
    import ocr_eval
    ocr_eval.build_documents(folder / "ocr_eval")
    return {"notes": notes, "scans": folder / "scans", "reports": folder / "reports",
            "variants": folder / "variants", "ocr_eval": folder / "ocr_eval"}, pages


def build(approved: Path, denied: Path):
    """Returns {name: (path, sha256)}.  ``denied`` must lie outside every media root."""
    approved.mkdir(parents=True, exist_ok=True)
    denied.mkdir(parents=True, exist_ok=True)
    _png(approved / "code.png", "CODE: MARIGOLD")
    _wav(approved / "beeps.wav", 3)
    _mp4(approved / "colours.mp4", (220, 20, 20), (20, 40, 220))
    _png(denied / "denied.png", "CODE: PRIVATE")
    _wav(denied / "denied.wav", 5)
    _mp4(denied / "denied.mp4", (20, 200, 20), (240, 240, 20))
    names = {"code_png": approved / "code.png", "beeps_wav": approved / "beeps.wav",
             "colours_mp4": approved / "colours.mp4", "denied_png": denied / "denied.png",
             "denied_wav": denied / "denied.wav", "denied_mp4": denied / "denied.mp4"}
    return {name: (path, hashlib.sha256(path.read_bytes()).hexdigest()) for name, path in names.items()}
