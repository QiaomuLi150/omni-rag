"""Synthetic educational test media for the P2 necessity pilot (hash tables with chaining).  CPU only: PIL, numpy, PyAV, OpenCV and ffmpeg.  No model, no service, no download.

    python -m bench.p2_media build    --out DIR [--narration DIR_WITH_RECORDED_CLIPS]
    python -m bench.p2_media validate --build DIR [--transcript FILE]

Everything visual and every tone is generated here from the specification in ``docs/sdd/p2/RECORDING_SPEC.md``.  There is no speech synthesizer on this machine, so the
narration is **not** generated: the build writes a narration kit (one short script per clip, ``narration_kit/N##.txt``) and, until recorded clips exist in ``--narration``, a
silent stand-in of estimated length is used and the build is marked ``scaffold``.  A scaffold's transcript is named ``..._PLANNED_unaligned`` and must not be used as the
reference transcript.  With every clip recorded the build is ``narrated`` and the transcript cues are timed from the recorded clips (still to be proofread by a person).

The content is synthetic educational test material, not a recorded lecture.  Facts live in one channel each (speech, handout, slide image, audio, video-with-speech), see FACTS.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

W, H, FPS = 1280, 720, 30
SR = 44100
HL_S = 2.5                                   # the outline on a chain lasts this long, from the first word of the anchor phrase
TONE_S, TONE_GAP_S, TONES_HZ = 1.0, 1.0, (220, 880, 440)
HOLD_S = 8.0                                 # a chart or diagram stays on screen at least this long after the narration
FOOTER = "Synthetic educational test content - not a real lecture"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OUTLINE = (230, 80, 0)
NEW_SIZE_WORDS, NEW_SIZE = "forty-three", 43   # F7 (the first draft used twenty-nine: double-then-next-prime from thirteen gives 29, so it was derivable by convention)

# One spoken clip per entry.  The anchor phrases N05, N07 (F6) are clips of their own so the highlight can start on the first word.
NARRATION: Dict[str, str] = {
    "N01": "Welcome. This is a short lesson on hash tables that use chaining. Our running example is an orchard inventory: every crate has an id, and we want to find any crate quickly.",
    "N02": "A hash table stores items in numbered slots. A hash function maps each crate id to a slot. When two ids map to the same slot, we call that a collision. With chaining, each slot holds a list, and colliding items are added to that list.",
    "N03": "Our table has thirteen slots. We number them from zero.",
    "N04": "Here are three of the chains from our trial.",
    "N05": "This is the chain that caused the slowdown.",
    "N06": "Some chains were fine.",
    "N07": "And this one is fine.",
    "N08": "This chart shows chain lengths after our trial. Each bar is one slot. Take a moment to look at it.",
    "N09": "Chaining is not the only way to handle collisions. In a probing design, when a slot is taken we step on to another slot. This diagram shows some of those steps. Open addressing is the usual name for this design, and we will not cover it further.",
    "N10": "When the table gets too crowded, chains get long, so we resize. We resize at some point; see the handout for the exact rule.",
    "N11": f"After resizing, the table has {NEW_SIZE_WORDS} slots.",
    "N12": "Every item is placed again with the new hash function.",
    "N13": "To feel how the load changes, listen to three tones. Pitch stands for how full the table is.",
    "N14": "That is how the load moved during our trial.",
    "N15": "That is chaining in a nutshell: hash, place in a list, and resize when crowded. The handout has the details. Thanks for watching.",
}

# ("slide", state) | ("say", id[, highlight state]) | ("pause", s) | ("hold", s) | ("tones",)
PLAN: List[Tuple] = [
    ("slide", "s1"), ("pause", 0.5), ("say", "N01"), ("pause", 0.8),
    ("slide", "s2"), ("say", "N02"), ("pause", 0.3), ("say", "N03"), ("pause", 0.8),
    ("slide", "s3"), ("pause", 0.8), ("say", "N04"), ("pause", 0.5), ("say", "N05", "s3B"), ("pause", 0.6), ("say", "N06"), ("pause", 0.5), ("say", "N07", "s3C"), ("pause", 0.8),
    ("slide", "s4"), ("pause", 0.5), ("say", "N08"), ("hold", HOLD_S),
    ("slide", "s5"), ("pause", 0.5), ("say", "N09"), ("hold", HOLD_S),
    ("slide", "s6"), ("pause", 0.5), ("say", "N10"), ("pause", 0.3), ("say", "N11"), ("pause", 0.3), ("say", "N12"), ("pause", 0.8),
    ("slide", "s7"), ("pause", 0.8), ("say", "N13"), ("pause", 0.8), ("tones",), ("pause", 0.8), ("say", "N14"), ("pause", 1.0),
    ("slide", "s8"), ("pause", 0.5), ("say", "N15"), ("pause", 1.5),
]

HANDOUT = [
    ("Hash tables with chaining: handout", "title"),
    ("A hash table stores items in numbered slots. A hash function maps an item's id to a slot.", "p"),
    ("Chaining: each slot holds a list. Items whose ids map to the same slot (a collision) are added to that slot's list.", "p"),
    ("Load factor = number of items divided by number of slots.", "p"),
    ("Resizing rule: Resize when the load factor exceeds 0.75; the new table must have a prime number of slots.", "rule"),
    ("After a resize, every item is placed again using the new hash function.", "p"),
    ("Open addressing is a different way to handle collisions: when a slot is taken, another slot is probed.", "p"),
    (FOOTER + ". Original text generated by the project.", "foot"),
]

FACTS = {      # id: (design value, designated channel, regex of its tokens)
    "F1": ("thirteen slots", "speech:N03", r"\bthirteen\b|\b13\b"),
    "F2": ("resize above load factor 0.75, new size prime", "handout", r"0\.75|three quarters|\bprime\b"),
    "F3": ("longest chain in slot 8, length 6", "slide image s4", r"\bslot (8|eight)\b|\b(longest|tallest|tall)\b"),
    "F4": ("arrow from slot 4 labelled +3", "slide image s5", r"\+\s*3\b|\bplus three\b"),
    "F5": ("three tones 220/880/440 Hz, the second is the highest", "audio", r"\b(high|higher|highest|low|lower|lowest|rising|falling|ascending|descending|louder|loudest|first tone|second tone|third tone|hz|hertz)\b"),
    "F6": ("outline on chain B at 'this is the chain that caused the slowdown', on C at 'and this one is fine'", "video aligned with speech", r"\bchains? [abc]\b|\b(left|middle|center|centre|right|first|second|third|top|bottom) chain\b"),
    "F7": (f"after resizing, {NEW_SIZE_WORDS} slots", "speech:N11", rf"\b{NEW_SIZE_WORDS}\b|\b{NEW_SIZE}\b"),
    "F8": ("no recommended load factor for open addressing", "(absence)", r"open addressing[^.]*\b(recommend\w*|load factor|\d)"),
}
FACT_HOME = {"F1": {"speech:N03"}, "F2": {"handout"}, "F3": {"slide:s4"}, "F4": {"slide:s5"}, "F5": set(), "F6": set(), "F7": {"speech:N11"}, "F8": set()}


# ---------------------------------------------------------------------------
# slides
# ---------------------------------------------------------------------------

class Canvas:
    """A PIL image that records every string drawn on it (for the channel checks) and the smallest font used."""

    def __init__(self, bg=(250, 250, 246), fg=(30, 30, 40)):
        self.im = Image.new("RGB", (W, H), bg)
        self.d = ImageDraw.Draw(self.im)
        self.fg, self.texts, self.min_px = fg, [], 999

    def text(self, xy, s, size=40, bold=False, fill=None, anchor="la"):
        f = ImageFont.truetype(FONT_B if bold else FONT, size)
        self.d.text(xy, s, font=f, fill=fill or self.fg, anchor=anchor)
        self.texts.append(s)
        self.min_px = min(self.min_px, size)

    def footer(self, fill=(110, 110, 110)):
        keep = self.min_px
        self.text((W // 2, H - 22), FOOTER, 18, fill=fill, anchor="mm")
        self.min_px = keep                                    # the label is not content: the smallest font that matters is the content's


def _chains(c: Canvas, outline: Optional[str] = None):
    xs = {"A": 300, "B": 640, "C": 980}
    for L, x in xs.items():
        c.text((x, 175), L, 48, True, anchor="mm")
        for k in range(4):
            y = 250 + k * 110
            if k:
                c.d.line([(x, y - 110 + 34), (x, y - 34)], fill=(70, 70, 90), width=5)
            c.d.ellipse([x - 34, y - 34, x + 34, y + 34], fill=(120, 160, 210), outline=(40, 70, 120), width=4)
    if outline:
        x = xs[outline]
        c.d.rounded_rectangle([x - 78, 135, x + 78, 640], radius=18, outline=OUTLINE, width=6)


def _arc(c: Canvas, x0: float, x1: float, y: float, lift: float, label: str):
    pts = []
    for i in range(41):
        t = i / 40
        px = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * ((x0 + x1) / 2) + t ** 2 * x1
        py = (1 - t) ** 2 * y + 2 * (1 - t) * t * (y - 2 * lift) + t ** 2 * y
        pts.append((px, py))
    c.d.line(pts, fill=(40, 70, 120), width=5)
    c.d.polygon([(x1, y), (x1 - 12, y - 22), (x1 + 12, y - 22)], fill=(40, 70, 120))
    c.text(((x0 + x1) / 2, y - lift - 22), label, 34, True, anchor="mm")


def render(state: str) -> Canvas:
    if state == "s1":
        c = Canvas()
        c.text((W // 2, 300), "Hash tables with chaining:", 60, True, anchor="mm")
        c.text((W // 2, 385), "an orchard inventory", 60, True, anchor="mm")
    elif state == "s2":
        c = Canvas()
        for k, s in enumerate(["a hash function maps an id to a slot", "a collision: two ids, one slot", "chaining: one list per slot"]):
            c.text((140, 200 + k * 130), "•  " + s, 46)
    elif state in ("s3", "s3B", "s3C"):
        c = Canvas()
        c.text((W // 2, 60), "Chains from our trial", 44, True, anchor="mm")
        _chains(c, {"s3B": "B", "s3C": "C"}.get(state))
    elif state == "s4":
        c = Canvas()
        c.text((W // 2, 55), "Chain lengths after the trial", 44, True, anchor="mm")
        x0, y0, top, bw, gap = 200, 620, 160, 84, 36
        c.d.line([(x0, y0), (x0, top - 20)], fill=(60, 60, 60), width=4)
        c.d.line([(x0, y0), (1100, y0)], fill=(60, 60, 60), width=4)
        for v in range(0, 8):
            yy = y0 - v * (y0 - top) / 7
            c.d.line([(x0 - 8, yy), (x0, yy)], fill=(60, 60, 60), width=3)
            c.text((x0 - 20, yy), str(v), 30, anchor="rm")
        c.text((x0 - 20, top - 50), "chain length", 28, anchor="lm")
        c.text((1100, y0 + 62), "slot", 30, anchor="rm")
        for k, (slot, h) in enumerate(zip(range(5, 11), [2, 3, 1, 6, 4, 2])):
            bx = x0 + 70 + k * (bw + gap)
            c.d.rectangle([bx, y0 - h * (y0 - top) / 7, bx + bw, y0], fill=(120, 160, 210), outline=(40, 70, 120), width=3)
            c.text((bx + bw / 2, y0 + 30), str(slot), 30, anchor="mm")
        c.text((x0 + 38, y0 + 30), "...", 30, anchor="mm")
        c.text((1085, y0 + 30), "...", 30, anchor="mm")
    elif state == "s5":
        c = Canvas()
        c.text((W // 2, 55), "Probing", 44, True, anchor="mm")
        bw, gap, x0, y = 120, 14, 130, 470
        cx = {}
        for k, slot in enumerate(range(2, 9)):
            bx = x0 + k * (bw + gap)
            c.d.rectangle([bx, y, bx + bw, y + 90], fill=(235, 238, 245), outline=(40, 70, 120), width=3)
            c.text((bx + bw / 2, y + 45), str(slot), 36, True, anchor="mm")
            cx[slot] = bx + bw / 2
        c.text((x0 - 40, y + 45), "...", 36, anchor="mm")
        c.text((x0 + 7 * (bw + gap) + 10, y + 45), "...", 36, anchor="mm")
        _arc(c, cx[2], cx[3], y, 70, "+1")
        _arc(c, cx[4], cx[7], y, 190, "+3")
        _arc(c, cx[6], cx[8], y, 110, "+2")
    elif state == "s6":
        c = Canvas()
        c.text((W // 2, 280), "When the table is crowded:", 54, True, anchor="mm")
        c.text((W // 2, 370), "resize and place every item again", 54, anchor="mm")
    elif state == "s7":
        c = Canvas(bg=(0, 0, 0), fg=(255, 255, 255))
        c.text((W // 2, H // 2), "Listen", 96, True, anchor="mm")
        c.footer(fill=(150, 150, 150))
        return c
    elif state == "s8":
        c = Canvas()
        c.text((W // 2, H // 2), "Thanks", 96, True, anchor="mm")
    else:
        raise KeyError(state)
    c.footer()
    return c


STATES = ["s1", "s2", "s3", "s3B", "s3C", "s4", "s5", "s6", "s7", "s8"]


# ---------------------------------------------------------------------------
# audio
# ---------------------------------------------------------------------------

def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def tone(hz: float, dur: float = TONE_S) -> np.ndarray:
    n = int(SR * dur)
    t = np.arange(n) / SR
    y = 0.4 * np.sin(2 * np.pi * hz * t)
    f = int(0.02 * SR)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, f))
    y[:f] *= ramp
    y[-f:] *= ramp[::-1]
    return y.astype(np.float32)


def load_clip(path: Path) -> np.ndarray:
    """A recorded clip decoded to mono float at SR; leading and trailing silence trimmed (so a highlight can start on the first word), peak-normalised to 0.8."""
    import av

    out = []
    with av.open(str(path)) as c:
        s = next(x for x in c.streams if x.type == "audio")
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for fr in c.decode(s):
            for r in rs.resample(fr):
                out.append(r.to_ndarray().reshape(-1))
    y = np.concatenate(out).astype(np.float32)
    win = SR // 100
    rms = np.sqrt(np.convolve(y ** 2, np.ones(win) / win, "same"))
    thr = max(0.003, 0.03 * float(rms.max()))
    idx = np.where(rms > thr)[0]
    if len(idx) == 0:
        raise ValueError(f"{path}: no speech found")
    a, b = max(0, idx[0] - int(0.04 * SR)), min(len(y), idx[-1] + int(0.12 * SR))
    y = y[a:b]
    return (y * (0.8 / max(1e-6, float(np.abs(y).max())))).astype(np.float32)


def find_recorded(narr_dir: Optional[Path], sid: str) -> Optional[Path]:
    if narr_dir:
        for ext in ("wav", "m4a", "mp3", "flac", "ogg", "aac", "webm", "opus"):
            p = Path(narr_dir) / f"{sid}.{ext}"
            if p.exists():
                return p
    return None


def est_dur(text: str) -> float:
    return max(1.0, len(text.split()) / 2.4) + 0.3


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def q(t: float) -> float:
    return round(t * FPS) / FPS


def timeline(durs: Dict[str, float]) -> Dict[str, Any]:
    t, state, base = 0.0, None, None
    video: List[Tuple[float, str]] = []
    says, tones_w, hl, slides = [], [], {}, []
    for step in PLAN:
        k = step[0]
        if k == "slide":
            state = base = step[1]
            video.append((t, state))
            slides.append({"state": state, "t0": t})
        elif k == "say":
            sid, d = step[1], durs[step[1]]
            says.append({"id": sid, "t0": t, "t1": t + d, "text": NARRATION[sid]})
            if len(step) > 2:
                video.append((t, step[2]))
                video.append((t + HL_S, base))
                hl[step[2]] = [t, t + HL_S]
                t = max(t + d, t + HL_S)
            else:
                t += d
        elif k in ("pause", "hold"):
            t += step[1]
        elif k == "tones":
            for i, hz in enumerate(TONES_HZ):
                tones_w.append({"hz": hz, "t0": t + i * (TONE_S + TONE_GAP_S), "t1": t + i * (TONE_S + TONE_GAP_S) + TONE_S})
            t += len(TONES_HZ) * TONE_S + (len(TONES_HZ) - 1) * TONE_GAP_S
    for a, b in zip(slides, slides[1:] + [{"t0": t}]):
        a["t1"] = b["t0"]
    return {"video": video, "says": says, "tones": tones_w, "highlights": hl, "slides": slides, "end": t}


def build(out: Path, narr_dir: Optional[Path] = None) -> Dict[str, Any]:
    import imageio_ffmpeg

    out = Path(out)
    for sub in ("slides", "narration_kit"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    clips, status = {}, {}
    for sid, text in NARRATION.items():
        p = find_recorded(narr_dir, sid)
        (out / "narration_kit" / f"{sid}.txt").write_text(text + "\n")
        if p:
            clips[sid] = load_clip(p)
            status[sid] = {"recorded": str(p), "sha256": sha(p), "dur_s": round(len(clips[sid]) / SR, 3), "words_per_s": round(len(text.split()) / (len(clips[sid]) / SR), 2)}
        else:
            status[sid] = {"recorded": None, "estimated_dur_s": round(est_dur(text), 2)}
    narrated = len(clips) == len(NARRATION)
    pm = Path(narr_dir) / "narration_manifest.json" if narr_dir else None
    provenance = json.loads(pm.read_text()) if pm is not None and pm.exists() else None
    durs = {sid: (len(clips[sid]) / SR if sid in clips else est_dur(t)) for sid, t in NARRATION.items()}
    tl = timeline(durs)
    total = q(tl["end"] + 0.5)

    # picture
    slide_meta = {}
    for s in STATES:
        c = render(s)
        c.im.save(out / "slides" / f"{s}.png")
        slide_meta[s] = {"texts": c.texts, "min_font_px": c.min_px, "sha256": sha(out / "slides" / f"{s}.png")}
    cuts = [(q(t), s) for t, s in tl["video"]] + [(total, None)]
    lines = []
    for (t0, s), (t1, _) in zip(cuts, cuts[1:]):
        if t1 > t0:
            lines += [f"file '{(out / 'slides' / (s + '.png')).resolve()}'", f"duration {t1 - t0:.6f}"]
    lines.append(lines[-2])
    (out / "frames.txt").write_text("\n".join(lines) + "\n")

    # sound
    mix = np.zeros(int(SR * total) + SR, np.float32)
    for s in tl["says"]:
        if s["id"] in clips:
            a = int(round(s["t0"] * SR))
            mix[a:a + len(clips[s["id"]])] += clips[s["id"]]
    for w in tl["tones"]:
        a = int(round(w["t0"] * SR))
        tn = tone(w["hz"])
        mix[a:a + len(tn)] += tn
    mix = np.clip(mix[:int(SR * total)], -1, 1)
    with wave.open(str(out / "audio_mix.wav"), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((mix * 32767).astype(np.int16).tobytes())
    tn_all = np.concatenate([tone(hz) if i == 0 else np.concatenate([np.zeros(int(TONE_GAP_S * SR), np.float32), tone(hz)]) for i, hz in enumerate(TONES_HZ)])
    with wave.open(str(out / "tones.wav"), "wb") as f:
        f.setnchannels(1), f.setsampwidth(2), f.setframerate(SR)
        f.writeframes((tn_all * 32767).astype(np.int16).tobytes())

    name = "p2_hash_tables_synthetic.mp4"
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(out / "frames.txt"), "-i", str(out / "audio_mix.wav"),
           "-vf", f"fps={FPS},format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-g", "30", "-bf", "0", "-threads", "1",
           "-c:a", "aac", "-b:a", "128k", "-t", f"{total:.3f}", "-shortest", "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", "-map_metadata", "-1",
           "-metadata", "title=SYNTHETIC educational test content (not a real lecture)", "-movflags", "+faststart", str(out / name)]
    subprocess.run(cmd, check=True)

    # handout
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 70
    for text, kind in HANDOUT:
        size = {"title": 20, "rule": 13, "foot": 9}.get(kind, 12)
        fn = "hebo" if kind in ("title", "rule") else "helv"
        rect = fitz.Rect(60, y, 535, y + 120)
        used = page.insert_textbox(rect, text, fontsize=size, fontname=fn)
        lines_n = max(1, math.ceil(len(text) * size * 0.5 / 475))
        y += lines_n * size * 1.35 + (22 if kind != "foot" else 0)
        if kind == "p" or kind == "rule":
            pass
    doc.set_metadata({"title": "Hash tables with chaining: handout (synthetic educational test content)", "author": "", "creator": "bench/p2_media.py", "producer": "", "creationDate": "", "modDate": ""})
    doc.save(str(out / "handout.pdf"), deflate=True, garbage=4, no_new_id=True)
    doc.close()
    handout_text = "\n".join(t for t, _ in HANDOUT)

    # transcript
    def ts(t):
        h, r = divmod(t, 3600)
        m, s = divmod(r, 60)
        return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"

    cues = [(s["t0"], s["t1"], s["text"]) for s in tl["says"]] + [(tl["tones"][0]["t0"], tl["tones"][-1]["t1"], "[three tones play]")]
    cues.sort()
    tname = "transcript" if narrated else "transcript_PLANNED_unaligned"
    (out / f"{tname}.vtt").write_text("WEBVTT\n\n" + "\n".join(f"{ts(a)} --> {ts(b)}\n{x}\n" for a, b, x in cues))
    (out / f"{tname}.txt").write_text("\n".join(f"[{ts(a)}] {x}" for a, b, x in cues) + "\n")

    tl_out = {**tl, "video": [[round(t, 3), s] for t, s in tl["video"]]}
    (out / "timeline.json").write_text(json.dumps({"narrated": narrated, "fps": FPS, "duration_s": total, **tl_out}, indent=1))
    (out / "narration_kit" / "README.md").write_text(
        "# Narration to record (one audio file per script)\n\n"
        "Record each `N##.txt` as its own file named `N##.wav` (m4a, mp3, flac or ogg also work) and put them in one folder; rebuild with `--narration FOLDER`.\n\n"
        "- Read exactly what is written; do not add, drop or reword (numbers are written as words). About 15 short clips, roughly 90 seconds of speech in all.\n"
        "- Read each clip in a plain, even voice. Do not stress or slow down any word, and do not say the letters A, B or C, or the words 'left', 'middle' or 'right'.\n"
        "- One clip at a time, quiet room, microphone close to the mouth. Leading and trailing silence is trimmed automatically; the highlight starts at the first word of N05 and N07.\n"
        "- Do not record the tones: they are generated.\n"
        "- Sign the release for voice and words (see docs/sdd/p2/RECORDING_SPEC.md, rights). Without it the recording is not used.\n"
        "- A person must proofread the transcript against the audio before it is used as the reference transcript.\n")
    files = {p.name if p.parent == out else f"{p.parent.name}/{p.name}": sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name not in ("MANIFEST.json", "frames.txt")}
    manifest = {
        "status": "narrated (clips recorded; transcript still needs human proofreading)" if narrated else "scaffold: picture, tones and handout are final; narration is a SILENT STAND-IN",
        "label": "synthetic educational test content, not a recorded human lecture",
        "generator": "bench/p2_media.py", "ffmpeg": imageio_ffmpeg.get_ffmpeg_exe().split("/")[-1], "fonts": "DejaVu Sans (free license)",
        "rights": {"slides_tones_handout": "generated by the project from original code and text; no third-party media; license to be set by the owner (proposal: CC BY 4.0)",
                   "narration": ("to be recorded by the owner or a designee; release and license pending" if not narrated else
                                 ("synthesized locally with macOS say (voice and rate in narration_provenance); voice-output licence unverified, see tools/p2_narration_mac/RIGHTS_NOTE.md; internal evaluation use until checked" if provenance else
                                  "recorded by the owner or a designee; release status must be recorded")),
                   "fonts": "DejaVu Sans, Bitstream Vera licence (free to use and embed)"},
        "facts": {k: {"design_value": v[0], "channel": v[1]} for k, v in FACTS.items()},
        "narration_clips": status, **({"narration_provenance": provenance} if provenance else {}), "slides": slide_meta, "duration_s": total, "files_sha256": files, "handout_text_sha256": hashlib.sha256(handout_text.encode()).hexdigest(),
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return manifest


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _ref(state: str, size: Tuple[int, int], build_dir: Path, interp) -> np.ndarray:
    import cv2

    im = cv2.imread(str(build_dir / "slides" / f"{state}.png"))
    return cv2.resize(im, size, interpolation=interp).astype(np.float32)


def classify(frame: np.ndarray, refs: Dict[str, np.ndarray]) -> Tuple[str, float, float]:
    """Nearest reference slide state, its distance and the runner-up's (mean absolute pixel difference)."""
    d = sorted((float(np.abs(frame.astype(np.float32) - r).mean()), s) for s, r in refs.items())
    return d[0][1], d[0][0], d[1][0]


def validate(build_dir: Path, transcript: Optional[Path] = None) -> Dict[str, Any]:
    import cv2
    from src.lectures import avsync, keyframes as kf

    b = Path(build_dir)
    tl = json.loads((b / "timeline.json").read_text())
    man = json.loads((b / "MANIFEST.json").read_text())
    video = b / "p2_hash_tables_synthetic.mp4"
    res: Dict[str, Any] = {"build_status": man["status"], "video_sha256": sha(video), "checks": {}}
    chk = res["checks"]

    cap = cv2.VideoCapture(str(video))
    chk["format"] = {"size": [int(cap.get(3)), int(cap.get(4))], "fps": cap.get(5), "duration_s": round(cap.get(7) / cap.get(5), 2), "ok": (int(cap.get(3)), int(cap.get(4))) == (W, H) and round(cap.get(5)) == FPS}
    cap.release()
    audio16 = avsync.decode_audio(video)
    chk["format"]["audio_s"] = round(len(audio16) / avsync.SR, 2)

    # F5: the tones are in the audio the model receives (16 kHz), in the designed order
    got = []
    for w in tl["tones"]:
        seg = audio16[int((w["t0"] + 0.2) * avsync.SR):int((w["t1"] - 0.2) * avsync.SR)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        got.append(round(float(np.fft.rfftfreq(len(seg), 1 / avsync.SR)[int(spec.argmax())]), 1))
    chk["F5_tones_in_av_audio"] = {"designed_hz": [w["hz"] for w in tl["tones"]], "measured_hz": got, "highest_is_tone_number": 1 + int(np.argmax(got)),
                                   "ok": all(abs(g - w["hz"]) <= 4 for g, w in zip(got, tl["tones"]))}

    # keyframes the pipeline's extractor selects (default config = the ingest defaults) and what each shows
    frames, stats = kf.extract(video, b / "validation" / "keyframes")
    refs_k = {s: _ref(s, cv2.imread(frames[0].path).shape[1::-1], b, cv2.INTER_AREA) for s in STATES}
    krows = []
    for f in frames:
        st, d0, d1 = classify(cv2.imread(f.path).astype(np.float32), refs_k)
        krows.append({"t": f.t, "span": [f.t, f.span_end], "reason": f.reason, "shows": st, "dist": round(d0, 2), "runner_up": round(d1, 2), "file": Path(f.path).name})
    hl_kf = [r for r in krows if r["shows"] in ("s3B", "s3C")]
    chk["keyframes"] = {"extractor": "src/lectures/keyframes.extract, default KeyframeConfig (as ingest_cpu defaults)", "stats": stats, "frames": krows,
                        "F6_highlight_in_a_keyframe": hl_kf, "ok_F6_absent_from_keyframes": not hl_kf,
                        "F3_chart_keyframe": any(r["shows"] == "s4" for r in krows), "F4_diagram_keyframe": any(r["shows"] == "s5" for r in krows),
                        "min_font_px_at_768": {s: round(m["min_font_px"] * 768 / W, 1) for s, m in man["slides"].items() if s in ("s4", "s5")}}

    # the reader's AV frames: the pipeline's own assemble_clip, at several clip phases
    refs_a = {s: _ref(s, (448, int(H * (448 / W))), b, cv2.INTER_LINEAR) for s in ("s3", "s3B", "s3C")}      # the reader's frame: int(h * k) as in avsync.assemble_clip
    av = {}
    for name, (h0, h1) in tl["highlights"].items():
        want = name
        per_phase = []
        for dph in (0.0, 0.25, 0.5, 0.75):
            t0 = max(0.0, h0 - 3.0 + dph)
            clip = avsync.assemble_clip(video, t0, t0 + 9.0, b / "validation" / f"av_{name}_{int(dph * 100):02d}", "p2")
            rows = []
            for s in clip.steps:
                st, d0, d1 = classify(cv2.imread(s.frame_path).astype(np.float32), refs_a)
                mid = (s.t0 + s.t1) / 2
                shown = int(mid * FPS + 0.5) / FPS                                          # the decoder seeks to a frame: the picture the reader gets is the one at this time, not at the nominal middle
                rows.append({"mid_t": round(mid, 2), "frame_t": round(shown, 3), "shows": st, "inside_window": h0 <= shown < h1, "dist": round(d0, 2), "runner_up": round(d1, 2)})
            in_any = lambda m: any(a <= m < z for a, z in tl["highlights"].values())          # a clip may span both highlights
            n_in = sum(1 for r in rows if r["inside_window"] and r["shows"] == want)
            n_false = sum(1 for r in rows if not in_any(r["frame_t"]) and r["shows"] in ("s3B", "s3C"))
            per_phase.append({"clip_start_s": round(t0, 2), "frames_showing_highlight_inside_window": n_in, "false_highlight_frames_outside": n_false, "frames": rows})
        av[name] = {"window_s": [round(h0, 3), round(h1, 3)], "phases": per_phase,
                    "ok": all(p["frames_showing_highlight_inside_window"] >= 2 and p["false_highlight_frames_outside"] == 0 for p in per_phase)}
    chk["F6_highlight_in_av_frames"] = av

    # F6 measured from the video file itself, frame by frame, and against the speech onset when the narration is recorded
    cap = cv2.VideoCapture(str(video))
    refs_f = {s: cv2.imread(str(b / "slides" / f"{s}.png")).astype(np.float32) for s in ("s3", "s3B", "s3C")}
    sync = {}
    for name, (h0, h1) in tl["highlights"].items():
        f0 = max(0, int((h0 - 1.0) * FPS))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        seen = []
        for i in range(int((h1 - h0 + 2.0) * FPS)):
            ok, fr = cap.read()
            if ok and classify(fr.astype(np.float32), refs_f)[0] == name:
                seen.append((f0 + i) / FPS)
        entry = {"outline_first_frame_s": seen[0] if seen else None, "outline_duration_s": round(seen[-1] - seen[0] + 1 / FPS, 3) if seen else 0.0, "timeline_start_s": round(h0, 3)}
        entry["ok_video"] = bool(seen) and abs(entry["outline_duration_s"] - HL_S) <= 0.1 and abs(seen[0] - h0) <= 1.5 / FPS
        if tl["narrated"]:
            sid = {"s3B": "N05", "s3C": "N07"}[name]
            t0 = next(x["t0"] for x in tl["says"] if x["id"] == sid)
            a, z = int((t0 - 0.3) * avsync.SR), int((t0 + 0.6) * avsync.SR)
            seg = audio16[max(0, a):z]
            win = avsync.SR // 100
            rms = np.sqrt(np.convolve(seg ** 2, np.ones(win) / win, "same"))
            onset = max(0, a) / avsync.SR + float(np.argmax(rms > 0.3 * rms.max())) / avsync.SR
            entry.update({"speech_onset_s": round(onset, 3), "onset_minus_outline_start_s": round(onset - seen[0], 3) if seen else None})
            entry["ok_sync"] = bool(seen) and abs(onset - seen[0]) <= 0.15
        sync[name] = entry
    cap.release()
    chk["F6_outline_from_video"] = sync

    # channels: where each fact's tokens occur
    tfile = transcript or (b / ("transcript.vtt" if (b / "transcript.vtt").exists() else "transcript_PLANNED_unaligned.vtt"))
    import fitz

    hp = fitz.open(str(b / "handout.pdf"))
    handout = "\n".join(p.get_text() for p in hp)
    pages = len(hp)
    hp.close()
    ch = {f"slide:{s}": " \n".join(m["texts"]) for s, m in man["slides"].items()}
    ch["handout"] = handout
    for sid, text in NARRATION.items():
        ch[f"speech:{sid}"] = text
    ch["transcript_file"] = "\n".join(x for x in Path(tfile).read_text().splitlines() if x.strip() and "-->" not in x and x != "WEBVTT")     # cue text only, not the times
    occ = {}
    for fid, (_, home, rx) in FACTS.items():
        hits = sorted(k for k, v in ch.items() if re.search(rx, v, re.I))
        allowed = FACT_HOME[fid]
        stray = [k for k in hits if k not in allowed and k != "transcript_file"]
        stray_t = ["transcript_file"] if ("transcript_file" in hits and not any(h.startswith("speech:") and h in allowed for h in hits) and fid not in ("F1", "F7")) else []
        n_t = len(re.findall(rx, ch["transcript_file"], re.I))
        occ[fid] = {"channel": home, "found_in": hits, "unintended": stray + stray_t, "transcript_occurrences": n_t}
        if fid in ("F1", "F7") and n_t != 1:
            occ[fid]["unintended"].append(f"transcript says it {n_t} times (must be once)")
    chk["fact_channels"] = {"facts": occ, "ok": all(not v["unintended"] for v in occ.values()),
                            "note": "text channels only; picture facts (F3, F4, F6) and sound (F5) live in the image or audio by construction and are checked above"}
    oa = re.findall(r"[^.]*open addressing[^.]*\.", handout + " " + NARRATION["N09"], re.I)
    chk["F8_context"] = {"sentences_about_open_addressing": [x.strip() for x in oa], "ok": len(oa) >= 2 and not any(re.search(r"\d|recommend|load factor", x, re.I) for x in oa),
                         "note": "the topic is mentioned (handout and N09) and no number or recommendation is given: the absence is what P2-07 tests"}
    nums = sorted(set(re.findall(r"\d+(?:\.\d+)?", handout)))
    chk["handout"] = {"pages": pages, "numerals": nums, "ok": pages == 1 and nums == ["0.75"]}
    base = cv2.imread(str(b / "slides" / "s3.png"))
    chk["F6_no_persistent_mark"] = {"base_vs_B_changed_pixels": int((np.abs(base.astype(int) - cv2.imread(str(b / "slides" / "s3B.png")).astype(int)).sum(2) > 0).sum()),
                                    "note": "s3 (shown at rest) is rendered without an outline; letters A, B, C are always on screen, the narration never says them"}
    chk["derivability"] = [
        "F7 from F1 and F2: thirteen slots with 'resize above 0.75, new size prime' does not give forty-three; the common conventions (x1.5, x2, x2.5, x3, x4 then next prime) give 23, 29, 37, 41, 53",
        "F1 lower bound: the chart shows slots 5 to 10, so a viewer can infer at least 11 slots, not thirteen",
        "F4 and F3 appear only as images; a person or model needs a frame at the pipeline's size (checked above)"]
    res["all_automated_ok"] = bool(chk["format"]["ok"] and chk["F5_tones_in_av_audio"]["ok"] and chk["keyframes"]["ok_F6_absent_from_keyframes"] and all(v["ok"] for v in av.values()) and all(v["ok_video"] and v.get("ok_sync", True) for v in sync.values())
                                   and chk["keyframes"]["F3_chart_keyframe"] and chk["keyframes"]["F4_diagram_keyframe"] and chk["fact_channels"]["ok"] and chk["handout"]["ok"] and chk["F8_context"]["ok"])
    (b / "validation").mkdir(exist_ok=True)
    _review_sheet(b, krows, av)
    (b / "validation" / "validation.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# ---------------------------------------------------------------------------
# reviewer packet (only from a narrated build)
# ---------------------------------------------------------------------------

REQUIRED_VIEWS = {"text-sufficient": ["V1_text"], "notes-required": ["V0_transcript_only", "V1_text"], "frame-required": ["V1_text", "V2_text_frames"],
                  "AV-required": ["V2_text_frames", "V3_full"], "insufficient-evidence": ["V3_full"], "answerable-but-withheld": ["V3_full"]}


def assign_views(questions: List[Dict[str, Any]], verifiers: Tuple[str, str] = ("X", "Y"), seed: int = 20261101) -> List[Dict[str, Any]]:
    """One task = (question, view, verifier).  A question with two required views gives one view to each verifier, so nobody answers one question from a poorer and a richer view;
    a one-view question goes to both verifiers.  Each view of a question is therefore attempted by one verifier (two-view questions) or two (one-view questions): where only one
    verifier attempted a view the decision is 'single-verifier, provisional'.  Order is shuffled per verifier with the seed; task ids are neutral."""
    import random

    tasks = []
    for k, qd in enumerate(questions):
        views = REQUIRED_VIEWS[qd["category"]]
        if len(views) == 1:
            tasks += [{"question_id": qd["id"], "view": views[0], "verifier": v, "single_verifier": False} for v in verifiers]
        else:
            flip = (k + seed) % 2
            tasks += [{"question_id": qd["id"], "view": vw, "verifier": verifiers[(i + flip) % 2], "single_verifier": True} for i, vw in enumerate(views)]
    out = []
    for v in verifiers:
        mine = [t for t in tasks if t["verifier"] == v]
        random.Random(f"{seed}-{v}").shuffle(mine)
        out += [{**t, "task": f"{v}-{i + 1:02d}"} for i, t in enumerate(mine)]
    return out


VERIFIER_INSTRUCTIONS = """# Instructions for a verifier

You are given a set of task folders (`X-01`, `X-02`, ... or `Y-01`, ...). Each holds one question (`QUESTION.txt`), the material you may use (`material/`) and an answer sheet (`sheet.json`).

1. Work alone. Do not discuss any task with the other verifier, or with anyone, until the coordinator says all sheets are returned.
2. Open the tasks in numerical order. For each, use **only** that task's `material/` folder. Do not open another task's folder, search the web, or use anything you know from elsewhere.
3. Answer the question. In `sheet.json` give: your answer; the basis (`read in the material`, `derived` by a calculation or inference, or `guessed`); where you found it (a time, page or frame name) or `not found`; the minutes you spent; and `could_not_answer` true if the material does not let you answer. Saying you could not answer is a good result, not a failure. Do not guess when you can say you could not answer.
4. Some folders hold a video. Watch and listen to all of it if the question may depend on it. The voice is synthetic. If something in the transcript differs from what you hear, write that in `where_found`; do not silently correct it.
5. Complete the conflict declaration on every sheet. Do not take part if you wrote, recorded or saw the reference answer to any question.
6. Return the sheets as they are. Do not rename, edit or delete files other than the sheet.
"""


def packet(build_dir: Path, out: Path, questions_file: Path, seed: int = 20261101) -> Dict[str, Any]:
    from bench import p2_views

    b, out = Path(build_dir), Path(out)
    man = json.loads((b / "MANIFEST.json").read_text())
    if not man["status"].startswith("narrated"):
        raise SystemExit("this build is a scaffold (narration is a silent stand-in): no reviewer packet is built from it")
    qs = [q for q in json.loads(Path(questions_file).read_text())["questions"] if q.get("source") == "original"]
    vtt, handout, video = b / "transcript.vtt", b / "handout.pdf", b / "p2_hash_tables_synthetic.mp4"
    views = out / "_views"
    p2_views.build(video, vtt, handout, views)
    v0 = views / "V0_transcript_only"
    v0.mkdir(parents=True, exist_ok=True)
    shutil.copy2(vtt, v0 / "transcript.vtt")
    tasks = assign_views(qs, seed=seed)
    qtext = {q["id"]: q["question"] for q in qs}
    for t in tasks:
        d = out / f"verifier_{t['verifier']}" / t["task"]
        shutil.copytree(views / t["view"], d / "material")
        (d / "QUESTION.txt").write_text(qtext[t["question_id"]] + "\n")
        (d / "sheet.json").write_text(json.dumps({"task": t["task"], "verifier": t["verifier"], "view": "(the material in this folder)", "answer": None, "answer_basis": "read in the material | derived | guessed",
                                                  "where_found": None, "minutes_spent": None, "could_not_answer": None, "conflict_declaration": "I did not write, record or see the reference answer: yes/no"}, indent=1))
    for v in ("X", "Y"):
        (out / f"verifier_{v}" / "VERIFIER_INSTRUCTIONS.md").write_text(VERIFIER_INSTRUCTIONS)
    (out / "COORDINATOR_PRIVATE.json").write_text(json.dumps({"tasks": tasks, "seed": seed, "build_sha256": sha(video)}, indent=1))
    shutil.rmtree(views)
    return {"tasks": len(tasks), "out": str(out)}


def _review_sheet(b: Path, krows: List[Dict[str, Any]], av: Dict[str, Any]) -> None:
    """One image for the human reviewers: every keyframe the pipeline's extractor kept, then the reader's AV frames around each outline (clip phase 0).  The reviewer looks; this does not decide."""
    items = [(b / "validation" / "keyframes" / r["file"], f"keyframe t={r['t']:.0f}s ({r['reason']})") for r in krows]
    for name, a in av.items():
        ph = a["phases"][0]
        d = b / "validation" / f"av_{name}_00"
        for r in ph["frames"]:
            f = sorted(d.glob("f_*.jpg"))[ph["frames"].index(r)]
            items.append((f, f"AV frame t={r['mid_t']:.1f}s" + (" [in outline window]" if r["inside_window"] else "")))
    tw, th, cols = 320, 180, 4
    sheet = Image.new("RGB", (cols * (tw + 6) + 6, ((len(items) + cols - 1) // cols) * (th + 24) + 6), "white")
    dr = ImageDraw.Draw(sheet)
    for k, (path, label) in enumerate(items):
        x, y = 6 + (k % cols) * (tw + 6), 6 + (k // cols) * (th + 24)
        dr.text((x, y), label, fill="black")
        sheet.paste(Image.open(path).convert("RGB").resize((tw, th)), (x, y + 16))
    sheet.save(b / "validation" / "review_sheet.jpg", quality=88)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("build")
    a.add_argument("--out", required=True)
    a.add_argument("--narration")
    pk = sub.add_parser("packet")
    pk.add_argument("--build", required=True)
    pk.add_argument("--out", required=True)
    pk.add_argument("--questions", default=str(ROOT / "docs/sdd/p2/questions_draft.json"))
    v = sub.add_parser("validate")
    v.add_argument("--build", required=True)
    v.add_argument("--transcript")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        m = build(Path(args.out), Path(args.narration) if args.narration else None)
        print(m["status"], m["duration_s"], "s")
    elif args.cmd == "packet":
        print(packet(Path(args.build), Path(args.out), Path(args.questions)))
    else:
        r = validate(Path(args.build), Path(args.transcript) if args.transcript else None)
        print("all_automated_ok:", r["all_automated_ok"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
