"""Build the compact evidence package (real video, still and audio excerpts + manifest) for an independent reviewer who cannot reach the local review server.

Extracts, with FFmpeg, from the original ``lecture.mp4`` files (never modified): a ~10 s H.264/AAC clip centred on each checklist timestamp, a full-resolution still at it, and the whole of each
audio interval (+1 s of context each side) as stereo AAC (.m4a).  Checkpoints are read from ``packet.json`` and reconciled against ``CHECKLIST.md``; every output is decoded and checked
against the manifest; the result is zipped.  It reviews nothing: it only gathers evidence.

    python -m bench.lecturebench.build_review_package --root data/lectures/ocw_6006_s2020
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import av  # noqa: E402

PKG = "review_package_for_chatgpt"
CLIP_PAD_S = 5.0
AUDIO_PAD_S = 1.0
FPS = 15
CRF = 28


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def enc(t: float) -> str:
    """Stable filename form of a time: whole seconds as 6 digits, a fractional part as ``p<digits>`` (``8.0`` -> ``t000008``, ``116.2`` -> ``t000116p2``)."""
    whole = int(t)
    frac = round(t - whole, 2)
    if abs(frac) < 1e-9:
        return f"{whole:06d}"
    digits = f"{int(round(frac * 100)):02d}".rstrip("0")
    return f"{whole:06d}p{digits}"


def mmss(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def parse_checklist(text: str) -> Dict[str, Any]:
    """{lecture: {"times": [seconds...], "audio": {id: (start_mmss, end_mmss)}}} from the human-readable checklist, for reconciliation with ``packet.json``."""
    out: Dict[str, Any] = {}
    cur = None
    for line in text.splitlines():
        if line.startswith("## "):
            cur = line[3:].split()[0]
            out[cur] = {"times": [], "audio": {}}
        elif cur and (m := re.match(r"- (\d+:\d{2}) \(([\d.]+) s\):", line)):
            out[cur]["times"].append(float(m.group(2)))
        elif cur and (m := re.match(r"- `(a\d+)` (\d+:\d{2}) to (\d+:\d{2}) \(", line)):
            out[cur]["audio"][m.group(1)] = (m.group(2), m.group(3))
    return out


def run(cmd: List[str]) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-400:])


def probe(path: Path) -> Dict[str, Any]:
    with av.open(str(path)) as c:
        duration = float(c.duration) / 1e6 if c.duration else None
        has_audio = bool(c.streams.audio)
        channels = c.streams.audio[0].channels if has_audio else None
        size = (c.streams.video[0].width, c.streams.video[0].height) if c.streams.video else None
        frames = sum(1 for _ in c.decode(video=0)) if c.streams.video else 0
    peak = 0.0
    if has_audio:
        with av.open(str(path)) as c:
            for fr in c.decode(audio=0):
                peak = max(peak, float(abs(fr.to_ndarray()).max()))
    return {"duration_s": duration, "video_frames": frames, "has_audio": has_audio, "audio_peak": peak, "size": size, "audio_channels": channels}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    root = a.root.resolve()
    rv = root / "_license_review"
    out = rv / PKG
    ff = ffmpeg_exe()
    packet = json.loads((rv / "packet.json").read_text())
    checklist = parse_checklist((rv / "CHECKLIST.md").read_text())
    problems: List[str] = []
    for asset in packet["assets"]:                                  # reconcile the checklist with the structured packet
        lec = asset["lecture_id"]
        ck = checklist.get(lec)
        if ck is None:
            problems.append(f"{lec}: not in CHECKLIST.md")
            continue
        if [round(t, 1) for t in ck["times"]] != [round(t, 1) for t in asset["times_s"]]:
            problems.append(f"{lec}: checklist times differ from packet.json")
        for i in asset["audio"]:
            want = ck["audio"].get(i["id"])
            if want != (mmss(i["start"]), mmss(i["end"])):
                problems.append(f"{lec} {i['id']}: checklist {want} vs packet {(mmss(i['start']), mmss(i['end']))}")
        if set(ck["audio"]) != set(i["id"] for i in asset["audio"]):
            problems.append(f"{lec}: audio ids differ")
    if problems:
        print("RECONCILIATION FAILED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 3
    if out.exists():
        shutil.rmtree(out)
    records: List[Dict[str, Any]] = []
    from src.lectures import transcript as tr

    for asset in packet["assets"]:
        lec = asset["lecture_id"]
        src = (root / asset["video"]).resolve()
        if not src.exists():
            records.append({"lecture_id": lec, "evidence_type": "video", "status": "FAILED: source video missing", "original_media": asset["video"]})
            continue
        with av.open(str(src)) as c:
            dur = float(c.duration) / 1e6
            src_info = {"size": (c.streams.video[0].width, c.streams.video[0].height), "audio": bool(c.streams.audio)}
        cap = root / lec / "captions.vtt"
        cues = tr.parse_vtt(cap.read_text(encoding="utf-8", errors="replace")) if cap.exists() else []
        captions_in = lambda a0, b0: " ".join(f"({mmss(c.start)}) {c.text}" for c in cues if c.start < b0 and c.end > a0)[:1500]
        for sub in ("video_clips", "still_frames", "audio_clips"):
            (out / lec / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy(rv / lec / "contact_sheet.jpg", out / lec / "contact_sheet.jpg")
        for t in asset["times"]:
            ts, why = t["t"], t["why"]
            s0, s1 = max(0.0, ts - CLIP_PAD_S), min(dur, ts + CLIP_PAD_S)
            vid = out / lec / "video_clips" / f"video_t{enc(ts)}.mp4"
            img = out / lec / "still_frames" / f"frame_t{enc(ts)}.jpg"
            base = {"lecture_id": lec, "checkpoint_s": ts, "checkpoint_label": mmss(ts), "description": why, "original_media": asset["video"], "original_duration_s": round(dur, 3),
                    "original_start_s": ts, "original_end_s": ts, "captions": captions_in(s0, s1)}
            for kind, path, cmd in (("video", vid, [ff, "-y", "-v", "error", "-ss", f"{s0:.3f}", "-t", f"{s1 - s0:.3f}", "-i", str(src), "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
                                                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(vid)]),
                                    ("image", img, [ff, "-y", "-v", "error", "-ss", f"{min(ts, max(0.0, dur - 0.1)):.3f}", "-i", str(src), "-frames:v", "1", "-q:v", "2", str(img)])):
                rec = {**base, "evidence_type": kind, "file": str(path.relative_to(out)), "extracted_start_s": round(s0, 3) if kind == "video" else ts, "extracted_end_s": round(s1, 3) if kind == "video" else ts}
                try:
                    run(cmd)
                    rec["status"] = "ok"
                except Exception as exc:
                    rec["status"] = f"FAILED: {exc}"
                records.append(rec)
        for i in asset["audio"]:
            a0, a1 = max(0.0, i["start"] - AUDIO_PAD_S), min(dur, i["end"] + AUDIO_PAD_S)
            f = out / lec / "audio_clips" / f"audio_{i['id']}_{enc(i['start'])}_{enc(i['end'])}.m4a"
            rec = {"lecture_id": lec, "evidence_type": "audio", "interval_id": i["id"], "category": i["category"], "description": i.get("caption") or i["category"], "level_dbfs": i.get("level_dbfs"),
                   "original_media": asset["video"], "original_duration_s": round(dur, 3), "original_start_s": i["start"], "original_end_s": i["end"], "extracted_start_s": round(a0, 3),
                   "extracted_end_s": round(a1, 3), "file": str(f.relative_to(out)), "captions": captions_in(a0, a1)}
            try:
                run([ff, "-y", "-v", "error", "-ss", f"{a0:.3f}", "-t", f"{a1 - a0:.3f}", "-i", str(src), "-vn", "-c:a", "aac", "-b:a", "128k", "-ac", "2", str(f)])
                rec["status"] = "ok"
            except Exception as exc:
                rec["status"] = f"FAILED: {exc}"
            records.append(rec)
    # validation: decode every file, check duration and content
    for r in records:
        if r["status"] != "ok":
            continue
        p = out / r["file"]
        try:
            if r["evidence_type"] == "image":
                from PIL import Image

                with Image.open(p) as im:
                    r["decoded"] = {"size": im.size}
                    if im.size != (640, 360):
                        r["status"] = f"FAILED: still is {im.size}, source is 640x360"
            else:
                info = probe(p)
                r["decoded"] = info
                want = r["extracted_end_s"] - r["extracted_start_s"]
                if info["duration_s"] is None or abs(info["duration_s"] - want) > 0.6:
                    r["status"] = f"FAILED: duration {info['duration_s']} vs {want:.2f}"
                elif r["evidence_type"] == "video" and (info["video_frames"] < 10 or not info["has_audio"]):
                    r["status"] = "FAILED: no video frames or no audio"
                elif r["evidence_type"] == "audio" and (not info["has_audio"] or info["audio_peak"] <= 0):
                    r["status"] = "FAILED: no audio data"
            r["size_bytes"] = p.stat().st_size
        except Exception as exc:
            r["status"] = f"FAILED: not decodable: {exc}"
    counts: Dict[str, Any] = {}
    for r in records:
        d = counts.setdefault(r["lecture_id"], {"video": 0, "image": 0, "audio": 0, "failed": 0})
        if r["status"] == "ok":
            d[r["evidence_type"]] += 1
        else:
            d["failed"] += 1
    expected = {a["lecture_id"]: {"video": len(a["times"]), "image": len(a["times"]), "audio": len(a["audio"])} for a in packet["assets"]}
    complete = all(counts.get(l, {}).get(k) == v for l, e in expected.items() for k, v in e.items()) and all(d["failed"] == 0 for d in counts.values())
    on_disk = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.suffix in (".mp4", ".jpg", ".m4a") and p.name != "contact_sheet.jpg"}
    listed = {r["file"] for r in records if "file" in r}
    manifest = {"summary": {"complete": complete, "expected": expected, "extracted_ok": counts, "files_not_in_manifest": sorted(on_disk - listed), "manifest_files_missing": sorted(f for f in listed if not (out / f).exists()),
                            "clip_pad_s": CLIP_PAD_S, "audio_pad_s": AUDIO_PAD_S, "video_encoding": f"H.264 CRF {CRF}, {FPS} fps, AAC 96k, native 640x360 (the source is 360p: nothing finer exists)",
                            "audio_encoding": "AAC 128k stereo (.m4a)", "filename_scheme": "times: whole seconds as 6 digits, a fraction as p<digits> (116.2 s -> t000116p2)",
                            "reconciliation": "CHECKLIST.md agrees with packet.json for every time and audio interval"}, "records": records}
    (out / "evidence_manifest.json").write_text(json.dumps(manifest, indent=1))
    # supporting files
    for name in ("CHECKLIST.md", "reviews.template.json", "packet.json"):
        shutil.copy(rv / name, out / name)
    shutil.copy(rv / "PRELIMINARY_SCREEN_BY_CLAUDE.md", out / "REFERENCE_ONLY_preliminary_screen_by_Claude.md")
    audit = json.loads((root / "license_audit.json").read_text())
    meta = {"manifest_video_assets": [x for x in json.loads((root / "manifest.json").read_text())["assets"] if x["role"] == "video"],
            "licence_audit_for_videos": [x for x in audit["assets"] if x["role"] == "video"], "licence_notices": {k: audit["notices"][k] for k in ("licence", "changes_made", "no_endorsement", "people", "noncommercial")},
            "embedded_tags_and_speaker_labels": [{"lecture_id": x["lecture_id"], "tags": x["embedded_tags"], "speaker_labels_in_captions": x["speaker_labels_in_captions"]} for x in packet["assets"]]}
    (out / "licence_and_source_metadata.json").write_text(json.dumps(meta, indent=1))
    (out / "README.md").write_text(README.format(complete="YES" if complete else "NO (see evidence_manifest.json summary)", counts=json.dumps(counts)))
    # zip
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    zips = []
    if total < 150 * 1024 * 1024:
        z = rv / f"{PKG}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, Path(PKG) / p.relative_to(out))
        zips.append(z)
    else:
        shared = [p for p in out.iterdir() if p.is_file()]
        for label, files in [("shared", shared)] + [(l, [p for p in (out / l).rglob("*") if p.is_file()]) for l in expected]:
            z = rv / f"{PKG}_{label}.zip"
            with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(files):
                    zf.write(p, Path(PKG) / p.relative_to(out))
            zips.append(z)
    with zipfile.ZipFile(zips[0]) as zf:
        assert zf.testzip() is None
    print(json.dumps({"complete": complete, "counts": counts, "total_bytes": total, "zips": [(str(z), z.stat().st_size) for z in zips], "failures": [(r["lecture_id"], r.get("checkpoint_label") or r.get("interval_id"), r["status"]) for r in records if r["status"] != "ok"]}, indent=1))
    return 0 if complete else 1


README = """# Video licence review evidence package

**Purpose.** Real video, still and audio excerpts from three MIT OpenCourseWare 6.006 (Spring 2020) lecture videos, so that an independent reviewer who cannot reach the project's local review
server can inspect the material a licence review has to cover. Extraction complete: {complete}. Extracted per lecture: {counts}.

**Lectures.** `ocw6006s20_l01` (Lecture 1, Jason Ku), `ocw6006s20_l04` (Lecture 4, Jason Ku), `ocw6006s20_l15` (Lecture 15, Erik Demaine). Source files are 640x360 (360p), 30 fps, stereo AAC.

**How the files map to the checklist.** `CHECKLIST.md` and `packet.json` list, per lecture, 19 times to view and 14 / 12 / 10 audio intervals to hear (a01, a02, ...). For each time there is a ~10 s
clip `<lecture>/video_clips/video_t<time>.mp4` (5 s either side, with the original audio), a full-resolution still `<lecture>/still_frames/frame_t<time>.jpg`; for each audio interval there is
`<lecture>/audio_clips/audio_<id>_<start>_<end>.m4a` (the whole interval plus 1 s of context each side). Times in file names are whole seconds in 6 digits, a fraction as `p<digits>`
(116.2 s is `t000116p2`). The contact sheet per lecture is `<lecture>/contact_sheet.jpg`.

**`evidence_manifest.json`.** `summary` gives expected and extracted counts, `complete`, any file missing from the manifest or the disk, and the encoding. `records` has one entry per file with the lecture,
the checkpoint time or interval id and category, the original start/end, the actually extracted start/end (clipped at the video's start and end), the file, the original media path and duration, the
status (`ok` or `FAILED: ...`), and the caption text spoken in that window. Map every file to the original with these fields.

**What to examine.** All of: the 57 video clips, the 57 stills, the 36 audio clips, the 3 contact sheets, `CHECKLIST.md`, `licence_and_source_metadata.json` (licence evidence, embedded file tags, the
speaker labels found in the captions). `REFERENCE_ONLY_preliminary_screen_by_Claude.md` is a non-validated earlier look: do not treat it as a finding.

**Limits.** The clips are **samples** (about 10 s around 19 times and 10 to 14 audio intervals per lecture, out of 46 to 57 minutes each): they are not a continuous review of the lectures. Final
legal or compliance clearance may require human sign-off.

**Instruction for the downstream reviewer.** Review all supplied video and audio evidence, identify timestamped concerns involving privacy, publicity, third-party copyright, and trademarks, and
populate the review JSON using only evidence actually examined. Clearly distinguish completed evidence inspection from missing verification. Do not invent reviewer identities or mark unperformed
checks as completed.
"""

if __name__ == "__main__":
    raise SystemExit(main())
