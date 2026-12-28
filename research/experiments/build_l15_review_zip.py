"""Build one downloadable ZIP for the human review of ONE lecture video (default L15): the video, a self-contained review form for that lecture only, the stills and contact sheet, the checklist
section, and the supplemental-check material for the demo frames.  It fills in nothing: the form and the templates are blank, the decision is the reviewer's.

    python -m research.experiments.build_l15_review_zip --root data/lectures/ocw_6006_s2020 --lecture ocw6006s20_l15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.lecturebench import video_review as vr  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    ap.add_argument("--lecture", default="ocw6006s20_l15")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--supplemental-only", action="store_true", help="only the supplemental material (updated frames, windows, template), without the video")
    a = ap.parse_args(argv)
    root, lec = a.root, a.lecture
    review = root / vr.PACKET_DIR
    prep = root / "_demo_prep"
    packet = json.loads((review / "packet.json").read_text())
    packet["assets"] = [x for x in packet["assets"] if x["lecture_id"] == lec]
    if not packet["assets"]:
        print(f"no packet for {lec}", file=sys.stderr)
        return 2
    asset = packet["assets"][0]
    import base64
    import io

    from PIL import Image

    thumbs = []
    for t in asset["times"]:
        f = review / lec / "stills" / f"t_{int(round(t['t'] * 10)):06d}.jpg"
        im = Image.open(f).convert("RGB")
        im.thumbnail((240, 135))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=70)
        thumbs.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
    asset["thumbs"] = thumbs
    asset["video"] = "lecture.mp4"                                      # the form is in form/, the video one level up
    form = vr.FORM_TEMPLATE.replace("__DATA__", json.dumps(packet).replace("</", "<\\/"))
    video = root / lec / "lecture.mp4"
    manifest = json.loads((root / "manifest.json").read_text())
    expect = next(x["sha256"] for x in manifest["assets"] if x["asset_id"] == f"{lec}:video")
    sha = expect if a.supplemental_only else hashlib.sha256(video.read_bytes()).hexdigest()
    sel = json.loads((prep / "frame_selection.json").read_text())
    clips = json.loads((prep / "clip_check.json").read_text())["checked"]
    checklist = (review / "CHECKLIST.md").read_text()
    section = re.search(rf"## {lec} .*?(?=\n## ocw6006|\Z)", checklist, re.S)
    template = {"reviewer": "", "date": "", "frame_selection_sha256": hashlib.sha256(json.dumps(sel["frame_ids"]).encode()).hexdigest(),
                "frames_ok": "", "frames_flagged": [], "av_windows_ok": "", "av_windows_flagged": [], "note": "Fill in yourself. frames_ok / av_windows_ok: \"all\" confirms every frame / window; anything you do not confirm goes under *_flagged."}
    readme = f"""# {lec}: human review package

*Prepared by Claude. Nothing in this package is filled in or decided: the form is blank and the templates are empty. The decision is yours.*

Video integrity: SHA-256 of `lecture.mp4` = `{sha}` ({'matches' if sha == expect else 'DOES NOT MATCH'} the manifest). The video is MIT OpenCourseWare, CC BY-NC-SA 4.0; this copy is for your review only.

## Part 1: the licence review (about an hour)
1. Open `form/review_form.html` in a browser (Chrome/Firefox). The time links open `lecture.mp4` at the sampled second in a new tab (keep the file next to `form/`).
2. Watch around each of the {len(asset['times'])} sampled times; listen to each of the {len(asset['audio'])} audio intervals (the form lists them; `CHECKLIST_{lec}.md` has the same lists and what to look for). Use `contact_sheet.jpg` and `stills/` as pointers only.
3. **Include the audience question as a concern** (it is already recorded for the tools in `supplemental/confirmed_exclusions.json`, but your review must list it): start 942.95, end 944.62, what "audience question 'What about the f of n minus 2?'", category privacy (or publicity, your call), status excluded. Then, in the form: record each other concern separately (privacy, publicity, third_party_copyright, trademark) with status excluded / unresolved / accepted (+rationale), tick the scopes (imagery, audio, persons), enter your name and the decision. When everything is ticked the form downloads **reviews.json** (no server needed).
4. Put it on the machine as `data/lectures/ocw_6006_s2020/reviews.json`, then run `python -m bench.lecturebench.license_audit audit --root data/lectures/ocw_6006_s2020` (or tell me and I will).

## Part 2: supplemental check of the demo items (about 10 minutes; do it after Part 1)
* Current state: the q4 audio-video windows are 14:35-15:42 and 15:46-16:40 (the audience interval is cut out, with a 0.5 s margin applied by the tools); the 15:29 frame was replaced by 15:05. Contact-sheet tiles show each frame's exposure span.
* `supplemental/SUPPLEMENTAL_CHECK.md` explains it. Look at `supplemental/*_frames_contact_sheet_1.jpg` and `_2.jpg` (the exact {len(sel['frame_ids'])} frames, with lecture times) and play `lecture.mp4` with sound over the {len(clips)} audio-video windows listed in `supplemental/windows.txt`.
* Fill in `supplemental/supplemental_check.template.json`, save it as `supplemental_check.json`, and put it at `data/lectures/ocw_6006_s2020/_demo_prep/supplemental_check.json`.
* `supplemental/REVIEW_SHEET_q4_q5_q6.md` is the content sheet (questions, expected answers, timestamps) you already reviewed.

Nothing is embedded or sent to any model until both records exist and you authorize the exact counts.
"""
    out = a.out or review / (f"{lec}_supplemental_update.zip" if a.supplemental_only else f"{lec}_review_package.zip")
    top = f"{lec}_review"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        if a.supplemental_only:
            z.writestr(f"{top}/README_UPDATE.md", "# Supplemental update (replaces the supplemental/ folder of the review package)\n\n"
                       "* q4 audio-video windows (approved): 14:35-15:42 (875-942 s) and 15:46-16:40 (946-1000 s), chunks in `supplemental/windows.txt`.\n"
                       "* The audience question 942.95-944.62 s is recorded in `supplemental/confirmed_exclusions.json` (with the tools' 0.5 s margin the protected interval is 942.45-945.12 s). Your own `reviews.json` must still list it as a concern.\n"
                       "* The 15:29 frame was replaced by 15:05 (the former is on screen 929.9-947.9 s, across the excluded interval); contact-sheet tiles show each frame's exposure span.\n"
                       "* Redo Part 2 with these files and fill `supplemental_check.template.json` yourself. `MANIFEST_SHA256.txt` lists the SHA-256 of every file here.\n")
            z.write(root / "confirmed_exclusions.json", f"{top}/supplemental/confirmed_exclusions.json")
            z.write(prep / "frame_selection.json", f"{top}/supplemental/frame_selection.json")
            z.write(prep / "clip_check.json", f"{top}/supplemental/clip_check.json")
            for f in sorted(prep.glob("*_frames_contact_sheet_*.jpg")):
                z.write(f, f"{top}/supplemental/{f.name}")
            for name in ("SUPPLEMENTAL_CHECK.md", "REVIEW_SHEET_q4_q5_q6.md"):
                z.write(prep / name, f"{top}/supplemental/{name}")
            z.writestr(f"{top}/supplemental/windows.txt", "\n".join(sorted({f"{r['id']}  {r['window']}" for r in clips})) + "\n")
            z.writestr(f"{top}/supplemental/supplemental_check.template.json", json.dumps(template, indent=1))
            z.writestr(f"{top}/MANIFEST_SHA256.txt", "\n".join(f"{hashlib.sha256(z.read(n)).hexdigest()}  {n}" for n in sorted(z.namelist())) + "\n")
            z.close()
            print(json.dumps({"zip": str(out), "mb": round(Path(out).stat().st_size / 1e6, 2), "zip_sha256": hashlib.sha256(Path(out).read_bytes()).hexdigest()}))
            return 0
        z.writestr(f"{top}/README.md", readme)
        z.writestr(f"{top}/form/review_form.html", form)
        z.write(video, f"{top}/lecture.mp4")
        z.writestr(f"{top}/CHECKLIST_{lec}.md", "# Video licence review: checklist (this lecture)\n\n" + (section.group(0) if section else checklist))
        z.write(review / lec / "contact_sheet.jpg", f"{top}/contact_sheet.jpg")
        z.write(review / lec / vr_attached(asset), f"{top}/attached_picture.png") if (review / lec / vr_attached(asset)).exists() else None
        for f in sorted((review / lec / "stills").glob("*.jpg")):
            z.write(f, f"{top}/stills/{f.name}")
        for f in sorted(prep.glob("*_frames_contact_sheet_*.jpg")):
            z.write(f, f"{top}/supplemental/{f.name}")
        for name in ("SUPPLEMENTAL_CHECK.md", "REVIEW_SHEET_q4_q5_q6.md"):
            z.write(prep / name, f"{top}/supplemental/{name}")
        z.writestr(f"{top}/supplemental/windows.txt", "\n".join(sorted({f"{r['id']}  {r['window']}" for r in clips})) + "\n")
        z.writestr(f"{top}/supplemental/supplemental_check.template.json", json.dumps(template, indent=1))
        z.write(root / "confirmed_exclusions.json", f"{top}/supplemental/confirmed_exclusions.json")
        z.write(prep / "frame_selection.json", f"{top}/supplemental/frame_selection.json")
        z.write(prep / "clip_check.json", f"{top}/supplemental/clip_check.json")
        z.writestr(f"{top}/MANIFEST_SHA256.txt", "\n".join(f"{hashlib.sha256(z.read(n)).hexdigest()}  {n}" for n in sorted(z.namelist()) if not n.endswith("lecture.mp4")) + f"\n{sha}  {top}/lecture.mp4\n")
    print(json.dumps({"zip_sha256": hashlib.sha256(Path(out).read_bytes()).hexdigest(), "zip": str(out), "mb": round(Path(out).stat().st_size / 1e6, 1), "video_sha_matches_manifest": sha == expect, "times": len(asset["times"]), "audio_intervals": len(asset["audio"])}, indent=1))
    return 0


def vr_attached(asset) -> str:
    return asset.get("attached_picture", "attached_picture.png")


if __name__ == "__main__":
    raise SystemExit(main())
