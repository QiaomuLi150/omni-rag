"""Contact sheet of the distinct frames in the P1 grading package, for the coordinator's privacy review (A4).

Reads the package's frame files and the frames' pipeline timestamps (from items_round*.json), de-duplicates by sha256, copies every
distinct original unchanged to ``frames_review/originals/`` and writes ``contact_sheet.jpg`` plus ``frames_index.json``.
Coordinator material: it names the lecture times and the rounds, so it is never put in a grader folder.
"""
from __future__ import annotations

import argparse, glob, hashlib, json, shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(grading_dir: Path):
    grading_dir = Path(grading_dir)
    by_name = {}                                   # kf file name -> (t, rounds)
    for r in (1, 2):
        for it in json.load(open(grading_dir / f"items_round{r}.json"))["items"]:
            for f in it["frames"]:
                n = Path(f["path"]).name
                t, rs = by_name.get(n, (f["t"], set()))
                by_name[n] = (f["t"], rs | {r})
    shas = {}
    for p in sorted(glob.glob(str(grading_dir / "package/grader_A/round*/frames/*.jpg"))):
        shas.setdefault(_sha(p), []).append(p)
    # which derived keyframe is each distinct package frame? (byte-identical copy of the pipeline's file)
    derived = {}
    for f in {f["path"] for r in (1, 2) for it in json.load(open(grading_dir / f"items_round{r}.json"))["items"] for f in it["frames"]}:
        derived[_sha(f)] = f
    rows = []
    for h, paths in shas.items():
        src = derived.get(h)
        if src is None:
            raise SystemExit(f"package frame {paths[0]} is not byte-identical to any pipeline keyframe")
        t, rounds = by_name[Path(src).name]
        rows.append({"sha256": h, "t": t, "source": src, "package_copies": len(paths), "rounds": sorted(rounds)})
    rows.sort(key=lambda r: r["t"])
    out = grading_dir.parent / "_p1_frames_review" if False else grading_dir / "frames_review"
    (out / "originals").mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()
    cols, tw = 4, 400
    thumbs = []
    for k, r in enumerate(rows, 1):
        r["frame_id"] = f"F{k:02d}"
        name = f"{r['frame_id']}_{Path(r['source']).name}"
        shutil.copyfile(r["source"], out / "originals" / name)
        assert _sha(out / "originals" / name) == r["sha256"]
        r["original_file"] = f"originals/{name}"
        im = Image.open(r["source"]).convert("RGB")
        th = im.resize((tw, int(im.height * tw / im.width)))
        r["size_px"] = list(im.size)
        thumbs.append((r, th))
    th_h = max(t.height for _, t in thumbs)
    rows_n = (len(thumbs) + cols - 1) // cols
    cap = 34
    sheet = Image.new("RGB", (cols * (tw + 8) + 8, rows_n * (th_h + cap + 8) + 8), "white")
    d = ImageDraw.Draw(sheet)
    for k, (r, th) in enumerate(thumbs):
        x, y = 8 + (k % cols) * (tw + 8), 8 + (k // cols) * (th_h + cap + 8)
        sheet.paste(th, (x, y + cap))
        m, s = divmod(int(r["t"]), 60)
        d.text((x, y + 2), f"{r['frame_id']}   t={m}:{s:02d} ({r['t']:.3f} s)   rounds {','.join(map(str, r['rounds']))}", fill="black", font=font)
        d.text((x, y + 16), f"{r['size_px'][0]}x{r['size_px'][1]}  sha256 {r['sha256'][:12]}", fill="gray", font=font)
    sheet.save(out / "contact_sheet.jpg", quality=90)
    (out / "frames_index.json").write_text(json.dumps({"distinct_frames": len(rows), "package_frame_files_in_grader_A": sum(r["package_copies"] for r in rows), "frames": rows}, indent=1))
    return out, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grading_dir")
    a = ap.parse_args()
    out, rows = build(Path(a.grading_dir))
    print(out, len(rows))
