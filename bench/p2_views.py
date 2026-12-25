"""Restricted views of one recording for the human necessity check (P2).  CPU only; no model, no service.

    python -m bench.p2_views --video REC.mp4 --transcript TRANSCRIPT.txt --notes NOTES.pdf|.txt|.md --out DIR

Three views, each a folder a verifier can be given on its own:
  V1_text         the proofread transcript and the notes (what a text-only system can index), nothing else
  V2_text_frames  V1 plus every keyframe the pipeline's own extractor selects, at the size the pipeline uses (``KeyframeConfig.max_side``), with their times
  V3_full         V1 plus the complete recording (video and sound)
No question, reference answer or category is ever written into a view.  ``MANIFEST.json`` lists every file with its sha256 so that what each verifier saw is on record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(video: Path, transcript: Path, notes: Path, out: Path) -> Dict[str, Any]:
    from src.lectures import keyframes as kf

    out.mkdir(parents=True, exist_ok=True)
    v1, v2, v3 = out / "V1_text", out / "V2_text_frames", out / "V3_full"
    for d in (v1, v2, v3):
        d.mkdir(exist_ok=True)
        shutil.copy2(transcript, d / "transcript.txt")
        shutil.copy2(notes, d / f"notes{Path(notes).suffix}")
    raw = out / "_raw_frames"
    frames, info = kf.extract(Path(video), raw)
    (v2 / "frames").mkdir(exist_ok=True)
    index = []
    for f in frames:                                                  # the extractor already writes each frame at the size the pipeline uses (KeyframeConfig.max_side)
        name = f"frame_{int(f.t) // 60:02d}m{int(f.t) % 60:02d}s_{int(round(f.t * 1000)):07d}.jpg"
        shutil.copy2(f.path, v2 / "frames" / name)
        index.append({"file": name, "t": round(f.t, 3)})
    shutil.rmtree(raw, ignore_errors=True)
    (v2 / "frames_index.json").write_text(json.dumps(index, indent=1))
    shutil.copy2(video, v3 / Path(video).name)
    manifest = {"video": Path(video).name, "video_sha256": _sha(Path(video)), "frames": len(index), "max_side": kf.KeyframeConfig().max_side, "views": {}}
    for d in (v1, v2, v3):
        manifest["views"][d.name] = {str(p.relative_to(d)): _sha(p) for p in sorted(d.rglob("*")) if p.is_file()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return {"out": str(out), "keyframes": len(index), "views": {k: len(v) for k, v in manifest["views"].items()}}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--transcript", type=Path, required=True)
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.video, a.transcript, a.notes, a.out), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
