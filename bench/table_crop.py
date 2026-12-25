"""Cropping utilities for arm C: parse a grounding reply, crop the page image, cache the file.

A box is a fraction of the page (x0, y0, x1, y1 in 0..1).  Qwen3-VL grounds in a 0..1000 relative frame,
as JSON (``{"bbox_2d": [x0, y0, x1, y1]}``) or as ``<|box_start|>(x0,y0),(x1,y1)<|box_end|>``; both parse.
Nothing here calls a model: the replies come from a grounding pass run (and cached) separately, in
``boxes.jsonl`` (``{"case_id", "page_id", "reply"}``), and ``load_boxes`` turns that file into
``case['boxes']`` for ``bench.table_render.arm_c``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]

CROP_DIR = Path(__file__).resolve().parent / "results" / "reader_dx_frozen" / "crops"
MIN_AREA = 0.02       # smaller than 2% of the page: not a table region
MAX_AREA = 0.92       # larger than this saves nothing over the full page
MAX_SIDE = 1600       # pixels; keeps the image-token cost of a crop at or below the page's

_JSON_BOX = re.compile(r'"?bbox_2d"?\s*:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]')
_TAG_BOX = re.compile(r"<\|box_start\|>\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*,\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*<\|box_end\|>")


def normalise(values: Sequence[float], frame: float = 1000.0) -> Optional[Box]:
    """Corners in a 0..frame frame -> a box in 0..1, ordered and clipped; None when it is empty."""
    x0, y0, x1, y1 = (min(max(float(v) / frame, 0.0), 1.0) for v in values)
    x0, x1, y0, y1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def parse_grounding(reply: str) -> List[Box]:
    """Every box in a grounding reply, in the order given."""
    found = [m.groups() for m in _JSON_BOX.finditer(reply or "")] + [m.groups() for m in _TAG_BOX.finditer(reply or "")]
    boxes = [normalise([float(v) for v in g]) for g in found]
    return [b for b in boxes if b is not None]


def usable(box: Box) -> bool:
    area = (box[2] - box[0]) * (box[3] - box[1])
    return MIN_AREA <= area <= MAX_AREA


def table_region(boxes: Iterable[Box]) -> Optional[Box]:
    """The union of the usable boxes (a table the grounder returned in pieces), or None."""
    parts = [b for b in boxes if usable(b)]
    if not parts:
        return None
    union = (min(b[0] for b in parts), min(b[1] for b in parts), max(b[2] for b in parts), max(b[3] for b in parts))
    return union if usable(union) else None


def load_boxes(path: Path, case_id: str) -> Dict[str, Box]:
    """page id -> table region for one case, from the cached grounding replies."""
    out: Dict[str, Box] = {}
    if not Path(path).exists():
        return out
    for row in map(json.loads, open(path)):
        if row["case_id"] == case_id:
            region = table_region(parse_grounding(row["reply"]))
            if region is not None:
                out[str(row["page_id"])] = region
    return out


def crop_name(image: Path, box: Box, margin: float) -> str:
    h = hashlib.sha1(Path(image).read_bytes())
    h.update(repr((tuple(round(v, 4) for v in box), margin)).encode())
    return h.hexdigest()[:20] + ".png"


def crop_to_file(image_path: str, box: Box, out_dir: Optional[Path] = None, margin: float = 0.02) -> Optional[str]:
    """Crop ``box`` (plus a margin) out of the page image; the same page and box give the same file.

    Returns None when the box is unusable, so the caller keeps the full page.  The crop is scaled down
    (never up) so its longest side is at most ``MAX_SIDE``."""
    from PIL import Image

    if not usable(box):
        return None
    out_dir = Path(out_dir or CROP_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / crop_name(Path(image_path), box, margin)
    if target.exists():
        return str(target)
    with Image.open(image_path) as im:
        w, h = im.size
        x0, y0, x1, y1 = box
        region = (int(max(0, x0 - margin) * w), int(max(0, y0 - margin) * h), int(min(1, x1 + margin) * w), int(min(1, y1 + margin) * h))
        crop = im.convert("RGB").crop(region)
    if max(crop.size) > MAX_SIDE:
        scale = MAX_SIDE / max(crop.size)
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
    crop.save(target)
    return str(target)
