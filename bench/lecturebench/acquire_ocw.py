"""Fetch MIT OpenCourseWare 6.006 (Spring 2020) lecture materials with a provenance record.

Each lecture is taken from its public OCW pages: the video (the 300 kbit/s file OCW links from archive.org), the
timestamped WebVTT captions, the transcript PDF, and the lecture notes PDF.  Everything is licensed CC BY-NC-SA 4.0
(the pages declare it in their JSON-LD); the corpus is for noncommercial research use, with attribution, and derivatives
(transcript windows, frames, vectors) are share-alike.  Nothing here uses a model; the only network use is plain HTTP GETs of
public files, one at a time, with a pause between requests.

    python -m bench.lecturebench.acquire_ocw --lectures 1 4 15 --out data/lectures/ocw_6006_s2020
    python -m bench.lecturebench.acquire_ocw --verify  --out data/lectures/ocw_6006_s2020

The manifest (``manifest.json``) is written next to the files and a copy without media is kept in
``bench/lecturebench/corpus/ocw_6006_s2020/`` (committed); the media stay out of git.
"""

from __future__ import annotations

import argparse
import html as htmllib
import json
import re
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures.provenance import Asset, CorpusManifest, attribution_text, sha256_file  # noqa: E402

BASE = "https://ocw.mit.edu"
COURSE = "/courses/6-006-introduction-to-algorithms-spring-2020"
GALLERY = f"{COURSE}/video_galleries/lecture-videos/"
LICENSE_KEY = "CC-BY-NC-SA-4.0"
HOLDER = "MIT OpenCourseWare, Massachusetts Institute of Technology"
USER_AGENT = "omni-rag-research/0.5 (noncommercial research; single sequential fetch; contact: project owner)"
PAUSE_SECONDS = 1.0


class AcquireError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# page parsing (pure functions; tested on small HTML fixtures)
# ---------------------------------------------------------------------------

def lecture_slugs(gallery_html: str) -> Dict[int, str]:
    """{lecture number: resource path} from the lecture-videos gallery."""
    out: Dict[int, str] = {}
    for path in sorted(set(re.findall(r'href="(/courses/6-006[^"#?]*?/resources/lecture-(\d+)-[^"#?]+)"', gallery_html))):
        out[int(path[1])] = path[0]
    return out


def parse_lecture_page(page: str) -> Dict[str, Optional[str]]:
    """Video, captions, transcript PDF, YouTube id and title of one lecture resource page."""
    title = re.search(r"<title>(.*?)\s*\|", page, re.S)
    video = re.search(r'(https://archive\.org/download/[^"\s]+?_300k\.mp4)', page) or re.search(r'(https://archive\.org/download/[^"\s]+\.mp4)', page)
    vtt = re.search(r'(/courses/[^"\s]+\.vtt)', page)
    pdf = re.search(r'(/courses/[^"\s]+_[A-Za-z0-9_-]{11}\.pdf)', page)
    yt = re.search(r"youtube\.com/embed/([A-Za-z0-9_-]{11})", page)
    return {"title": htmllib.unescape(title.group(1)).strip() if title else None, "video": video.group(1) if video else None,
            "vtt": BASE + vtt.group(1) if vtt else None, "transcript_pdf": BASE + pdf.group(1) if pdf else None, "youtube_id": yt.group(1) if yt else None}


def notes_page_path(n: int) -> str:
    """The OCW resource page of lecture ``n``'s notes (the page that presents the PDF, hence its citation target)."""
    return f"{COURSE}/resources/mit6_006s20_lec{n}/"


def parse_notes_page(page: str) -> Optional[str]:
    pdf = re.search(r'(/courses/[^"\s]+_MIT6_006S20_[^"\s]+\.pdf)', page) or re.search(r'(/courses/[^"\s]+\.pdf)', page)
    return BASE + pdf.group(1) if pdf else None


def declared_license(page: str) -> Optional[str]:
    m = re.search(r'"license"\s*:\s*"(https://creativecommons\.org/licenses/[^"]+)"', page)
    return m.group(1) if m else None


def instructors(page: str) -> List[str]:
    return [htmllib.unescape(x).strip() for x in re.findall(r'course-info-instructor[^>]*>([^<]+)</a>', page)]


# ---------------------------------------------------------------------------
# fetching
# ---------------------------------------------------------------------------

def http_get(url: str, dest: Optional[Path] = None, timeout: float = 60.0) -> Tuple[bytes, Dict[str, Optional[str]]]:
    """GET ``url``; with ``dest`` the body is streamed to that file (returned bytes are empty)."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        meta = {"etag": resp.headers.get("ETag"), "last_modified": resp.headers.get("Last-Modified"), "content_type": resp.headers.get("Content-Type"),
                "final_url": resp.geturl()}
        if dest is None:
            return resp.read(), meta
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as handle:
            shutil.copyfileobj(resp, handle, 1 << 20)
        tmp.replace(dest)
        return b"", meta


Fetch = Callable[[str, Optional[Path]], Tuple[bytes, Dict[str, Optional[str]]]]


ROLE_TITLE_SUFFIX = {"video": "", "transcript_vtt": " (captions)", "transcript_pdf": " (transcript)", "notes_pdf": " (lecture notes)"}


def _asset(corpus_dir: Path, lecture_id: Optional[str], role: str, rel: str, url: str, page: str, meta: Dict[str, Optional[str]], title: str, notes: str = "",
           authors: str = "") -> Asset:
    path = corpus_dir / rel
    return Asset(
        asset_id=f"{lecture_id}:{role}" if lecture_id else rel, lecture_id=lecture_id, role=role, path=rel, source_url=url, source_page=page,
        retrieved_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), bytes=path.stat().st_size, sha256=sha256_file(path), license=LICENSE_KEY,
        attribution=attribution_text(LICENSE_KEY, title + ROLE_TITLE_SUFFIX.get(role, ""), HOLDER, page, authors), http={k: v for k, v in meta.items() if k != "final_url"}, notes=notes)


def acquire(numbers: List[int], out: Path, fetch: Fetch = http_get, pause: float = PAUSE_SECONDS, skip_video: bool = False) -> CorpusManifest:
    """Fetch the lectures and write ``manifest.json`` (re-using files already present and verified)."""
    existing = CorpusManifest.read(out / "manifest.json") if (out / "manifest.json").exists() else None
    known = {a.asset_id: a for a in (existing.assets if existing else [])}

    def page(path: str) -> str:
        body, _ = fetch(BASE + path, None)
        time.sleep(pause)
        return body.decode("utf-8", "replace")

    gallery = lecture_slugs(page(GALLERY))
    course_page = page(COURSE + "/")
    if declared_license(course_page) != "https://creativecommons.org/licenses/by-nc-sa/4.0/":
        raise AcquireError("the course page does not declare CC BY-NC-SA 4.0: not fetching")
    course_instructors = instructors(course_page)
    assets: Dict[str, Asset] = dict(known)
    for n in numbers:
        if n not in gallery:
            raise AcquireError(f"lecture {n} is not in the gallery")
        slug = gallery[n]
        lec_page = page(slug)
        if declared_license(lec_page) != "https://creativecommons.org/licenses/by-nc-sa/4.0/":
            raise AcquireError(f"lecture {n}: licence not declared as CC BY-NC-SA 4.0")
        info = parse_lecture_page(lec_page)
        notes_url = parse_notes_page(page(f"{COURSE}/resources/mit6_006s20_lec{n}/"))
        lecture_id = f"ocw6006s20_l{n:02d}"
        title = info["title"] or f"Lecture {n}"
        wanted = [("transcript_vtt", info["vtt"], f"{lecture_id}/captions.vtt"), ("transcript_pdf", info["transcript_pdf"], f"{lecture_id}/transcript.pdf"),
                  ("notes_pdf", notes_url, f"{lecture_id}/notes.pdf")]
        if not skip_video:
            wanted.insert(0, ("video", info["video"], f"{lecture_id}/lecture.mp4"))
        for role, url, rel in wanted:
            if not url:
                raise AcquireError(f"lecture {n}: no {role} link on {slug}")
            aid = f"{lecture_id}:{role}"
            have = out / rel
            if aid in assets and have.exists() and have.stat().st_size == assets[aid].bytes:
                continue
            if have.exists() and not have.with_suffix(have.suffix + ".part").exists():
                meta = {"note": "file already present from an earlier fetch of this run; re-hashed, not re-downloaded"}
            else:
                _, meta = fetch(url, have)
                time.sleep(pause)
            page_url = BASE + (notes_page_path(n) if role == "notes_pdf" else slug)
            assets[aid] = _asset(out, lecture_id, role, rel, url, page_url, meta, title,
                                 notes=f"youtube:{info['youtube_id']}; instructors: {', '.join(course_instructors)}" if role == "video" else "",
                                 authors=", ".join(course_instructors))
    manifest = CorpusManifest(
        corpus_id="ocw_6006_s2020", title="MIT OpenCourseWare 6.006 Introduction to Algorithms, Spring 2020",
        description=("Lecture videos, WebVTT captions, transcript PDFs and lecture notes PDFs of " + ", ".join(course_instructors) + ". "
                     "Source: https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/. Videos are the 300k files linked from the OCW pages (archive.org)."),
        purpose="noncommercial research (retrieval and question answering evaluation); attribution required; derivatives share-alike",
        assets=sorted(assets.values(), key=lambda a: (a.lecture_id or "", a.role)), created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    problems = manifest.validate()
    if problems:
        raise AcquireError("; ".join(problems))
    manifest.write(out / "manifest.json")
    return manifest


def refresh_records(manifest: CorpusManifest) -> int:
    """Correct the citation fields of an existing manifest without any download: each notes asset cites its own resource page, and every credit line
    names the course instructors (read from the video record) and the kind of material.  Returns the number of assets changed."""
    instructors = ""
    for a in manifest.assets:
        m = re.search(r"instructors: (.+)$", a.notes or "")
        if m:
            instructors = m.group(1)
            break
    changed = 0
    for a in manifest.assets:
        n = int(re.search(r"_l(\d+)$", a.lecture_id or "").group(1)) if a.lecture_id and re.search(r"_l(\d+)$", a.lecture_id) else None
        page = BASE + notes_page_path(n) if a.role == "notes_pdf" and n is not None else a.source_page
        m = re.match(r'"(.*?)(?: \((?:captions|transcript|lecture notes)\))?", ', a.attribution)
        title = m.group(1) if m else (a.lecture_id or a.asset_id)
        line = attribution_text(a.license, title + ROLE_TITLE_SUFFIX.get(a.role, ""), HOLDER, page, instructors)
        if (a.source_page, a.attribution) != (page, line):
            a.source_page, a.attribution = page, line
            changed += 1
    return changed


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lectures", type=int, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verify", action="store_true", help="re-hash the files on disk against manifest.json")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--refresh-records", action="store_true", help="correct citation fields of the existing manifest (no download)")
    a = ap.parse_args(argv)
    if a.refresh_records:
        manifest = CorpusManifest.read(a.out / "manifest.json")
        changed = refresh_records(manifest)
        problems = manifest.validate()
        if problems:
            raise AcquireError("; ".join(problems))
        manifest.write(a.out / "manifest.json")
        print(json.dumps({"assets_changed": changed}, indent=1))
        return 0
    if a.verify:
        manifest = CorpusManifest.read(a.out / "manifest.json")
        problems = manifest.validate() + manifest.verify_files(a.out)
        print(json.dumps({"assets": len(manifest.assets), "problems": problems}, indent=1))
        return 1 if problems else 0
    manifest = acquire(a.lectures, a.out, skip_video=a.skip_video)
    print(json.dumps({"assets": len(manifest.assets), "bytes": sum(x.bytes for x in manifest.assets)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
