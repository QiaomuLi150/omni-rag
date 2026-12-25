"""Asset-level licence and attribution audit, including third-party exceptions (SDD 11.2, owner request on D7).

``provenance.py`` records where a file came from and under which licence; this module **checks** that record against evidence and the files:

* **evidence from the publisher** (``collect_evidence``, a handful of public GETs, snapshots kept next to the corpus): the licence each OCW page
  declares (JSON-LD), the Terms of Use page (CC BY-NC-SA 4.0 summary, MIT's non-commercial interpretation, trademark rule, publicity/privacy
  notice) and the archive.org item (licence URL, creator, and **per-file size and MD5** of the published videos);
* **checks per asset** (``audit_manifest``): the licence key is known and agrees with what the page and the item declare; the attribution
  carries what CC BY asks for (title, credit, source link, licence name and link) and does not suggest MIT's endorsement; the file matches
  the manifest hash and, for a video, the publisher's own MD5 and size;
* **content scans for third-party material**: PDF and caption text are searched for credits, permission statements, copyright notices and other
  licences; PDF pages for embedded raster images; speaker labels for named individuals.  Text markers are *flags*, not proof either way;
* **what a tool cannot see**: third-party imagery or music inside a video, and the publicity and privacy rights of the people recorded (the CC
  licence does not grant them).  A video therefore stays ``needs_review`` until a **person** records a sampled review in ``reviews.json``
  (reviewer, date, the sampled times viewed and audio intervals heard, the scopes checked, third-party **exceptions** with their time ranges, decision); a review that
  leaves out a sampled time of the review packet, a scope or the exception list counts for nothing, a reviewer that is not a person's name is refused, and the
  tool never clears video by itself.  ``not_cleared`` blocks the asset; ``cleared`` with concerns lets the rest through; each concern is **flagged under its own category** (privacy, publicity, third-party copyright,
  trademark) with a status the reviewer sets: ``excluded`` and ``unresolved`` ranges are left out of every derived frame (``in_exception``), ``accepted`` ones stay with the reviewer's
  recorded rationale.  Nothing is classified by a tool: audience shots, student speech and OCW title cards are neither prohibited nor allowed until a person decides.

Status per asset: ``blocked`` (the licence record is wrong or unverifiable, a file differs from the record), ``needs_review`` (usable for
internal noncommercial research on this machine, **not** for export or redistribution until reviewed) or ``cleared``.  ``export_policy`` turns
the statuses into what may leave the machine, with the notices any derivative must carry (attribution, licence link, changes made, share-alike,
no MIT endorsement).  Nothing here uses a model.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import unquote

from .provenance import LICENSES, Asset, CorpusManifest, sha256_file

try:                                     # the current import name; older installs only have ``fitz``
    import pymupdf as _mupdf
except Exception:                        # pragma: no cover
    import fitz as _mupdf

AUDIT_VERSION = "licensecheck/1"
OCW_HOSTS = ("ocw.mit.edu",)
SOURCE_HOSTS = ("ocw.mit.edu", "archive.org")
EXPECTED_SPEAKERS = {"JASON KU", "ERIK DEMAINE", "JUSTIN SOLOMON", "STUDENT", "AUDIENCE", "PROFESSOR", "INSTRUCTOR"}
ENDORSEMENT_RE = re.compile(r"endorsed by|approved by|official(ly)? (mit|partner)|in partnership with mit|sponsored by mit", re.I)

# (category, pattern): a hit is a *flag* for a person to look at, never a verdict
MARKERS: Sequence[Tuple[str, "re.Pattern[str]"]] = (
    ("third_party_credit", re.compile(r"courtesy of|used with permission|reprinted with permission|reproduced with permission|image (source|credit)|figure (source|credit)|photo(graph)? (by|credit)|"
                                      r"adapted from|from wikipedia|wikimedia|getty images|shutterstock|source:\s*https?://", re.I)),
    ("copyright_notice", re.compile(r"©|\(c\)\s*\d{4}|\bcopyright\b|all rights reserved", re.I)),
    ("other_licence", re.compile(r"\bcc[- ]by(?![- ]nc[- ]sa)\b|\bcc0\b|\bgpl\b|apache licen[cs]e|public domain|creative commons(?! attribution-noncommercial-sharealike)", re.I)),
    ("permission", re.compile(r"\bpermission\b", re.I)),
    ("trademark", re.compile(r"®|™|\btrademark\b", re.I)),
)
EXPECTED_NOTICE = re.compile(r"ocw\.mit\.edu/terms|for information about citing these materials", re.I)


class AuditError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# page and item parsers (pure; tested on small fixtures)
# ---------------------------------------------------------------------------

def jsonld_license(html: str) -> Optional[str]:
    for block in re.findall(r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', html, flags=re.S):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        for d in (data if isinstance(data, list) else [data]):
            if isinstance(d, dict) and d.get("license"):
                return str(d["license"])
    return None


def visible_text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S | re.I))).strip()


def page_markers(html: str) -> List[Dict[str, str]]:
    """Third-party and permission markers in the visible text of a page (the boilerplate of the site footer is not a marker)."""
    text = visible_text(html)
    text = re.sub(r"Creative Commons License", " ", text)       # the footer link of every OCW page, not a different licence
    out = []
    for category, pattern in MARKERS:
        if category in ("copyright_notice", "trademark"):
            continue                                       # the footer of every OCW page carries "© 2001–2026 MIT" and the trademark paragraph: expected, recorded on the terms page
        for m in pattern.finditer(text):
            out.append({"category": category, "context": text[max(0, m.start() - 60):m.end() + 80]})
    return out


def terms_clauses(html: str) -> Dict[str, Any]:
    """The clauses of the Terms of Use the audit relies on, found by their wording (so a change of the page is noticed)."""
    text = visible_text(html)
    want = {"cc_by_nc_sa": "Attribution-NonCommercial-ShareAlike 4.0", "attribution_duties": "give appropriate credit, provide a link to the license, and indicate if changes were made",
            "share_alike": "must distribute your contributions under the same license", "noncommercial": "may not use the material for commercial purposes",
            "trademark": "trademarks of the Massachusetts Institute of Technology", "no_endorsement": "relationship with or endorsement by MIT",
            "publicity_privacy": "publicity, privacy, or moral rights", "public_domain_exceptions": "elements of the material in the public domain"}
    return {k: (v.lower() in text.lower()) for k, v in want.items()}


def archive_item(meta: Dict[str, Any]) -> Dict[str, Any]:
    m = meta.get("metadata", {})
    return {"identifier": m.get("identifier"), "title": m.get("title"), "creator": m.get("creator"), "licenseurl": m.get("licenseurl"), "uploader": m.get("uploader"),
            "files": {f["name"]: {"md5": f.get("md5"), "sha1": f.get("sha1"), "size": int(f["size"]) if str(f.get("size", "")).isdigit() else None} for f in meta.get("files", [])}}


# ---------------------------------------------------------------------------
# content scans
# ---------------------------------------------------------------------------

def scan_text(text: str, where: str) -> List[Dict[str, Any]]:
    flags = []
    for category, pattern in MARKERS:
        for m in pattern.finditer(text):
            flags.append({"category": category, "where": where, "context": re.sub(r"\s+", " ", text[max(0, m.start() - 60):m.end() + 80]).strip()})
    return flags


def scan_pdf(path: Path) -> Dict[str, Any]:
    doc = _mupdf.open(str(path))
    flags: List[Dict[str, Any]] = []
    images = 0
    notice_pages: List[int] = []
    for n, page in enumerate(doc, start=1):
        text = page.get_text()
        if EXPECTED_NOTICE.search(text) and len(text) < 400:
            notice_pages.append(n)                         # the OCW closing page: the expected citation / Terms of Use notice, not a flag
            continue
        flags += scan_text(text, f"page {n}")
        images += len(page.get_images(full=True))
    meta = {k: v for k, v in doc.metadata.items() if v and k in ("title", "author", "creator", "producer", "creationDate")}
    return {"pages": len(doc), "flags": flags, "embedded_raster_images": images, "ocw_notice_pages": notice_pages, "metadata": meta}


def scan_vtt(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    speakers: Dict[str, int] = {}
    for label in re.findall(r"^([A-Z][A-Z .'-]{1,38}):", text, re.M):
        speakers[label.strip()] = speakers.get(label.strip(), 0) + 1
    unexpected = {k: v for k, v in speakers.items() if k not in EXPECTED_SPEAKERS}
    return {"flags": scan_text(text, "captions"), "speaker_labels": speakers, "unexpected_speaker_labels": unexpected}


ATTACHED_PIC = 1024                                  # libav's AV_DISPOSITION_ATTACHED_PIC


def video_metadata(path: Path) -> Optional[Dict[str, Any]]:
    """What the video file says about itself (container tags, an attached picture): evidence from the file, read offline; None when it cannot be opened."""
    try:
        import av
    except Exception:                                    # pragma: no cover
        return None
    try:
        with av.open(str(path)) as container:
            tags = {k: str(v) for k, v in dict(container.metadata).items()}
            attached = [s for s in container.streams if s.type == "video" and int(s.disposition) & ATTACHED_PIC]
            return {"tags": tags, "streams": [s.type for s in container.streams], "attached_picture": bool(attached), "duration_s": float(container.duration) / 1e6 if container.duration else None}
    except Exception:
        return None


def licence_marker(spec: Optional[Dict[str, str]]) -> str:
    """The short form of a licence name as MIT OCW writes it in file tags (``Attribution-NonCommercial-ShareAlike 4.0``)."""
    return (spec["name"].replace("Creative Commons ", "").replace(" International", "")) if spec else ""


# ---------------------------------------------------------------------------
# evidence collection (the only network use; plain GETs of public pages, one at a time)
# ---------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _lecture_number(lecture_id: str) -> Optional[int]:
    m = re.search(r"_l(\d+)$", lecture_id)
    return int(m.group(1)) if m else None


def evidence_urls(manifest: CorpusManifest, course_url: str, terms_url: str, notes_page: Callable[[int], str]) -> Dict[str, str]:
    urls = {"course": course_url, "terms": terms_url}
    for a in manifest.assets:
        if a.role == "video":
            urls[f"{a.lecture_id}:lecture_page"] = a.source_page
            m = re.search(r"archive\.org/download/([^/]+)/", a.source_url)
            if m:
                urls[f"archive:{m.group(1)}"] = f"https://archive.org/metadata/{m.group(1)}"
        if a.role == "notes_pdf" and _lecture_number(a.lecture_id or "") is not None:
            urls[f"{a.lecture_id}:notes_page"] = notes_page(_lecture_number(a.lecture_id))
    return urls


def collect_evidence(root: Path, manifest: CorpusManifest, fetch: Callable[[str], bytes], course_url: str, terms_url: str, notes_page: Callable[[int], str],
                     pause: float = 1.0) -> Dict[str, Any]:
    """Fetch each evidence page once, keep the snapshot (``license_evidence/``) and a record with its hash and what it declares."""
    root = Path(root)
    snap = root / "license_evidence"
    snap.mkdir(parents=True, exist_ok=True)
    records: Dict[str, Any] = {}
    for key, url in evidence_urls(manifest, course_url, terms_url, notes_page).items():
        body = fetch(url)
        time.sleep(pause)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", key) + (".json" if key.startswith("archive:") else ".html")
        (snap / name).write_bytes(body)
        text = body.decode("utf-8", "replace")
        rec: Dict[str, Any] = {"url": url, "retrieved_utc": _now(), "sha256": hashlib.sha256(body).hexdigest(), "snapshot": f"license_evidence/{name}", "bytes": len(body)}
        if key.startswith("archive:"):
            rec["archive_item"] = archive_item(json.loads(text))
        elif key == "terms":
            rec["clauses"] = terms_clauses(text)
        else:
            rec["declared_license"] = jsonld_license(text)
            rec["third_party_markers"] = page_markers(text)
        records[key] = rec
    out = {"audit_version": AUDIT_VERSION, "collected_utc": _now(), "records": records}
    (snap / "evidence.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    return out


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------

def attribution_problems(asset: Asset) -> List[str]:
    """What CC BY asks of a credit line: a title, who to credit, a link to the source, the licence name and its link; and no suggestion of endorsement."""
    spec = LICENSES.get(asset.license)
    a = asset.attribution
    problems = []
    if not re.search(r'"[^"]{3,}"', a):
        problems.append("no quoted title")
    if not re.search(r"MIT OpenCourseWare|Massachusetts Institute of Technology|Erik Demaine|Jason Ku|Justin Solomon", a):
        problems.append("no credit (holder or authors)")
    if asset.source_page not in a:
        problems.append("the source page is not linked in the attribution")
    if spec:
        if spec["name"] not in a:
            problems.append("the licence name is missing")
        if spec["url"] not in a:
            problems.append("the licence link is missing")
    if ENDORSEMENT_RE.search(a):
        problems.append("wording suggests MIT's endorsement")
    return problems


def _host(url: str) -> str:
    m = re.match(r"https?://([^/]+)/", url)
    return m.group(1) if m else ""


@dataclass
class Check:
    name: str
    result: str                 # pass | fail | review
    detail: str = ""


def audit_asset(root: Path, asset: Asset, evidence: Dict[str, Any], manifest: CorpusManifest, reviews: Dict[str, Dict[str, Any]],
                review_problems: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    root = Path(root)
    checks: List[Check] = []
    records = evidence.get("records", {})
    spec = LICENSES.get(asset.license)
    path = root / asset.path

    # 1. the record itself
    checks.append(Check("licence key known", "pass" if spec else "fail", asset.license))
    probs = attribution_problems(asset)
    checks.append(Check("attribution complete", "pass" if not probs else "fail", "; ".join(probs)))
    host_ok = _host(asset.source_url) in SOURCE_HOSTS and _host(asset.source_page) in OCW_HOSTS and asset.source_url.startswith("https://")
    checks.append(Check("source is the publisher over https", "pass" if host_ok else "fail", f"{_host(asset.source_url)} via {_host(asset.source_page)}"))
    # 2. the file
    if not path.exists():
        checks.append(Check("file present", "fail", asset.path))
    else:
        same = path.stat().st_size == asset.bytes and sha256_file(path) == asset.sha256
        checks.append(Check("file matches the manifest hash", "pass" if same else "fail", asset.sha256[:12]))
    # 3. what the publisher declares
    page_key = f"{asset.lecture_id}:notes_page" if asset.role == "notes_pdf" else f"{asset.lecture_id}:lecture_page"
    page = records.get(page_key)
    if page is None:
        checks.append(Check("page-declared licence", "review", f"no evidence collected for {page_key}"))
    else:
        want = spec["url"] if spec else None
        checks.append(Check("page-declared licence", "pass" if page.get("declared_license") == want else "fail", f"{page_key}: {page.get('declared_license')}"))
        if page.get("third_party_markers"):
            checks.append(Check("no third-party marker on the page", "review", f"{len(page['third_party_markers'])} marker(s), first: {page['third_party_markers'][0]['context'][:100]}"))
        else:
            checks.append(Check("no third-party marker on the page", "pass", page_key))
    terms = records.get("terms", {}).get("clauses")
    if terms is None:
        checks.append(Check("terms of use snapshot", "review", "not collected"))
    else:
        missing = [k for k, v in terms.items() if not v]
        checks.append(Check("terms of use snapshot has the clauses relied on", "pass" if not missing else "review", ", ".join(missing)))
    # 4. role-specific content checks
    scan: Dict[str, Any] = {}
    if path.exists() and asset.role in ("notes_pdf", "transcript_pdf"):
        try:
            scan = scan_pdf(path)
        except Exception as exc:                          # a corrupt or replaced file is a finding, not a crash
            scan = {}
            checks.append(Check("PDF can be read", "fail", f"{type(exc).__name__}: {str(exc)[:80]}"))
    if scan and asset.role in ("notes_pdf", "transcript_pdf"):
        checks.append(Check("no third-party credit or other licence in the PDF text", "pass" if not scan["flags"] else "review", f"{len(scan['flags'])} flag(s)" + (f", first: {scan['flags'][0]['context'][:90]}" if scan["flags"] else "")))
        checks.append(Check("no embedded raster images in the PDF", "pass" if not scan["embedded_raster_images"] else "review", f"{scan['embedded_raster_images']} image(s)"))
        if asset.role == "notes_pdf":
            checks.append(Check("closing OCW citation / Terms notice present", "pass" if scan["ocw_notice_pages"] else "review", str(scan["ocw_notice_pages"])))
    if path.exists() and asset.role == "transcript_vtt":
        scan = scan_vtt(path)
        checks.append(Check("no third-party credit or other licence in the captions", "pass" if not scan["flags"] else "review", f"{len(scan['flags'])} flag(s)"))
        checks.append(Check("speaker labels are roles or the instructors, no named individuals", "pass" if not scan["unexpected_speaker_labels"] else "review", json.dumps(scan["unexpected_speaker_labels"])))
    if asset.role == "video":
        item = next((r["archive_item"] for k, r in records.items() if k.startswith("archive:")), None)
        m = re.search(r"archive\.org/download/[^/]+/(.+)$", asset.source_url)
        name = unquote(m.group(1)) if m else ""
        if item is None or name not in item["files"]:
            checks.append(Check("publisher's file record", "review", "archive.org item or file not found in the evidence"))
        else:
            f = item["files"][name]
            md5 = hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else None
            checks.append(Check("publisher's md5 and size match", "pass" if (md5 == f["md5"] and f["size"] == asset.bytes) else "fail", f"md5 {md5} vs {f['md5']}"))
            lic_ok = item["licenseurl"] == (spec["url"] if spec else None)
            checks.append(Check("archive.org item declares the same licence", "pass" if lic_ok else "fail", str(item["licenseurl"])))
            checks.append(Check("archive.org item credits MIT OpenCourseWare", "pass" if "MIT OpenCourseWare" in (item.get("creator") or "") else "review", str(item.get("creator"))))
        meta = video_metadata(path) if path.exists() else None
        if meta is None:
            checks.append(Check("the file's own metadata declares the licence", "info", "the file could not be opened for its tags"))
        else:
            declared = " ".join(meta["tags"].get(k, "") for k in ("copyright", "comment", "license", "licence"))
            ok = bool(spec) and licence_marker(spec) in declared
            checks.append(Check("the file's own metadata declares the licence", "pass" if ok else "review",
                                (f"tags: {declared[:140]}" if declared else "no licence tag in the file")))
            art = re.search(r"[Aa]lbum art image by ([^.;]+)", declared)
            if meta.get("attached_picture"):
                checks.append(Check("the attached picture (album art) is credited", "pass" if art else "review", f"by {art.group(1).strip()}" if art else "the file carries a picture with no credit in its tags"))
        review = reviews.get(asset.asset_id)
        if review and review.get("decision") == "cleared":
            exc = review.get("exceptions") or []
            checks.append(Check("human review of imagery, audio and recorded persons", "pass",
                                f"{review['reviewer']} on {review['date']}, viewed {len(set(review['times_viewed']))} sampled times, {sum(1 for e in exc if e.get("status") != "accepted")} concern(s) excluded from derived frames, {sum(1 for e in exc if e.get("status") == "accepted")} accepted"))
        elif review and review.get("decision") == "not_cleared":
            checks.append(Check("human review of imagery, audio and recorded persons", "fail", f"{review['reviewer']} on {review['date']} did not clear it: {review.get('notes', '')[:120]}"))
        else:
            why = "; ".join((review_problems or {}).get(asset.asset_id, [])[:3])
            checks.append(Check("human review of imagery, audio and recorded persons", "review",
                                (f"a recorded review does not count yet: {why}" if why else
                                 "a tool cannot see third-party imagery or music in a video, nor the publicity and privacy rights of the people recorded (the licence does not grant them)")))
    failed = [c for c in checks if c.result == "fail"]
    review_needed = [c for c in checks if c.result == "review"]
    status = "blocked" if failed else ("needs_review" if review_needed else "cleared")
    return {"asset_id": asset.asset_id, "role": asset.role, "lecture_id": asset.lecture_id, "status": status, "checks": [asdict(c) for c in checks],
            "reasons": [f"{c.name}: {c.detail}" for c in failed + review_needed], "scan": {k: v for k, v in scan.items() if k != "flags"} | ({"flags": scan["flags"][:10]} if scan.get("flags") else {})}


CONCERN_CATEGORIES = ("privacy", "publicity", "third_party_copyright", "trademark")     # flagged separately: each is a different question with a different owner
CONCERN_STATUSES = ("excluded", "unresolved", "accepted")   # excluded and unresolved leave bulk embedding; accepted is the reviewer's recorded decision to keep it (rationale required)
MIN_SAMPLED_TIMES = 10
REVIEW_SCOPES = ("imagery", "audio", "persons")
NOT_A_PERSON_RE = re.compile(r"claude|\bai\b|assistant|\bbot\b|\bauto|\bmodel\b|gpt|\bllm\b|\bscript\b|\btool\b", re.I)


def _packet_requirements(path: Path) -> Dict[str, Dict[str, Any]]:
    """What a reviewer must have viewed and heard per asset, from the packet ``bench/lecturebench/video_review.py`` wrote next to ``reviews.json`` (if any)."""
    f = Path(path).parent / "_license_review" / "packet.json"
    if not f.exists():
        return {}
    return {a["asset_id"]: a for a in json.loads(f.read_text()).get("assets", [])}


def review_issues(path: Path) -> Dict[str, List[str]]:
    """Why each recorded review does not count yet (empty list: it counts).  A review is a person's attestation; the checks below only make a vague one impossible."""
    path = Path(path)
    if not path.exists():
        return {}
    need = _packet_requirements(path)
    out: Dict[str, List[str]] = {}
    for r in json.loads(path.read_text()):
        aid = r.get("asset_id")
        if not aid:
            continue
        issues: List[str] = []
        reviewer = str(r.get("reviewer") or "").strip()
        if not reviewer:
            issues.append("no reviewer")
        elif NOT_A_PERSON_RE.search(reviewer):
            issues.append(f"reviewer {reviewer!r} is not a person's name: the review must be a human's")
        if not r.get("date"):
            issues.append("no date")
        times = [t for t in (r.get("times_viewed") or []) if isinstance(t, (int, float))]
        if len(set(times)) < MIN_SAMPLED_TIMES:
            issues.append(f"fewer than {MIN_SAMPLED_TIMES} distinct sampled times viewed ({len(set(times))})")
        missing_scopes = [x for x in REVIEW_SCOPES if x not in (r.get("checked") or [])]
        if missing_scopes:
            issues.append(f"scopes not checked: {', '.join(missing_scopes)}")
        if not isinstance(r.get("exceptions"), list):
            issues.append("'exceptions' must be a list (empty when none were found)")
        else:
            for e in r["exceptions"]:
                if not (isinstance(e.get("start_s"), (int, float)) and isinstance(e.get("end_s"), (int, float)) and e["start_s"] < e["end_s"] and e.get("what")):
                    issues.append(f"concern {e!r} needs start_s < end_s and a description")
                elif e.get("category") not in CONCERN_CATEGORIES:
                    issues.append(f"concern at {e['start_s']}: category must be one of {CONCERN_CATEGORIES}")
                elif e.get("status") not in CONCERN_STATUSES:
                    issues.append(f"concern at {e['start_s']}: status must be one of {CONCERN_STATUSES}")
                elif e["status"] == "accepted" and not str(e.get("rationale") or "").strip():
                    issues.append(f"concern at {e['start_s']}: an accepted concern needs the reviewer's rationale")
        if r.get("decision") not in ("cleared", "not_cleared"):
            issues.append("decision must be 'cleared' or 'not_cleared'")
        req = need.get(aid)
        if req:
            unseen = [t for t in req.get("times_s", []) if not any(abs(t - v) < 0.5 for v in times)]
            if unseen:
                issues.append(f"{len(unseen)} of the {len(req['times_s'])} sampled times in the review packet were not viewed (first: {unseen[0]})")
            heard = set(r.get("audio_heard") or [])
            not_heard = [i for i in req.get("audio_ids", []) if i not in heard]
            if not_heard:
                issues.append(f"{len(not_heard)} of the {len(req['audio_ids'])} audio intervals in the review packet were not listened to (first: {not_heard[0]})")
        out[aid] = issues
    return out


def load_reviews(path: Path) -> Dict[str, Dict[str, Any]]:
    """``reviews.json``: ``[{"asset_id", "reviewer", "date", "times_viewed": [...], "audio_heard": [...], "checked": ["imagery", "audio", "persons"],
    "exceptions": [{"start_s", "end_s", "what", "category": privacy | publicity | third_party_copyright | trademark, "status": excluded | unresolved | accepted, "rationale"}], "decision": "cleared" | "not_cleared", "notes"}]``.  A review that ``review_issues`` finds incomplete counts for nothing."""
    path = Path(path)
    if not path.exists():
        return {}
    issues = review_issues(path)
    return {r["asset_id"]: r for r in json.loads(path.read_text()) if r.get("asset_id") and not issues.get(r["asset_id"], ["x"])}


def exception_intervals(reviews: Dict[str, Dict[str, Any]], asset_id: str) -> List[Tuple[float, float, str]]:
    r = reviews.get(asset_id)
    if not r or r.get("decision") != "cleared":
        return []
    # only a concern the reviewer explicitly *accepted* stays in; excluded, unresolved (and, for safety, an entry with no status) leave bulk embedding
    return [(float(e["start_s"]), float(e["end_s"]), f"{e.get('category', 'concern')}: {e['what']}" + (" (unresolved)" if e.get("status") == "unresolved" else ""))
            for e in r.get("exceptions", []) if e.get("status") != "accepted"]


CONFIRMED_EXCLUSIONS_FILE = "confirmed_exclusions.json"


def load_confirmed_exclusions(root: Path) -> Dict[str, List[Tuple[float, float, str]]]:
    """``<root>/confirmed_exclusions.json``: intervals a person confirmed must stay out of every model input, recorded in the review's exception schema
    (``{asset_id, start_s, end_s, what, category, status, rationale}``) but INDEPENDENT of whether a complete review exists, so they apply before and without a clearance.  They only ever
    remove material: they never clear anything.  Only ``excluded`` / ``unresolved`` entries count (an ``accepted`` one is not an exclusion)."""
    f = Path(root) / CONFIRMED_EXCLUSIONS_FILE
    if not f.exists():
        return {}
    out: Dict[str, List[Tuple[float, float, str]]] = {}
    for e in json.loads(f.read_text()).get("exclusions", []):
        if e.get("status", "excluded") == "accepted":
            continue
        out.setdefault(e["asset_id"], []).append((float(e["start_s"]), float(e["end_s"]), f"{e.get('category', 'concern')}: {e['what']}"))
    return out


def all_exclusion_intervals(root: Path, reviews: Dict[str, Dict[str, Any]], asset_id: str) -> List[Tuple[float, float, str]]:
    """The reviewed exception intervals (complete cleared review) plus the confirmed exclusions of the asset."""
    return exception_intervals(reviews, asset_id) + load_confirmed_exclusions(root).get(asset_id, [])


def in_exception(reviews: Dict[str, Dict[str, Any]], asset_id: str, t0: float, t1: float) -> Optional[str]:
    """The description of the reviewed third-party exception a time range overlaps, or None."""
    for a, b, what in exception_intervals(reviews, asset_id):
        if t0 < b and t1 > a:
            return what
    return None


def dedupe_credit_names(attribution: str) -> str:
    """The acquisition recorded each instructor once per page record, so a credit line can name the same people several times in a row; the notice repeats each
    name once.  The manifest itself is left untouched (it is the record of what was retrieved); only the line that goes out is tidied."""
    parts = [p.strip() for p in attribution.split(", ")]
    seen, out = set(), []
    for p in parts:
        if re.match(r"(Prof\.|Dr\.) ", p):
            if p in seen:
                continue
            seen.add(p)
        out.append(p)
    return ", ".join(out)


def corpus_notices(manifest: CorpusManifest) -> Dict[str, Any]:
    lic = LICENSES["CC-BY-NC-SA-4.0"]
    credits = sorted({dedupe_credit_names(a.attribution) for a in manifest.assets})
    return {
        "licence": f"{lic['name']} ({lic['url']})",
        "attribution_lines": credits,
        "changes_made": ("Transformed by this project: captions regrouped into about 30 second windows, video reduced to still frames (JPEG, at most 768 px on the long side), PDF notes "
                         "split into sections, derived embeddings and indexes. Not endorsed by MIT."),
        "share_alike": "derivatives (windows, frames, sections, vectors, indexes) may be shared only under CC BY-NC-SA 4.0 with the attribution lines and the statement of changes above",
        "noncommercial": "no commercial use, sale or monetisation of the material or of works derived from it (MIT's interpretation is in the Terms of Use)",
        "no_endorsement": "do not use MIT's name or logos beyond attribution, and do not suggest MIT's endorsement or involvement",
        "people": "the licence does not grant publicity, privacy or moral rights: no speaker identification, voice or face modelling, or identity-related use of the recordings"}


def audit_manifest(root: Path, manifest: CorpusManifest, evidence: Dict[str, Any], reviews: Optional[Dict[str, Dict[str, Any]]] = None,
                   review_problems: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    reviews = reviews or {}
    assets = [audit_asset(root, a, evidence, manifest, reviews, review_problems) for a in manifest.assets]
    by_status: Dict[str, int] = {}
    for a in assets:
        by_status[a["status"]] = by_status.get(a["status"], 0) + 1
    problems = manifest.validate()
    return {"audit_version": AUDIT_VERSION, "audited_utc": _now(), "corpus_id": manifest.corpus_id, "purpose": manifest.purpose, "manifest_problems": problems,
            "evidence_sha256": hashlib.sha256(json.dumps(evidence.get("records", {}), sort_keys=True).encode()).hexdigest(), "counts": by_status,
            "assets": assets, "notices": corpus_notices(manifest), "policy": export_policy({"assets": assets, "manifest_problems": problems})}


def export_policy(audit: Dict[str, Any]) -> Dict[str, Any]:
    """What may be done with the corpus given the statuses: use for noncommercial research here, and export only what is ``cleared``."""
    assets = audit["assets"]
    blocked = [a["asset_id"] for a in assets if a["status"] == "blocked"]
    review = [a["asset_id"] for a in assets if a["status"] == "needs_review"]
    return {"internal_noncommercial_research": not blocked and not audit.get("manifest_problems"), "blocked": blocked, "needs_review": review,
            "export_or_redistribution_allowed": not blocked and not review and not audit.get("manifest_problems"),
            "exportable_assets": [a["asset_id"] for a in assets if a["status"] == "cleared"],
            "rule": "files derived from an asset that is not cleared stay on this machine; a published derivative carries the notices and the statement of changes"}


def gate(audit: Dict[str, Any], asset_ids: Sequence[str]) -> List[str]:
    """Reasons the given assets must not be ingested (empty list: go ahead).  ``needs_review`` does not block internal research use."""
    by = {a["asset_id"]: a for a in audit["assets"]}
    return [f"{i}: {by[i]['status']}: {'; '.join(by[i]['reasons'][:2])}" if i in by and by[i]["status"] == "blocked" else f"{i}: not in the audit" for i in asset_ids if i not in by or by[i]["status"] == "blocked"]


# ---------------------------------------------------------------------------
# verified local fixtures: the only corpora allowed to skip the video clearance
# ---------------------------------------------------------------------------

FIXTURE_FILE = "fixture_provenance.json"
TRUSTED_FIXTURE_GENERATORS = frozenset({"src.lectures.synth_course", "src.lectures.synth_speech_course"})     # code in this repository that writes original generated media


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_fixture_provenance(root: Path, generator: str) -> Dict[str, Any]:
    """Record that every file of the corpus at ``root`` was generated locally by ``generator`` (call it right after the generator wrote the manifest)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    rec = {"generator": generator, "manifest_sha256": _sha(root / "manifest.json"), "files": {a["asset_id"]: _sha(root / a["path"]) for a in manifest["assets"]}}
    (root / FIXTURE_FILE).write_text(json.dumps(rec, indent=1, sort_keys=True))
    return rec


def verify_fixture(root: Path) -> Tuple[bool, str]:
    """True only if the corpus carries a provenance record from a generator on the allowlist AND the manifest and every asset file still hash to what the record says.
    A corpus's name, id or licence fields count for nothing; a real lecture that is renamed, or a file swapped in after generation, fails the hashes.  (A person with write access
    to the folder could forge the record: this stops accidents and mislabelling, not a deliberate bypass.)"""
    root = Path(root)
    f = root / FIXTURE_FILE
    if not f.exists():
        return False, "no fixture provenance record"
    try:
        rec = json.loads(f.read_text())
        manifest = json.loads((root / "manifest.json").read_text())
    except (OSError, ValueError):
        return False, "unreadable provenance record or manifest"
    if rec.get("generator") not in TRUSTED_FIXTURE_GENERATORS:
        return False, f"generator {rec.get('generator')!r} is not on the allowlist"
    if rec.get("manifest_sha256") != _sha(root / "manifest.json"):
        return False, "the manifest changed after generation"
    for a in manifest["assets"]:
        p = root / a["path"]
        if not p.exists() or rec.get("files", {}).get(a["asset_id"]) != _sha(p):
            return False, f"{a['asset_id']} differs from what the generator wrote"
    if set(rec.get("files", {})) != {a["asset_id"] for a in manifest["assets"]}:
        return False, "the asset list differs from what the generator wrote"
    return True, f"generated locally by {rec['generator']}"
