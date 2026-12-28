#!/usr/bin/env python3
"""Bounded, official-range-only NExT-GQA member acquisition for M16-G.

The script discovers the Google Drive confirmation form, reads the ZIP64
central directory, and fetches only the approved local-header/member ranges.
Gold labels and temporal annotations are kept in a separate evaluator-only
manifest; the inference manifest never contains them.
"""

from __future__ import annotations

import argparse
import binascii
import csv
import hashlib
import html.parser
import json
import re
import struct
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlencode, urljoin, urlparse

import requests
import cv2


ARCHIVE_URL = "https://drive.google.com/file/d/1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH/view"
EXPECTED_SIZE = 24_253_160_380
MAX_TRANSFER = 2 * 1024**3
MAX_MEMBER_COMPRESSED = 64 * 1024**2
LOCAL_EXTRA_PADDING = 64 * 1024
TAIL_PROBE = 4 * 1024**2
ZIP64_EOCD = bytes.fromhex("504b0606")
ZIP64_LOCATOR = bytes.fromhex("504b0607")
CENTRAL = bytes.fromhex("504b0102")
LOCAL = bytes.fromhex("504b0304")
MAX_QUOTA_ATTEMPTS = 3


class AcquisitionError(RuntimeError):
    """A bounded acquisition integrity or policy failure."""


class _HiddenFormParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.action: Optional[str] = None
        self.hidden: Dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        values = dict(attrs)
        if tag.lower() == "form" and values.get("action"):
            self.action = values["action"]
        if tag.lower() == "input" and values.get("type", "").lower() == "hidden" and values.get("name"):
            self.hidden[str(values["name"])] = values.get("value") or ""


@dataclass(frozen=True)
class ArchiveMember:
    name: str
    compression_method: int
    flags: int
    crc32: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int
    filename_length: int
    extra_length: int


@dataclass
class TransferLedger:
    requests: int = 0
    bytes: int = 0

    def add(self, amount: int) -> None:
        self.requests += 1
        self.bytes += int(amount)
        if self.bytes > MAX_TRANSFER:
            raise AcquisitionError(f"transfer budget exceeded: {self.bytes} > {MAX_TRANSFER}")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_member_path(root: Path, member_name: str) -> Path:
    raw = member_name.replace("\\", "/")
    path = Path(raw)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise AcquisitionError(f"unsafe archive member path: {member_name!r}")
    target = (root / path).resolve()
    root_resolved = root.resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise AcquisitionError(f"archive member escapes dataset root: {member_name!r}")
    return target


def _parse_content_range(value: str) -> Tuple[int, int, int]:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value.strip())
    if not match:
        raise AcquisitionError(f"invalid Content-Range: {value!r}")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


class OfficialArchive:
    def __init__(self, public_url: str, *, timeout: float = 60.0) -> None:
        self.public_url = public_url
        self.timeout = timeout
        self.session = requests.Session()
        self.download_url: Optional[str] = None
        self.archive_size: Optional[int] = None
        self.ledger = TransferLedger()
        self.members: Dict[str, ArchiveMember] = {}
        self.central_directory_sha256: Optional[str] = None
        self.zip64: Dict[str, int] = {}

    def prepare_download_url(self) -> str:
        # A prior Drive range response can leave a confirmation cookie that
        # makes the next otherwise-valid range fall back to HTML.  Clear only
        # this downloader's session cookies before obtaining the next official
        # token; no request is retried and no body is accepted without 206.
        self.session = requests.Session()
        parsed = urlparse(self.public_url)
        file_id = None
        match = re.search(r"/file/d/([^/]+)", parsed.path)
        if match:
            file_id = match.group(1)
        if not file_id:
            file_id = parse_qs(parsed.query).get("id", [None])[0]
        if not file_id:
            raise AcquisitionError("official Drive file ID could not be derived")
        # The public /file/.../view URL is a JavaScript viewer.  The official
        # download endpoint is the stable place where Drive exposes the
        # confirmation form for large files.
        probe_url = f"https://drive.google.com/uc?export=download&id={file_id}"
        response = self.session.get(probe_url, timeout=self.timeout, allow_redirects=True, stream=True)
        try:
            content_type = response.headers.get("content-type", "").lower()
            if "text/html" not in content_type:
                raise AcquisitionError("official Drive probe returned a non-HTML body; refusing unbounded download")
            parser = _HiddenFormParser()
            parser.feed(response.text)
        finally:
            response.close()
        if not parser.action or "id" not in parser.hidden:
            raise AcquisitionError("official Drive confirmation form was not found")
        action = urljoin(self.public_url, parser.action)
        self.download_url = action + ("&" if "?" in action else "?") + urlencode(parser.hidden)
        return self.download_url

    def range_bytes(self, start: Optional[int], end: Optional[int]) -> bytes:
        # Drive's large-file confirmation token is one-range in practice on
        # this archive. Refreshing it per attempt remains bounded and avoids
        # a later request falling back to an HTML confirmation page.
        headers: Dict[str, str] = {}
        if start is None and end is not None:
            headers["Range"] = f"bytes=-{end}"
        elif start is not None and end is not None:
            headers["Range"] = f"bytes={start}-{end}"
        else:
            raise AcquisitionError("a bounded range is required")
        headers["Accept-Encoding"] = "identity"
        for attempt in range(1, MAX_QUOTA_ATTEMPTS + 1):
            self.prepare_download_url()
            time.sleep(2.0 if attempt == 1 else 5.0 * (attempt - 1))
            response = self.session.get(self.download_url, headers=headers, timeout=self.timeout, stream=True)
            try:
                if response.status_code != 206:
                    sample = response.raw.read(4096)
                    if response.status_code == 200 and b"quota exceeded" in sample.lower() and attempt < MAX_QUOTA_ATTEMPTS:
                        time.sleep(5.0 * attempt)
                        continue
                    raise AcquisitionError(f"official archive did not return 206 for {start}-{end}: {response.status_code}")
                content_range = response.headers.get("Content-Range")
                if not content_range:
                    raise AcquisitionError("official archive omitted Content-Range")
                actual_start, actual_end, total = _parse_content_range(content_range)
                body = response.content
                break
            finally:
                response.close()
        else:
            raise AcquisitionError(f"official archive quota retry budget exhausted for {start}-{end}")
        if self.archive_size is None:
            self.archive_size = total
        elif self.archive_size != total:
            raise AcquisitionError(f"archive size changed: {self.archive_size} -> {total}")
        expected_start = total - len(body) if start is None else start
        expected_end = total - 1 if start is None else end
        if actual_start != expected_start or actual_end != expected_end or len(body) != actual_end - actual_start + 1:
            raise AcquisitionError(f"range mismatch: requested {start}-{end}, got {actual_start}-{actual_end}, body={len(body)}")
        self.ledger.add(len(body))
        return body

    def inspect_zip(self) -> None:
        first = self.range_bytes(0, 1023)
        if self.archive_size != EXPECTED_SIZE:
            raise AcquisitionError(f"archive size {self.archive_size} != expected {EXPECTED_SIZE}")
        if not first.startswith(LOCAL):
            raise AcquisitionError("archive does not begin with a ZIP local-file header")
        tail_start = max(0, self.archive_size - TAIL_PROBE)  # type: ignore[operator]
        tail = self.range_bytes(tail_start, self.archive_size - 1)  # type: ignore[operator]
        zip64_pos = tail.rfind(ZIP64_EOCD)
        locator_pos = tail.rfind(ZIP64_LOCATOR)
        if zip64_pos < 0 or locator_pos < 0:
            raise AcquisitionError("ZIP64 end records were not found in the bounded suffix")
        _, record_size, _, _, disk, cd_disk, entries_disk, entries, cd_size, cd_offset = struct.unpack_from("<4sQ2H2I4Q", tail, zip64_pos)
        if disk != 0 or cd_disk != 0 or entries_disk != entries:
            raise AcquisitionError("multi-disk ZIP archives are not supported")
        self.zip64 = {"record_size": record_size, "entries": entries, "central_directory_size": cd_size, "central_directory_offset": cd_offset}
        if cd_offset >= tail_start and cd_offset + cd_size <= self.archive_size:
            central = tail[cd_offset - tail_start : cd_offset - tail_start + cd_size]
        else:
            central = self.range_bytes(cd_offset, cd_offset + cd_size - 1)
        if len(central) != cd_size:
            raise AcquisitionError("central directory range is incomplete")
        self.central_directory_sha256 = _sha256(central)
        self.members = self._parse_central_directory(central, int(entries))

    @staticmethod
    def _parse_central_directory(data: bytes, expected_entries: int) -> Dict[str, ArchiveMember]:
        members: Dict[str, ArchiveMember] = {}
        offset = 0
        while offset < len(data):
            if data[offset : offset + 4] != CENTRAL:
                raise AcquisitionError(f"invalid central-directory signature at {offset}")
            fields = struct.unpack_from("<4s6H3I5H2I", data, offset)
            _, _, _, flags, method, _, _, crc, csize, usize, fn_len, ex_len, comment_len, _, _, _, local = fields
            name_start = offset + 46
            name = data[name_start : name_start + fn_len].decode("utf-8", "strict")
            extra = data[name_start + fn_len : name_start + fn_len + ex_len]
            need_usize, need_csize, need_offset = usize == 0xFFFFFFFF, csize == 0xFFFFFFFF, local == 0xFFFFFFFF
            zip64_values: List[int] = []
            pos = 0
            while pos + 4 <= len(extra):
                field_id, field_len = struct.unpack_from("<HH", extra, pos)
                field = extra[pos + 4 : pos + 4 + field_len]
                if field_id == 0x0001:
                    zip64_values = [struct.unpack_from("<Q", field, i)[0] for i in range(0, len(field) - 7, 8)]
                    break
                pos += 4 + field_len
            value_index = 0
            if need_usize:
                if value_index >= len(zip64_values):
                    raise AcquisitionError(f"missing ZIP64 uncompressed size for {name}")
                usize = zip64_values[value_index]
                value_index += 1
            if need_csize:
                if value_index >= len(zip64_values):
                    raise AcquisitionError(f"missing ZIP64 compressed size for {name}")
                csize = zip64_values[value_index]
                value_index += 1
            if need_offset:
                if value_index >= len(zip64_values):
                    raise AcquisitionError(f"missing ZIP64 local offset for {name}")
                local = zip64_values[value_index]
            members[name] = ArchiveMember(name, method, flags, crc, csize, usize, local, fn_len, ex_len)
            offset = name_start + fn_len + ex_len + comment_len
        if offset != len(data) or len(members) != expected_entries:
            raise AcquisitionError(f"central-directory count mismatch: parsed={len(members)} expected={expected_entries}")
        return members

    def member(self, name: str) -> ArchiveMember:
        try:
            return self.members[name]
        except KeyError as exc:
            raise AcquisitionError(f"required official member is absent: {name}") from exc

    def fetch_member(self, member: ArchiveMember, output_root: Path) -> Dict[str, Any]:
        if member.flags & 0x1:
            raise AcquisitionError(f"encrypted ZIP member is not accepted: {member.name}")
        if member.compressed_size > MAX_MEMBER_COMPRESSED:
            raise AcquisitionError(f"member exceeds 64 MiB cap: {member.name}")
        full_end = member.local_header_offset + 30 + member.filename_length + member.extra_length + LOCAL_EXTRA_PADDING + member.compressed_size - 1
        if self.archive_size is not None:
            full_end = min(full_end, self.archive_size - 1)
        blob = self.range_bytes(member.local_header_offset, full_end)
        header = blob[:30]
        if header[:4] != LOCAL:
            raise AcquisitionError(f"invalid local header: {member.name}")
        _, _, flags, method, _, _, _, _, _, fn_len, ex_len = struct.unpack("<4s5H3I2H", header)
        if fn_len != member.filename_length:
            raise AcquisitionError(f"local/central filename length mismatch: {member.name}")
        local_name = blob[30 : 30 + fn_len].decode("utf-8", "strict")
        if local_name != member.name or flags != member.flags or method != member.compression_method:
            raise AcquisitionError(f"local/central header mismatch: {member.name}")
        payload_start = 30 + fn_len + ex_len
        compressed = blob[payload_start : payload_start + member.compressed_size]
        if len(compressed) != member.compressed_size:
            raise AcquisitionError(f"compressed member is truncated: {member.name}")
        if method == 0:
            raw = compressed
        elif method == 8:
            try:
                raw = zlib.decompress(compressed, -15)
            except zlib.error as exc:
                raise AcquisitionError(f"deflate decompression failed: {member.name}") from exc
        else:
            raise AcquisitionError(f"unsupported ZIP compression method {method}: {member.name}")
        if len(raw) != member.uncompressed_size or (binascii.crc32(raw) & 0xFFFFFFFF) != member.crc32:
            raise AcquisitionError(f"CRC/size validation failed: {member.name}")
        target = _safe_member_path(output_root, member.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        return {"path": str(target), "sha256": _sha256(raw), "bytes": len(raw), "member": asdict(member)}


def _write_json(path: Path, value: Any, mode: int = 0o640) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.chmod(mode)


def _decode_video(path: Path) -> Dict[str, Any]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise AcquisitionError(f"decoded video could not be opened: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    decoded_frames = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded_frames += 1
    finally:
        capture.release()
    if decoded_frames <= 0 or width <= 0 or height <= 0:
        raise AcquisitionError(f"video decode produced no valid frames: {path}")
    return {
        "decoded_frames": decoded_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_s": decoded_frames / fps if fps > 0 else None,
    }


def _load_gsub(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _intervals(gsub: Mapping[str, Any], video_id: str, qid: str) -> List[List[float]]:
    entry = gsub.get(str(video_id), {})
    return [[float(a), float(b)] for a, b in (entry.get("location", {}) or {}).get(str(qid), [])]


def _select_rows(annotation_root: Path, archive: OfficialArchive, val_count: int, test_count: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    nextqa = annotation_root / "datasets" / "nextgqa"
    mapping = json.loads((nextqa / "map_vid_vidorID.json").read_text(encoding="utf-8"))
    gsubs = {"development": _load_gsub(nextqa / "gsub_val.json"), "independent": _load_gsub(nextqa / "gsub_test.json")}
    selected: Dict[str, List[Dict[str, Any]]] = {"development": [], "independent": []}
    used: set[str] = set()
    for cohort, filename, limit in (("development", "val.csv", val_count), ("independent", "test.csv", test_count)):
        with (nextqa / filename).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                video_id, qid = str(row["video_id"]), str(row["qid"])
                if video_id in used or video_id not in mapping or not _intervals(gsubs[cohort], video_id, qid):
                    continue
                member_name = f"NExTVideo/{mapping[video_id]}.mp4"
                member = archive.member(member_name)
                if not member.name.lower().endswith(".mp4") or member.compressed_size <= 0 or member.compressed_size > MAX_MEMBER_COMPRESSED:
                    continue
                options = [row[f"a{i}"] for i in range(5)]
                base = {
                    "cohort": cohort,
                    "dataset_split": "val" if cohort == "development" else "test",
                    "qid": qid,
                    "video_id": video_id,
                    "member_name": member_name,
                    "question": row["question"],
                    "options": options,
                    "question_type": row["type"],
                    "frame_count_annotation": int(row["frame_count"]),
                    "member": asdict(member),
                }
                evaluator = dict(base)
                raw_answer = str(row["answer"]).strip()
                if raw_answer.isdigit() and 0 <= int(raw_answer) < len(options):
                    answer_index = int(raw_answer)
                else:
                    folded = raw_answer.casefold()
                    matches = [index for index, option in enumerate(options) if str(option).strip().casefold() == folded]
                    if len(matches) != 1:
                        raise AcquisitionError(f"annotation answer is not a unique option for {qid}: {raw_answer!r}")
                    answer_index = matches[0]
                evaluator.update({"gold_answer_index": answer_index, "gold_answer": options[answer_index], "gold_intervals_s": _intervals(gsubs[cohort], video_id, qid)})
                selected[cohort].append(evaluator)
                used.add(video_id)
                if len(selected[cohort]) >= limit:
                    break
        if len(selected[cohort]) != limit:
            raise AcquisitionError(f"only {len(selected[cohort])}/{limit} eligible {cohort} questions fit the official member inventory")
    return selected["development"], selected["independent"]


def _finalize_available(output_root: Path) -> Dict[str, Any]:
    plan = json.loads((output_root / "acquisition_plan.json").read_text(encoding="utf-8"))
    evaluator = json.loads((output_root / "evaluator_manifest.json").read_text(encoding="utf-8"))
    acquired = json.loads((output_root / "acquired_manifest.json").read_text(encoding="utf-8"))
    acquired_by_video = {str(row["video_id"]): row for row in acquired.get("sources", [])}
    rows = [row for row in evaluator.get("sources", []) if str(row["video_id"]) in acquired_by_video]
    if not rows:
        raise AcquisitionError("no locally acquired sources are available to finalize")
    if len({row["video_id"] for row in rows}) != len(rows):
        raise AcquisitionError("available acquisition has duplicate source videos")
    public_rows = []
    inference_rows = []
    for row in rows:
        acquired_row = acquired_by_video[str(row["video_id"])]
        public_rows.append({key: row[key] for key in ("cohort", "dataset_split", "qid", "video_id", "member_name", "question_type", "frame_count_annotation", "member")})
        inference = {key: row[key] for key in ("cohort", "dataset_split", "qid", "video_id", "member_name", "question", "options", "question_type", "frame_count_annotation", "member")}
        inference.update({"source_path": acquired_row["path"], "source_sha256": acquired_row["sha256"], "decode": acquired_row["decode"]})
        inference_rows.append(inference)
    _write_json(output_root / "available_acquisition_plan.json", {"schema": "omni-rag-m16g-available-acquisition-plan-v1", "planned_video_count": plan["selected_video_count"], "available_video_count": len(rows), "development_question_count": sum(row["cohort"] == "development" for row in rows), "independent_question_count": sum(row["cohort"] == "independent" for row in rows), "source_video_overlap": [], "quota_limited": len(rows) < plan["selected_video_count"], "sources": public_rows})
    _write_json(output_root / "inference_manifest_available.json", {"schema": "omni-rag-m16g-inference-manifest-available-v1", "sources": inference_rows})
    _write_json(output_root / "evaluator_manifest_available.json", {"schema": "omni-rag-m16g-evaluator-only-manifest-available-v1", "sources": rows}, mode=0o600)
    return {"planned": plan["selected_video_count"], "available": len(rows), "development": sum(row["cohort"] == "development" for row in rows), "independent": sum(row["cohort"] == "independent" for row in rows)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--archive-url", default=ARCHIVE_URL)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--test-count", type=int, default=60)
    parser.add_argument("--download", action="store_true", help="fetch and validate approved member ranges after planning")
    parser.add_argument("--resume", action="store_true", help="resume downloads from the already frozen local plan without re-probing Drive metadata")
    parser.add_argument("--finalize-available", action="store_true", help="freeze the locally acquired subset after an external quota or source limit")
    args = parser.parse_args(argv)
    if args.finalize_available:
        print(json.dumps(_finalize_available(args.output_root), sort_keys=True))
        return 0
    if args.annotations_root is None:
        parser.error("--annotations-root is required unless --finalize-available is used")
    archive = OfficialArchive(args.archive_url)
    resume_manifest = args.output_root / "evaluator_manifest.json"
    resume_plan = args.output_root / "acquisition_plan.json"
    if args.resume:
        if not args.download or not resume_manifest.exists() or not resume_plan.exists():
            raise AcquisitionError("--resume requires --download and an existing frozen acquisition plan")
        saved_plan = json.loads(resume_plan.read_text(encoding="utf-8"))
        if saved_plan.get("archive_file_id") != "1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH" or saved_plan.get("archive_size") != EXPECTED_SIZE:
            raise AcquisitionError("frozen acquisition plan does not match the official archive identity")
        saved = json.loads(resume_manifest.read_text(encoding="utf-8"))
        rows = list(saved.get("sources", []))
        development = [row for row in rows if row.get("cohort") == "development"]
        independent = [row for row in rows if row.get("cohort") == "independent"]
        if len(development) != args.val_count or len(independent) != args.test_count:
            raise AcquisitionError("frozen acquisition plan has unexpected cohort counts")
        if set(row["video_id"] for row in development) & set(row["video_id"] for row in independent):
            raise AcquisitionError("frozen acquisition plan has source overlap")
        archive.archive_size = EXPECTED_SIZE
        archive.central_directory_sha256 = saved_plan.get("central_directory_sha256")
    else:
        archive.prepare_download_url()
        archive.inspect_zip()
        development, independent = _select_rows(args.annotations_root, archive, args.val_count, args.test_count)
    rows = development + independent
    compressed_sum = sum(int(row["member"]["compressed_size"]) for row in rows)
    if compressed_sum > MAX_TRANSFER:
        raise AcquisitionError(f"selected compressed bytes exceed 2 GiB: {compressed_sum}")
    public_rows = [{key: row[key] for key in ("cohort", "dataset_split", "qid", "video_id", "member_name", "question_type", "frame_count_annotation", "member")} for row in rows]
    inference_rows = [{key: row[key] for key in ("cohort", "dataset_split", "qid", "video_id", "member_name", "question", "options", "question_type", "frame_count_annotation", "member")} for row in rows]
    plan = {
        "schema": "omni-rag-m16g-acquisition-plan-v1",
        "archive_file_id": "1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH",
        "archive_size": archive.archive_size,
        "central_directory_sha256": archive.central_directory_sha256,
        "zip64": archive.zip64,
        "central_directory_member_count": len(archive.members),
        "mp4_member_count": sum(name.lower().endswith(".mp4") for name in archive.members),
        "selected_video_count": len(rows),
        "development_question_count": len(development),
        "independent_question_count": len(independent),
        "source_video_overlap": sorted(set(x["video_id"] for x in development) & set(x["video_id"] for x in independent)),
        "selected_compressed_bytes": compressed_sum,
        "declared_transfer_budget_bytes": MAX_TRANSFER,
        "per_video_compressed_cap_bytes": MAX_MEMBER_COMPRESSED,
        "range_probe_bytes": archive.ledger.bytes,
        "range_probe_requests": archive.ledger.requests,
        "selection_rule": "official CSV order; one question per distinct video; mapped member; temporal location present; validation before test; no overlap",
        "sources": public_rows,
    }
    if not args.resume:
        _write_json(args.output_root / "acquisition_plan.json", plan)
        inference_manifest = {"schema": "omni-rag-m16g-inference-manifest-v1", "sources": inference_rows}
        _write_json(args.output_root / "inference_manifest.json", inference_manifest)
        _write_json(args.output_root / "evaluator_manifest.json", {"schema": "omni-rag-m16g-evaluator-only-manifest-v1", "sources": rows}, mode=0o600)
    if args.download:
        video_root = args.output_root / "videos"
        acquired: List[Dict[str, Any]] = []
        for row in rows:
            member = ArchiveMember(**row["member"]) if args.resume else archive.member(row["member_name"])
            target = _safe_member_path(video_root, member.name)
            if target.exists() and target.stat().st_size == member.uncompressed_size:
                decoded = _decode_video(target)
                result = {"path": str(target), "sha256": _sha256(target.read_bytes()), "bytes": target.stat().st_size, "member": asdict(member), "reused_local_validated": True}
            else:
                result = archive.fetch_member(member, video_root)
                decoded = _decode_video(Path(result["path"]))
            acquired.append({"cohort": row["cohort"], "qid": row["qid"], "video_id": row["video_id"], "decode": decoded, **result})
            _write_json(args.output_root / "acquired_manifest.json", {"schema": "omni-rag-m16g-acquired-source-manifest-v1", "archive_size": archive.archive_size, "central_directory_sha256": archive.central_directory_sha256, "transfer_bytes": archive.ledger.bytes, "transfer_requests": archive.ledger.requests, "sources": acquired})
    print(json.dumps({"archive_size": archive.archive_size, "central_directory_member_count": len(archive.members), "selected_video_count": len(rows), "selected_compressed_bytes": compressed_sum, "transfer_bytes": archive.ledger.bytes, "transfer_requests": archive.ledger.requests, "downloaded": bool(args.download), "output_root": str(args.output_root)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AcquisitionError as exc:
        print(f"m16g acquisition refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
