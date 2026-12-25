"""Offline preparation of the L15 real-lecture demonstration.  DEMO PREPARATION, not unbiased evaluation: nothing here measures the system, and nothing here calls a model.

    frames   freeze the (up to 24) frames to embed, write a contact sheet of exactly those frames, check them against the reviewed excluded/unresolved intervals
    budget   print the planned and the maximum number of requests per service (:8001 embedding, :8003 Qwen, :8004 MiniCPM-o) for the chosen questions
    clips    assemble the native audio-video clips the demo could send, locally, and check each one: contract of the deployed server, token fit, readability by the server's user, cleared sources
    sheet    the one-page human review sheet for the chosen questions

The video must be cleared for ``frames`` and ``clips`` to say "ok"; before the review they only report what is pending.  Frames of the video are read locally (decoding, resizing, a contact
sheet on disk); none is sent anywhere.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import e1_embed as e1  # noqa: E402
from bench import embed_course as ec  # noqa: E402
from bench import mit_demo as md  # noqa: E402
from src.lectures import avsync, mvp  # noqa: E402

CLASSIFICATION = "DEMO PREPARATION - not an unbiased evaluation; not used to tune or to score anything"
SERVER_PY = ROOT / "deploy" / "minicpmo45" / "server.py"


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# frames
# ---------------------------------------------------------------------------

def contact_sheets(frames: List[Dict[str, Any]], out_dir: Path, prefix: str, per_sheet: int = 12, cols: int = 3) -> List[str]:
    """Contact sheets of the exact frames, native 640x360 per tile, labelled with number, lecture time and id."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=22)
    paths = []
    for k in range(0, len(frames), per_sheet):
        part = frames[k:k + per_sheet]
        rows = -(-len(part) // cols)
        sheet = Image.new("RGB", (cols * 640, rows * (360 + 34)), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        for j, f in enumerate(part):
            x, y = (j % cols) * 640, (j // cols) * (360 + 34)
            sheet.paste(Image.open(f["path"]).convert("RGB").resize((640, 360)), (x, y + 34))
            span = f"  exposed {f['start']:.0f}-{f['end']:.0f} s" if "start" in f else ""
            draw.text((x + 6, y + 5), f"#{k + j + 1}  {clock(f['t'])}  ({f['t']:.0f} s){span}  {f['item_id'].split(':')[-1]}", fill=(255, 255, 255), font=font)
        p = out_dir / f"{prefix}_{k // per_sheet + 1}.jpg"
        sheet.save(p, quality=88)
        paths.append(str(p))
    return paths


def cmd_frames(a) -> int:
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = e1.build_plan(root, lectures=[a.lecture])
    if a.keep:                                           # adjust a frozen selection: keep these, replace the rest by the evenly spaced rule is NOT done; the list is explicit
        sample = ec.select_by_ids(plan, a.keep.split(","))
    else:
        sample = ec.select_frames(plan, a.count, lectures=[a.lecture])
    frames = sorted(({"item_id": i.item_id, "t": float(i.meta_dict().get("t", 0.0)), "path": i.image_paths[0], "sha256": _sha(i.image_paths[0]), "content_hash": i.content_hash}
                     for i in plan.by_group("image")), key=lambda f: f["t"])
    spans = {u.item_id: (u.start_timestamp, u.end_timestamp) for u in mvp.load_units(root) if u.lecture_id == a.lecture and u.kind.value == "keyframe"}
    for f in frames:
        f["start"], f["end"] = spans[f["item_id"]]                       # the exposure span: the time the keyframe stays on screen, which is what an exclusion is tested against
    stats = {s["item_id"]: s for s in next(iter(sample.get("lectures", {}).values()), {}).get("selected", [])} if "lectures" in sample else {}
    for f in frames:
        f.update({k: v for k, v in stats.get(f["item_id"], {}).items() if k in ("ink", "edges", "kept_at_embedder_size")})
    exclusions = mvp.lecture_exclusions(root)
    clashes = [f["item_id"] for f in frames if mvp.interval_exclusion(exclusions, a.lecture, f["start"], f["end"])]
    cleared, gated = mvp.lecture_clearance(root)
    sheets = contact_sheets(frames, out, f"{a.lecture}_frames_contact_sheet")
    sel = {"classification": CLASSIFICATION, "lecture": a.lecture, "selection_rule": "evenly spaced in lecture time after dropping blank and duplicate frames; content-blind" if not a.keep else "explicit list (adjusted after viewing the contact sheet)",
           "adjustment_note": a.note,
           "frame_ids": [f["item_id"] for f in frames], "frames": frames, "contact_sheets": sheets, "lecture_cleared_by_human_review": a.lecture in cleared,
           "not_cleared_because": gated.get(a.lecture), "frames_in_excluded_or_unresolved_intervals": clashes, "exclusions_applied": {l: [list(map(float, x[:2])) + [x[2]] for x in v] for l, v in exclusions.items()}, "sample": {k: v for k, v in sample.items() if k != "lectures"}}
    (out / "frame_selection.json").write_text(json.dumps(sel, indent=1))
    print(json.dumps({k: sel[k] for k in ("classification", "lecture", "selection_rule", "lecture_cleared_by_human_review", "not_cleared_because", "frames_in_excluded_or_unresolved_intervals", "contact_sheets")}, indent=1))
    print(f"{len(frames)} frames frozen in {out / 'frame_selection.json'}; times: " + " ".join(clock(f['t']) for f in frames))
    return 1 if clashes else 0


# ---------------------------------------------------------------------------
# clips
# ---------------------------------------------------------------------------

def server_user() -> Optional[str]:
    """The user the deployed MiniCPM-o server runs as (read from /proc; None if it is not running)."""
    import os
    import pwd

    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
            if "minicpmo45" in cmd and "server.py" in cmd:
                return pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
        except OSError:
            continue
    return None


def readable_by(path: str, user: Optional[str]) -> str:
    """'ok' if the server's user can read the file: the same user as ours, or world-readable file in world-searchable directories."""
    import os
    import pwd
    import stat

    p = Path(path)
    if not p.is_absolute() or not p.exists():
        return "not an absolute existing path"
    if user is not None and pwd.getpwuid(os.getuid()).pw_name == user:
        return "ok" if os.access(p, os.R_OK) else "not readable"
    if not (p.stat().st_mode & stat.S_IROTH) or any(not (q.stat().st_mode & stat.S_IXOTH) for q in p.parents if str(q) != "/"):
        return f"server runs as {user or 'an unknown user'} and the file or a parent directory is not world-readable"
    return "ok"


def check_clip(video: Path, lecture: str, t0: float, t1: float, workdir: Path, question: str, exclusions) -> Dict[str, Any]:
    """Assemble the clip exactly as the pipeline would (<= 20 s from the start of the moment), build the per_message request, and check it without sending it."""
    row: Dict[str, Any] = {"window_s": [t0, t1], "window": f"{clock(t0)}-{clock(t1)}"}
    hit = mvp.interval_exclusion(exclusions, lecture, t0, t1)
    row["excluded_interval_overlap"] = hit
    if hit:
        row["ok"] = False
        return row
    clip = avsync.assemble_clip(video, t0, t1, workdir, lecture, question_tokens=len(question.split()) * 2)
    m = mvp.EXCLUSION_MARGIN_S
    padded = {l: [(x0 - m, x1 + m, w) for x0, x1, w in v] for l, v in exclusions.items()}          # the 0.5 s margin is applied here, never stored in the reviewed timestamps
    edges = [(st.t0, st.t1) for st in clip.steps]
    row["assembled"] = {"t0": clip.t0, "t1": clip.t1, "first_step": edges[0], "last_step": edges[-1], "margin_s": m}
    row["assembled_overlap_with_padded_exclusion"] = mvp.interval_exclusion(padded, lecture, min(a for a, _ in edges), max(b for _, b in edges))
    payload = avsync.build_minicpmo_payload(clip, question, layout="per_message")
    summary = avsync.verify_payload(payload, clip)
    contract = avsync.server_contract(SERVER_PY)
    avsync.check_contract(payload, contract)
    user = server_user()
    read = {readable_by(s.audio_path, user) for s in clip.steps} | {readable_by(s.frame_path, user) for s in clip.steps}
    est = len(clip.steps) * avsync.step_tokens(clip.step_s) + len(question.split()) * 2 + 120 + avsync.ANSWER_TOKENS     # steps + question + instruction + the answer
    import wave
    w = wave.open(clip.steps[0].audio_path)
    assembled_ok = row["assembled_overlap_with_padded_exclusion"] is None and edges[-1][1] <= t1 + 1e-6 and edges[0][0] >= t0 - 1e-6      # the cut media stays inside the window and clear of the padded exclusion
    row.update({"steps": len(clip.steps), "assembled_ok": assembled_ok, "dropped_steps": clip.dropped_steps, "payload": summary, "server_user": user, "files_readable_by_server": sorted(read), "estimated_tokens": est,
                "audio_format": {"rate": w.getframerate(), "channels": w.getnchannels()}, "contract": {k: contract[k] for k in ("part_types", "video_url_handled")},
                "ok": assembled_ok and read == {"ok"} and w.getframerate() == 16000 and w.getnchannels() == 1 and est < avsync.CONTEXT and not clip.dropped_steps})
    w.close()
    return row


def cmd_clips(a) -> int:
    root = Path(a.root)
    qs = [q for q in json.loads(Path(a.questions).read_text())["questions"] if not a.ids or q["id"] in a.ids.split(",")]
    cleared, gated = mvp.lecture_clearance(root)
    exclusions = mvp.lecture_exclusions(root)
    rows = []
    for q in qs:
        route = md.route_of(q["question"])
        if route != "visual_first":
            continue
        video = root / q["lecture"] / "lecture.mp4"
        for a0, b0 in q.get("av_windows_s") or q["supporting_timestamps_s"]:
            t = float(a0)
            while t < b0:                                    # every 20 s window the moment could start in
                with tempfile.TemporaryDirectory(prefix="clipcheck_") as work:       # the local frame and audio copies are removed after the check
                    r = check_clip(video, q["lecture"], t, min(b0, t + 20.0), Path(work), q["question"], exclusions)
                r["technical_ok"] = r.pop("ok")
                r["lecture_cleared_by_human_review"] = q["lecture"] in cleared
                r["ok"] = r["technical_ok"] and r["lecture_cleared_by_human_review"]        # a clip of an uncleared lecture is checked locally only and is never ok to send
                rows.append({"id": q["id"], **r})
                t += 20.0
    rep = {"classification": CLASSIFICATION, "checked": rows, "all_technical_ok": bool(rows) and all(r.get("technical_ok") for r in rows), "all_ok": bool(rows) and all(r.get("ok") for r in rows),
           "pending": None if all(r.get("lecture_cleared_by_human_review") for r in rows) else "the lecture is not cleared by the human review: clips were assembled and checked locally only, none may be sent"}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "clip_check.json").write_text(json.dumps(rep, indent=1, default=str))
    short = {k: v for k, v in rep.items() if k != 'checked'}
    short['windows'] = [{k: r.get(k) for k in ('id', 'window', 'steps', 'estimated_tokens', 'files_readable_by_server', 'excluded_interval_overlap', 'technical_ok', 'ok')} for r in rows]
    print(json.dumps(short, indent=1, default=str))
    return 0 if rep["all_technical_ok"] else 1


# ---------------------------------------------------------------------------
# sheet
# ---------------------------------------------------------------------------

def supplemental_issues(prep_dir: Path, need_av: bool = False) -> List[str]:
    """What is still missing from the human's supplemental check (``supplemental_check.json``) of the EXACT frames (and AV windows): [] means it is complete and refers to the frozen selection."""
    from src.lectures.licensecheck import NOT_A_PERSON_RE

    prep_dir = Path(prep_dir)
    sel_f, chk_f = prep_dir / "frame_selection.json", prep_dir / "supplemental_check.json"
    if not sel_f.exists():
        return ["no frozen frame selection"]
    if not chk_f.exists():
        return ["no supplemental_check.json: a person has not yet looked at the exact frames"]
    sel, chk = json.loads(sel_f.read_text()), json.loads(chk_f.read_text())
    out = []
    who = str(chk.get("reviewer") or "").strip()
    if not who or NOT_A_PERSON_RE.search(who):
        out.append("the reviewer is missing or not a person's name")
    if not chk.get("date"):
        out.append("no date")
    if chk.get("frame_selection_sha256") != hashlib.sha256(json.dumps(sel["frame_ids"]).encode()).hexdigest():
        out.append("the check refers to a different frame selection than the frozen one")
    ok_frames = chk.get("frames_ok")
    if not (ok_frames == "all" or set(ok_frames or []) == set(sel["frame_ids"])) or chk.get("frames_flagged"):
        out.append("not every frozen frame is confirmed, or a frame is flagged")
    if need_av:
        f = prep_dir / "clip_check.json"
        windows = {f"{r['id']}:{r['window']}" for r in json.loads(f.read_text())["checked"]} if f.exists() else None
        if windows is None:
            out.append("no clip_check.json: the audio-video windows were not prepared")
        elif not (chk.get("av_windows_ok") == "all" or windows <= set(chk.get("av_windows_ok") or [])) or chk.get("av_windows_flagged"):
            out.append("not every audio-video window is confirmed, or one is flagged")
    return out


def cmd_checklist(a) -> int:
    prep = Path(a.out)
    sel = json.loads((prep / "frame_selection.json").read_text())
    clips = json.loads((prep / "clip_check.json").read_text())["checked"] if (prep / "clip_check.json").exists() else []
    windows = [f"{r['id']}:{r['window']}" for r in clips]
    frames = sel["frames"]
    lines = [f"# L15 supplemental check (about 10 minutes, after your L15 review)", "",
             f"*{CLASSIFICATION}.* Your review of the sampled times does not by itself cover the EXACT items below. Anything you excluded or left unresolved is also removed automatically, "
             "but this is a second look at what will actually be sent.", "",
             "## 0. Recorded exclusion (applies to everything sent to a model)",
             "Audience question at **942.95-944.62 s** (15:42.95-15:44.62), recorded in `confirmed_exclusions.json` at your instruction. The tools add a 0.5 s margin when trimming (protected 942.45-945.12 s) without changing the recorded times. "
             "Consequences: the transcript window 932.0-963.5 s is not indexed or sent; the 15:29 frame (exposed 929.9-947.9 s) is out of the plan and replaced by 15:05 (exposed 905.9-929.9 s); a clip is trimmed around the interval, re-checked after it is cut, and not made at all if under 6 s remain (Qwen text+frames is the recorded fallback). "
             "Your own `reviews.json` must still list this concern: this file is not a substitute.", "",
             f"## 1. The {len(frames)} frames to be embedded (contact sheets: {', '.join(Path(p).name for p in sel['contact_sheets'])})",
             "Each tile shows the lecture time and the exposure span (how long the frame stays on screen). Confirm each shows nothing you excluded or are unsure about (recognisable audience or students, third-party material, anything you would not want a model to see). Times (m:ss): "
             + ", ".join(f"#{k + 1} {clock(f['t'])}" for k, f in enumerate(frames)), "",
             f"## 2. The audio-video windows the demo could send ({len(windows)} windows of up to 20 s, from `clip_check.json`)",
             "Play the video (review server) over each window WITH sound; confirm no excluded or unresolved interval, no student voice or name you would not clear: " + (", ".join(windows) or "none (no question is routed to native audio-video)"), "",
             "## 3. Record it", "Write `supplemental_check.json` next to `frame_selection.json` (a person's name, not an assistant's; `\"all\"` confirms every frame / window listed above, or list the ids / windows you confirm, and put any you do not confirm under `*_flagged`):", "```json",
             json.dumps({"reviewer": "Your Name", "date": "YYYY-MM-DD", "frame_selection_sha256": hashlib.sha256(json.dumps(sel["frame_ids"]).encode()).hexdigest(),
                         "frames_ok": "all", "frames_flagged": [], "av_windows_ok": "all", "av_windows_flagged": []}, indent=1), "```",
             "A flagged frame or window must be fixed first: put the range in your `reviews.json` as `excluded` and I will re-select (the plan hash changes); nothing is embedded or sent until this file is complete.",
             "The tools refuse the embedding run (and any audio-video request) without it.", ""]
    (prep / "SUPPLEMENTAL_CHECK.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def cmd_final(a) -> int:
    """After the human review: the final frame plan, whether it is final, and the exact counts to authorize.  Prints nothing it could send."""
    import contextlib
    import io

    prep = Path(a.out)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = ec.main(["--root", str(a.root), "--out", str(a.root / "_e1"), "--lectures", a.lecture, "--frames-file", str(prep / "frame_selection.json"), "--max-new-requests", str(a.frame_requests), "--plan-only"])
    rep = json.loads(buf.getvalue()) if rc == 0 else {}
    qs = [q for q in json.loads(Path(a.questions).read_text())["questions"] if q["id"] in a.ids.split(",")]
    bud = md.request_budget(qs, True, True)
    lines = ["FINAL PLAN" if rep.get("final") else "PROVISIONAL (not final): " + "; ".join(rep.get("not_final_because", ["plan could not be built (a frozen frame is excluded or changed: re-select)"])), ""]
    if rep:
        lines += [f"Frames: {len(rep['frames'])} eligible frame ids, bound with their image bytes: " + " ".join(clock(float(f['t'])) for f in rep["frames"]),
                  f"Plan hash: {rep['plan_hash']}  (binds frame ids + image bytes + text inputs + the review state: reviews.json, licence audit, supplemental check)",
                  f"Reviewed exclusions applied to the plan: {rep['excluded_for_reviewed_exceptions']} frame(s).",
                  f"Embedding authorization to request: {a.frame_requests} NEW requests to :8001 on top of the {rep['budget']['requests_already_counted']} already counted (cap {rep['budget']['cap_after']}), for plan hash {rep['plan_hash']}.", ""]
    t = bud["totals"]
    lines += ["Demo authorization to request (after the frames are embedded): " + ", ".join(f":{k} {t[k]['max']}" for k in ('8001', '8003', '8004')) + "  (planned " + ", ".join(f":{k} {t[k]['planned']}" for k in ('8001', '8003', '8004')) + ")"]
    print("\n".join(lines))
    return 0 if rep.get("final") else 1


def cmd_sheet(a) -> int:
    qs = [q for q in json.loads(Path(a.questions).read_text())["questions"] if q["id"] in a.ids.split(",")]
    lines = [f"# L15 demo: review sheet for {', '.join(q['id'] for q in qs)}", "",
             "*Prepared by Claude from the lecture's captions and notes, unreviewed.* **Please check each row before authorizing inference.** The expected answers come from the captions and the notes text; "
             "what the board shows at those times is NOT verified until you look at the frame contact sheets (`_demo_prep/*_frames_contact_sheet_*.jpg`). "
             "Demo preparation, not an evaluation; the results will be reported apart from the unbiased evaluation.", ""]
    for q in qs:
        route = md.route_of(q["question"])
        spans = ", ".join(f"{clock(a0)}-{clock(b0)}" for a0, b0 in q["supporting_timestamps_s"])
        board = ", ".join(f"{clock(a0)}-{clock(b0)}" for a0, b0 in q.get("board_timestamps_s", []))
        lines += [f"## {q['id']}  ({q['lecture']})", f"**Question.** {q['question']}", "", f"**Expected answer.** {q['expected_answer']}", "",
                  f"**Supporting timestamps (approximate).** speech {spans}" + (f"; board evidence {board}" if board else "") + f".  **Notes section:** {q['notes_section']}.",
                  f"**Required modalities.** {', '.join(q['required_modalities'])}.  **Route the pipeline takes:** `{route}`"
                  + (" (the frame verifier picks the moment; native audio-video is preferred, Qwen text+frames is the recorded fallback)." if route == "visual_first" else " (Qwen with transcript, notes and frames)."),
                  f"**You check:** {q['you_check']}", "",
                  *([f"**Evidence limitations (recorded).** {q['evidence_limitations']}", ""] if q.get("evidence_limitations") else []),
                  *([f"**Frame evidence check (my screen of the approved frames, not a review).** {q['frame_evidence_check']}", ""] if q.get("frame_evidence_check") else []), "Verdict on the question (keep / reword / drop): ______    Expected answer correct (yes / fix): ______", ""]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "REVIEW_SHEET_q4_q5_q6.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["frames", "budget", "clips", "checklist", "final", "sheet"])
    ap.add_argument("--root", type=Path, default=ROOT / "data/lectures/ocw_6006_s2020")
    ap.add_argument("--lecture", default="ocw6006s20_l15")
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--keep", default="", help="frames: an explicit comma-separated list of frame ids (an adjusted selection)")
    ap.add_argument("--note", default="", help="frames: why an explicit list differs from the evenly spaced rule (recorded in frame_selection.json)")
    ap.add_argument("--questions", type=Path, default=ROOT / "bench/mit_questions_draft.json")
    ap.add_argument("--ids", default="q4,q5,q6")
    ap.add_argument("--verifier", action="store_true")
    ap.add_argument("--av", action="store_true")
    ap.add_argument("--frame-requests", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    a.out = a.out or a.root / "_demo_prep"
    if a.command == "budget":
        qs = [q for q in json.loads(a.questions.read_text())["questions"] if q["id"] in a.ids.split(",")]
        print(md.format_budget(md.request_budget(qs, a.verifier, a.av), a.frame_requests))
        return 0
    return {"frames": cmd_frames, "clips": cmd_clips, "checklist": cmd_checklist, "final": cmd_final, "sheet": cmd_sheet}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
