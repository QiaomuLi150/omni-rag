"""The review packet for the human licence review of the lecture videos (SDD 11.2), and the status of that review.

A tool cannot see third-party imagery or music in a video, nor the publicity and privacy rights of the people recorded (a CC licence does not grant those), so a
**person** must watch and listen before frames derived from a video are embedded or exported.  This module does the preparation, never the decision:

* ``prepare``: for each video, the **sampled times** the reviewer must view (the opening and closing seconds, a stratified random draw across the lecture, and the
  shots that look least like the usual board view) with a full-size still of each and a contact sheet; the **audio intervals** the reviewer must listen to (the opening
  and closing 30 s, every captioned non-speech sound, a sample of the captioned audience/student speech, and the longest audible stretches that have no caption), with
  a level reading of each; the file's own metadata (licence tag, the credit of the attached picture); the attached picture itself (never used as a unit).
  The packet records exactly what must be viewed and heard (``packet.json``); ``licensecheck.review_issues`` refuses a review that leaves any of it out;
* ``status``: what the recorded reviews (``reviews.json``) still lack, per video.

Nothing here writes ``reviews.json``: that file is the reviewer's attestation (reviewer, date, times viewed, audio heard, scopes checked, exceptions with time ranges,
decision).  Any machine screen in the packet is labelled as a hint for where to look.

    python -m bench.lecturebench.video_review prepare --root data/lectures/ocw_6006_s2020
    python -m bench.lecturebench.video_review status  --root data/lectures/ocw_6006_s2020
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lectures import licensecheck as lc  # noqa: E402
from src.lectures import transcript as tr  # noqa: E402
from src.lectures.provenance import CorpusManifest  # noqa: E402

PACKET_DIR = "_license_review"
ATTACHED_PIC = lc.ATTACHED_PIC
N_STRATA = 12
N_UNUSUAL = 3
EDGE_TIMES = (0.0, 20.0)
TAIL_BEFORE_END = (30.0, 4.0)
AUDIO_EDGE_S = 30.0
MIN_GAP_S = 6.0
AUDIBLE_DBFS = -45.0
MAX_UNCAPTIONED = 8
MAX_AUDIENCE = 6
_AUDIENCE = re.compile(r"^\s*(STUDENT|AUDIENCE)\b", re.I)
_NONSPEECH_TAG = re.compile(r"\[(?!INAUDIBLE)[A-Z][A-Z ,'-]*\]")


def sample_times(duration: float, seed: str, unusual: Sequence[float] = (), n_strata: int = N_STRATA) -> List[Dict[str, Any]]:
    """The times to view: opening, closing, one random time in each of ``n_strata`` equal stretches of the lecture's interior, and the ``unusual`` shots.  Deterministic in
    ``seed`` (the video's hash), so the reviewer cannot be steered to easy moments by re-running it."""
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = [{"t": t, "why": "opening"} for t in EDGE_TIMES if t < duration]
    out += [{"t": round(max(0.0, duration - d), 1), "why": "closing"} for d in TAIL_BEFORE_END]
    lo, hi = EDGE_TIMES[-1] + 10.0, max(EDGE_TIMES[-1] + 20.0, duration - TAIL_BEFORE_END[0] - 10.0)
    width = (hi - lo) / n_strata
    out += [{"t": round(lo + width * k + rng.random() * width, 1), "why": f"random, stretch {k + 1} of {n_strata}"} for k in range(n_strata)]
    out += [{"t": round(float(t), 1), "why": "shot unlike the usual board view (machine hint)"} for t in unusual]
    seen: List[float] = []
    final = []
    for item in sorted(out, key=lambda x: x["t"]):
        if all(abs(item["t"] - u) >= 1.0 for u in seen):
            seen.append(item["t"])
            final.append(item)
    return final


def unusual_times(frames: Sequence[Tuple[float, np.ndarray]], k: int = N_UNUSUAL, min_apart_s: float = 90.0) -> List[float]:
    """Times of the keyframes whose colour distribution is furthest from the lecture's typical one (a title card, a cut to a person, a slide): where to look first.
    ``frames`` are (time, HxWx3 uint8 array)."""
    if len(frames) < 4:
        return []
    feats = np.array([np.concatenate([a.reshape(-1, 3).mean(0), a.reshape(-1, 3).std(0)]) for _, a in frames])
    centre = np.median(feats, axis=0)
    spread = np.maximum(feats.std(0), 1e-6)
    dist = np.linalg.norm((feats - centre) / spread, axis=1)
    chosen: List[float] = []
    for i in np.argsort(-dist):
        t = frames[int(i)][0]
        if all(abs(t - c) >= min_apart_s for c in chosen):
            chosen.append(t)
        if len(chosen) >= k:
            break
    return sorted(chosen)


def audio_intervals(cues: Sequence[tr.Cue], duration: float, levels: Optional[Any] = None) -> List[Dict[str, Any]]:
    """The audio the reviewer must hear.  ``levels(start, end) -> dBFS`` reads the level of a stretch (None: unknown, treated as audible)."""
    out: List[Dict[str, Any]] = [{"category": "opening", "start": 0.0, "end": min(AUDIO_EDGE_S, duration)}, {"category": "closing", "start": max(0.0, duration - AUDIO_EDGE_S), "end": duration}]
    for c in cues:
        if _NONSPEECH_TAG.search(c.text):
            out.append({"category": "captioned non-speech sound", "start": round(c.start, 2), "end": round(max(c.end, c.start + 2.0), 2), "caption": c.text[:80]})
    audience = [c for c in cues if _AUDIENCE.match(c.text) and not re.fullmatch(r"\s*(STUDENT|AUDIENCE):\s*\[INAUDIBLE\]\W*", c.text)]
    step = max(1, len(audience) // MAX_AUDIENCE) if audience else 1
    for c in audience[::step][:MAX_AUDIENCE]:
        out.append({"category": "a student or audience member speaking (recorded person other than the lecturers)", "start": round(c.start, 2), "end": round(c.end, 2), "caption": c.text[:80]})
    gaps: List[Tuple[float, float]] = []
    last = 0.0
    for c in sorted(cues, key=lambda x: x.start):
        if c.start - last >= MIN_GAP_S:
            gaps.append((last, c.start))
        last = max(last, c.end)
    if duration - last >= MIN_GAP_S:
        gaps.append((last, duration))
    scored = []
    for a, b in gaps:
        level = levels(a, b) if levels else None
        if level is None or level > AUDIBLE_DBFS:
            scored.append((b - a, a, b, level))
    for length, a, b, level in sorted(scored, reverse=True)[:MAX_UNCAPTIONED]:
        out.append({"category": "audible stretch without a caption (machine hint)", "start": round(a, 2), "end": round(b, 2), "level_dbfs": None if level is None else round(level, 1)})
    out.sort(key=lambda x: (x["start"], x["end"]))
    merged: List[Dict[str, Any]] = []
    for item in out:                                    # overlapping intervals are one listening task
        if merged and item["start"] < merged[-1]["end"] and item["category"] == merged[-1]["category"]:
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
        else:
            merged.append(dict(item))
    for n, item in enumerate(merged, start=1):
        item["id"] = f"a{n:02d}"
    return merged


def rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    return 20.0 * np.log10(max(r, 1e-6))


def decode_audio(path: Path, rate: int = 16000) -> np.ndarray:
    """Mono float samples in [-1, 1] at ``rate`` (PyAV; any container with an audio stream)."""
    import av

    out: List[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(stream):
            for r in resampler.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
    return (np.concatenate(out).astype(np.float32) / 32768.0) if out else np.zeros(0, dtype=np.float32)


def level_reader(samples: np.ndarray, rate: int = 16000):
    return lambda a, b: rms_dbfs(samples[int(a * rate):int(b * rate)])


def extract_stills(video: Path, times: Sequence[float], out_dir: Path) -> List[Path]:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    files: List[Path] = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            f = out_dir / f"t_{int(round(t * 10)):06d}.jpg"
            if ok:
                cv2.imwrite(str(f), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                files.append(f)
    finally:
        cap.release()
    return files


def contact_sheet(files: Sequence[Path], labels: Sequence[str], out: Path, cols: int = 4, thumb: Tuple[int, int] = (320, 180)) -> None:
    from PIL import Image, ImageDraw

    rows = -(-len(files) // cols)
    sheet = Image.new("RGB", (cols * thumb[0], rows * (thumb[1] + 18)), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for n, (f, label) in enumerate(zip(files, labels)):
        im = Image.open(f).convert("RGB")
        im.thumbnail(thumb)
        x, y = (n % cols) * thumb[0], (n // cols) * (thumb[1] + 18)
        sheet.paste(im, (x, y + 18))
        draw.text((x + 3, y + 3), label, fill=(240, 240, 120))
    sheet.save(out, quality=88)


def _mmss(t: float) -> str:
    return f"{int(t // 60):d}:{int(t % 60):02d}"


def build_packet(root: Path) -> Dict[str, Any]:
    import cv2
    from PIL import Image

    root = Path(root)
    manifest = CorpusManifest.read(root / "manifest.json")
    out_root = root / PACKET_DIR
    assets: List[Dict[str, Any]] = []
    for a in (x for x in manifest.assets if x.role == "video"):
        lec = a.lecture_id
        video = root / a.path
        meta = lc.video_metadata(video) or {}
        duration = meta.get("duration_s") or 0.0
        folder = out_root / lec
        frames: List[Tuple[float, np.ndarray]] = []
        kf = root / "_derived" / lec / "keyframes.jsonl"
        if kf.exists():
            for line in kf.read_text().splitlines()[::4]:
                u = json.loads(line)
                im = Image.open(root / u["image_path"]).convert("RGB").resize((64, 36))
                frames.append((float(u["start_timestamp"]), np.asarray(im)))
        times = sample_times(duration, hashlib.sha256(f"{a.sha256}:review".encode()).hexdigest(), unusual_times(frames))
        stills = extract_stills(video, [x["t"] for x in times], folder / "stills")
        contact_sheet(stills, [f"{_mmss(x['t'])}  {x['why'][:28]}" for x in times][:len(stills)], folder / "contact_sheet.jpg")
        cap_asset = next((x for x in manifest.assets if x.lecture_id == lec and x.role == "transcript_vtt"), None)
        cues = tr.parse_vtt((root / cap_asset.path).read_text(encoding="utf-8", errors="replace")) if cap_asset else []
        samples = decode_audio(video)
        intervals = audio_intervals(cues, duration, level_reader(samples))
        for item in intervals:
            item["level_dbfs"] = item.get("level_dbfs") if item.get("level_dbfs") is not None else round(level_reader(samples)(item["start"], item["end"]), 1)
        picture = None
        try:
            import av

            with av.open(str(video)) as c:
                s = next((s for s in c.streams if s.type == "video" and int(s.disposition) & ATTACHED_PIC), None)
                if s is not None:
                    for pk in c.demux(s):
                        for fr in pk.decode():
                            folder.mkdir(parents=True, exist_ok=True)
                            fr.to_image().save(folder / "attached_picture.png")
                            picture = "attached_picture.png"
                            break
                        break
        except Exception:
            picture = None
        assets.append({"asset_id": a.asset_id, "lecture_id": lec, "video": a.path, "duration_s": round(duration, 1), "times_s": [x["t"] for x in times], "times": times,
                       "audio_ids": [i["id"] for i in intervals], "audio": intervals, "contact_sheet": f"{lec}/contact_sheet.jpg", "attached_picture": picture,
                       "embedded_tags": {k: v for k, v in (meta.get("tags") or {}).items() if k in ("title", "artist", "album_artist", "copyright", "comment", "date")},
                       "speaker_labels_in_captions": lc.scan_vtt(root / cap_asset.path)["speaker_labels"] if cap_asset else {}})
    packet = {"purpose": "what a person must view and hear before the videos' derived frames are embedded or exported (reviews.json is the person's attestation, not written by any tool)",
              "min_sampled_times": lc.MIN_SAMPLED_TIMES, "scopes": list(lc.REVIEW_SCOPES), "assets": assets}
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "packet.json").write_text(json.dumps(packet, indent=1, sort_keys=True))
    (out_root / "CHECKLIST.md").write_text(checklist(packet))
    template = [{"asset_id": x["asset_id"], "reviewer": "", "date": "", "times_viewed": [], "audio_heard": [], "checked": [], "exceptions": [], "decision": "", "notes": ""} for x in assets]
    (out_root / "reviews.template.json").write_text(json.dumps(template, indent=1))
    return packet


def checklist(packet: Dict[str, Any]) -> str:
    lines = ["# Video licence review: checklist for the reviewer", "",
             "You are the person the licence review needs. Nothing in this folder is a decision: the machine screens are hints for where to look.", "",
             "For each lecture: watch the video at **every** sampled time below (a few seconds around it is enough; the still is only a pointer), listen to **every** audio interval, then write your",
             "review in `reviews.json` next to `manifest.json` (copy `reviews.template.json`). Fill: `reviewer` (your name), `date`, `times_viewed` (the times in seconds you viewed: all of the",
             "packet's, more if you like), `audio_heard` (the interval ids), `checked` (`imagery`, `audio`, `persons` once each is done), `exceptions` (a list of concerns, each `{start_s, end_s, what, category, status, rationale}`; see below) for",
             "anything not owned by MIT: images, music, recorded persons other than the lecturers, third-party logos; frames in those ranges are then never embedded), `decision`",
             "(`cleared` if what remains is fine, `not_cleared` if the video cannot be used), `notes`. A review that leaves out a time, an interval or a scope is ignored by the tools.", "",
             "Look for: images or video clips from other sources, music, logos of other organisations, text from other works, people other than the lecturers (the licence does not grant their",
             "publicity or privacy rights: students who are recognisable or audible, a voice that names someone), and anything stated to be used with permission.", "",
             "**Record each concern separately, under its own category**: `privacy`, `publicity`, `third_party_copyright` or `trademark` (one range can need two entries). Nothing is presumed:",
             "an audience shot, a student's voice or an MIT OpenCourseWare title card is neither prohibited nor allowed until you decide. For each concern set `status`: `excluded` (frames in the range",
             "are never embedded), `unresolved` (you cannot decide yet: also excluded from bulk embedding until you do) or `accepted` (you decide it may stay; `rationale` is then required).",
             "`unresolved` and `excluded` are treated the same by the tools; the difference is yours to record.", ""]
    for a in packet["assets"]:
        lines += [f"## {a['lecture_id']} ({a['duration_s'] / 60:.0f} min)", "", f"Contact sheet: `{a['contact_sheet']}`; stills in `{a['lecture_id']}/stills/`; attached picture: `{a['attached_picture']}`.", "",
                  f"Embedded tags: licence `{a['embedded_tags'].get('copyright', '')[:150]}`", "", "### Times to view", ""]
        lines += [f"- {_mmss(t['t'])} ({t['t']} s): {t['why']}" for t in a["times"]]
        lines += ["", "### Audio to hear", ""]
        lines += [f"- `{i['id']}` {_mmss(i['start'])} to {_mmss(i['end'])} ({i['category']}; level {i.get('level_dbfs')} dBFS){': ' + i['caption'] if i.get('caption') else ''}" for i in a["audio"]]
        lines += ["", f"Speaker labels in the captions: {json.dumps(a['speaker_labels_in_captions'])}", ""]
    return "\n".join(lines)


FORM_TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Video licence review form</title>
<style>:root{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--acc:#1f5fbf;--bad:#b3261e;--ok:#1b7a3a}@media(prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--mut:#aaa;--line:#333;--acc:#7aa7ff;--bad:#ff8a80;--ok:#7fd99a}}
body{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}h1{font-size:20px}h2{font-size:17px;margin-top:28px;border-top:2px solid var(--line);padding-top:12px}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:middle}img.t{width:120px;border-radius:3px}a{color:var(--acc)}
input,select,textarea{background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:4px;font:inherit}textarea{width:100%}.mut{color:var(--mut)}.bad{color:var(--bad)}.ok{color:var(--ok)}
button{padding:6px 12px;border:1px solid var(--acc);background:var(--acc);color:#fff;border-radius:4px;cursor:pointer}button.s{background:none;color:var(--acc)}.box{border:1px solid var(--line);border-radius:6px;padding:10px;margin:8px 0}
.row{display:grid;grid-template-columns:70px 70px 1fr 150px 130px;gap:6px;margin:6px 0}@media(max-width:700px){.row{grid-template-columns:1fr 1fr}}</style></head><body>
<h1>Video licence review</h1>
<p class="mut">You are the reviewer. Nothing here is pre-decided: the machine hints only say where to look. View the video at <b>every</b> listed time and listen to <b>every</b> listed interval (the links open the video at that time),
tick each when done, record concerns under their own category, decide, then download <code>reviews.json</code> and save it next to <code>manifest.json</code> in the corpus folder. Progress is saved in this browser.</p>
<div class="box"><label>Reviewer (your name) <input id="reviewer" size="28"></label> &nbsp; <label>Date <input id="date" type="date"></label></div>
<div id="app"></div><div class="box"><button id="dl">Check and download reviews.json</button> <span id="msg"></span><ul id="problems" class="bad"></ul></div>
<script>
const DATA=__DATA__;const CATS=["privacy","publicity","third_party_copyright","trademark"];const STAT=["excluded","unresolved","accepted"];
const KEY="licence-review-"+DATA.assets.map(a=>a.asset_id).join("|");let S={};try{S=JSON.parse(localStorage.getItem(KEY)||"{}")}catch(e){}
const g=(k,d)=>(k in S?S[k]:d);const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}};
const mmss=t=>Math.floor(t/60)+":"+String(Math.floor(t%60)).padStart(2,"0");
document.getElementById("reviewer").value=g("reviewer","");document.getElementById("date").value=g("date",new Date().toISOString().slice(0,10));
for(const id of["reviewer","date"])document.getElementById(id).oninput=e=>{S[id]=e.target.value;save()};
const app=document.getElementById("app");
DATA.assets.forEach((a,ai)=>{const sec=document.createElement("section");const v="../"+a.video;
let h=`<h2>${a.lecture_id} <span class="mut">(${Math.round(a.duration_s/60)} min)</span></h2><p class="mut">Embedded tag: ${a.embedded_tags.copyright||""}. Speaker labels in captions: ${JSON.stringify(a.speaker_labels_in_captions)}.</p>
<h3>Times to view</h3><table>`;
a.times.forEach((t,i)=>{h+=`<tr><td><input type="checkbox" data-k="t|${ai}|${i}"></td><td><a href="${v}#t=${t.t}" target="_blank">${mmss(t.t)}</a></td><td class="mut">${t.why}</td><td>${(a.thumbs||[])[i]?`<img class="t" src="${a.thumbs[i]}">`:""}</td></tr>`});
h+=`</table><h3>Audio to hear</h3><table>`;
a.audio.forEach((x,i)=>{h+=`<tr><td><input type="checkbox" data-k="a|${ai}|${i}"></td><td><code>${x.id}</code></td><td><a href="${v}#t=${x.start}" target="_blank">${mmss(x.start)}&ndash;${mmss(x.end)}</a></td><td class="mut">${x.category}${x.caption?": "+x.caption:""} (${x.level_dbfs} dBFS)</td></tr>`});
h+=`</table><h3>Scopes checked</h3>`+["imagery","audio","persons"].map(c=>`<label><input type="checkbox" data-k="s|${ai}|${c}"> ${c}</label> `).join("")+
`<h3>Concerns <span class="mut">(one entry each; a range may need several; leave empty if none)</span></h3><div id="c${ai}"></div><button class="s" data-add="${ai}">+ add concern</button>
<h3>Decision</h3><select data-k="d|${ai}"><option value="">choose…</option><option value="cleared">cleared (what remains is fine)</option><option value="not_cleared">not cleared (cannot be used)</option></select><br>
<textarea rows="2" data-k="n|${ai}" placeholder="notes (optional)"></textarea>`;sec.innerHTML=h;app.appendChild(sec)});
function concernRow(ai,c){const d=document.createElement("div");d.className="row";d.innerHTML=`<input placeholder="start s" value="${c.start_s??""}"><input placeholder="end s" value="${c.end_s??""}"><input placeholder="what (describe)" value="${c.what||""}">
<select>${CATS.map(x=>`<option ${c.category===x?"selected":""}>${x}</option>`).join("")}</select><select>${STAT.map(x=>`<option ${c.status===x?"selected":""}>${x}</option>`).join("")}</select>
<input style="grid-column:1/-1" placeholder="rationale (required if accepted)" value="${c.rationale||""}">`;d.oninput=()=>{collect();save()};document.getElementById("c"+ai).appendChild(d)}
function collect(){const C={};DATA.assets.forEach((a,ai)=>{C[ai]=[...document.querySelectorAll("#c"+ai+" .row")].map(r=>{const i=r.querySelectorAll("input,select");return{start_s:i[0].value,end_s:i[1].value,what:i[2].value,category:i[3].value,status:i[4].value,rationale:i[5].value}})});S.concerns=C}
document.querySelectorAll("[data-k]").forEach(el=>{const k=el.dataset.k;if(el.type==="checkbox")el.checked=!!g(k,false);else el.value=g(k,"");el.oninput=el.onchange=()=>{S[k]=el.type==="checkbox"?el.checked:el.value;save()}});
document.querySelectorAll("[data-add]").forEach(b=>b.onclick=()=>concernRow(+b.dataset.add,{}));
DATA.assets.forEach((a,ai)=>((g("concerns",{})[ai])||[]).forEach(c=>concernRow(ai,c)));
document.getElementById("dl").onclick=()=>{collect();save();const P=[],out=[];const rv=S.reviewer||"",dt=S.date||"";if(!rv.trim())P.push("Enter your name.");if(!dt)P.push("Enter the date.");
DATA.assets.forEach((a,ai)=>{const L=a.lecture_id;const tv=a.times.filter((t,i)=>g(`t|${ai}|${i}`,false)).map(t=>t.t),ah=a.audio.filter((x,i)=>g(`a|${ai}|${i}`,false)).map(x=>x.id);
if(tv.length<a.times.length)P.push(`${L}: ${a.times.length-tv.length} listed time(s) not ticked.`);if(ah.length<a.audio.length)P.push(`${L}: ${a.audio.length-ah.length} audio interval(s) not ticked.`);
const sc=["imagery","audio","persons"].filter(c=>g(`s|${ai}|${c}`,false));if(sc.length<3)P.push(`${L}: tick all three scopes once each is done.`);
const dec=g(`d|${ai}`,"");if(!dec)P.push(`${L}: choose a decision.`);const ex=[];
(S.concerns[ai]||[]).forEach((c,j)=>{const s=parseFloat(c.start_s),e=parseFloat(c.end_s);if(!(s<e))P.push(`${L} concern ${j+1}: start must be before end (seconds).`);else if(!c.what.trim())P.push(`${L} concern ${j+1}: describe it.`);
else if(c.status==="accepted"&&!c.rationale.trim())P.push(`${L} concern ${j+1}: an accepted concern needs a rationale.`);else ex.push({start_s:s,end_s:e,what:c.what.trim(),category:c.category,status:c.status,rationale:c.rationale.trim()})});
out.push({asset_id:a.asset_id,reviewer:rv.trim(),date:dt,times_viewed:tv,audio_heard:ah,checked:sc,exceptions:ex,decision:dec,notes:g(`n|${ai}`,"")})});
document.getElementById("problems").innerHTML=P.map(x=>"<li>"+x+"</li>").join("");const m=document.getElementById("msg");
if(P.length){m.className="bad";m.textContent=P.length+" thing(s) to fix before download.";return}const text=JSON.stringify(out,null,1);const dl=()=>{const b=new Blob([text],{type:"application/json"}),u=URL.createObjectURL(b),l=document.createElement("a");l.href=u;l.download="reviews.json";l.click()};
fetch("/save",{method:"POST",body:text,headers:{"Content-Type":"application/json"}}).then(r=>r.json().then(j=>({ok:r.ok,j}))).then(x=>{if(x.ok){m.className="ok";m.textContent="Saved on the server as reviews.json (any earlier file was moved aside)."}else{m.className="bad";m.textContent="The server found problems: "+JSON.stringify(x.j.issues||x.j)}}).catch(()=>{m.className="ok";m.textContent="Downloaded (no save server): put it next to manifest.json as reviews.json.";dl()})};
</script></body></html>"""


def build_form(root: Path) -> Path:
    """One self-contained HTML page (stills embedded as thumbnails) that collects the reviewer's ticks, concerns and decision and downloads a valid ``reviews.json``.  It records what
    the person enters; it decides nothing, and it will not download until every listed time and interval is ticked."""
    import base64
    import io

    from PIL import Image

    root = Path(root)
    packet = json.loads((root / PACKET_DIR / "packet.json").read_text())
    for a in packet["assets"]:
        thumbs = []
        for t in a["times"]:
            f = root / PACKET_DIR / a["lecture_id"] / "stills" / f"t_{int(round(t['t'] * 10)):06d}.jpg"
            if f.exists():
                im = Image.open(f).convert("RGB")
                im.thumbnail((240, 135))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=70)
                thumbs.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
            else:
                thumbs.append("")
        a["thumbs"] = thumbs
    out = root / PACKET_DIR / "review_form.html"
    out.write_text(FORM_TEMPLATE.replace("__DATA__", json.dumps(packet).replace("</", "<\\/")))
    return out


def status(root: Path) -> Dict[str, Any]:
    root = Path(root)
    packet_f = root / PACKET_DIR / "packet.json"
    reviews_f = root / "reviews.json"
    issues = lc.review_issues(reviews_f) if reviews_f.exists() else {}
    valid = lc.load_reviews(reviews_f)
    manifest = CorpusManifest.read(root / "manifest.json")
    rows = []
    for a in (x for x in manifest.assets if x.role == "video"):
        rows.append({"asset_id": a.asset_id, "review_recorded": a.asset_id in issues, "counts": a.asset_id in valid, "decision": valid.get(a.asset_id, {}).get("decision"),
                     "exceptions": len(valid.get(a.asset_id, {}).get("exceptions", [])), "still_missing": issues.get(a.asset_id, ["no review recorded in reviews.json"])})
    return {"packet_prepared": packet_f.exists(), "videos": rows, "all_cleared": all(r["counts"] and r["decision"] == "cleared" for r in rows)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["prepare", "form", "status"])
    ap.add_argument("--root", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.command == "prepare":
        packet = build_packet(a.root)
        print(json.dumps({"folder": str(a.root / PACKET_DIR), "videos": [{"asset_id": x["asset_id"], "times_to_view": len(x["times_s"]), "audio_to_hear": len(x["audio_ids"])} for x in packet["assets"]]}, indent=1))
        return 0
    if a.command == "form":
        print(build_form(a.root))
        return 0
    st = status(a.root)
    print(json.dumps(st, indent=1))
    return 0 if st["all_cleared"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
