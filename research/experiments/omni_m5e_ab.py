"""M5-E joint-AV beep diagnosis, PREPARED AND REHEARSED ON THE CPU; the real run needs its own authorisation.

    python -m research.experiments.omni_m5e_ab budget
    python -m research.experiments.omni_m5e_ab rehearse
    python -m research.experiments.omni_m5e_ab run --authorized-by NAME --confirm-ceilings     # REAL MiniCPM-o endpoint; refuses without both flags

Why.  The offline inspection (docs/sdd/omni/M5E_REPORT.md, section 1) found the joint request correct: the transmitted WAVs are the source's samples at 16 kHz mono, the 1760 Hz tone is inside the steps it belongs to,
the model's own processor builds one audio block per second interleaved with the frames, and the tone is visible in its log-mel features.  What is left is a question about the MODEL, and it has two possible
answers that three requests separate:

    X1  the tone alone through the AUDIO route (the route that heard every real recording so far)            hears the tone  -> the joint layout / prompt loses it;  does not -> the tone-in-noise stimulus is the limit
    X2  the beep clip's frames with the audio replaced by a REAL recording (the Chihuahua crop used in D2)       hears barking   -> the joint route can hear non-speech audio next to pictures
    X3  the same real recording through the audio route (control; equals the D2 reading)                       reads as in D2  -> the endpoint behaves today as it did

Nothing else is called: no embedding, no Qwen, no reranker, no shared Qdrant.  Concurrency one, no retries, nothing re-run or adjusted; the first ceiling violation stops the run.  The three requests, the exact
payload facts (per-step rms/peak/samples) and the raw replies are recorded.  The result is a diagnosis, not a benchmark; it decides what the next change may be and tunes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from research.experiments import omni_m5a_accept as A
from research.experiments import omni_m5a_smoke as S5
from research.experiments.omni_m5a_smoke import CountingAudio, CountingTransport, Ledger

ROOT = A.ROOT
CEILINGS = {"minicpmo": 3, "embedding": 0, "qwen": 0, "reranker": 0, "shared_qdrant": 0}
DOG = "20141026 Chihuahua Barking Licking 01.wav"
DOG_CROP = (4.0, 10.0)
CASES = [
    {"id": "X1", "route": "audio", "material": "the 6 s audio of the beep clip cut (tone at cut seconds 1-3, noise floor otherwise)", "asks": "does the model report the tone when it is alone?"},
    {"id": "X2", "route": "joint", "material": "the beep clip cut's six frames with the six one-second audio chunks of the Chihuahua crop (4-10 s of a CC0 field recording)", "asks": "does the joint route report real non-speech audio next to pictures?"},
    {"id": "X3", "route": "audio", "material": "the Chihuahua crop alone", "asks": "control: the endpoint reads it as in M5-D D2"},
]


def budget() -> Dict[str, Any]:
    return {"ceilings": CEILINGS, "cases": CASES, "concurrency": 1, "automatic_retries": 0, "not_used": ["embedding", "Qwen", "reranker", "shared Qdrant", "product routes", "any download"],
            "material": "project-owned synthetic beep clip (bench.omni_av_fakes) + a 6 s crop of one Clotho CC0 recording (rights by research.experiments.omni_m5a_smoke.inspect_rights: per-file licence + both hash records); export and redistribution stay disabled",
            "stop_rule": "first ceiling violation or service error stops the run; the record is kept; nothing is re-run or adjusted"}


def execute(joint_transport: Any, audio_transport: Any, out_dir: Path, ledger: Ledger, clotho_dir: Optional[Path] = None) -> Dict[str, Any]:
    import numpy as np

    from bench import omni_av_fakes as F
    from src.lectures import avsync
    from src.omni.av_channel import AVMediaStore
    from src.omni.av_observer import PROMPT_AUDIO, AVJointAdapter, audio_energy
    from src.omni.observer import PROMPT_DESCRIBE

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clotho_dir = Path(clotho_dir) if clotho_dir else A.CLOTHO
    owned = out_dir / "owned_media"
    media = F.make_synthetic_corpus(owned)
    rights = S5.inspect_rights(owned, clotho_dir, [{"name": DOG}])                    # raises (and the run does not start) unless the licence and both hash records match
    cut = out_dir / "beep_cut.mp4"
    AVMediaStore._cut(Path(media["beep_red.mp4"]), cut, 3.0, 9.0, True)
    dog = avsync.decode_audio(clotho_dir / DOG)[int(DOG_CROP[0] * avsync.SR):int(DOG_CROP[1] * avsync.SR)]
    tone = avsync.decode_audio(cut)
    wavs = {"tone": out_dir / "tone.wav", "dog": out_dir / "dog.wav"}
    avsync.write_wav(wavs["tone"], tone)
    avsync.write_wav(wavs["dog"], dog)
    rec: Dict[str, Any] = {"schema": "omni.m5e_ab/v1", "ceilings": ledger.ceilings, "cases": [], "rights": rights, "stopped": None}
    import base64

    def audio_case(cid: str, wav: Path) -> Dict[str, Any]:
        raw = audio_transport(PROMPT_AUDIO.format(n=8), base64.b64encode(wav.read_bytes()).decode("ascii"))
        x = np.asarray(avsync.decode_audio(wav), dtype=np.float64)
        return {"id": cid, "route": "audio", "samples": int(len(x)), "rms": round(float(np.sqrt((x ** 2).mean())), 5), "peak": round(float(np.abs(x).max()), 5), "raw_text": raw}

    def joint_case(cid: str) -> Dict[str, Any]:
        clip = avsync.assemble_clip_segments(cut, [(0.0, 6.0)], out_dir / "clip_x2", "m5e:x2", question_tokens=20)
        for k, s in enumerate(clip.steps):                                            # the audio of every step is the real recording's second k; the frames stay the beep clip's
            avsync.write_wav(Path(s.audio_path), dog[k * avsync.SR:(k + 1) * avsync.SR])
        r = AVJointAdapter(joint_transport, real_endpoint=True).answer(clip, PROMPT_DESCRIBE.format(n=8))
        return {"id": cid, "route": "joint", "audio_energy": audio_energy(clip), "request": r.request, "raw_text": r.text, "latency_s": r.latency_s}

    try:
        rec["cases"].append(audio_case("X1", wavs["tone"]))
        rec["cases"].append(joint_case("X2"))
        rec["cases"].append(audio_case("X3", wavs["dog"]))
    except S5.CeilingExceeded as exc:
        rec["stopped"] = str(exc)
    rec["ledger"], rec["within_ceilings"] = dict(ledger.counts), all(ledger.counts.get(k, 0) <= v for k, v in ledger.ceilings.items())
    return rec


def rehearse(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    from bench import omni_av_fakes as F

    ledger = Ledger(CEILINGS)
    return execute(CountingTransport(F.PerceivingMiniCPMo(), ledger), CountingAudio(F.PerceivingAudioTransport(), ledger), Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="m5e_ab_")), ledger)


def run_real(authorized_by: str, out_dir: Path) -> Dict[str, Any]:
    from src.lectures.avsync import HttpTransport
    from src.minicpmo_client import MiniCPMOClient

    base = os.environ.get("MMR_MINICPMO_BASE_URL", "http://127.0.0.1:8004")
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?", base):
        raise SystemExit("refused: MMR_MINICPMO_BASE_URL is not a loopback endpoint")
    ledger = Ledger(CEILINGS)
    client = MiniCPMOClient(base_url=base, timeout=55.0)
    rec = execute(CountingTransport(HttpTransport(base, timeout=55.0), ledger), CountingAudio(lambda p, b: client.generate_audio(p, audio_base64=b, max_new_tokens=220)["text"], ledger), Path(out_dir), ledger)
    rec["authorized_by"] = authorized_by
    (Path(out_dir) / "m5e_ab.json").write_text(json.dumps(rec, indent=1, default=str))
    return rec


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    sub.add_parser("rehearse")
    g = sub.add_parser("run")
    g.add_argument("--authorized-by", required=True)
    g.add_argument("--confirm-ceilings", action="store_true")
    g.add_argument("--out", default=str(ROOT / "docs" / "sdd" / "omni" / "m5e" / "real"))
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        print(json.dumps(budget(), indent=1))
        return 0
    if a.cmd == "rehearse":
        rec = rehearse()
        print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
        return 0 if rec["within_ceilings"] and not rec["stopped"] else 1
    if not a.confirm_ceilings:
        print("refused: pass --confirm-ceilings to confirm the ceilings printed by `budget` are the authorised ones", file=sys.stderr)
        return 2
    rec = run_real(a.authorized_by, Path(a.out))
    print(json.dumps({"ledger": rec["ledger"], "within_ceilings": rec["within_ceilings"], "stopped": rec["stopped"]}, indent=1))
    return 0 if not rec["stopped"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
