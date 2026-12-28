"""M11 C: a minimal, objective feasibility assessment of signal-processing event counting for Clotho-AQA count questions.  CPU only, no model.

    python -m research.experiments.omni_m11_event_feasibility            # writes docs/sdd/omni/m11/event_feasibility.json

Step 1 - what CAN be measured objectively (decided from the QUESTION TEXT of all 30 count questions of the 600 Clotho-AQA DEV cases, before any audio is processed):
  discrete_repeated_event   the question asks how many times a discrete, impulsive or repeated sound occurs (honk, beep set, knock/strike/hit, click, drop, howl, hiss, 'repeat', 'start up', 'back and forth'):
                            the answer is a number of ACOUSTIC onsets, so a waveform onset/burst counter is a legitimate objective instrument (its ceiling still depends on the annotators' integer)
  entity_count              the question asks how many SOURCES (people, vehicles, engines, birds, animals, species, objects, jets): the number of sources is not a number of onsets; it needs source identification or
                            speaker diarization (semantic).  Energy peaks cannot measure it and are not tried.
  zero_or_none              the reference is zero/none: counting the absence of an event needs an event definition
Step 2 - a ONE-PASS probe on the discrete_repeated_event cases only, with parameters fixed here BEFORE the run (no tuning, no second pass): 16 kHz mono (the production decode), 25 ms frames / 10 ms hop RMS, log energy, 50 ms
smoothing; 'onsets' = local maxima of the positive log-energy flux that exceed median + 3 MAD of the flux, at least 150 ms apart; 'bursts' = maximal runs where the smoothed log energy exceeds median + 2 MAD for at least
50 ms, runs closer than 100 ms merged.  Graded against the benchmark integer: exact match and within one.  Comparators: the constant predictor (the most common reference integer among these cases) and V2a's MiniCPM-o (0 of 8 counts).
Interpretation limits: a handful of cases, the audio is development-exposed (some cases are in the sealed partition or V2a), so this says whether the idea is worth building, not how well it will work.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research.experiments import omni_m6_manifest as M
from research.experiments.omni_m9_grade import NUMBER_WORDS
from src.omni import question_obs as Q

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "sdd" / "omni" / "m11"
DISCRETE = re.compile(r"\bhow\s+many\s+times\b|\bhonk|\bbeeps?\b|\bsets?\s+of\b|\bclick|\bhit\b|\bstruck\b|\bknock|\bdropp|\bhowl|\bhiss|\brepeat|\bstart\s+up\b|\bback\s+and\s+forth\b|\bbark|\bring", re.I)
ENTITY = re.compile(r"\b(?:people|persons?|vehicles?|cars?|engines?|birds?|animals?|species|objects?|jets?|speakers?|voices?|dogs?)\b", re.I)
EXTRA = {"twice": 2, "thrice": 3, "none": 0, "nineteen": 19, "thirteen": 13}
FRAME, HOP = 0.025, 0.010
SMOOTH_S, SEP_S, BURST_MIN_S, BURST_MERGE_S = 0.050, 0.150, 0.050, 0.100
K_ONSET, K_BURST = 3.0, 2.0


def ref_int(label: str) -> int | None:
    t = label.strip().lower()
    return EXTRA.get(t, NUMBER_WORDS.get(t, int(t) if t.isdigit() else None))


def classify(q: str, ref: int | None) -> str:
    if ref == 0:
        return "zero_or_none"
    if DISCRETE.search(q) and not (ENTITY.search(q) and not re.search(r"\bhow\s+many\s+times\b", q, re.I)):
        return "discrete_repeated_event"
    return "entity_count"


def envelope(x: np.ndarray, sr: int = 16000) -> np.ndarray:
    n, h = int(FRAME * sr), int(HOP * sr)
    if len(x) < n:
        return np.zeros(1)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::h]
    e = np.log(np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1)) + 1e-6)
    k = max(1, int(SMOOTH_S / HOP))
    return np.convolve(e, np.ones(k) / k, mode="same")


def mad(v: np.ndarray) -> float:
    return float(np.median(np.abs(v - np.median(v))) * 1.4826) or 1e-6


def count_onsets(env: np.ndarray) -> int:
    flux = np.maximum(np.diff(env), 0.0)
    thr = float(np.median(flux)) + K_ONSET * mad(flux)
    peaks, last = [], -10 ** 9
    sep = int(SEP_S / HOP)
    for i in range(1, len(flux) - 1):
        if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and i - last >= sep:
            peaks.append(i)
            last = i
    return len(peaks)


def count_bursts(env: np.ndarray) -> int:
    thr = float(np.median(env)) + K_BURST * mad(env)
    above = env > thr
    runs, i = [], 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            runs.append([i, j])
            i = j
        else:
            i += 1
    merged: List[List[int]] = []
    for r in runs:
        if merged and (r[0] - merged[-1][1]) * HOP < BURST_MERGE_S:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return sum(1 for a, b in merged if (b - a) * HOP >= BURST_MIN_S)


def build() -> Dict[str, Any]:
    from src.lectures import avsync

    dev = [c for c in M.load_dev() if c["dataset_name"] == "Clotho"]
    cnt = [c for c in dev if Q.request_type(c["query_or_question"]) == "count"]
    R = M.clotho_rights()
    rows = []
    for c in cnt:
        ref = ref_int(str(c["ground_truth"][0]) if isinstance(c["ground_truth"], list) else str(c["ground_truth"]).strip("[]'\" "))
        rows.append({"case": c["case_id"], "question": c["query_or_question"], "reference": ref, "class": classify(c["query_or_question"], ref), "file": c["original_source_id"]})
    tax = {k: sum(1 for r in rows if r["class"] == k) for k in ("discrete_repeated_event", "entity_count", "zero_or_none")}
    probe = []
    for r in [r for r in rows if r["class"] == "discrete_repeated_event" and r["reference"] is not None]:
        c = next(x for x in cnt if x["case_id"] == r["case"])
        ok, _ = M.clotho_ok(c["original_source_id"], c["source_asset_path"], R)
        if not ok:
            probe.append({**r, "skipped": "rights/hash not established"})
            continue
        env = envelope(np.asarray(avsync.decode_audio(Path(c["source_asset_path"])), np.float32))
        on, bu = count_onsets(env), count_bursts(env)
        probe.append({**r, "onsets": on, "bursts": bu, "onset_exact": on == r["reference"], "burst_exact": bu == r["reference"], "onset_within1": abs(on - r["reference"]) <= 1, "burst_within1": abs(bu - r["reference"]) <= 1,
                      "duration_s": round(len(env) * HOP, 1)})
    done = [p for p in probe if "skipped" not in p]
    mode = max(set(p["reference"] for p in done), key=[p["reference"] for p in done].count) if done else None
    summ = {"cases": len(done), "onset_exact": sum(p["onset_exact"] for p in done), "onset_within1": sum(p["onset_within1"] for p in done), "burst_exact": sum(p["burst_exact"] for p in done), "burst_within1": sum(p["burst_within1"] for p in done),
            "constant_predictor": {"value": mode, "exact": sum(1 for p in done if p["reference"] == mode), "within1": sum(1 for p in done if abs(p["reference"] - mode) <= 1)},
            "mean_abs_error_onsets": round(float(np.mean([abs(p["onsets"] - p["reference"]) for p in done])), 2) if done else None, "mean_abs_error_bursts": round(float(np.mean([abs(p["bursts"] - p["reference"]) for p in done])), 2) if done else None,
            "minicpmo_v2a": "0 of 8 correct counts (6 abstained, 2 ungraded)"}
    return {"schema": "omni.m11_event_feasibility/v1", "question_taxonomy": tax, "n_count_questions": len(rows), "of_dev_clotho_aqa": len(dev), "share_discrete": round(tax["discrete_repeated_event"] / len(dev), 4), "classification": [{k: r[k] for k in ("question", "reference", "class")} for r in rows],
            "parameters_fixed_before_the_run": {"frame_s": FRAME, "hop_s": HOP, "smooth_s": SMOOTH_S, "onset_sep_s": SEP_S, "k_onset_mad": K_ONSET, "k_burst_mad": K_BURST, "burst_min_s": BURST_MIN_S, "burst_merge_s": BURST_MERGE_S}, "probe": probe, "summary": summ}


if __name__ == "__main__":
    r = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "event_feasibility.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in ("question_taxonomy", "n_count_questions", "share_discrete", "summary")}, indent=1))
    for p in r["probe"]:
        print(p["reference"], p.get("onsets"), p.get("bursts"), p["question"][:70])
