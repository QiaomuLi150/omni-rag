"""Anchor alignment: which typed-notes section (or slide) is the lecturer talking about in each transcript window.

A monotone-with-revisit Viterbi over states "anchor i" and "off-anchor after anchor i" (the lecturer talks about something that is not
in the anchors, e.g. an aside or a student question).  The off-anchor state remembers the position it left, so going back to an earlier
anchor through it costs the same as a direct revisit; a revisit is never cheaper by way of an aside.

* emissions: TF-IDF cosine between the window and the anchor text (optional smoothing over neighbours, off by default), so no model and no vectors are needed;
  dense similarity can be passed in through ``similarity`` once vectors exist;
* transitions: stay 0, advance one anchor a small cost, skip forward a cost that grows with the gap (skipping is allowed: a lecture
  need not cover every section), go back (a **revisit**) a larger cost, leave/enter off-anchor a cost;
* output: per window the anchor (or None) and a confidence (the forward-backward posterior of that label), per anchor its
  ``covered_spans`` (several for a revisit), and summary numbers: coverage, share of off-anchor windows, revisits, skipped anchors.

Costs are energies (the likelihood weight is ``scale``); they are defaults to be set on annotated dev lectures.  Windows are
assumed ordered by time.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schema import Unit

ALIGNER_VERSION = "align/1"
_STOP = frozenset("a an the and or but if then of to in on at by for with as is are was were be been it its this that these those we you i he she they "
                  "so do does did not no yes can will would should could have has had from into than there here what which who how when where why "
                  "let say just like going gonna kind okay ok right um uh yeah now also very much more".split())


def tokens(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z][a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        for suf in ("ing", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


@dataclass
class AlignConfig:
    scale: float = 6.0            # energy per unit of similarity
    none_sim: float = 0.06        # similarity at which "off-anchor" is as good as an anchor
    c_advance: float = 0.15
    c_skip: float = 0.12          # per anchor skipped, capped by skip_cap
    skip_cap: float = 1.2
    c_revisit: float = 1.2
    c_leave: float = 0.35         # anchor -> off-anchor
    c_resume: float = 0.15        # off-anchor -> the same anchor again
    c_off_stay: float = 0.03
    smooth: Tuple[float, float, float] = (0.0, 1.0, 0.0)   # emission smoothing off by default: the transition costs already carry continuity
    temperature: float = 0.3      # posterior sharpness (forward-backward). Chosen to spread the confidences on the three real lectures (labels do not depend on it); uncalibrated until annotated
    low_confidence: float = 0.6


@dataclass
class Alignment:
    labels: List[Optional[int]]                     # per window: anchor index or None
    confidence: List[float]
    spans: Dict[int, List[Tuple[float, float]]]     # anchor index -> covered spans
    similarity: np.ndarray                          # (windows, anchors)
    summary: Dict[str, Any] = field(default_factory=dict)


def tfidf_similarity(window_texts: Sequence[str], anchor_texts: Sequence[str]) -> np.ndarray:
    docs = [Counter(tokens(t)) for t in list(window_texts) + list(anchor_texts)]
    df: Counter = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    vocab = {w: i for i, w in enumerate(sorted(df))}
    idf = np.array([math.log(1.0 + n / df[w]) for w in sorted(df)], dtype=np.float64)
    mat = np.zeros((n, len(vocab)), dtype=np.float64)
    for r, d in enumerate(docs):
        for w, c in d.items():
            mat[r, vocab[w]] = (1.0 + math.log(c)) * idf[vocab[w]]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.where(norms == 0, 1.0, norms)
    return mat[: len(window_texts)] @ mat[len(window_texts):].T


def _smooth(sim: np.ndarray, kernel: Sequence[float]) -> np.ndarray:
    if sim.shape[0] < 2:
        return sim
    k0, k1, k2 = kernel
    padded = np.vstack([sim[:1], sim, sim[-1:]])
    return k0 * padded[:-2] + k1 * padded[1:-1] + k2 * padded[2:]


def _transition_matrix(n_anchor: int, cfg: AlignConfig) -> Tuple[np.ndarray, np.ndarray]:
    """(T, initial) energies over states 0..A-1 anchors, A..2A-1 off-anchor after anchor i, 2A off-anchor before any anchor."""
    A = n_anchor
    N = 2 * A + 1
    inf = float("inf")
    T = np.full((N, N), inf)

    def to_anchor(pos: int, j: int) -> float:
        if j == pos + 1:
            return cfg.c_advance
        if j > pos + 1:
            return cfg.c_advance + min(cfg.skip_cap, cfg.c_skip * (j - pos - 1))
        return cfg.c_revisit

    for i in range(A):
        for j in range(A):
            T[i, j] = 0.0 if i == j else to_anchor(i, j)
            T[A + i, j] = cfg.c_resume if i == j else to_anchor(i, j)
        T[i, A + i] = cfg.c_leave
        T[A + i, A + i] = cfg.c_off_stay
    for j in range(A):
        T[2 * A, j] = to_anchor(-1, j)
    T[2 * A, 2 * A] = cfg.c_off_stay
    init = np.full(N, inf)
    init[2 * A] = 0.0
    for j in range(A):
        init[j] = to_anchor(-1, j)
    return T, init


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def align(window_texts: Sequence[str], window_spans: Sequence[Tuple[float, float]], anchor_texts: Sequence[str], cfg: AlignConfig = AlignConfig(),
          similarity: Optional[np.ndarray] = None) -> Alignment:
    W, A = len(window_texts), len(anchor_texts)
    if W == 0 or A == 0:
        return Alignment([None] * W, [0.0] * W, {}, np.zeros((W, A)), {"windows": W, "anchors": A})
    sim = similarity if similarity is not None else tfidf_similarity(window_texts, anchor_texts)
    sim = _smooth(np.asarray(sim, dtype=np.float64), cfg.smooth)
    N = 2 * A + 1
    energy = np.empty((W, N))
    energy[:, :A] = -cfg.scale * sim
    energy[:, A:] = -cfg.scale * cfg.none_sim
    T, init = _transition_matrix(A, cfg)

    cost = np.empty((W, N))
    back = np.zeros((W, N), dtype=np.int64)
    cost[0] = init + energy[0]
    for w in range(1, W):
        cand = cost[w - 1][:, None] + T
        back[w] = np.argmin(cand, axis=0)
        cost[w] = cand[back[w], np.arange(N)] + energy[w]
    path = [int(np.argmin(cost[-1]))]
    for w in range(W - 1, 0, -1):
        path.append(int(back[w, path[-1]]))
    path.reverse()

    inv_t = 1.0 / max(cfg.temperature, 1e-6)
    logT = -T * inv_t
    logE = -energy * inv_t
    fwd = np.empty((W, N))
    bwd = np.zeros((W, N))
    fwd[0] = -init * inv_t + logE[0]
    for w in range(1, W):
        fwd[w] = _logsumexp(fwd[w - 1][:, None] + logT, axis=0) + logE[w]
    for w in range(W - 2, -1, -1):
        bwd[w] = _logsumexp(logT + (logE[w + 1] + bwd[w + 1])[None, :], axis=1)
    post = fwd + bwd
    post = np.exp(post - _logsumexp(post, axis=1)[:, None])

    labels: List[Optional[int]] = []
    confidence: List[float] = []
    for w, s in enumerate(path):
        if s < A:
            labels.append(s)
            confidence.append(float(post[w, s]))
        else:
            labels.append(None)
            confidence.append(float(post[w, A:].sum()))
    spans: Dict[int, List[Tuple[float, float]]] = {}
    run_start = 0
    for w in range(1, W + 1):
        if w == W or labels[w] != labels[run_start]:
            if labels[run_start] is not None:
                spans.setdefault(labels[run_start], []).append((float(window_spans[run_start][0]), float(window_spans[w - 1][1])))
            run_start = w
    seq = [l for l in labels if l is not None]
    revisits = sum(1 for a, b in zip(seq, seq[1:]) if b < a)
    total = max(1e-9, float(window_spans[-1][1]) - float(window_spans[0][0]))
    covered = sum(b - a for sp in spans.values() for a, b in sp)
    summary = {"aligner": ALIGNER_VERSION, "windows": W, "anchors": A, "none_share": round(labels.count(None) / W, 4), "revisits": revisits,
               "anchors_never_covered": [i for i in range(A) if i not in spans], "time_coverage": round(min(1.0, covered / total), 4),
               "mean_confidence": round(float(np.mean(confidence)), 4), "low_confidence_share": round(sum(c < cfg.low_confidence for c in confidence) / W, 4),
               "order_violations_large": sum(1 for a, b in zip(seq, seq[1:]) if a - b >= 3)}
    return Alignment(labels, confidence, spans, sim, summary)


def apply_alignment(windows: Sequence[Unit], anchors: Sequence[Unit], result: Alignment, low_confidence: float = 0.6) -> None:
    """Write the result onto the units: ``covered_spans`` of each anchor and the ``notes_section`` link (with confidence) of each window."""
    for i, anchor in enumerate(anchors):
        anchor.covered_spans = list(result.spans.get(i, []))
        anchor.provenance["aligner_version"] = ALIGNER_VERSION
    for w, label in zip(windows, result.labels):
        w.links.pop("notes_section", None)
    for w, label, conf in zip(windows, result.labels, result.confidence):
        if label is None:
            continue
        a = anchors[label]
        w.links["notes_section"] = [a.item_id]
        w.link_confidence[a.item_id] = round(conf, 4)
        w.provenance["notes_link_low_confidence"] = conf < low_confidence
