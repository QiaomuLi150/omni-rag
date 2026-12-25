"""Paired comparison of two arms on the same questions: exact McNemar, bootstrap interval, sensitivity.

Inputs are per-question booleans (an arm's repeats are pooled by majority first).  Questions
that share a gold page are correlated, so the bootstrap resamples clusters, not questions.
The DEV questions come from very few reports (the holdout is one company), so an interval
describes these reports only; it does not cover other reports.

    wins   = questions arm B got right and arm A did not
    losses = questions arm A got right and arm B did not
"""

from __future__ import annotations

import random
from math import comb
from typing import Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple


def mcnemar_exact(wins: int, losses: int) -> float:
    """Two-sided exact p-value of wins vs losses (binomial, p = 0.5)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def min_wins(discordant: int, alpha: float = 0.05) -> Optional[int]:
    """Fewest wins (rest are losses) among ``discordant`` pairs that reach p < alpha; None if never."""
    for w in range(discordant // 2 + 1, discordant + 1):
        if mcnemar_exact(w, discordant - w) < alpha:
            return w
    return None


def sensitivity(n_questions: int, discordant: Sequence[int], alpha: float = 0.05) -> List[Dict[str, float]]:
    """For each number of discordant pairs: the smallest net gain (questions and points) with p < alpha."""
    rows = []
    for d in discordant:
        w = min_wins(d, alpha)
        if w is None:
            continue
        net = w - (d - w)
        rows.append({"discordant": d, "wins": w, "losses": d - w, "net": net, "points": round(100 * net / n_questions, 1)})
    return rows


def holm(pvalues: Mapping[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    """Holm-Bonferroni over a named family of tests: adjusted p and the decision."""
    order = sorted(pvalues, key=pvalues.get)
    m, running, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        out[name] = {"p": pvalues[name], "p_adjusted": running, "reject": running < alpha}
    return out


def pool_repeats(repeats: Mapping[Hashable, Sequence[bool]]) -> Dict[Hashable, bool]:
    """Majority of an arm's repeats per question (ties count as not correct)."""
    return {q: sum(map(bool, v)) * 2 > len(v) for q, v in repeats.items()}


def paired_diff(
    a: Mapping[Hashable, bool],
    b: Mapping[Hashable, bool],
    clusters: Optional[Mapping[Hashable, Hashable]] = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """B minus A on the questions both arms answered: counts, exact p, and a cluster-bootstrap 95% interval."""
    ids = sorted(set(a) & set(b), key=str)
    if not ids:
        raise ValueError("no common questions")
    wins = sum(b[q] and not a[q] for q in ids)
    losses = sum(a[q] and not b[q] for q in ids)
    diff = (sum(map(bool, (b[q] for q in ids))) - sum(map(bool, (a[q] for q in ids)))) / len(ids)
    groups: Dict[Hashable, List[Hashable]] = {}
    for q in ids:
        groups.setdefault(clusters[q] if clusters else q, []).append(q)
    keys = list(groups)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        picked = [groups[rng.choice(keys)] for _ in keys]
        n = sum(len(g) for g in picked)
        boots.append(sum(b[q] - a[q] for g in picked for q in g) / n)
    boots.sort()
    return {
        "n": len(ids), "clusters": len(keys), "acc_a": sum(map(bool, (a[q] for q in ids))) / len(ids),
        "acc_b": sum(map(bool, (b[q] for q in ids))) / len(ids), "diff": diff, "wins": wins, "losses": losses,
        "p_exact": mcnemar_exact(wins, losses),
        "ci95_lo": boots[int(0.025 * n_boot)], "ci95_hi": boots[min(n_boot - 1, int(0.975 * n_boot))],
    }
