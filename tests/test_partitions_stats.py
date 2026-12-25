"""Dataset partitions and the paired statistics behind the reader-diagnosis gates."""

import json
from pathlib import Path

import pytest

from bench import paired_stats as ps
from bench import partitions

SPLIT = {f"q{i}": ("tune" if i < 6 else "holdout") for i in range(10)}


def test_roles_are_disjoint_and_cover_everything():
    p = partitions.partition(SPLIT, dx=["q1", "q7"], seen=["q2", "q8", "q1"])
    roles = p["roles"]
    flat = [c for v in roles.values() for c in v]
    assert sorted(flat) == sorted(SPLIT) and len(flat) == len(set(flat))
    assert roles["dx"] == ["q1", "q7"]
    assert roles["seen"] == ["q2", "q8"]                  # q1 is dx, so it is not counted twice
    assert roles["rules"] == ["q0", "q3", "q4", "q5"] and roles["clean"] == ["q6", "q9"]


def test_clean_is_never_tune_and_rules_is_never_holdout():
    p = partitions.partition(SPLIT, dx=["q0"], seen=[])
    assert all(SPLIT[c] == "holdout" for c in p["roles"]["clean"])
    assert all(SPLIT[c] == "tune" for c in p["roles"]["rules"])


def test_evaluation_overlap_is_reported():
    p = partitions.partition(SPLIT, dx=["q1", "q7"], seen=[])
    assert p["counts"]["evaluation"] == 5 and p["intersections"]["holdout & dx"] == 1 and p["intersections"]["tune & holdout"] == 0


def test_unknown_ids_are_rejected():
    with pytest.raises(ValueError):
        partitions.partition(SPLIT, dx=["nope"], seen=[])


def test_committed_partitions_match_the_arithmetic():
    data = json.loads((Path(partitions.OUT)).read_text())
    c, i = data["counts"], data["intersections"]
    assert (c["tune"], c["holdout"], c["dx"]) == (124, 70, 62)
    assert c["evaluation"] == c["dx"] + c["holdout"] - i["holdout & dx"] == 108   # 62 + 70 - 24 overlap
    assert sum(data["role_counts"].values()) == 194
    assert data["role_by_split"]["clean"]["tune"] == 0


def test_mcnemar_known_values():
    assert ps.mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert ps.mcnemar_exact(8, 1) == pytest.approx(0.0390625)
    assert ps.mcnemar_exact(5, 5) == 1.0 and ps.mcnemar_exact(0, 0) == 1.0
    assert ps.mcnemar_exact(0, 6) == ps.mcnemar_exact(6, 0)


def test_min_wins_matches_the_published_table():
    assert ps.min_wins(6) == 6 and ps.min_wins(8) == 8 and ps.min_wins(12) == 10 and ps.min_wins(16) == 13
    row = ps.sensitivity(24, [6])[0]
    assert (row["wins"], row["losses"], row["net"], row["points"]) == (6, 0, 6, 25.0)
    assert ps.sensitivity(24, [4]) == []   # four discordant pairs can never reach p < 0.05


def test_holm_adjustment():
    out = ps.holm({"a": 0.01, "b": 0.02, "c": 0.04})
    assert out["a"]["p_adjusted"] == pytest.approx(0.03) and out["a"]["reject"]
    assert out["c"]["p_adjusted"] == pytest.approx(0.04)
    assert not ps.holm({"a": 0.03, "b": 0.04})["a"]["reject"]


def test_pool_repeats_majority():
    assert ps.pool_repeats({"q": [True, True, False], "r": [True, False], "s": [False]}) == {"q": True, "r": False, "s": False}


def test_paired_diff_counts_and_interval():
    a = {f"q{i}": i < 10 for i in range(40)}
    b = {f"q{i}": i < 10 or 10 <= i < 20 for i in range(40)}  # +10 wins, no losses
    r = ps.paired_diff(a, b, n_boot=2000)
    assert (r["wins"], r["losses"], r["n"]) == (10, 0, 40) and r["diff"] == pytest.approx(0.25)
    assert r["p_exact"] < 0.01 and r["ci95_lo"] > 0 and r["ci95_hi"] <= 0.5


def test_clustered_bootstrap_is_wider_than_independent():
    a = {f"q{i}": False for i in range(40)}
    b = {f"q{i}": i % 4 == 0 for i in range(40)}
    clusters = {f"q{i}": i // 4 for i in range(40)}      # every cluster holds one win and three ties
    w_indep = ps.paired_diff(a, b, n_boot=3000)
    w_clust = ps.paired_diff(a, b, clusters={q: q for q in a}, n_boot=3000)
    assert w_indep["ci95_hi"] - w_indep["ci95_lo"] == pytest.approx(w_clust["ci95_hi"] - w_clust["ci95_lo"], abs=0.02)
    # when wins are concentrated in a few clusters the interval widens
    b2 = {f"q{i}": i < 10 for i in range(40)}
    clustered = {f"q{i}": i // 10 for i in range(40)}
    narrow = ps.paired_diff(a, b2, n_boot=3000)
    wide = ps.paired_diff(a, b2, clusters=clustered, n_boot=3000)
    assert wide["ci95_hi"] - wide["ci95_lo"] > narrow["ci95_hi"] - narrow["ci95_lo"]
    assert wide["clusters"] == 4


def test_no_common_questions_is_an_error():
    with pytest.raises(ValueError):
        ps.paired_diff({"a": True}, {"b": True})
