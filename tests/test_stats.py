import numpy as np
import pytest

from bright_al.stats import (UnitCounts, bootstrap_weights, h1, h3, recall, super_block, unit_counts)


def test_unit_counts_keep_only_units_with_the_class():
    units = np.array(["b1", "b1", "b2", "b3", "b3", "b4"])
    truth = np.array([3, 1, 3, 3, 3, 1])                      # b4 has no destroyed building
    preds = {"random": np.array([[3, 3, 1, 3, 1, 3], [1, 1, 3, 3, 3, 3]])}
    c = unit_counts(units, truth, preds)
    assert c.units == ("b1", "b2", "b3")
    assert list(c.total) == [1, 1, 2]
    np.testing.assert_array_equal(c.hits["random"], [[1, 0, 1], [0, 1, 2]])
    assert list(recall(c.hits["random"], c.total)) == [0.5, 0.75]
    with pytest.raises(ValueError):
        unit_counts(units, truth, {"x": np.zeros((1, 5))})


def test_bootstrap_weights_resample_units_with_replacement():
    w = bootstrap_weights(23, 1000, seed=0)
    assert w.shape == (1000, 23) and (w.sum(axis=1) == 23).all()
    np.testing.assert_array_equal(w, bootstrap_weights(23, 1000, seed=0))
    assert abs(w.mean() - 1) < 0.02


def counts(arm_hits, base_hits, total):
    return UnitCounts(tuple(f"u{i}" for i in range(len(total))), np.array(total),
                      {"arm": np.array(arm_hits, dtype=float), "random": np.array(base_hits, dtype=float)})


def test_identical_units_give_a_degenerate_interval():
    c = counts([[6, 6]] * 3, [[4, 4]] * 3, [10, 10])
    r = h1(c, "arm")
    assert (r.delta, r.lower, r.upper, r.level) == pytest.approx((0.2, 0.2, 0.2, 0.975))
    assert r.supported


def test_one_negative_seed_blocks_support_even_with_a_positive_interval():
    c = counts([[6, 6], [6, 6], [3, 3]], [[4, 4]] * 3, [10, 10])   # per-seed deltas +0.2, +0.2, -0.1
    r = h1(c, "arm")
    assert r.lower == pytest.approx(0.1) and r.per_seed == pytest.approx((0.2, 0.2, -0.1))
    assert not r.supported


def test_bootstrap_distribution_matches_enumeration():
    # unit A: the arm finds its destroyed building and random does not; unit B: neither does.
    c = counts([[1, 0]], [[0, 0]], [1, 1])
    w = bootstrap_weights(2, 10_000, seed=0)
    freq = {k: np.mean((w[:, 0] == k)) for k in (0, 1, 2)}           # copies of A: 1/4, 1/2, 1/4
    assert freq[2] == pytest.approx(0.25, abs=0.02) and freq[1] == pytest.approx(0.5, abs=0.02)
    r = h1(c, "arm", weights=w)
    assert r.delta == 0.5 and (r.lower, r.upper) == (0.0, 1.0) and not r.supported


def test_bonferroni_level_changes_the_lower_bound():
    # 400 hand-made resamples: 8 with delta 0, 384 with 0.5, 8 with 1. 1.25th percentile -> 0; 2.5th -> 0.5.
    w = np.array([[0, 2]] * 8 + [[1, 1]] * 384 + [[2, 0]] * 8)
    c = counts([[1, 0]], [[0, 0]], [1, 1])
    assert h1(c, "arm", weights=w).lower == 0.0
    c3 = UnitCounts(c.units, c.total, {"K3": c.hits["arm"], "K2": c.hits["random"]})
    assert h3(c3, weights=w).lower == 0.5


def test_h3_non_inferiority_margin():
    ok = UnitCounts(("u0", "u1"), np.array([100, 100]),
                    {"K3": np.array([[48, 50], [49, 49]], float), "K2": np.array([[50, 50], [50, 50]], float)})
    r = h3(ok)                                                       # per-seed deltas -0.01, -0.01
    assert r.level == 0.95 and r.lower > -0.03 and r.supported
    bad = UnitCounts(ok.units, ok.total, {"K3": np.array([[44, 48], [50, 50]], float), "K2": ok.hits["K2"]})
    assert not h3(bad).supported                                     # one seed at -0.04


def test_super_block():
    assert super_block("antakya_0103") == "antakya_0001"
    assert super_block("kahramanmaras_0504") == "kahramanmaras_0202"
    with pytest.raises(ValueError):
        super_block("antakya_13")
