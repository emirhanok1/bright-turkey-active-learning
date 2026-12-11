import numpy as np
import pytest

from bright_al.stats import (Comparison, UnitCounts, auc, average_precision, bootstrap_weights, f1_comparison, f1_scores,
                             h1, h1_recall, h3, stratified_verdict,
                             pooled_confusion, precision, precision_check, recall, super_block, unit_confusion,
                             unit_counts)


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
    r = h1_recall(c, "arm")
    assert (r.delta, r.lower, r.upper, r.level) == pytest.approx((0.2, 0.2, 0.2, 0.975))
    assert r.supported


def test_one_negative_seed_blocks_support_even_with_a_positive_interval():
    c = counts([[6, 6], [6, 6], [3, 3]], [[4, 4]] * 3, [10, 10])   # per-seed deltas +0.2, +0.2, -0.1
    r = h1_recall(c, "arm")
    assert r.lower == pytest.approx(0.1) and r.per_seed == pytest.approx((0.2, 0.2, -0.1))
    assert not r.supported


def test_bootstrap_distribution_matches_enumeration():
    # unit A: the arm finds its destroyed building and random does not; unit B: neither does.
    c = counts([[1, 0]], [[0, 0]], [1, 1])
    w = bootstrap_weights(2, 10_000, seed=0)
    freq = {k: np.mean((w[:, 0] == k)) for k in (0, 1, 2)}           # copies of A: 1/4, 1/2, 1/4
    assert freq[2] == pytest.approx(0.25, abs=0.02) and freq[1] == pytest.approx(0.5, abs=0.02)
    r = h1_recall(c, "arm", weights=w)
    assert r.delta == 0.5 and (r.lower, r.upper) == (0.0, 1.0) and not r.supported


def test_bonferroni_level_changes_the_lower_bound():
    # 400 hand-made resamples: 8 with delta 0, 384 with 0.5, 8 with 1. 1.25th percentile -> 0; 2.5th -> 0.5.
    w = np.array([[0, 2]] * 8 + [[1, 1]] * 384 + [[2, 0]] * 8)
    c = counts([[1, 0]], [[0, 0]], [1, 1])
    assert h1_recall(c, "arm", weights=w).lower == 0.0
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


def test_unit_confusion_and_f1_match_a_hand_count():
    units = np.array(["a", "a", "b", "b", "b"])
    truth = np.array([3, 1, 3, 2, 1])
    preds = np.array([[3, 1, 1, 2, 3],
                      [3, 3, 3, 1, 1]])
    names, conf = unit_confusion(units, truth, preds)
    assert names == ("a", "b") and conf.shape == (2, 2, 3, 3) and conf.sum() == 10
    assert conf[0, 1, 2, 0] == 1 and conf[0, 1, 0, 2] == 1          # seed 0, unit b: destroyed -> intact, intact -> destroyed
    pooled = pooled_confusion(conf)
    f1_d, macro = f1_scores(pooled)
    # seed 0: destroyed tp 1, fp 1, fn 1 -> 0.5; intact tp 1, fp 1, fn 1 -> 0.5; damaged tp 1 -> 1.0
    assert f1_d[0] == pytest.approx(0.5) and macro[0] == pytest.approx(2 / 3)
    # seed 1: destroyed tp 2, fp 1, fn 0 -> 0.8; intact tp 1, fp 1, fn 1 -> 0.5; damaged tp 0, fn 1 -> 0
    assert f1_d[1] == pytest.approx(0.8) and macro[1] == pytest.approx((0.8 + 0.5 + 0) / 3)
    with pytest.raises(ValueError):
        unit_confusion(units[:4], truth, preds)


def test_f1_agrees_with_scikit_learn_and_unit_weights_of_one_give_the_full_sample():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    units, truth = rng.integers(0, 6, 300).astype(str), rng.integers(1, 4, 300)
    preds = rng.integers(1, 4, (3, 300))
    names, conf = unit_confusion(units, truth, preds)
    f1_d, macro = f1_scores(pooled_confusion(conf))
    for s in range(3):
        assert macro[s] == pytest.approx(metrics.f1_score(truth, preds[s], labels=[1, 2, 3], average="macro"))
        assert f1_d[s] == pytest.approx(metrics.f1_score(truth, preds[s], labels=[3], average="macro"))
    ones = np.ones((2, len(names)))
    np.testing.assert_allclose(pooled_confusion(conf, ones)[0], pooled_confusion(conf))


def test_auc_and_average_precision_by_hand_and_against_scikit_learn():
    assert auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auc([0.5, 0.5], [1, 0]) == 0.5                          # a tie counts half
    assert np.isnan(auc([0.1, 0.2], [0, 0]))
    # ranked: + (P 1/1), - , + (P 2/3): AP = 0.5 * 1 + 0.5 * 2/3
    assert average_precision([0.9, 0.5, 0.4], [1, 0, 1]) == pytest.approx(0.5 + 1 / 3)
    assert np.isnan(average_precision([0.3], [0]))
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(2)
    y = rng.random(2000) < 0.02
    s = np.round(rng.random(2000) + 0.3 * y, 2)                     # rounding creates ties
    assert auc(s, y) == pytest.approx(metrics.roc_auc_score(y, s))
    assert average_precision(s, y) == pytest.approx(metrics.average_precision_score(y, s))


def test_precision_is_pooled_per_seed_and_nan_without_calls():
    truth = np.array([3, 3, 1, 1, 2])
    preds = np.array([[3, 1, 3, 1, 1],      # 1 of 2 destroyed calls correct
                      [3, 3, 1, 1, 3],      # 2 of 3
                      [1, 1, 1, 1, 1]])     # no destroyed call
    p = precision(truth, preds)
    assert p[:2] == pytest.approx([0.5, 2 / 3]) and np.isnan(p[2])
    with pytest.raises(ValueError):
        precision(truth, np.ones((1, 4), int))


def seed(truth, n_correct, n_wrong):
    """One seed's labels: the first n_correct destroyed buildings and the first n_wrong intact ones called destroyed."""
    p = np.ones(truth.size, int)
    p[np.flatnonzero(truth == 3)[:n_correct]] = 3
    p[np.flatnonzero(truth == 1)[:n_wrong]] = 3
    return p


def test_precision_condition_boundary_is_three_points():
    truth = np.array([3] * 1000 + [1] * 1000)
    base = np.stack([seed(truth, 450, 550)] * 2)                              # 0.45
    exactly = precision_check(truth, np.stack([seed(truth, 420, 580)] * 2), base)
    assert exactly.gap == pytest.approx(-0.03) and exactly.passed           # exactly 3 points lower passes
    assert not precision_check(truth, np.stack([seed(truth, 419, 581)] * 2), base).passed
    assert precision_check(truth, np.stack([seed(truth, 500, 500)] * 2), base).passed


def test_precision_condition_averages_seeds_not_pooled_counts():
    truth = np.array([3] * 20 + [1] * 20)
    arm = np.stack([seed(truth, 1, 0), seed(truth, 1, 9)])                  # 1.0 and 0.1: mean 0.55, pooled 2/11
    base = np.stack([seed(truth, 11, 9)] * 2)                                # 0.55
    r = precision_check(truth, arm, base)
    assert r.arm == pytest.approx((1.0, 0.1)) and r.gap == pytest.approx(0.0) and r.passed


def test_precision_condition_fails_when_a_seed_makes_no_destroyed_call():
    truth = np.array([3] * 20 + [1] * 20)
    r = precision_check(truth, np.stack([seed(truth, 5, 0), seed(truth, 0, 0)]), np.stack([seed(truth, 5, 5)] * 2))
    assert np.isnan(r.gap) and not r.passed
    with pytest.raises(ValueError):
        precision_check(truth, np.stack([seed(truth, 5, 0)] * 2), np.stack([seed(truth, 5, 0)] * 3))


def test_h1_needs_all_three_conditions():
    # two units, each with 10 destroyed and 10 intact buildings
    units = np.repeat(["u0", "u0", "u1", "u1"], 10)
    truth = np.tile(np.repeat([3, 1], 10), 2)

    def arm(found, false_alarms):
        p = np.ones(40, int)
        for start in (0, 20):
            p[start:start + found] = 3
            p[start + 10:start + 10 + false_alarms] = 3
        return np.stack([p, p])

    preds = {"random": arm(4, 0), "good": arm(6, 0), "noisy": arm(6, 5), "worse": arm(3, 0)}
    good, noisy, worse = (h1(units, truth, preds, a) for a in ("good", "noisy", "worse"))
    assert good.recall.supported and good.precision.passed and good.supported
    assert noisy.recall.supported and not noisy.precision.passed and not noisy.supported   # recall bought by alarms
    assert noisy.precision.gap == pytest.approx(12 / 22 - 1)
    assert not worse.recall.supported and worse.precision.passed and not worse.supported


def test_f1_comparison_matches_scikit_learn_per_seed_and_is_zero_for_identical_arms():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(3)
    units, truth = rng.integers(0, 8, 400).astype(str), rng.integers(1, 4, 400)
    a, b = rng.integers(1, 4, (3, 400)), rng.integers(1, 4, (3, 400))
    c = f1_comparison(units, truth, a, b, weights=bootstrap_weights(8, 2000))
    f1 = lambda p: metrics.f1_score(truth, p, labels=[3], average="macro")
    assert c.per_seed == pytest.approx([f1(a[s]) - f1(b[s]) for s in range(3)])
    assert c.delta == pytest.approx(np.mean(c.per_seed)) and c.level == 0.975 and c.lower <= c.upper
    same = f1_comparison(units, truth, a, a, weights=bootstrap_weights(8, 2000))
    assert (same.delta, same.lower, same.upper, same.supported) == (0.0, 0.0, 0.0, False)
    better = a.copy()
    better[:, truth == 3] = 3                                            # every destroyed found, nothing else changed
    assert f1_comparison(units, truth, better, a, weights=bootstrap_weights(8, 2000)).supported
    with pytest.raises(ValueError):
        f1_comparison(units, truth, a, b[:2])


def test_stratified_verdict_is_tried_in_the_protocol_order():
    def c(lower, upper, *seeds):
        return Comparison(float(np.mean(seeds)), seeds, lower, upper, 0.975, False)
    assert stratified_verdict(c(0.01, 0.05, 0.02, 0.03, 0.01)) == "better"
    assert stratified_verdict(c(0.01, 0.05, 0.02, 0.03, -0.01)) == "not worse"       # (b) of "better" fails
    assert stratified_verdict(c(-0.02, -0.005, -0.01, -0.01, -0.02)) == "not worse"   # worse, but within the margin
    assert stratified_verdict(c(-0.03, 0.01, 0.0, 0.0, 0.0)) == "not distinguished"   # lower bound on the margin
    assert stratified_verdict(c(-0.08, -0.01, -0.05, -0.04, -0.02)) == "worse"
    assert stratified_verdict(c(-0.06, 0.02, -0.04, 0.01, 0.0)) == "not distinguished"
