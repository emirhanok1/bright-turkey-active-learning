import numpy as np
import pytest

from bright_al.counting import Z95, allocation, draw_samples, simulate, stratified_total, summarise


def test_allocation_follows_the_protocol():
    assert allocation("D1", 250, [26_326]) == [250]
    assert allocation("D2", 250, [800, 25_526]) == [125, 125]
    assert allocation("D2", 100, [31, 26_295]) == [31, 69]          # small first stratum: all of it
    assert allocation("D2", 100, [0, 4_485]) == [0, 100]            # the model calls nothing destroyed
    with pytest.raises(ValueError):
        allocation("D1", 300, [200])
    with pytest.raises(ValueError):
        allocation("D3", 100, [10, 90])


def test_draws_are_without_replacement_and_reproducible():
    a = draw_samples(np.random.default_rng(0), [50, 5], [10, 5], 20)
    assert a[0].shape == (20, 10) and a[1].shape == (20, 5)
    assert all(len(set(row)) == 10 and row.max() < 50 for row in a[0])
    assert all(sorted(row) == [0, 1, 2, 3, 4] for row in a[1])         # a stratum taken whole
    b = draw_samples(np.random.default_rng(0), [50, 5], [10, 5], 20)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_stratified_total_by_hand_and_for_a_census():
    # one stratum of N = 10, sample values 1, 0, 1, 0: mean 0.5, s^2 = 1/3; var = 100 * (1 - 4/10) * (1/3) / 4 = 5
    total, se = stratified_total([np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])], [np.array([[0, 1, 2, 3]])])
    assert total[0] == pytest.approx(5.0) and se[0] == pytest.approx(np.sqrt(5.0))
    # first stratum taken whole: exact total, no variance; second stratum sampled
    v1, v2 = np.array([1, 1, 0]), np.array([0, 1, 0, 0, 0, 0])
    total, se = stratified_total([v1, v2], [np.array([[0, 1, 2]]), np.array([[0, 1]])])
    # 2 + 6 * 0.5 = 5; var = 36 * (1 - 2/6) * 0.5 / 2 = 6
    assert total[0] == pytest.approx(5.0) and se[0] == pytest.approx(np.sqrt(6.0))
    total, se = stratified_total([np.array([]), v2], [np.empty((1, 0), int), np.array([[0, 1, 2, 3, 4, 5]])])
    assert (total[0], se[0]) == (1.0, 0.0)
    with pytest.raises(ValueError):
        stratified_total([v2], [np.array([[3]])])                   # one audit building: no variance


def test_summary_counts_coverage_and_leaves_e0_without_interval():
    s = summarise(np.array([9.0, 11.0, 14.0]), np.array([1.0, 1.0, 1.0]), 10.0)
    assert s.bias == pytest.approx(4 / 3) and s.rmse == pytest.approx(np.sqrt((1 + 1 + 16) / 3))   # errors -1, 1, 4
    assert s.coverage == pytest.approx(2 / 3) and s.half_width == pytest.approx(Z95)
    e0 = summarise(np.full(4, 12.0), None, 10.0)
    assert (e0.bias, e0.rmse) == (2.0, 2.0) and np.isnan(e0.coverage) and np.isnan(e0.half_width)


def population(seed=1, size=6000):
    """A rare class (about 2 %) and an imperfect model: it calls 60 % of the positives and 1 % of the rest."""
    rng = np.random.default_rng(seed)
    y = (rng.random(size) < 0.02).astype(int)
    called = np.where(y == 1, rng.random(size) < 0.6, rng.random(size) < 0.01).astype(int)
    prob = np.clip(0.5 * called + 0.1 * y + 0.05 * rng.random(size), 0, 1)
    return y, called, prob


def test_audit_estimators_are_unbiased_and_their_intervals_cover():
    y, called, prob = population()
    for design in ("D1", "D2"):
        r = simulate(y, called, prob, design, 500, 3000, np.random.default_rng(7))
        for name in ("E1", "E2_bin", "E2_prob"):
            assert abs(r[name].bias) < 0.1 * r[name].rmse + 1.0, (design, name)   # unbiased up to noise
            assert 0.90 <= r[name].coverage <= 0.98, (design, name, r[name].coverage)
        assert r["E0_bin"].bias == called.sum() - y.sum()           # the raw count is biased, no audit
    d1 = simulate(y, called, prob, "D1", 500, 3000, np.random.default_rng(7))
    d2 = simulate(y, called, prob, "D2", 500, 3000, np.random.default_rng(7))
    assert d2["E1"].rmse < d1["E1"].rmse                            # stratifying by the model helps the audit
    assert d1["E2_bin"].rmse < d1["E1"].rmse                        # so does the model's count


def test_the_standard_error_matches_the_spread_of_the_estimates():
    y, called, prob = population(seed=3)
    rng = np.random.default_rng(11)
    for design in ("D1", "D2"):
        strata = [np.arange(y.size)] if design == "D1" else [np.flatnonzero(called == 1), np.flatnonzero(called == 0)]
        sizes = [len(s) for s in strata]
        samples = draw_samples(rng, sizes, allocation(design, 400, sizes), 4000)
        total, se = stratified_total([y[s] for s in strata], samples)
        assert np.mean(se ** 2) == pytest.approx(total.var(), rel=0.1), design


def test_simulate_checks_its_inputs():
    with pytest.raises(ValueError):
        simulate([1, 0], [1, 0, 0], [0.5, 0.1], "D1", 1, 5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        simulate([1, 0, 0], [2, 0, 0], [0.5, 0.1, 0.1], "D1", 2, 5, np.random.default_rng(0))
