import numpy as np
import pytest

from bright_al.selection import (PoolScores, initial_set, query_rng, select, select_entropy, select_hybrid,
                                 select_kcenter, select_random)


def unit(deg):
    a = np.deg2rad(np.asarray(deg, dtype=float))
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def test_random_is_a_reproducible_subset_without_repeats():
    cand = np.arange(100, 200)
    a = select_random(cand, 10, query_rng(3, 2))
    assert len(set(a)) == 10 and set(a) <= set(cand)
    np.testing.assert_array_equal(a, select_random(cand, 10, query_rng(3, 2)))
    assert not np.array_equal(a, select_random(cand, 10, query_rng(3, 1)))
    with pytest.raises(ValueError):
        select_random(cand, 101, query_rng(0, 0))


def test_initial_set_is_shared_by_arms_of_a_seed():
    pool = np.arange(1000)
    np.testing.assert_array_equal(initial_set(pool, 50, 1), initial_set(pool, 50, 1))
    assert not np.array_equal(initial_set(pool, 50, 1), initial_set(pool, 50, 2))


def test_entropy_takes_highest_scores_and_breaks_ties_by_id():
    cand = np.array([13, 11, 12, 10])
    ent = np.array([0.1, 0.9, 0.9, 0.5])
    assert list(select_entropy(cand, ent, 3)) == [11, 12, 10]


def test_kcenter_hand_example_on_the_unit_circle():
    # Labelled centre at 0 deg. Greedy: 180 deg is farthest; then 90 and 270 tie (90 deg from both centres)
    # and the lower position (90) wins; 100 deg is 80 deg from 180.
    cand = np.array([1, 2, 3, 4, 5])
    feats = unit([10, 90, 180, 270, 100])
    assert list(select_kcenter(cand, feats, unit([0]), 3)) == [3, 2, 4]


def naive_kcenter(x, centers, q):
    chosen, pool = [], list(range(len(x)))
    for _ in range(q):
        cur = np.vstack([centers] + [x[chosen]]) if chosen else centers
        d = [min(np.linalg.norm(x[i] - c) for c in cur) if i not in chosen else -1 for i in pool]
        chosen.append(int(np.argmax(d)))
    return chosen


def test_kcenter_matches_a_naive_implementation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 8)); x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = rng.normal(size=(5, 8)); c /= np.linalg.norm(c, axis=1, keepdims=True)
    got = select_kcenter(np.arange(60), x, c, 12, chunk=7)       # small chunks exercise the chunked path
    assert list(got) == naive_kcenter(x, c, 12)


def test_hybrid_is_half_entropy_half_random_and_disjoint():
    cand = np.arange(20)
    ent = np.linspace(0, 1, 20)                                  # highest entropy: 19, 18, 17
    got = select_hybrid(cand, ent, 5, query_rng(0, 1))
    assert list(got[:3]) == [19, 18, 17] and len(set(got)) == 5 and not set(got[3:]) & {19, 18, 17}


def test_select_dispatch_excludes_labelled_buildings():
    pool = np.arange(10)
    labelled = np.array([0, 9])
    scores = PoolScores(pool, entropy=np.arange(10) / 10, features=unit(np.arange(10) * 36))
    assert list(select("entropy", scores, pool, labelled, 2, seed=0, round_=1)) == [8, 7]
    assert not set(select("random", None, pool, labelled, 8, seed=0, round_=1)) & {0, 9}
    km = select("kcenter", scores, pool, labelled, 1, seed=0, round_=1)
    assert km[0] in (4, 5)                                       # 144 and 180 deg: farthest from 0 and 324 deg
    with pytest.raises(ValueError):
        select("entropy", None, pool, labelled, 2, seed=0, round_=1)
    with pytest.raises(ValueError):
        select("entropy", PoolScores(pool[:5], np.zeros(5)), pool, np.array([9]), 1, seed=0, round_=1)
