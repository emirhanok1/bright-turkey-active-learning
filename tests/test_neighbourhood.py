import numpy as np
import pytest

from bright_al.neighbourhood import STRATA, classify, strata


@pytest.mark.parametrize("label, neighbours, expected", [
    (1, [], "no_neighbours"),
    (1, [1, 1, 1, 1], "concordant"),
    (1, [1, 1, 1, 3], "concordant"),            # exactly 75 % share the level
    (3, [3, 3, 3, 2], "concordant"),
    (3, [1, 1, 1, 1], "isolated_damaged"),
    (2, [1, 1, 1, 1, 3], "isolated_damaged"),   # 20 % damaged
    (3, [2, 1, 1, 1], "level_discordant"),      # exactly 25 % damaged is not isolated
    (3, [2, 2, 2, 2], "level_discordant"),
    (1, [3, 3, 2, 1], "isolated_intact"),       # exactly 75 % damaged
    (1, [3, 3, 1, 1], "mixed"),
    (3, [3, 2, 1, 1], "mixed"),                 # 25 % share the level: not level-discordant
    (2, [2, 2, 3, 3], "mixed"),
])
def test_classify_follows_table_3(label, neighbours, expected):
    assert classify(label, neighbours) == expected


def test_strata_are_complete_and_exclusive():
    rng = np.random.default_rng(0)
    for _ in range(500):
        label, nb = int(rng.integers(1, 4)), rng.integers(1, 4, size=int(rng.integers(0, 9)))
        assert classify(label, nb) in STRATA


def test_strata_use_an_inclusive_radius_and_skip_the_building_itself():
    xy = np.array([[0, 0], [30, 0], [0, 30.01], [100, 100]])
    labels = np.array([3, 1, 3, 1])
    # building 0 sees only building 1 (at exactly 30 m); building 3 sees nobody
    assert list(strata(xy, labels, [0, 3])) == ["isolated_damaged", "no_neighbours"]
    # a larger radius brings in building 2: 1 of 2 neighbours damaged and shares level 3
    assert list(strata(xy, labels, [0], radius=31)) == ["mixed"]


def test_duplicate_centroids_count_as_neighbours():
    xy = np.array([[5, 5], [5, 5], [5, 5]])
    assert list(strata(xy, np.array([1, 3, 3]), [0])) == ["isolated_intact"]


def test_query_order_is_kept():
    xy = np.array([[0, 0], [10, 0], [500, 0]])
    labels = np.array([1, 1, 2])
    assert list(strata(xy, labels, [2, 0, 1])) == ["no_neighbours", "concordant", "concordant"]


@pytest.mark.parametrize("xy, labels, radius", [
    (np.zeros((3, 3)), np.ones(3, int), 30),
    (np.zeros((3, 2)), np.ones(2, int), 30),
    (np.zeros((3, 2)), np.array([1, 2, 0]), 30),
    (np.zeros((3, 2)), np.ones(3, int), 0),
])
def test_bad_inputs_are_rejected(xy, labels, radius):
    with pytest.raises(ValueError):
        strata(xy, labels, [0], radius)
