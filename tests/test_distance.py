import numpy as np
import pytest

from bright_al.distance import BANDS, bands, nearest_distance


def test_nearest_distance_stays_within_the_group():
    q = np.array([[0, 0], [0, 0]])
    ref = np.array([[50, 0], [0, 300], [3, 4]])
    # the point at 5 m belongs to the other settlement and must be ignored for the first query
    d = nearest_distance(q, ["a", "b"], ref, ["a", "a", "b"])
    assert d == pytest.approx([50, 5])


def test_nearest_distance_rejects_a_group_without_references():
    with pytest.raises(ValueError, match="no reference"):
        nearest_distance([[0, 0]], ["c"], [[1, 1]], ["a"])
    with pytest.raises(ValueError):
        nearest_distance([[0, 0, 0]], ["a"], [[1, 1]], ["a"])


def test_band_edges_are_closed_on_the_left():
    d = [100, 199.99, 200, 399.99, 400, 1500]
    assert list(bands(d)) == ["100-200", "100-200", "200-400", "200-400", "400+", "400+"]
    assert set(bands(d)) == set(BANDS)


@pytest.mark.parametrize("d", [[99.99], [np.nan]])
def test_distances_inside_the_buffer_are_refused(d):
    with pytest.raises(ValueError):
        bands(d)
