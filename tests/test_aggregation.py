import numpy as np
import pytest

from bright_al.aggregation import Aggregator, inverse_frequency_weights

MEAN = np.array([[0.6, 0.1, 0.3],    # mean -> intact
                 [0.2, 0.3, 0.5],    # mean -> destroyed
                 [0.3, 0.3, 0.4]])
VOTES = np.array([[2, 0, 3],         # majority -> destroyed
                  [5, 0, 5],         # vote tie (intact, destroyed) -> higher mean: destroyed
                  [4, 4, 4]])        # three-way tie -> highest mean: destroyed


def test_mean_majority_and_tie_breaking():
    assert list(Aggregator().labels(MEAN, VOTES)) == [1, 3, 3]
    assert list(Aggregator("majority").labels(MEAN, VOTES)) == [3, 3, 3]


def test_weighted_votes_favour_rare_classes():
    votes = np.array([[10, 2, 1]])
    assert Aggregator("majority").labels(MEAN[:1], votes)[0] == 1
    assert Aggregator("weighted", (1.0, 3.0, 12.0)).labels(MEAN[:1], votes)[0] == 3   # 10 vs 6 vs 12


def test_exact_tie_goes_to_the_lower_class():
    assert Aggregator("majority").labels(np.array([[0.4, 0.2, 0.4]]), np.array([[3, 0, 3]]))[0] == 1


def test_inverse_frequency_weights():
    w = inverse_frequency_weights([90, 9, 1])
    assert sum(w) == pytest.approx(1) and w[2] / w[0] == pytest.approx(90)


def test_invalid_configurations():
    with pytest.raises(ValueError):
        Aggregator("median")
    with pytest.raises(ValueError):
        Aggregator("weighted")
    with pytest.raises(ValueError):
        Aggregator("mean", (1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        inverse_frequency_weights([1, 0, 2])
