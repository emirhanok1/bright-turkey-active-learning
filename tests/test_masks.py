import numpy as np
import pytest

from bright_al.footprints import Building, TileLabels
from bright_al.masks import BACKGROUND, IGNORE, TileFootprints, training_target


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


# 8 x 8 tile. Pixel (row r, col c) belongs to a polygon when its centre (c + .5, r + .5) lies inside.
A = Building(1, 3, square(1, 1, 4, 4))   # rows 1-3, cols 1-3, destroyed
C = Building(2, 2, square(3, 1, 6, 4))   # rows 1-3, cols 3-5, damaged; shares col 3 with A
D = Building(3, 1, square(2, 2, 3, 3))   # pixel (2, 2), intact, nested inside A
B = Building(4, 1, square(1, 5, 3, 7))   # rows 5-6, cols 1-2, intact
E = Building(5, 1, square(5, 5, 7, 7))   # rows 5-6, cols 5-6, e.g. a buffered building (never opened)
TILE = TileFootprints(TileLabels("t", 8, 8, {}, (A, C, D, B, E)))


def test_opened_classes_conflicts_and_unopened_footprints():
    t = training_target(TILE, {1, 2}, "include")
    expected = np.full((8, 8), BACKGROUND, dtype=np.uint8)
    expected[1:4, 1:3] = 3          # A only (D is nested but unopened: it does not override A)
    expected[1:4, 3] = IGNORE       # A (3) and C (2) both opened -> conflict
    expected[1:4, 4:6] = 2          # C only
    expected[5:7, 1:3] = IGNORE     # B unopened
    expected[5:7, 5:7] = IGNORE     # E never opened
    np.testing.assert_array_equal(t, expected)


def test_unopened_overlap_keeps_opened_class_and_background_can_be_ignored():
    t = training_target(TILE, {1}, "ignore")
    expected = np.full((8, 8), IGNORE, dtype=np.uint8)
    expected[1:4, 1:4] = 3          # all of A, including the column shared with unopened C
    np.testing.assert_array_equal(t, expected)


def test_nested_opened_buildings_of_different_classes_conflict():
    t = training_target(TILE, {1, 3}, "include")
    assert t[2, 2] == IGNORE and t[1, 1] == 3 and t[3, 3] == 3


def test_same_class_overlap_is_not_a_conflict():
    a2 = Building(9, 3, square(2, 1, 5, 4))   # overlaps A on cols 2-3, same class
    tile = TileFootprints(TileLabels("t", 8, 8, {}, (A, a2)))
    t = training_target(tile, {1, 9})
    assert (t[1:4, 1:5] == 3).all() and (t[0] == BACKGROUND).all()


def test_nothing_opened_masks_every_footprint():
    t = training_target(TILE, set())
    assert set(np.unique(t[1:4, 1:6])) == {IGNORE} and t[0, 0] == BACKGROUND and t[7, 7] == BACKGROUND


def test_empty_and_clipped_footprints_are_handled():
    outside = Building(7, 1, square(20, 20, 30, 30))   # entirely off the tile
    edge = Building(8, 2, square(6, 6, 12, 12))        # clipped to rows/cols 6-7
    tile = TileFootprints(TileLabels("t", 8, 8, {}, (outside, edge)))
    t = training_target(tile, {7, 8})
    assert (t[6:8, 6:8] == 2).all() and (t == 2).sum() == 4


def test_rejects_unknown_background_mode():
    with pytest.raises(ValueError):
        training_target(TILE, {1}, "zero")
