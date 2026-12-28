import pytest

from bright_al.web_map import to_map

GEOREF = {"epsg": 32637, "origin_lon": 352097.2, "origin_lat": 4106739.35, "pixel_size_lon": 0.35,
          "pixel_size_lat": 0.35, "tie_point_pixel_x": 0, "tie_point_pixel_y": 0}


def test_to_map_converts_pixels_and_closes_the_ring():
    ring = to_map([[0, 0], [100, 0], [100, 20]], GEOREF)
    assert ring == [[352097.2, 4106739.35], [352132.2, 4106739.35], [352132.2, 4106732.35],
                    [352097.2, 4106739.35]]
    closed = to_map([[0, 0], [1, 0], [1, 1], [0, 0]], GEOREF)
    assert len(closed) == 4


def test_to_map_rejects_bad_input():
    with pytest.raises(ValueError, match="three points"):
        to_map([[0, 0], [1, 1]], GEOREF)
    with pytest.raises(ValueError, match="tie point"):
        to_map([[0, 0], [1, 0], [1, 1]], {**GEOREF, "tie_point_pixel_x": 5})


def test_tile_bounds_spans_the_whole_tile():
    from bright_al.web_map import tile_bounds
    assert tile_bounds(GEOREF, 1024, 512) == pytest.approx((352097.2, 4106739.35 - 512 * 0.35,
                                                            352097.2 + 1024 * 0.35, 4106739.35))


def test_outcomes_count_hits_misses_and_false_alarms():
    from bright_al.web_map import outcomes
    truth, pred = [3, 3, 3, 1, 2, 1], [3, 1, 2, 3, 3, 1]
    assert outcomes(truth, pred) == {"hit": 1, "miss": 2, "false_alarm": 2}
