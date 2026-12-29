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


def test_probability_summary_bins_and_top_k():
    from bright_al.web_map import probability_summary
    truth = [3, 1, 3, 1, 2] + [1] * 300
    p = [0.9, 0.6, 0.4, 0.2, 0.1] + [0.01] * 300
    s = probability_summary(truth, p)
    assert s["bins"] == [300, 1, 1, 1, 2]
    assert s["top"] == {"50": 2, "100": 2, "200": 2}


def test_audit_list_orders_by_probability_and_places_each_building():
    from bright_al.web_map import audit_list
    sq = lambda x: [[x, 0], [x + 2, 0], [x + 2, 2], [x, 2], [x, 0]]
    feats = [{"props": {"id": f"b{i}", "truth": t, "area": 10, "kcenter_p": p}, "ring": sq(10 * i)}
             for i, (t, p) in enumerate([(1, 0.2), (3, 0.9), (2, 0.5)])]
    out = audit_list(feats, "kcenter", k=2)
    assert [r["id"] for r in out] == ["b1", "b2"] and [r["rank"] for r in out] == [1, 2]
    assert (out[0]["lon"], out[0]["lat"], out[0]["truth"]) == (11.0, 1.0, 3)


def test_context_role_orders_pixelless_before_buffer():
    from types import SimpleNamespace

    from bright_al.web_map import BUFFER_ROLE, PIXELLESS_ROLE, POOL_ROLE, context_role
    s = SimpleNamespace(buffer_ids=frozenset({2, 3}), zero_pixel_ids=frozenset({3, 4}))
    assert [context_role(s, i) for i in (1, 2, 3, 4)] == [POOL_ROLE, BUFFER_ROLE, PIXELLESS_ROLE, PIXELLESS_ROLE]
