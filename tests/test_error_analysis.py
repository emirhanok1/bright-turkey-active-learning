import numpy as np
import pandas as pd
import pytest

from bright_al.error_analysis import (building_signals, check_items, compare, crop_window, cut, display_order,
                                      draw_sample, groups, label_check, nodata_mask, percentile_ranks, reference_pairs,
                                      stretch)


def test_groups_need_every_seed_to_agree():
    truth = np.array([3, 3, 3, 1, 2, 1, 2])
    preds = np.array([[1, 3, 3, 3, 3, 1, 3],
                      [2, 3, 1, 3, 3, 2, 1],
                      [1, 3, 3, 3, 3, 1, 2]])
    assert list(groups(truth, preds)) == ["KY", "BY", "", "YA", "YA", "DY", ""]


def frame(n_tiles=6, per_tile=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_tiles):
        for j in range(per_tile):
            label = int(rng.choice([1, 2, 3], p=[0.6, 0.2, 0.2]))
            g = rng.choice(["KY", "BY"]) if label == 3 else rng.choice(["YA", "DY"], p=[0.3, 0.7])
            rows.append({"tile": f"t{t}", "label": label, "city": f"c{t % 2}", "group": g})
    return pd.DataFrame(rows)


def test_draw_sample_sizes_partners_and_determinism():
    f = frame()
    s = draw_sample(f, np.random.default_rng(0), k=8)
    assert s.group.value_counts().to_dict() == {"KY": 8, "BY": 8, "YA": 8, "DY": 8}
    assert s.index.is_unique
    assert (f.loc[s.index, "group"].to_numpy() == s.group.to_numpy()).all()
    dy = s[s.group == "DY"]
    assert sorted(dy.partner) == sorted(s.index[s.group == "YA"])
    for i, row in dy.iterrows():
        ya = f.loc[row.partner]
        if row.match == "tile_class":
            assert (row.tile, row.label) == (ya.tile, ya.label)
        elif row.match == "tile":
            assert row.tile == ya.tile
        else:
            assert (row.match, row.city, row.label) == ("city_class", ya.city, ya.label)
    assert s.equals(draw_sample(f, np.random.default_rng(0), k=8))


def test_draw_sample_falls_back_to_tile_then_city():
    f = pd.DataFrame({"tile": ["a", "a", "b", "c", "d", "d", "d", "d"], "label": [2, 1, 2, 2, 3, 3, 3, 3],
                      "city": ["x"] * 8, "group": ["YA", "DY", "YA", "DY", "KY", "KY", "BY", "BY"]})
    s = draw_sample(f, np.random.default_rng(0), k=2)
    dy = s[s.group == "DY"].set_index("partner")
    assert dy.loc[0, "match"] == "tile" and dy.loc[2, "match"] == "city_class"
    with pytest.raises(ValueError, match="KY"):
        draw_sample(f.assign(group="DY"), np.random.default_rng(0), k=1)


def test_draw_sample_refuses_missing_partner():
    f = pd.DataFrame({"tile": ["a", "b", "c", "d"], "label": [2, 1, 3, 3], "city": ["x", "y", "x", "x"],
                      "group": ["YA", "DY", "KY", "BY"]})
    with pytest.raises(ValueError, match="no DY partner"):
        draw_sample(f, np.random.default_rng(0), k=1)


def test_display_order_repeats_first_half_in_second_half():
    o = display_order(160, np.random.default_rng(0))
    assert len(o) == 170 and set(o) == set(range(160))
    first, second = o[:80], o[80:]
    assert len(set(first)) == 80
    again = [i for i in set(o) if (o == i).sum() == 2]
    assert len(again) == 10 and set(again) <= set(first)
    assert all((second == i).sum() == 1 for i in again)


def test_crop_window_is_centred_has_a_minimum_side_and_stays_in_the_tile():
    square = [[100, 100], [110, 100], [110, 120], [100, 120]]
    assert crop_window(square, 1024, 1024) == (5, 10, 200)
    big = [[0, 0], [150, 0], [150, 90], [0, 90]]
    assert crop_window(big, 1024, 1024) == (0, 0, 450)                  # centred it would start at (-150, -180)
    corner = [[1000, 1010], [1024, 1010], [1024, 1024], [1000, 1024]]
    assert crop_window(corner, 1024, 1024) == (824, 824, 200)
    assert crop_window(big, 300, 1024) == (0, 0, 450)                    # larger than the tile: starts at 0


def test_cut_pads_outside_the_tile():
    img = np.arange(16, dtype=np.uint8).reshape(4, 4)
    out = cut(img, -1, 2, 3)
    assert out.tolist() == [[0, 8, 9], [0, 12, 13], [0, 0, 0]]
    rgb = np.ones((4, 4, 3), dtype=np.uint8)
    assert cut(rgb, 3, 3, 2).sum(axis=2).tolist() == [[3, 0], [0, 0]]
    assert cut(img, 10, 10, 2).sum() == 0


def test_stretch():
    sar = np.array([0, 10, 20, 30], dtype=np.uint8)
    assert stretch(sar, 10, 20).tolist() == [0, 0, 255, 255]
    assert stretch(np.array([15]), 10, 20).tolist() == [128]
    assert stretch(sar, 5, 5).sum() == 0


def test_reference_pairs_one_of_each_class_per_tile_and_distinct_cities():
    rows = []
    for t, city in enumerate(["a", "a", "b", "c", "d", "e"]):
        for label in (1, 1, 2, 3, 3):
            rows.append({"tile": f"t{t}", "city": city, "label": label, "area_m2": 400.0, "tile_edge": False})
    rows += [{"tile": "t6", "city": "f", "label": 1, "area_m2": 400.0, "tile_edge": False},
             {"tile": "t6", "city": "f", "label": 3, "area_m2": 50.0, "tile_edge": False},   # too small
             {"tile": "t7", "city": "g", "label": 1, "area_m2": 400.0, "tile_edge": False},
             {"tile": "t7", "city": "g", "label": 3, "area_m2": 400.0, "tile_edge": True}]   # on the edge
    f = pd.DataFrame(rows)
    out = reference_pairs(f, np.random.default_rng(0), min_area=300, n=4)
    assert len(out) == 8 and sorted(out.pair) == [1, 1, 2, 2, 3, 3, 4, 4]
    for _, p in out.groupby("pair"):
        assert sorted(p.label) == [1, 3] and p.tile.nunique() == 1
    assert out.groupby("pair").city.first().is_unique and not set(out.tile) & {"t6", "t7"}
    assert out.equals(reference_pairs(f, np.random.default_rng(0), min_area=300, n=4))
    with pytest.raises(ValueError, match="settlements"):
        reference_pairs(f, np.random.default_rng(0), min_area=300, n=6)


def test_check_items_takes_the_first_k_per_group_and_the_partners_of_the_chosen_ya():
    rows = [("b01", "KY", ""), ("b02", "YA", ""), ("b03", "BY", ""), ("b04", "DY", "b02"), ("b05", "KY", ""),
            ("b06", "YA", ""), ("b07", "BY", ""), ("b08", "DY", "b06"), ("b09", "YA", ""), ("b10", "DY", "b09")]
    sample = pd.DataFrame(rows, columns=["item", "group", "partner"]).sample(frac=1, random_state=0)
    assert check_items(sample, k=2) == ["b01", "b02", "b03", "b04", "b05", "b06", "b07", "b08"]
    with pytest.raises(ValueError, match="fewer than"):
        check_items(sample, k=3)
    with pytest.raises(ValueError, match="partner"):
        check_items(sample[sample.item != "b08"], k=2)


def test_nodata_mask_flags_only_large_zero_regions():
    sar = np.full((200, 200), 50, dtype=np.uint8)
    sar[:, :60] = 0          # 12,000 px block: no data
    sar[150, 150] = 0        # isolated dark pixel: valid
    m = nodata_mask(sar)
    assert m[:, :60].all() and not m[:, 60:].any()


def test_percentile_ranks_use_mid_ranks_over_valid_pixels():
    sar = np.array([[0, 0], [1, 2]], dtype=np.uint8)
    valid = np.ones_like(sar, dtype=bool)
    assert np.allclose(percentile_ranks(sar, valid), [[25, 25], [62.5, 87.5]])
    valid[1, 1] = False
    r = percentile_ranks(sar, valid)
    assert np.isnan(r[1, 1]) and np.allclose([r[0, 0], r[1, 0]], [100 / 3, 250 / 3])


def test_building_signals_attachment_overlap_and_sar_measures():
    def square(y, x, h, w):
        return y, x, np.ones((h, w), dtype=bool)
    b1, b2, b3, b4 = square(10, 10, 10, 10), square(10, 21, 10, 9), square(35, 35, 3, 3), square(30, 2, 4, 4)
    cover = np.zeros((40, 40), dtype=np.int32)
    for y, x, m in (b1, b2, b3, b4, square(31, 3, 2, 2)):   # the last one lies inside b4
        cover[y:y + m.shape[0], x:x + m.shape[1]] += m
    ranks = np.full(cover.shape, 50.0)
    ranks[10:20, 10:15] = 95   # half of building 1 is bright
    ranks[5:10, 10:20] = 5     # dark strip just above building 1
    s1 = building_signals(b1, cover, ranks, attach_px=2, ring_px=5)
    assert s1["attached"] and s1["fp_bright"] == 0.5 and s1["sar_median"] == 72.5
    assert 0 < s1["ring_dark"] < 1 and s1["ring_bright"] == 0
    assert not building_signals(b3, cover, ranks, attach_px=2, ring_px=1)["attached"]
    assert building_signals(b4, cover, ranks, attach_px=0, ring_px=1)["attached"]   # overlap
    ranks[10:20, 10:20] = np.nan
    assert np.isnan(building_signals(b1, cover, ranks, attach_px=2, ring_px=5)["sar_median"])
    with pytest.raises(ValueError, match="no pixels"):
        building_signals((0, 0, np.zeros((2, 2), dtype=bool)), cover, ranks, attach_px=2, ring_px=5)


def test_compare_plain_and_standardised_differences():
    group = np.array(["a"] * 4 + ["b"] * 6)
    strata = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1, 1])
    values = np.array([1.0, 1.0, 1.0, 5.0, 0.0, 4.0, 4.0, 4.0, 4.0, np.nan])
    unit = np.arange(10) % 5
    plain = compare(values, group, unit, "a", "b", n_resamples=500)
    assert plain["n_a"] == 4 and plain["n_b"] == 5
    assert np.isclose(plain["diff"], 2.0 - 16 / 5) and plain["lo"] <= plain["diff"] <= plain["hi"]
    std = compare(values, group, unit, "a", "b", strata=strata, n_resamples=500)
    # b standardised to a's shares (3/4 in stratum 0, 1/4 in stratum 1): 0.75 * 0 + 0.25 * 4 = 1
    assert np.isclose(std["mean_b"], 1.0) and np.isclose(std["diff"], 1.0)
    assert compare(values, group, unit, "a", "b", n_resamples=500) == plain


def test_label_check_shares_and_paired_comparison():
    rows = [("k1", "KY", 3, "", "intact"), ("k2", "KY", 3, "", "destroyed"), ("k3", "KY", 3, "", "cant"),
            ("k4", "KY", 3, "", ""),
            ("b1", "BY", 3, "", "destroyed"), ("b2", "BY", 3, "", "destroyed"),
            ("y1", "YA", 1, "", "destroyed"), ("y2", "YA", 2, "", "intact"),
            ("d1", "DY", 1, "y1", "intact"), ("d2", "DY", 2, "y2", "cant")]
    f = pd.DataFrame(rows, columns=["item", "group", "label", "partner", "s5"])
    out = label_check(f, n_resamples=2000)
    ky = out["groups"]["KY"]
    assert (ky["n"], ky["answered"], ky["destroyed_share"], ky["cant_share"]) == (4, 3, 0.5, 1 / 3)
    assert out["groups"]["DY"]["destroyed_share"] == 0 and out["groups"]["DY"]["cant_share"] == 0.5
    c = {(x["a"], x["measure"]): x for x in out["comparisons"]}
    assert c[("KY", "destroyed_share")]["diff"] == -0.5 and c[("YA", "destroyed_share")]["diff"] == 0.5
    assert c[("KY", "destroyed_share")]["lo"] <= -0.5 <= c[("KY", "destroyed_share")]["hi"]
    assert out["answer_by_label"][3]["unanswered"] == 1 and out["answer_by_label"][1]["destroyed"] == 1
    assert label_check(f, n_resamples=2000) == out
    with pytest.raises(ValueError, match="partner"):
        label_check(f[f.item != "d2"], n_resamples=10)
    with pytest.raises(ValueError, match="unknown"):
        label_check(f.assign(s5=f.s5.replace("cant", "maybe")), n_resamples=10)
