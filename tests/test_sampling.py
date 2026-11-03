import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from bright_al.sampling import Sample, bright_crop, centroid_window, make_plan, plan_rng
from bright_al.training import augment, iterations, round_samples


def test_centroid_window_always_contains_the_centroid_pixel():
    rng = np.random.default_rng(0)
    for c in list(rng.uniform(0, 1024, 500)) + [0.0, 0.4, 639.5, 1023.99, -3.0, 1030.0]:
        start = centroid_window(c, 1024, 640, rng)
        p = int(np.floor(min(max(c, 0), 1024 - 1e-6)))
        assert 0 <= start <= 384 and start <= p < start + 640


def test_plan_is_reproducible_and_mixes_sources_exactly():
    labelled = pd.DataFrame({"tile": ["a", "b"], "cx": [100.0, 900.5], "cy": [50.0, 1000.0]})
    plan = make_plan(labelled, 1000, plan_rng(100, 2), source_tiles=["s1", "s2"], rho=0.3)
    assert plan == make_plan(labelled, 1000, plan_rng(100, 2), source_tiles=["s1", "s2"], rho=0.3)
    assert sum(s.source for s in plan) == 300 and {s.tile for s in plan if s.source} == {"s1", "s2"}
    for s in plan:
        if not s.source:
            row = labelled[labelled.tile == s.tile].iloc[0]
            assert s.y0 <= int(row.cy) < s.y0 + 640 and s.x0 <= int(row.cx) < s.x0 + 640
    assert {s.rot_k for s in plan} == {1, 2, 3}
    assert 0.45 < np.mean([s.flip_lr for s in plan]) < 0.55
    with pytest.raises(ValueError):
        make_plan(labelled, 10, plan_rng(0, 0), rho=0.5)            # no source tiles


def test_bright_crop_prefers_mixed_windows():
    label = np.ones((64, 64), dtype=np.uint8)
    label[:24, :24] = 3                                            # a destroyed patch in one corner
    y0, x0 = bright_crop(label, 32, np.random.default_rng(1))
    vals, counts = np.unique(label[y0:y0 + 32, x0:x0 + 32], return_counts=True)
    assert counts.max() / counts.sum() < 0.75
    y0, x0 = bright_crop(np.ones((64, 64)), 32, np.random.default_rng(1))   # impossible: keeps the last draw
    assert 0 <= y0 <= 32 and 0 <= x0 <= 32


def bright_numpy_aug(a, lr, ud, k):
    """BRIGHT imutils: random_fliplr, random_flipud, random_rot on HWC / HW arrays."""
    if lr:
        a = np.fliplr(a)
    if ud:
        a = np.flipud(a)
    return np.rot90(a, k).copy()


def test_augment_matches_bright_numpy_ops_for_every_combination():
    rng = np.random.default_rng(0)
    img, lab = rng.normal(size=(6, 5, 3)), rng.integers(0, 4, (6, 5))
    for lr, ud, k in itertools.product((False, True), (False, True), (1, 2, 3)):
        s = Sample("t", False, 0, 0, lr, ud, k, 0)
        ours = augment(torch.from_numpy(img.transpose(2, 0, 1).copy()), s).permute(1, 2, 0).numpy()
        np.testing.assert_array_equal(ours, bright_numpy_aug(img, lr, ud, k))
        np.testing.assert_array_equal(augment(torch.from_numpy(lab), s).numpy(), bright_numpy_aug(lab, lr, ud, k))


def test_round_samples_and_iterations():
    assert round_samples(847, 2) == 1692          # 1,694 rounded down to whole batches of 4
    assert round_samples(847, 5) == 4232
    assert round_samples(4233, 10) == 20_000      # capped
    assert iterations(20_000) == 5000
    with pytest.raises(ValueError):
        iterations(1694)
