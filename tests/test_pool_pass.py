import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from bright_al.buildings import BuildingIndex
from bright_al.footprints import rasterize
from bright_al.masks import Footprint
from bright_al.models import DamageNet, FeatureTap
from bright_al.pool_pass import building_feature, cell_weights, check_feature_map, pool_pass
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from conftest import BRIGHT_ROOT, make_tile, needs_bright


def random_footprint(rng, size=37):
    x0, y0 = rng.uniform(0, size - 8, 2)
    w, h = rng.uniform(1.5, 8, 2)
    poly = np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
    y, x, m = rasterize(poly, size, size)
    return Footprint(1, 1, y, x, m)


def full_mask(fp, size):
    m = np.zeros((size, size), dtype=np.float32)
    m[fp.window] = fp.mask
    return m


def test_cell_weights_equal_avg_pool_of_the_full_mask():
    rng = np.random.default_rng(0)
    for _ in range(50):
        fp = random_footprint(rng, size=40)
        if not fp.mask.any():
            continue
        pooled = F.avg_pool2d(torch.from_numpy(full_mask(fp, 40))[None, None], 4)[0, 0].numpy()
        cy, cx, cells = cell_weights(fp)
        expected = np.zeros_like(pooled)
        expected[cy:cy + cells.shape[0], cx:cx + cells.shape[1]] = cells
        np.testing.assert_allclose(expected, pooled, atol=1e-6)


def test_building_feature_is_the_normalised_weighted_mean():
    rng = np.random.default_rng(1)
    fp = random_footprint(rng, size=40)
    fmap = rng.normal(size=(5, 10, 10)).astype(np.float32)
    w = F.avg_pool2d(torch.from_numpy(full_mask(fp, 40))[None, None], 4)[0, 0].numpy()
    v = (fmap * w).sum(axis=(1, 2)) / w.sum()
    np.testing.assert_allclose(building_feature(fmap, fp), v / np.linalg.norm(v), atol=1e-5)


def test_check_feature_map_rejects_unexpected_shapes():
    check_feature_map(torch.zeros(1, 256, 16, 16), (64, 64))
    with pytest.raises(RuntimeError):
        check_feature_map(torch.zeros(1, 256, 32, 32), (64, 64))    # wrong stride
    with pytest.raises(RuntimeError):
        check_feature_map(torch.zeros(1, 128, 16, 16), (64, 64))    # wrong channels


class _FusionNet(nn.Module):
    """Stand-in for BRIGHT's DamageFormer: a fusion_layer_3 at 1/4 resolution, then damage logits."""

    def __init__(self):
        super().__init__()
        self.fusion_layer_3 = nn.Conv2d(6, 256, kernel_size=1)

    def forward(self, pre, post):
        feat = self.fusion_layer_3(F.avg_pool2d(torch.cat([pre, post], 1), 4))
        b, _, h, w = pre.shape
        dam = torch.zeros(b, 4, h, w)
        dam[:, 3, :, : w // 2] = 3.0       # left half leans "destroyed", right half is uncertain
        return feat, dam


class _FusionModel(DamageNet):
    def forward(self, pre, post):
        _feat, dam = self.net(pre, post)
        return {"dam": dam}


def test_pool_pass_scores_every_pool_building_in_index_order(tmp_path):
    tiles = ["turkey-earthquake_00000001", "turkey-earthquake_00000002"]
    for t in tiles:
        make_tile(tmp_path, t)
    store = TileStore(tmp_path)
    manifest = SplitManifest({tiles[0]: TileSplit(tiles[0], "c", "c_0000", "pool", frozenset({3}), frozenset()),
                              tiles[1]: TileSplit(tiles[1], "c", "c_0000", "test", frozenset(), frozenset())}, "sha")
    index = BuildingIndex.build(manifest, [store.labels(t) for t in tiles])
    model = _FusionModel(_FusionNet())
    scores = pool_pass(model, store, index, torch.device("cpu"), features=True, amp=False, workers=0)
    assert list(scores.ids) == list(index.ids("pool")) == [0, 1]            # building 3 is buffered out
    left, right = scores.entropy                                            # left: confident, right: uniform
    assert left < right and right == pytest.approx(np.log(3), rel=1e-4)
    assert scores.features.shape == (2, 256)
    assert scores.mean.shape == scores.votes.shape == (2, 3)                # for the building prediction
    np.testing.assert_allclose(scores.mean.sum(axis=1), 1.0, rtol=1e-6)
    assert scores.votes.sum(axis=1).tolist() == index.frame.loc[scores.ids, "n_px"].tolist()
    np.testing.assert_allclose(np.linalg.norm(scores.features, axis=1), 1.0, atol=1e-5)
    assert pool_pass(model, store, index, torch.device("cpu"), features=False, amp=False, workers=0).features is None
    test_scores = pool_pass(model, store, index, torch.device("cpu"), features=True, amp=False, workers=0, split="test")
    assert list(test_scores.ids) == list(index.ids("test")) and not set(test_scores.ids) & set(scores.ids)
    assert test_scores.features.shape == (len(index.ids("test")), 256)


@needs_bright
def test_real_damageformer_feature_layer_has_256_channels_at_quarter_resolution():
    from bright_al.models import build
    model = build("damageformer", BRIGHT_ROOT).eval()
    with torch.inference_mode(), FeatureTap(model) as tap:
        out = model(torch.zeros(1, 3, 128, 128), torch.zeros(1, 3, 128, 128))
    assert out["dam"].shape == (1, 4, 128, 128)
    check_feature_map(tap.output, (128, 128))                               # (1, 256, 32, 32)
