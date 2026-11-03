import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from bright_al.checkpoint import load_state, save_state
from bright_al.masks import IGNORE
from bright_al.sampling import Sample, make_plan, plan_rng
from bright_al.tiles import TileStore
from bright_al.training import PlannedCrops, augment, train_on_plan
from conftest import make_tile

TILE = "turkey-earthquake_00000001"


def test_planned_crop_uses_the_round_mask(tmp_path):
    make_tile(tmp_path, TILE)                  # destroyed 1 at rows/cols 2-5, intact 2 at rows 2-5 cols 10-13
    s = Sample(TILE, False, 0, 0, False, False, 2, 0)
    ds = PlannedCrops(TileStore(tmp_path), [s], {TILE: frozenset({1})}, crop=8)
    pre, post, target = ds[0]
    assert pre.shape == post.shape == (3, 8, 8) and target.dtype == torch.int64
    expected = np.zeros((8, 8), dtype=np.int64)
    expected[2:6, 2:6] = 3                     # opened building 1; building 2 (cols 10-13) is outside the crop
    np.testing.assert_array_equal(target.numpy(), augment(torch.from_numpy(expected), s).numpy())


def test_unopened_building_is_ignored_and_source_crops_use_bright_labels(tmp_path):
    make_tile(tmp_path, TILE)
    store = TileStore(tmp_path)
    s = Sample(TILE, False, 0, 8, False, False, 1, 0)          # crop over building 2 (unopened)
    _, _, target = PlannedCrops(store, [s], {TILE: frozenset({1})}, crop=8)[0]
    assert set(target.unique().tolist()) == {0, IGNORE}
    src = Sample(TILE, True, -1, -1, True, False, 3, seed=5)
    _, _, target = PlannedCrops(store, [src], {}, crop=8)[0]
    assert set(target.unique().tolist()) <= {0, 1, 3}           # full BRIGHT labels, no masking


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 4, 3, padding=1)

    def forward(self, pre, post):
        return {"dam": self.conv(torch.cat([pre, post], 1))}


def ce(out, target):
    return F.cross_entropy(out["dam"], target, ignore_index=IGNORE)


def setup(tmp_path):
    for t in (TILE, "turkey-earthquake_00000002"):
        make_tile(tmp_path, t)
    import pandas as pd
    labelled = pd.DataFrame({"tile": [TILE, "turkey-earthquake_00000002"], "cx": [4.0, 12.0], "cy": [4.0, 4.0]})
    plan = make_plan(labelled, 24, plan_rng(100, 1), crop=8, tile_size=16)
    opened = {TILE: frozenset({1}), "turkey-earthquake_00000002": frozenset({2})}
    return PlannedCrops(TileStore(tmp_path), plan, opened, crop=8)


def fresh():
    torch.manual_seed(0)
    model = TinyNet()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    return model, opt, torch.amp.GradScaler("cpu", enabled=False)


def test_interrupted_round_resumes_to_identical_weights(tmp_path):
    ds = setup(tmp_path)
    cpu = torch.device("cpu")
    m_full, o_full, s_full = fresh()
    stats = train_on_plan(m_full, ce, o_full, s_full, ds, cpu, amp=False, workers=0)
    assert stats["batches"] == 6 and stats["finite"]

    class Killed(Exception):
        pass

    m, o, sc = fresh()
    rng = np.random.default_rng(0)

    def save_then_die(done, _loss):
        if done == 3:
            save_state(tmp_path / "state.pt", m, o, sc, done, rng)
            raise Killed

    with pytest.raises(Killed):
        train_on_plan(m, ce, o, sc, ds, cpu, amp=False, workers=0, on_batch=save_then_die)
    m2, o2, sc2 = fresh()
    step, _ = load_state(tmp_path / "state.pt", m2, o2, sc2, rng)
    rest = train_on_plan(m2, ce, o2, sc2, ds, cpu, amp=False, workers=0, start_batch=step)
    assert rest["batches"] == 3
    for a, b in zip(m_full.parameters(), m2.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_source_samples_are_read_from_the_source_dataset(tmp_path):
    make_tile(tmp_path / "target", TILE)
    make_tile(tmp_path / "sources", "bata-explosion_00000001")
    plan = [Sample("bata-explosion_00000001", True, -1, -1, False, False, 1, seed=3)]
    _, _, target = PlannedCrops(TileStore(tmp_path / "target"), plan, {}, crop=8,
                                source_store=TileStore(tmp_path / "sources"))[0]
    assert set(target.unique().tolist()) <= {0, 1, 3}
    with pytest.raises(FileNotFoundError):                       # not in the target dataset
        PlannedCrops(TileStore(tmp_path / "target"), plan, {}, crop=8)[0]
