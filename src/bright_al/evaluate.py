"""Zero-shot evaluation: BRIGHT-style pixel mIoU and building-level metrics on the frozen split."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .aggregation import Aggregator
from .footprints import TileLabels, rasterize
from .metrics import BuildingConfusion, PixelConfusion, footprint_summary
from .splits import TEST, SplitManifest, TileSplit
from .tiles import TileStore, model_inputs

BUILDING_COLUMNS = ("tile", "ann_id", "label", "split", "p_intact", "p_damaged", "p_destroyed",
                    "v_intact", "v_damaged", "v_destroyed", "entropy")
PROBS, VOTES, ENTROPY = slice(4, 7), slice(7, 10), 10  # positions in a building row


class TileDataset(Dataset):
    """(pre, post, target, tile_id) per tile, preprocessed like BRIGHT."""

    def __init__(self, store: TileStore, tiles: list[str]):
        self.store, self.tiles = store, tiles

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        tile = self.tiles[i]
        pre, post = model_inputs(self.store.pre(tile), self.store.post(tile))
        return torch.from_numpy(pre), torch.from_numpy(post), torch.from_numpy(self.store.target(tile)), tile


@dataclass
class EvalResult:
    pixel: PixelConfusion = field(default_factory=PixelConfusion)                 # all evaluated tiles
    pixel_by_split: dict = field(default_factory=dict)                            # split -> PixelConfusion
    buildings: list = field(default_factory=list)                                 # rows of BUILDING_COLUMNS
    tile_seconds: dict = field(default_factory=dict)                              # tile -> inference seconds

    def building_metrics(self, split: str = TEST, aggregator: Aggregator = Aggregator()) -> dict:
        rows = [r for r in self.buildings if r[3] == split]
        bc = BuildingConfusion()
        if rows:
            pred = aggregator.labels(np.array([r[PROBS] for r in rows]), np.array([r[VOTES] for r in rows]))
            bc.update([r[2] for r in rows], pred)
        return bc.summary()


def building_rows(labels: TileLabels, damage_probs: np.ndarray, split: TileSplit) -> list[tuple]:
    """Footprint summary (mean probabilities, votes, mean entropy) per usable building of a tile."""
    rows = []
    for b in labels.buildings:
        if split.usable(b.ann_id):
            s = footprint_summary(damage_probs, rasterize(b.polygon, labels.width, labels.height))
            rows.append((labels.tile_id, b.ann_id, b.label, split.split, *map(float, s.mean),
                         *map(int, s.votes), s.entropy))
    return rows


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model: torch.nn.Module, store: TileStore, tiles: list[str], manifest: SplitManifest,
             device: torch.device, amp: bool = False, workers: int = 2, log_every: int = 100,
             zero_pre: bool = False) -> EvalResult:
    """Full-tile inference without TTA (as in BRIGHT); pixel argmax over all 4 classes.

    zero_pre: the pre-event optical input is a zero tensor in the normalised space (RQ3 condition K4).
    """
    model.eval().to(device)
    loader = DataLoader(TileDataset(store, tiles), batch_size=1, num_workers=workers,
                        pin_memory=device.type == "cuda")
    res = EvalResult()
    for i, (pre, post, target, (tile,)) in enumerate(loader, 1):
        pre, post = pre.to(device, non_blocking=True), post.to(device, non_blocking=True)
        if zero_pre:
            pre = torch.zeros_like(pre)
        _sync(device)
        t0 = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(pre, post)["dam"]
        logits = logits[0].float()
        pred = logits.argmax(0).cpu().numpy()
        damage = torch.softmax(logits[1:], dim=0).cpu().numpy()  # background dropped, 3 classes renormalised
        _sync(device)
        res.tile_seconds[tile] = time.perf_counter() - t0
        target = target[0].numpy()
        res.pixel.update(target, pred)
        if tile in manifest:
            split = manifest[tile]
            res.pixel_by_split.setdefault(split.split, PixelConfusion()).update(target, pred)
            if store.has_labels(tile):
                res.buildings += building_rows(store.labels(tile), damage, split)
        if log_every and i % log_every == 0:
            print(f"  {i}/{len(tiles)} tiles, mean {np.mean(list(res.tile_seconds.values())):.3f} s/tile", flush=True)
    return res
