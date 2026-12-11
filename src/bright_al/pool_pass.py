"""Pool pass: per-building mean entropy, class probabilities, votes and k-center features from one inference."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader

from .buildings import BuildingIndex
from .evaluate import TileDataset
from .masks import Footprint, TileFootprints
from .metrics import footprint_summary
from .models import FEATURE_CHANNELS, FEATURE_STRIDE, FeatureTap
from .selection import PoolScores
from .splits import POOL
from .tiles import TileStore


def cell_weights(fp: Footprint, stride: int = FEATURE_STRIDE) -> tuple[int, int, np.ndarray]:
    """Footprint mask average-pooled onto the feature grid: (cell row, cell col, weights) of its window.

    Equal to avg_pool2d(full tile mask, stride) restricted to the cells the footprint touches.
    """
    oy, ox = fp.y0 % stride, fp.x0 % stride
    h, w = oy + fp.mask.shape[0], ox + fp.mask.shape[1]
    padded = np.zeros((-(-h // stride) * stride, -(-w // stride) * stride), dtype=np.float32)
    padded[oy:h, ox:w] = fp.mask
    cells = padded.reshape(padded.shape[0] // stride, stride, padded.shape[1] // stride, stride).mean(axis=(1, 3))
    return fp.y0 // stride, fp.x0 // stride, cells


def building_feature(features: np.ndarray, fp: Footprint, stride: int = FEATURE_STRIDE) -> np.ndarray:
    """Area-weighted mean of a (C, h, w) feature map over a footprint, L2-normalised."""
    cy, cx, cells = cell_weights(fp, stride)
    window = features[:, cy:cy + cells.shape[0], cx:cx + cells.shape[1]]
    v = (window * cells).sum(axis=(1, 2)) / cells.sum()
    return v / max(float(np.linalg.norm(v)), 1e-12)


def check_feature_map(feat: torch.Tensor, tile_hw: tuple[int, int]) -> None:
    """Runtime guard on the k-center layer (EXPERIMENT_PROTOCOL section 5)."""
    expected = (FEATURE_CHANNELS, tile_hw[0] // FEATURE_STRIDE, tile_hw[1] // FEATURE_STRIDE)
    if tuple(feat.shape[1:]) != expected:
        raise RuntimeError(f"feature map {tuple(feat.shape[1:])}, expected {expected}")


@torch.inference_mode()
def pool_pass(model, store: TileStore, index: BuildingIndex, device: torch.device, *, features: bool,
              amp: bool = True, workers: int = 2, split: str = POOL) -> PoolScores:
    """Inference over every tile of a split with usable buildings; scores aligned with index.ids(split)."""
    pool = index.frame.loc[index.ids(split)]
    rows_by_tile = {t: g for t, g in pool.groupby("tile", sort=True)}
    loader = DataLoader(TileDataset(store, sorted(rows_by_tile)), batch_size=1, num_workers=workers,
                        pin_memory=device.type == "cuda")
    ids, ent, mean, votes, feats = [], [], [], [], []
    model.eval().to(device)
    for pre, post, _target, (tile,) in loader:
        pre, post = pre.to(device, non_blocking=True), post.to(device, non_blocking=True)
        tap = FeatureTap(model) if features else None
        with tap or nullcontext(), torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(pre, post)["dam"][0].float()
        damage = torch.softmax(logits[1:], dim=0).cpu().numpy()  # background dropped, 3 classes renormalised
        fmap = None
        if features:
            check_feature_map(tap.output, tuple(pre.shape[-2:]))
            fmap = tap.output[0].float().cpu().numpy()
        footprints = TileFootprints(store.labels(tile))
        for bid, ann_id in zip(rows_by_tile[tile].index, rows_by_tile[tile].ann_id):
            fp = footprints.by_id[ann_id]
            crop = (fp.y0, fp.x0, fp.mask)
            summary = footprint_summary(damage, crop)
            ids.append(bid)
            ent.append(summary.entropy)
            mean.append(summary.mean)
            votes.append(summary.votes)
            if features:
                feats.append(building_feature(fmap, fp))
    order = np.argsort(ids)
    return PoolScores(np.asarray(ids)[order], np.asarray(ent)[order],
                      np.stack(feats)[order].astype(np.float32) if features else None,
                      np.stack(mean)[order], np.stack(votes)[order])
