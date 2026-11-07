"""One round of fine-tuning on a sample plan (EXPERIMENT_PROTOCOL sections 2 and 3)."""
from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .masks import TileFootprints, training_target
from .sampling import CROP, Sample, bright_crop
from .tiles import TileStore, model_inputs

WEIGHT_DECAY, BATCH = 5e-3, 4   # BRIGHT's AdamW weight decay; the learning rate comes from the run config


def iterations(n_samples: int, batch: int = BATCH) -> int:
    if n_samples % batch:
        raise ValueError(f"{n_samples} samples is not a whole number of batches of {batch}")
    return n_samples // batch


def round_samples(n_labelled: int, epochs: int, cap: int = 20_000, batch: int = BATCH) -> int:
    """S = min(cap, E * N_L), rounded down to whole batches (EXPERIMENT_PROTOCOL section 3)."""
    return min(cap, epochs * n_labelled) // batch * batch


def augment(x: torch.Tensor, s: Sample) -> torch.Tensor:
    """BRIGHT's flips and rotation on a (..., H, W) tensor, in BRIGHT's order."""
    if s.flip_lr:
        x = torch.flip(x, dims=(-1,))
    if s.flip_ud:
        x = torch.flip(x, dims=(-2,))
    return torch.rot90(x, s.rot_k, dims=(-2, -1))


class PlannedCrops(Dataset):
    """Crops of a sample plan. Target: the round's training mask (Türkiye) or BRIGHT's label (source tiles)."""

    def __init__(self, store: TileStore, plan: list[Sample], opened: dict[str, frozenset[int]],
                 background: str = "include", crop: int = CROP, source_store: TileStore | None = None):
        self.store, self.plan, self.opened, self.background, self.crop = store, plan, opened, background, crop
        self.source_store = source_store or store            # source-event tiles may live in another dataset
        self._footprints: dict[str, TileFootprints] = {}   # per worker process

    def __len__(self) -> int:
        return len(self.plan)

    def _target(self, s: Sample) -> np.ndarray:
        if s.source:
            return self.source_store.target(s.tile)
        if s.tile not in self._footprints:
            self._footprints[s.tile] = TileFootprints(self.store.labels(s.tile))
        return training_target(self._footprints[s.tile], self.opened.get(s.tile, frozenset()), self.background)

    def __getitem__(self, i: int):
        s = self.plan[i]
        target = self._target(s)
        y0, x0 = (bright_crop(target, self.crop, np.random.default_rng(s.seed)) if s.source else (s.y0, s.x0))
        win = (slice(y0, y0 + self.crop), slice(x0, x0 + self.crop))
        store = self.source_store if s.source else self.store
        pre, post = store.pre(s.tile), store.post(s.tile)
        if pre.shape[:2] != target.shape or post.shape != target.shape:
            raise ValueError(f"{s.tile}: image and label sizes differ")
        pre, post = model_inputs(pre[win], post[win])
        tgt = torch.from_numpy(target[win].astype(np.int64))
        return augment(torch.from_numpy(pre), s), augment(torch.from_numpy(post), s), augment(tgt, s)


def loss_curve(losses: list[float], points: int = 20) -> list[float]:
    """Mean loss of equal consecutive segments of the batches, oldest first."""
    return [float(np.mean(s)) for s in np.array_split(losses, min(points, len(losses)))] if losses else []


def train_on_plan(model, loss_fn, optimizer, scaler, dataset: PlannedCrops, device: torch.device, *,
                  amp: bool, batch: int = BATCH, start_batch: int = 0, workers: int = 2,
                  on_batch: Callable[[int, float], None] | None = None) -> dict:
    """Optimizer steps over the plan from batch start_batch on; on_batch(batches_done, loss) after each step."""
    n_batches = iterations(len(dataset), batch)
    todo = list(range(start_batch * batch, len(dataset)))
    loader = DataLoader(torch.utils.data.Subset(dataset, todo), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda", drop_last=False)
    model.train().to(device)
    losses, t0, done = [], time.perf_counter(), start_batch
    for pre, post, target in loader:
        pre, post, target = (t.to(device, non_blocking=True) for t in (pre, post, target))
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(pre, post)
        loss = loss_fn(out, target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        done += 1
        losses.append(float(loss.detach()))
        if on_batch is not None:
            on_batch(done, losses[-1])
    if done != n_batches:
        raise RuntimeError(f"ran {done} of {n_batches} batches")
    return {"batches": done - start_batch, "loss_mean": float(np.mean(losses)) if losses else None,
            "loss_last": losses[-1] if losses else None, "finite": bool(np.isfinite(losses).all()),
            "loss_curve": loss_curve(losses), "seconds": round(time.perf_counter() - t0, 1)}
