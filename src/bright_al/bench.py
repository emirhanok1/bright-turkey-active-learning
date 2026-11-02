"""Training-step and checkpoint timings for the F2 compute pilot; also a CLI for one-process-per-GPU runs."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import save_state
from .models import BrightLoss, build, load_checkpoint
from .tiles import TileStore, model_inputs

LR, WEIGHT_DECAY = 1e-4, 5e-3  # BRIGHT's AdamW settings


def gpu_tiles(store: TileStore, tiles: list[str], device: torch.device) -> tuple[torch.Tensor, ...]:
    """Stack full tiles on the device; crops are cut from them each step, so timing excludes disk I/O."""
    pre, post, target = [], [], []
    for t in tiles:
        p, s = model_inputs(store.pre(t), store.post(t))
        pre.append(p)
        post.append(s)
        target.append(store.target(t).astype(np.int64))
    return tuple(torch.from_numpy(np.stack(x)).to(device) for x in (pre, post, target))


def random_crops(src: tuple, batch: int, crop: int, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
    n, h, w = src[2].shape
    idx = torch.randint(n, (batch,), generator=gen).tolist()
    ys = torch.randint(h - crop + 1, (batch,), generator=gen).tolist()
    xs = torch.randint(w - crop + 1, (batch,), generator=gen).tolist()
    return tuple(torch.stack([t[i, ..., y:y + crop, x:x + crop] for i, y, x in zip(idx, ys, xs)]) for t in src)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_steps(model, loss_fn, src, *, batch: int, crop: int, steps: int, warmup: int, amp: bool,
                device: torch.device, seed: int = 0):
    """warmup + steps AdamW steps on random crops; returns (stats, optimizer, scaler)."""
    model.train().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    gen = torch.Generator().manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    losses, t0 = [], time.perf_counter()
    for i in range(warmup + steps):
        if i == warmup:
            _sync(device)
            t0 = time.perf_counter()
        pre, post, target = random_crops(src, batch, crop, gen)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(pre, post)
        loss = loss_fn(out, target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.detach())
    _sync(device)
    sec = (time.perf_counter() - t0) / max(steps, 1)
    loss_values = torch.stack(losses).float().cpu().numpy()
    stats = {"batch": batch, "crop": crop, "amp": amp, "steps": steps, "s_per_iter": round(sec, 4),
             "samples_per_s": round(batch / sec, 2),
             "peak_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else None,
             "loss_first": float(loss_values[0]), "loss_last": float(loss_values[-1]),
             "loss_finite": bool(np.isfinite(loss_values).all())}
    return stats, optimizer, scaler


def fresh_model(arch: str, bright_root, ckpt):
    model = build(arch, bright_root)
    load_checkpoint(model, ckpt)
    return model


def _timed_run(arch, bright_root, ckpt, src, device, **kw) -> dict:
    """One run in its own frame, so model and optimizer memory is released on return."""
    try:
        stats = train_steps(fresh_model(arch, bright_root, ckpt), BrightLoss(bright_root), src, device=device, **kw)[0]
        return {"arch": arch, "status": "ok", **stats}
    except torch.cuda.OutOfMemoryError:
        return {"arch": arch, "status": "oom", "batch": kw["batch"], "crop": kw["crop"], "amp": kw["amp"]}


def sweep(arch, bright_root, ckpt, src, device, batches=(16, 8, 4), amps=(False, True),
          crop: int = 640, steps: int = 20, warmup: int = 5) -> list[dict]:
    results = []
    for amp in amps:
        for batch in batches:
            results.append(_timed_run(arch, bright_root, ckpt, src, device, batch=batch, crop=crop,
                                      steps=steps, warmup=warmup, amp=amp))
            print(results[-1], flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def checkpoint_timing(arch, bright_root, ckpt, src, device, path: Path, *, batch: int, amp: bool,
                      crop: int = 640, steps: int = 10) -> dict:
    """Trains a few steps, writes a full resumable state and times the save and a weights_only load."""
    model = fresh_model(arch, bright_root, ckpt)
    stats, optimizer, scaler = train_steps(model, BrightLoss(bright_root), src, batch=batch, crop=crop,
                                           steps=steps, warmup=0, amp=amp, device=device)
    t0 = time.perf_counter()
    save_state(path, model, optimizer, scaler, steps, np.random.default_rng(0),
               extra={"arch": arch, "batch": batch, "amp": amp, "crop": crop, "loss_last": stats["loss_last"]})
    save_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    torch.load(path, map_location="cpu", weights_only=True)
    return {"arch": arch, "size_mb": round(path.stat().st_size / 1e6, 1), "save_s": round(save_s, 2),
            "load_s": round(time.perf_counter() - t0, 2), "steps_done": steps}


def main() -> None:
    ap = argparse.ArgumentParser(description="Time training steps on the visible GPU.")
    ap.add_argument("--arch", default="damageformer")
    ap.add_argument("--bright-root", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tiles", required=True, help="comma-separated tile ids")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=640)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    src = gpu_tiles(TileStore(Path(args.data)), args.tiles.split(","), device)
    stats = _timed_run(args.arch, args.bright_root, args.ckpt, src, device, batch=args.batch, crop=args.crop,
                       steps=args.steps, warmup=args.warmup, amp=args.amp)
    stats["gpu"] = torch.cuda.get_device_name(0)
    Path(args.out).write_text(json.dumps(stats))


if __name__ == "__main__":
    main()
