"""F2 compute pilot: the steps called from notebooks/f2_pilot.ipynb and f2_resume_check.ipynb."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .bench import checkpoint_timing, gpu_tiles, random_crops, sweep
from .checkpoint import load_state
from .evaluate import BUILDING_COLUMNS, PROBS, evaluate
from .models import BrightLoss, build, load_checkpoint
from .splits import POOL, TEST, SplitManifest
from .tiles import TileStore

PAPER_MIOU = {"damageformer": 37.20, "unet": 37.82}  # BRIGHT Table 10, Turkey zero-shot (verified at source)
_CKPT_NAME = {"damageformer": "DamageFormer", "unet": "UNet"}
EXPECTED_TILES = {"turkey-earthquake": 1114, "noto-earthquake": 79}
TARGET_EVENT = "turkey-earthquake"
BENCH_TILES = 8  # pool tiles held on the GPU for training timings


@dataclass(frozen=True)
class PilotContext:
    data: Path
    bright_root: Path
    manifest: SplitManifest
    out: Path
    device: torch.device

    @property
    def store(self) -> TileStore:
        return TileStore(self.data)

    def checkpoint(self, arch: str, event: str = TARGET_EVENT) -> Path:
        return self.data / "checkpoints" / f"ckpt_{_CKPT_NAME[arch]}_cross_event_zeroshot_{event}.pth"

    def bench_tiles(self) -> list[str]:
        return self.manifest.tiles(POOL)[:BENCH_TILES]


def find_data_root(base: str | Path = "/kaggle/input") -> Path:
    """The attached dataset built by notebooks/f2_data_prep.ipynb (identified by its provenance.json)."""
    for p in sorted(Path(base).rglob("provenance.json")):
        if (p.parent / "pre-event").is_dir() and (p.parent / "target").is_dir():
            if json.loads(p.read_text())["tiles"] != EXPECTED_TILES:
                raise ValueError(f"{p}: unexpected tile counts")
            return p.parent
    raise FileNotFoundError(f"no BRIGHT dataset with provenance.json under {base}")


def environment(ctx: PilotContext, commits: dict) -> dict:
    import torchvision

    n = torch.cuda.device_count()
    return {**commits, "manifest_sha256": ctx.manifest.sha256, "python": sys.version.split()[0],
            "torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpus": [torch.cuda.get_device_name(i) for i in range(n)],
            "gpu_mem_gb": [round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1) for i in range(n)],
            "arch_list": torch.cuda.get_arch_list() if n else [], "cpus": os.cpu_count(),
            "dev_shm_gb": round(shutil.disk_usage("/dev/shm").total / 1e9, 1) if Path("/dev/shm").exists() else None,
            "kaggle_image": os.environ.get("KAGGLE_DOCKER_IMAGE", "unknown"), "data": str(ctx.data)}


def load_zero_shot(ctx: PilotContext, arch: str) -> torch.nn.Module:
    model = build(arch, ctx.bright_root)
    load_checkpoint(model, ctx.checkpoint(arch))
    return model


def zero_shot_report(ctx: PilotContext, model: torch.nn.Module, arch: str, tiles: list[str],
                     amp_sample: int = 100, workers: int = 2) -> dict:
    """Paper-protocol pixel mIoU, building metrics on our split, timings, and fp16-vs-fp32 agreement."""
    t0 = time.perf_counter()
    res = evaluate(model, ctx.store, tiles, ctx.manifest, ctx.device, amp=False, workers=workers)
    wall = time.perf_counter() - t0
    pd.DataFrame(res.buildings, columns=BUILDING_COLUMNS).to_csv(ctx.out / f"zeroshot_buildings_{arch}.csv", index=False)
    report = {"miou_all_tiles": round(100 * res.pixel.miou(), 2), "n_tiles": len(tiles),
              "paper_miou": PAPER_MIOU.get(arch), "iou_per_class_all": [round(100 * x, 2) for x in res.pixel.iou()],
              "miou_by_split": {k: round(100 * v.miou(), 2) for k, v in res.pixel_by_split.items()},
              "building_test": res.building_metrics(TEST),
              "seconds_per_tile_mean": round(float(np.mean(list(res.tile_seconds.values()))), 4),
              "pool_pass_gpu_seconds": round(sum(s for t, s in res.tile_seconds.items()
                                                 if t in ctx.manifest and ctx.manifest[t].split == POOL), 1),
              "wall_seconds": round(wall, 1)}
    evaluated = set(tiles)
    sample = [t for t in ctx.manifest.tiles(POOL) if t in evaluated][:amp_sample]
    if sample:
        fast = evaluate(model, ctx.store, sample, ctx.manifest, ctx.device, amp=True, workers=workers, log_every=0)
        in_sample = set(sample)
        fp32 = {(r[0], r[1]): int(np.argmax(r[PROBS])) for r in res.buildings if r[0] in in_sample}
        agree = [fp32[(r[0], r[1])] == int(np.argmax(r[PROBS])) for r in fast.buildings]
        report["amp_inference"] = {"tiles": len(sample),
                                   "seconds_per_tile_mean": round(float(np.mean(list(fast.tile_seconds.values()))), 4),
                                   "building_label_agreement_with_fp32": round(float(np.mean(agree)), 4) if agree else None}
    return report


def train_sweep(ctx: PilotContext, archs=("damageformer", "unet"), **kw) -> list[dict]:
    src = gpu_tiles(ctx.store, ctx.bench_tiles(), ctx.device)
    return [r for arch in archs for r in sweep(arch, ctx.bright_root, ctx.checkpoint(arch), src, ctx.device, **kw)]


def best_setting(runs: list[dict], arch: str = "damageformer") -> dict:
    """Fastest per sample among settings that fit in memory."""
    ok = [r for r in runs if r["arch"] == arch and r["status"] == "ok"]
    if not ok:
        raise RuntimeError(f"every {arch} setting ran out of memory")
    best = min(ok, key=lambda r: r["s_per_iter"] / r["batch"])
    return {k: best[k] for k in ("arch", "batch", "amp", "crop", "s_per_iter", "samples_per_s", "peak_mem_gb")}


def checkpoint_report(ctx: PilotContext, setting: dict) -> dict:
    src = gpu_tiles(ctx.store, ctx.bench_tiles(), ctx.device)
    return checkpoint_timing(setting["arch"], ctx.bright_root, ctx.checkpoint(setting["arch"]), src, ctx.device,
                             ctx.out / f"resume_{setting['arch']}.pt", batch=setting["batch"], amp=setting["amp"],
                             crop=setting["crop"])


def two_gpu_report(ctx: PilotContext, setting: dict, package_src: Path) -> dict:
    """The same training setting as one process alone (GPU 1) and as two concurrent processes (GPU 0 and 1)."""
    if torch.cuda.device_count() < 2:
        return {"skipped": "only one GPU visible"}

    def run(gpus: list[int]) -> tuple[list[dict], float]:
        cmd = [sys.executable, "-m", "bright_al.bench", "--arch", setting["arch"], "--bright-root", str(ctx.bright_root),
               "--data", str(ctx.data), "--ckpt", str(ctx.checkpoint(setting["arch"])),
               "--tiles", ",".join(ctx.bench_tiles()), "--batch", str(setting["batch"]), "--crop", str(setting["crop"])]
        cmd += ["--amp"] if setting["amp"] else []
        t0, procs = time.perf_counter(), []
        for g in gpus:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": str(package_src)}
            procs.append(subprocess.Popen(cmd + ["--out", str(ctx.out / f"bench_gpu{g}_of{len(gpus)}.json")], env=env,
                                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        logs = [p.communicate()[0] for p in procs]
        for g, p, log in zip(gpus, procs, logs):
            if p.returncode:
                raise RuntimeError(f"GPU {g}: {log[-1500:]}")
        wall = time.perf_counter() - t0
        return [json.loads((ctx.out / f"bench_gpu{g}_of{len(gpus)}.json").read_text()) for g in gpus], wall

    try:  # GPU 0 also holds the notebook's CUDA context, so it has slightly less free memory
        (alone,), alone_wall = run([1])
        together, together_wall = run([0, 1])
    except RuntimeError as e:
        return {"error": str(e)}
    return {"alone_gpu1": alone, "together": together, "alone_wall_s": round(alone_wall, 1),
            "together_wall_s": round(together_wall, 1),
            "throughput_ratio": round(sum(r["samples_per_s"] for r in together) / alone["samples_per_s"], 2)}


def resume_report(ctx: PilotContext, state_path: Path, extra_steps: int = 5) -> dict:
    """Continue training from a state written by an earlier Kaggle run and check that it resumes cleanly."""
    payload = torch.load(state_path, map_location="cpu", weights_only=True)
    arch, batch, amp, crop = (payload["extra"][k] for k in ("arch", "batch", "amp", "crop"))
    model = build(arch, ctx.bright_root).to(ctx.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-3)
    scaler = torch.amp.GradScaler(ctx.device.type, enabled=amp)
    step, extra = load_state(state_path, model, optimizer, scaler, np.random.default_rng())
    restored = {int(s["step"]) for s in optimizer.state_dict()["state"].values()}
    src = gpu_tiles(ctx.store, ctx.bench_tiles(), ctx.device)
    loss_fn, gen, losses = BrightLoss(ctx.bright_root), torch.Generator().manual_seed(step), []
    model.train()
    for _ in range(extra_steps):
        pre, post, target = random_crops(src, batch, crop, gen)
        with torch.autocast(ctx.device.type, dtype=torch.float16, enabled=amp):
            out = model(pre, post)
        loss = loss_fn(out, target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach()))
    after = {int(s["step"]) for s in optimizer.state_dict()["state"].values()}
    return {"resumed_from_step": step, "optimizer_step_restored": sorted(restored), "saved_loss_last": extra["loss_last"],
            "losses_after_resume": losses, "optimizer_step_after": sorted(after),
            "ok": restored == {step} and after == {step + extra_steps} and bool(np.isfinite(losses).all())}


def save(results: dict, ctx: PilotContext, name: str = "f2_results.json") -> None:
    (ctx.out / name).write_text(json.dumps(results, indent=2))
