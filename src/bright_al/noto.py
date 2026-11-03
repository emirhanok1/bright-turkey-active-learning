"""P1 on the Noto proxy target (EXPERIMENT_PROTOCOL section 4): zero-shot check and building aggregation decision."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .aggregation import METHODS, Aggregator, inverse_frequency_weights
from .evaluate import BUILDING_COLUMNS, PROBS, VOTES, evaluate
from .metrics import BuildingConfusion
from .splits import SplitManifest
from .tiles import TileStore

EVENT = "noto-earthquake"
PAPER_MIOU = {"damageformer": 36.37, "unet": 31.02}  # BRIGHT Table 10, Noto zero-shot (read from the PDF page)
DEFAULT_METHOD = "mean"
MARGIN = 0.01   # macro F1: an alternative replaces the default only if it is at least 1 point better
_TOL = 1e-9     # float slack for differences that are exactly one point


def vote_weights(pixel_counts_json: str | Path) -> tuple[float, float, float]:
    """'weighted' vote weights from the source-tile pixel counts (damage classes 1-3)."""
    counts = json.loads(Path(pixel_counts_json).read_text(encoding="utf-8"))["pixel_counts"]
    return inverse_frequency_weights(counts[1:4])


def without_buffer(manifest: SplitManifest) -> SplitManifest:
    """Every building with at least one pixel is usable: nothing is trained on Noto here, so no buffer is needed."""
    return SplitManifest({t: replace(manifest[t], buffer_ids=frozenset()) for t in manifest.tiles()}, manifest.sha256)


def aggregation_scores(rows: list[tuple], class_weights) -> dict[str, dict]:
    """Building metrics of every aggregation method over the same buildings (rows of BUILDING_COLUMNS)."""
    truth = [r[2] for r in rows]
    probs, votes = np.array([r[PROBS] for r in rows]), np.array([r[VOTES] for r in rows])
    scores = {}
    for m in METHODS:
        bc = BuildingConfusion()
        bc.update(truth, Aggregator(m, class_weights if m == "weighted" else None).labels(probs, votes))
        scores[m] = bc.summary()
    return scores


def choose_aggregation(macro_f1: dict[str, float], default: str = DEFAULT_METHOD, margin: float = MARGIN) -> str:
    """Protocol rule: the best alternative wins only if it beats the default by at least `margin`."""
    best = max((m for m in METHODS if m != default), key=lambda m: (macro_f1[m], -METHODS.index(m)))
    return best if macro_f1[best] - macro_f1[default] >= margin - _TOL else default


def zero_shot_miou(model: torch.nn.Module, store: TileStore, device: torch.device, workers: int = 2) -> dict:
    """Paper protocol on Noto: every tile with pixel labels, argmax over 4 classes, no TTA, fp32."""
    tiles = store.tile_ids(EVENT)
    res = evaluate(model, store, tiles, SplitManifest({}, ""), device, amp=False, workers=workers, log_every=0)
    return {"n_tiles": len(tiles), "miou_all_tiles": round(100 * res.pixel.miou(), 2),
            "iou_per_class": [round(100 * x, 2) for x in res.pixel.iou()]}


def aggregation_report(model: torch.nn.Module, arch: str, store: TileStore, manifest: SplitManifest,
                       device: torch.device, class_weights, out: str | Path, workers: int = 2) -> dict:
    """Zero-shot mIoU on all Noto tiles plus the aggregation decision on every building of the labelled tiles."""
    tiles = store.tile_ids(EVENT)
    res = evaluate(model, store, tiles, without_buffer(manifest), device, amp=False, workers=workers, log_every=0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res.buildings, columns=BUILDING_COLUMNS).to_csv(out / f"noto_buildings_{arch}.csv", index=False)
    scores = aggregation_scores(res.buildings, class_weights)
    miou = round(100 * res.pixel.miou(), 2)
    return {"arch": arch, "n_tiles": len(tiles), "miou_all_tiles": miou, "paper_miou": PAPER_MIOU.get(arch),
            "matches_paper": miou == PAPER_MIOU.get(arch), "n_buildings": len(res.buildings),
            "n_labelled_tiles": len({r[0] for r in res.buildings}), "vote_weights": list(class_weights),
            "scores": scores, "decision": choose_aggregation({m: s["macro_f1"] for m, s in scores.items()})}
