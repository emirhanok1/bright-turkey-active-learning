"""P1 on the Noto proxy target (EXPERIMENT_PROTOCOL section 4): zero-shot check and building aggregation decision."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .aggregation import METHODS, Aggregator, inverse_frequency_weights
from .config import DEFAULT_LR
from .evaluate import BUILDING_COLUMNS, PROBS, VOTES, evaluate
from .metrics import BuildingConfusion, class_auc, recall_at_share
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


# ---- P1 proxy experiments: E x rho grid, then background, then loss weights (protocol section 4) ----------------
NOTO_BUDGETS = (847, 1693, 2540)        # same absolute label counts as Türkiye 1-3 %
PROXY_EPOCHS, PROXY_RHOS, PROXY_SEEDS = (2, 5, 10), (0.0, 0.5), (0, 1, 2)
DECISION_ROUND = 2                      # third round, N_L = 2,540
TRAINING_MARGIN = 0.02                  # destroyed recall: a costlier or non-default option needs 2 points more
RUN_KEYS = ("run_id", "seed", "epochs", "rho", "background", "loss_weighted", "lr")
# Decisions frozen on the proxy (protocol section 4, 7-9 Nov 2026); the Türkiye runs take them as they are
FROZEN = {"epochs": 2, "rho": 0.5, "background": "include", "aggregation": "weighted", "loss_class_weights": None, "lr": 1e-5}


def proxy_config(seed: int, epochs: int, rho: float, paths: dict, *, aggregation: str = DEFAULT_METHOD,
                 class_weights=None, background: str = "include", loss_class_weights=None, lr: float = DEFAULT_LR,
                 workers: int = 2) -> dict:
    """One Noto proxy run (random arm, 3 rounds) as a YAML-ready dict, validated by RunConfig."""
    from .config import RunConfig
    tag = (f"E{epochs}_rho{rho:g}_{background}" + ("_lossw" if loss_class_weights is not None else "")
           + ("" if lr == DEFAULT_LR else f"_lr{lr:g}"))
    cfg = {"experiment": f"p1_noto_{tag}", "seed": seed, "arms": ["random"], "epochs": epochs, "rho": rho,
           "background": background, "aggregation": aggregation, "class_weights": class_weights,
           "loss_class_weights": None if loss_class_weights is None else list(loss_class_weights), "lr": lr,
           "budgets_abs": list(NOTO_BUDGETS), "workers": workers, "paths": dict(paths)}
    RunConfig.from_dict(cfg)
    return cfg


def proxy_cost(cfg: dict) -> int:
    """Training samples of the run (rounds 0-2), the balance key of the session runner."""
    from .training import round_samples
    return sum(round_samples(n, cfg["epochs"], 20_000, 4) for n in NOTO_BUDGETS)


def zero_shot_test(model: torch.nn.Module, store: TileStore, manifest: SplitManifest, device: torch.device,
                   aggregator: Aggregator, workers: int = 2, predictions_csv: str | Path | None = None) -> dict:
    """Building metrics of the untrained model on the Noto test tiles, the worsening baseline; optionally saves its predictions."""
    from .splits import TEST
    res = evaluate(model, store, manifest.tiles(TEST), manifest, device, amp=False, workers=workers, log_every=0)
    if predictions_csv is not None:
        pd.DataFrame(res.buildings, columns=BUILDING_COLUMNS).to_csv(predictions_csv, index=False)   # only test tiles were evaluated
    return res.building_metrics(TEST, aggregator)


def prefer_cheaper(scores: dict, order: list, margin: float = TRAINING_MARGIN):
    """First option in cost/default order whose score is less than `margin` below the best score."""
    best = max(scores.values())
    return next(k for k in order if best - scores[k] < margin - _TOL)


def _round_means(frame: pd.DataFrame, seeds=PROXY_SEEDS, round_: int = DECISION_ROUND, **fixed) -> pd.DataFrame:
    sub = frame[frame["round"] == round_]
    sub = sub.assign(lr=sub["lr"].fillna(DEFAULT_LR) if "lr" in sub else DEFAULT_LR)   # older results carry no lr
    for col, value in fixed.items():
        sub = sub[sub[col] == value]
    g = sub.groupby(["epochs", "rho", "background", "loss_weighted", "lr"])
    out = g.agg(recall=("recall_destroyed", "mean"), seeds=("seed", lambda s: tuple(sorted(s))))
    bad = out[out.seeds != tuple(sorted(seeds))]
    if len(bad):
        raise ValueError(f"settings without exactly seeds {tuple(seeds)} at round {round_}:\n{bad}")
    return out


def decide_grid(frame: pd.DataFrame, seeds=PROXY_SEEDS) -> dict:
    """E and rho from the grid: the cheapest E (then rho = 0) whose mean recall is within 2 points of the best."""
    means = _round_means(frame, seeds, background="include", loss_weighted=False)
    scores = {(int(e), float(r)): float(v) for (e, r, *_), v in means.recall.items()}
    missing = {(e, r) for e in PROXY_EPOCHS for r in PROXY_RHOS} - set(scores)
    if missing:
        raise ValueError(f"grid cells missing: {sorted(missing)}")
    epochs, rho = prefer_cheaper(scores, [(e, r) for e in PROXY_EPOCHS for r in PROXY_RHOS])
    return {"epochs": epochs, "rho": rho, "scores": {f"E{e}_rho{r:g}": s for (e, r), s in scores.items()}}


def decide_option(frame: pd.DataFrame, column: str, default, alternative, seeds=PROXY_SEEDS, **fixed) -> dict:
    """Default against one alternative under fixed settings: the alternative needs 2 points more recall."""
    means = _round_means(frame, seeds, **fixed).reset_index()
    scores = {v: float(means.loc[means[column] == v, "recall"].iloc[0]) for v in (default, alternative)}
    return {column: prefer_cheaper(scores, [default, alternative]), "scores": scores}


def decision_frame(table: pd.DataFrame, method: str) -> pd.DataFrame:
    """An aggregation table as decide_option's input: round-2 destroyed recall under the frozen aggregation method."""
    return table.assign(round=DECISION_ROUND, recall_destroyed=table[f"recall_{method}"])


def worsening(frame: pd.DataFrame, zero_shot: dict, **setting) -> list[dict]:
    """Rounds where the chosen setting's seed-mean destroyed recall or macro F1 falls below the untrained model."""
    sub = frame
    for col, value in setting.items():
        sub = sub[sub[col] == value]
    by_round = sub.groupby("round")[["recall_destroyed", "macro_f1"]].mean()
    return [{"round": int(r), **{k: float(v) for k, v in row.items()}} for r, row in by_round.iterrows()
            if row.recall_destroyed < zero_shot["recall_destroyed"] or row.macro_f1 < zero_shot["macro_f1"]]


def aggregation_table(runs_dir: str | Path, class_weights, round_: int = DECISION_ROUND) -> pd.DataFrame:
    """Macro F1 and destroyed recall of every aggregation method, per finished run, from its saved test predictions."""
    rows = []
    for meta, preds in _saved_predictions(runs_dir, round_):
        scores = aggregation_scores(list(preds[list(BUILDING_COLUMNS)].itertuples(index=False, name=None)), class_weights)
        rows.append({**meta, **{m: s["macro_f1"] for m, s in scores.items()},
                     **{f"recall_{m}": s["recall_destroyed"] for m, s in scores.items()}})
    return pd.DataFrame(rows, columns=[*RUN_KEYS, *METHODS, *(f"recall_{m}" for m in METHODS)])  # columns even if empty


def ranking_table(runs_dir: str | Path, share: float, round_: int = DECISION_ROUND) -> pd.DataFrame:
    """Threshold-free supporting metrics per finished run (protocol section 4); they decide nothing."""
    rows = [{**meta, "auc_destroyed": class_auc(preds["label"], preds["p_destroyed"]),
             "auc_damaged": class_auc(preds["label"], preds["p_damaged"], label=2),
             "recall_at_share": recall_at_share(preds["label"], preds["p_destroyed"], share)}
            for meta, preds in _saved_predictions(runs_dir, round_)]
    return pd.DataFrame(rows, columns=[*RUN_KEYS, "auc_destroyed", "auc_damaged", "recall_at_share"])


def _saved_predictions(runs_dir: str | Path, round_: int):
    """(run settings, test predictions) of every run with a result at this round."""
    for result in sorted(Path(runs_dir).glob(f"*/random/result_r{round_}.json")):
        meta = {"lr": DEFAULT_LR, **json.loads(result.read_text(encoding="utf-8"))}   # results before 8 Nov carry no lr
        yield {k: meta[k] for k in RUN_KEYS}, pd.read_csv(result.with_name(f"test_buildings_r{round_}.csv"))


def retest_aggregation(table: pd.DataFrame, seeds=PROXY_SEEDS, **setting) -> dict:
    """The aggregation decision on a fine-tuned setting: seed-mean macro F1, same one-point rule as choose_aggregation."""
    sub = table
    for col, value in setting.items():
        sub = sub[sub[col] == value]
    if sorted(sub.seed) != sorted(seeds):
        raise ValueError(f"need exactly seeds {tuple(seeds)} for {setting}, got {sorted(sub.seed)}")
    macro_f1 = {m: float(sub[m].mean()) for m in METHODS}
    return {"decision": choose_aggregation(macro_f1), "macro_f1": macro_f1}
