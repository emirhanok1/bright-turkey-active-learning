"""F3: GPU-hour estimate of the run matrix (docs/EXPERIMENT_PROTOCOL.md, section 9).

Default rates are those measured in the P0 smoke run on Kaggle (real crops, building summaries, pool pass with
features); --rates f2 uses the F2 pilot (docs/compute_pilot.md). Run: python scripts/estimate_gpu_hours.py [--epochs 10]
"""
import argparse
import sys

N_P = 84_668                                            # usable pool buildings (F1)
BUDGETS = [round(k / 100 * N_P) for k in (1, 2, 3, 4, 5)]  # labelled buildings after rounds 0..4
EXTRA_BUDGETS = [round(k / 100 * N_P) for k in (7.5, 10, 15, 20)]
NOTO_BUDGETS = BUDGETS[:3]                              # same absolute label counts as Türkiye 1-3 %
S_MAX = 20_000                                          # samples per round cap (5,000 iterations at batch 4)
WHOLE_POOL = N_P                                        # one epoch over the pool
WHOLE_POOL_EPOCHS = 3                                   # upper bound and RQ3 whole-pool runs (P0 decision, 4 Nov)
NOTO_SEEDS = 3                                          # seeds per P1 Noto setting (P0 decision, 4 Nov)
RQ2_SAMPLES = 80_000                                    # 10 % of BRIGHT's 50,000 iterations x batch 16

TRAIN_S = 0.9337 / 4                                    # s/sample: DamageFormer, fp16, batch 4, crop 640
EVAL_S = 812.1 / 1114                                   # s/tile, fp32 wall: test evaluation
POOL_S = 0.2049 + (812.1 / 1114 - 0.5267)               # s/tile, fp16 pool pass: GPU time + measured fp32 overhead
TEST_TILES, POOL_TILES, NOTO_TEST_TILES, NOTO_TILES = 220, 781, 14, 70  # Noto: P0 split, instance-labelled tiles
MARGIN, PAIR_SPEEDUP, WEEKLY_QUOTA_H = 1.3, 1.82, 30
# P0 smoke run, 3 Nov 2026 (T4, notebooks/p0_smoke.ipynb): 844 samples in 220.4 s; 220 test tiles in 199.0 s;
# pool pass + selection over 781 tiles in 226.6 s (entropy) and 285.5 s (k-center).
P0_RATES = {"TRAIN_S": 220.4 / 844, "EVAL_S": 199.0 / 220, "POOL_S": (226.6 + 285.5) / 2 / 781}


def per_round(n_labelled: int, epochs: int) -> int:
    """Training samples in one round: epochs over the labelled buildings, capped."""
    return min(S_MAX, epochs * n_labelled)


def rows(e: int) -> list[tuple[str, str, int, int, int]]:
    """(plan, experiment, training samples, evaluated test tiles, pool-pass tiles)."""
    arm_rounds = sum(per_round(n, e) for n in BUDGETS[1:])     # one arm, rounds 1-4 (round 0 is shared)
    cumulative = per_round(BUDGETS[0], e) + arm_rounds          # one arm, rounds 0-4
    core_seed = (per_round(BUDGETS[0], e) + 3 * arm_rounds, 13 * TEST_TILES, 7 * POOL_TILES)
    noto = lambda ep, runs: runs * sum(per_round(n, ep) for n in NOTO_BUDGETS)
    return [
        ("minimum", "P1 lower bound: zero-shot, test", 0, TEST_TILES, 0),
        ("minimum", "P1 upper bound: whole pool, 3 epochs x 3 seeds", 3 * WHOLE_POOL_EPOCHS * WHOLE_POOL,
         3 * TEST_TILES, 0),
        ("minimum", "P1 building aggregation: Noto-unseen model on Noto", 0, NOTO_TILES, 0),
        ("minimum", "P1 Noto proxy: 3 E x 2 rho x 3 seeds",
         sum(noto(ep, 2 * NOTO_SEEDS) for ep in (2, 5, 10)), 3 * 2 * NOTO_SEEDS * 3 * NOTO_TEST_TILES, 0),
        ("minimum", "P1 Noto background mask: 3 seeds", noto(e, NOTO_SEEDS), NOTO_SEEDS * 3 * NOTO_TEST_TILES, 0),
        ("minimum", "P1 Noto class-weighted loss: 3 seeds", noto(e, NOTO_SEEDS), NOTO_SEEDS * 3 * NOTO_TEST_TILES, 0),
        ("minimum", "P3 core: 3 arms x 3 seeds, 1->5 %", *(3 * x for x in core_seed)),
        ("X1", "Seeds 4 and 5", *(2 * x for x in core_seed)),
        ("X2", "Hybrid arm, 3 seeds", 3 * arm_rounds, 3 * 4 * TEST_TILES, 3 * 3 * POOL_TILES),
        ("X3", "RQ3 whole pool: K2, K3 x 3 epochs x 3 seeds", 6 * WHOLE_POOL_EPOCHS * WHOLE_POOL, 12 * TEST_TILES, 0),
        ("X4", "Budgets 7.5-20 %: 3 arms x 3 seeds",
         9 * sum(per_round(n, e) for n in EXTRA_BUDGETS), 9 * 4 * TEST_TILES, 3 * 2 * 4 * POOL_TILES),
        ("X5", "RQ2 reduced: 3 pools x 1 seed", 3 * (RQ2_SAMPLES + per_round(BUDGETS[-1], e)), 3 * 2 * TEST_TILES, 0),
        ("X6", "Retrain from start at 5 %: 3 arms x 3 seeds", 9 * cumulative, 9 * TEST_TILES, 0),
        ("X7", "RQ3 at 5 %: K1-K3 retrained x 3 seeds", 9 * cumulative, 12 * TEST_TILES, 0),
    ]


def hours(samples: int, test_tiles: int, pool_tiles: int) -> float:
    return (samples * TRAIN_S + test_tiles * EVAL_S + pool_tiles * POOL_S) / 3600


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10, help="epochs per round (E); 10 is the largest candidate")
    ap.add_argument("--rates", choices=("f2", "p0"), default="p0", help="per-sample and per-tile rates to use")
    args = ap.parse_args()
    e = args.epochs
    if args.rates == "p0":
        globals().update(P0_RATES)
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"E = {e}, rates {args.rates}, round cap {S_MAX:,} samples; budgets {BUDGETS}; extra {EXTRA_BUDGETS}")
    print("| Plan | Experiment | Training samples | T4 h | +30 % | Quota h (paired) | Cumulative quota h |")
    print("|---|---|---|---|---|---|---|")
    total = 0.0
    for plan, name, samples, test_tiles, pool_tiles in rows(e):
        h = hours(samples, test_tiles, pool_tiles)
        quota = h * MARGIN / PAIR_SPEEDUP
        total += quota
        print(f"| {plan} | {name} | {samples:,} | {h:.1f} | {h * MARGIN:.1f} | {quota:.1f} | {total:.1f} |")
    print(f"weekly quota {WEEKLY_QUOTA_H} h -> all rows: {total / WEEKLY_QUOTA_H:.1f} weeks")
    for ep in (2, 5, 10):
        core = next(r for r in rows(ep) if r[1].startswith("P3"))
        print(f"P3 core with E={ep}: {hours(*core[2:]):.1f} T4 h")


if __name__ == "__main__":
    main()
