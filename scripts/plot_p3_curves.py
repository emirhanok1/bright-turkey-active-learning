"""Learning curves of the P3 core experiment from outputs/p3_core/decision.json (written by p3_decision.py).

Destroyed-building recall from 1 % to 5 % of the pool: seed mean as a line, the seed range as a band, the upper bound
as a reference line. Reads only the summary written by our own script, so it runs without -I (matplotlib needs that).

  python scripts/plot_p3_curves.py [--upper-bound 0.322] [--out outputs/p3_core/curves.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BUDGETS = [1, 2, 3, 4, 5]
ARMS = {"random": ("Rastgele", "#6b6b6b"), "entropy": ("Entropi", "#d55e00"), "kcenter": ("k-merkez", "#0072b2")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", default="outputs/p3_core/decision.json", type=Path)
    ap.add_argument("--upper-bound", default=0.322, type=float, help="3-seed upper-bound recall (P1)")
    ap.add_argument("--out", default="outputs/p3_core/curves.png", type=Path)
    a = ap.parse_args()
    report = json.loads(a.decision.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.axhline(100 * a.upper_bound, color="#222222", ls="--", lw=1.2)
    ax.text(5.05, 100 * a.upper_bound, "Üst sınır\n(bütün havuz)", va="center", fontsize=9, color="#222222")
    ends = {}
    for arm, (label, colour) in ARMS.items():
        curves = 100 * np.array(list(report["metrics"][arm]["curve"].values()))     # seeds x budgets
        ax.fill_between(BUDGETS, curves.min(axis=0), curves.max(axis=0), color=colour, alpha=0.15, lw=0)
        mean = curves.mean(axis=0)
        ax.plot(BUDGETS, mean, color=colour, lw=2, marker="o", ms=5, label=label)
        ends[arm] = mean[-1]
    placed = []                                                     # end labels at least 1.8 points apart
    for arm in sorted(ends, key=ends.get, reverse=True):
        y = ends[arm] if not placed else min(ends[arm], placed[-1] - 1.8)
        placed.append(y)
        label, colour = ARMS[arm]
        ax.text(5.08, y, f"{label} {ends[arm]:.1f}".replace(".", ","), va="center", fontsize=9, color=colour)
    ax.set_xticks(BUDGETS, [f"%{b}\n({n:,} bina)".replace(",", ".")
                            for b, n in zip(BUDGETS, (847, 1693, 2540, 3387, 4233))])
    ax.set_xlim(0.8, 6.0)
    ax.set_ylim(0, 40)
    ax.set_ylabel("Yıkılmış bina duyarlılığı (%)")
    ax.set_xlabel("Etiket bütçesi (aday havuzunun yüzdesi)")
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
