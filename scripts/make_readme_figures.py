"""README figures (English), drawn only from the saved run outputs under outputs/ (not in git).

  python scripts/make_readme_figures.py
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "img"
ARMS = ("random", "entropy", "kcenter")
NAME = {"random": "Random", "entropy": "Entropy", "kcenter": "k-center", "upper": "Upper bound",
        "matched_entropy": "Matched random (entropy's classes)", "matched_kcenter": "Matched random (k-center's classes)",
        "stratified": "Prediction-stratified random"}
COL = {"random": "#8A8F96", "entropy": "#D55E00", "kcenter": "#0072B2", "upper": "#2B2F36",
       "matched_entropy": "#D55E00", "matched_kcenter": "#0072B2", "stratified": "#6A4CE2"}
INK, MUTED, GRID = "#2B2F36", "#5F6670", "#E3E5E9"
N_TEST, N_DESTROYED, UPPER_RECALL = 26326, 450, 32.2

plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#B9BEC6", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False})


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def results(pattern):
    rows = []
    for p in glob.glob(str(ROOT / pattern)):
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        rows.append({"arm": r["arm"], "seed": r["seed"], "budget": r["round"] + 1,
                     "recall": 100 * r["recall_destroyed"], "precision": 100 * r["precision_destroyed"]})
    return pd.DataFrame(rows)


def ranked_hits(paths, k):
    """Cumulative destroyed buildings among the k most probable, one row per run."""
    out = []
    for p in sorted(paths):
        d = pd.read_csv(p, usecols=["label", "p_destroyed"]).sort_values("p_destroyed", ascending=False, kind="stable")
        out.append(np.cumsum(d.label.to_numpy()[:k] == 3))
    return np.array(out)


core = results("outputs/p3_core_s*/session1/*/runs/p3_core_s*/*/result_r*.json")
shared = core[core.budget == 1]                                   # round 0 is shared by every arm of a seed
core = pd.concat([core[core.budget > 1]] + [shared.assign(arm=a) for a in ARMS])
matched = results("outputs/p3_matched/session1/p3_matched/runs/p3_matched_s*/matched_*/result_r*.json")
strat = results("outputs/p3_stratified/session1/p3_stratified/runs/p3_stratified_s*/stratified/result_r*.json")
assert sorted(core.seed.unique()) == [0, 1, 2, 3, 4] and len(core) == 5 * 3 * 5
assert len(matched) == 3 * 2 * 4 and len(strat) == 3 * 4

# 1. learning curves
fig, ax = plt.subplots(figsize=(7.2, 4.0))
for arm in ARMS:
    g = core[core.arm == arm].groupby("budget").recall
    m, lo, hi = g.mean(), g.min(), g.max()
    off = {"random": -0.09, "entropy": 0.0, "kcenter": 0.09}[arm]
    ax.errorbar(m.index + off, m, yerr=[m - lo, hi - m], fmt="-o", color=COL[arm], lw=2, ms=6, elinewidth=1, capsize=3)
    dy = {"random": 0, "entropy": -1.3, "kcenter": 1.3}[arm]
    ax.text(5.2, m.iloc[-1] + dy, f"{NAME[arm]} {m.iloc[-1]:.1f}%", color=INK, va="center")
ax.axhline(UPPER_RECALL, color=INK, ls="--", lw=1.2)
ax.text(1.0, UPPER_RECALL + 1, f"Upper bound: whole pool labelled, {UPPER_RECALL}%", color=INK)
ax.set(xlabel="Labelled share of the candidate pool (budget)", ylabel="Destroyed-building recall (%)",
       xlim=(0.8, 6.3), ylim=(0, 37), title="Active learning pulls away from random selection as the budget grows")
ax.set_xticks([1, 2, 3, 4, 5], ["1%\n847", "2%\n1,693", "3%\n2,540", "4%\n3,387", "5%\n4,233"])
save(fig, "readme_learning_curves.png")

# 2. control arms: precision against recall at the 5 % budget
style = {"random": ("o", True), "entropy": ("o", True), "kcenter": ("o", True), "matched_entropy": ("^", False),
         "matched_kcenter": ("^", False), "stratified": ("s", True)}
pts = pd.concat([core[core.budget == 5], matched[matched.budget == 5], strat[strat.budget == 5]])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for f1 in (0.1, 0.2, 0.3, 0.4):                                  # iso-F1 curves
    p = np.linspace(f1 / 2 + 0.005, 0.6, 200)
    r = f1 * p / (2 * p - f1)
    ok = (r > 0) & (r < 0.6)
    ax.plot(100 * p[ok], 100 * r[ok], color=GRID, lw=1.2, zorder=1)
    ax.text(59, 100 * f1 * 0.59 / (2 * 0.59 - f1), f"F1 {f1:.1f}", color=MUTED, fontsize=8.5, va="center")
for arm, (mk, filled) in style.items():
    d = pts[pts.arm == arm]
    face = COL[arm] if filled else "white"
    ax.scatter(d.precision, d.recall, marker=mk, s=40, lw=1.3, edgecolor=COL[arm], facecolor=face, alpha=0.55, zorder=2)
    ax.scatter(d.precision.mean(), d.recall.mean(), marker=mk, s=150, lw=1.8, edgecolor=COL[arm], facecolor=face,
               zorder=3, label=NAME[arm])
ax.set(xlabel="Destroyed-building precision (%)", ylabel="Destroyed-building recall (%)", xlim=(0, 62), ylim=(0, 60),
       title="Matched random finds more, but with many more false alarms")
ax.legend(loc="upper right", fontsize=9)
save(fig, "readme_control_arms.png")

# 3. optical image on / off at test time (K1 vs K4)
k = json.loads((ROOT / "outputs/rq3_k4/report.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [2, 3]})
labels = ["Optical on (K1)", "Optical off (K4)"]
vals = [100 * np.mean(k[c]["recall_destroyed"]) for c in ("K1", "K4")]
axes[0].bar(labels, vals, color=["#0072B2", "#B9BEC6"], width=0.55)
for i, v in enumerate(vals):
    axes[0].text(i, v + 1, f"{v:.1f}%", ha="center", color=INK, fontweight="bold")
axes[0].set(ylabel="Destroyed-building recall (%)", ylim=(0, 40), title="The decision collapses")
for i, (lab, key) in enumerate((("AUC", "auc_destroyed"), ("AP", "ap_destroyed"))):
    a, b = np.mean(k["K1"][key]), np.mean(k["K4"][key])
    axes[1].bar(i - 0.17, a, 0.32, color="#0072B2", label=labels[0] if i == 0 else None)
    axes[1].bar(i + 0.17, b, 0.32, color="#B9BEC6", label=labels[1] if i == 0 else None)
    axes[1].text(i - 0.17, a + 0.02, f"{a:.3f}", ha="center", fontsize=9.5, color=INK)
    axes[1].text(i + 0.17, b + 0.02, f"{b:.3f}", ha="center", fontsize=9.5, color=INK)
axes[1].axhline(0.5, color=MUTED, ls=":", lw=1)
axes[1].text(1.45, 0.52, "random ranking AUC = 0.5", fontsize=8.5, color=MUTED, ha="right")
axes[1].set_xticks([0, 1], ["AUC (ranking)", "AP (top of the ranking)"])
axes[1].set(ylim=(0, 1.05), title="The ranking largely survives")
axes[1].legend(loc="upper right", fontsize=9)
save(fig, "readme_optical_off.png")

# 4. audit curve: destroyed buildings found among the k most probable
K = 1000
curves = {a: ranked_hits(glob.glob(str(ROOT / f"outputs/p3_core_s*/session1/*/runs/p3_core_s*/{a}/test_buildings_r4.csv")), K)
          for a in ARMS}
curves["upper"] = ranked_hits(glob.glob(str(ROOT / "outputs/rq3_k4/session1/p4_rq3_k4/K1_s*_test_buildings.csv")), K)
assert [len(curves[a]) for a in (*ARMS, "upper")] == [5, 5, 5, 3]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
kk = np.arange(1, K + 1)
for arm in ("upper", "kcenter", "entropy", "random"):
    c = curves[arm]
    ax.fill_between(kk, c.min(0), c.max(0), color=COL[arm], alpha=0.12, lw=0)
    ax.plot(kk, c.mean(0), color=COL[arm], lw=2)
    ax.text(K + 15, c.mean(0)[-1] + {"kcenter": 4, "entropy": -4}.get(arm, 0), f"{NAME[arm]} model {c.mean(0)[-1]:.0f}",
            color=INK, va="center")
ax.plot(kk, kk * N_DESTROYED / N_TEST, color=MUTED, ls="--", lw=1.2)
ax.text(K + 15, K * N_DESTROYED / N_TEST, f"Random inspection {K * N_DESTROYED / N_TEST:.0f}", color=MUTED, va="center")
ax.axvline(100, color=MUTED, lw=0.8, ls=":")
ax.set(xlim=(0, K * 1.42), ylim=(0, None), xlabel="Buildings inspected, most probable first",
       ylabel="Destroyed buildings found", title="Starting from the model's list finds far more destroyed buildings")
save(fig, "readme_audit_curve.png")
print("first 100:", {a: round(float(curves[a].mean(0)[99]), 1) for a in curves})


# 5-6. flow diagrams (plain boxes and arrows, so they render everywhere)
def box(ax, x, y, text, w=2.3, h=0.9, fill="#F2F4F7", edge="#B9BEC6", bold=False):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                                   facecolor=fill, edgecolor=edge, lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=10, color=INK, fontweight="bold" if bold else "normal")


def arrow(ax, a, b, **kw):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4, shrinkA=0, shrinkB=0, **kw))


def canvas(w, h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    return fig, ax


fig, ax = canvas(11, 2.6, (0, 13.6), (0, 3))
box(ax, 1.3, 2.15, "Pre-event\noptical image", fill="#E6F0F8", edge="#0072B2")
box(ax, 1.3, 0.85, "Post-event\nSAR image", fill="#E6F0F8", edge="#0072B2")
box(ax, 4.2, 1.5, "DamageFormer\n(two-branch Swin\nTransformer)", w=2.6, h=1.3, bold=True)
box(ax, 7.0, 1.5, "Per-pixel probabilities\nintact / damaged /\ndestroyed", w=2.5, h=1.3)
box(ax, 9.9, 1.5, "Weighted vote\ninside each\nbuilding footprint", h=1.3)
box(ax, 12.5, 1.5, "One label\nper building", w=1.9, fill="#FBE9DF", edge="#D55E00", bold=True)
arrow(ax, (2.45, 2.0), (2.9, 1.7))
arrow(ax, (2.45, 1.0), (2.9, 1.3))
for a, b in ((5.5, 5.75), (8.25, 8.75), (11.05, 11.55)):
    arrow(ax, (a, 1.5), (b, 1.5))
save(fig, "readme_model.png")

fig, ax = canvas(11, 3.4, (0, 13.6), (0, 4))
box(ax, 1.4, 2.9, "Label 847 random\nbuildings (1%)", w=2.4, fill="#E6F0F8", edge="#0072B2")
box(ax, 4.5, 2.9, "Fine-tune\nthe model", w=2.2, bold=True)
box(ax, 7.6, 2.9, "Score every unlabelled\npool building", w=2.6)
box(ax, 11.2, 2.9, "Select ~847 buildings\nrandom / entropy / k-center", w=3.5, fill="#FBE9DF", edge="#D55E00")
box(ax, 7.6, 0.9, "Reveal their labels\n(budget +1%)", w=2.6)
box(ax, 4.5, 0.9, "Evaluate on the\nfixed test blocks", w=2.2, fill="#EEF0F3")
arrow(ax, (2.6, 2.9), (3.4, 2.9))
arrow(ax, (5.6, 2.9), (6.3, 2.9))
arrow(ax, (8.9, 2.9), (9.45, 2.9))
arrow(ax, (11.2, 2.45), (8.9, 1.05), connectionstyle="arc3,rad=-0.25")
arrow(ax, (6.7, 1.35), (5.2, 2.45), connectionstyle="arc3,rad=0.2")
arrow(ax, (4.5, 2.45), (4.5, 1.35), ls="--")
ax.text(12.6, 0.9, "4 rounds:\n1% → 5%\n(4,233 buildings)", ha="center", va="center", fontsize=9.5, color=MUTED)
save(fig, "readme_al_loop.png")
