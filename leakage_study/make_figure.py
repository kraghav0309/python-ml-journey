"""Create the README figure.  Run:  python make_figure.py"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#cccccc", "xtick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
leaky, honest = [], []
for seed in range(20):
    rng = np.random.RandomState(seed)
    X, y = rng.normal(size=(100, 500)), rng.randint(0, 2, 100)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    leaky.append(cross_val_score(LogisticRegression(),
                                 SelectKBest(f_classif, k=10).fit_transform(X, y), y, cv=cv).mean())
    honest.append(cross_val_score(Pipeline([("select", SelectKBest(f_classif, k=10)),
                                            ("model", LogisticRegression())]), X, y, cv=cv).mean())

rng = np.random.RandomState(1)
fig, ax = plt.subplots(figsize=(9, 3))
for row, (label, vals, color) in enumerate([("Honest (Pipeline)", honest, BLUE),
                                            ("Leaky (select, then CV)", leaky, ORANGE)]):
    ax.scatter(vals, row + rng.uniform(-0.1, 0.1, len(vals)), s=50, color=color,
               edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(0.29, row, label, ha="right", va="center", color=INK)
    ax.text(np.mean(vals), row + 0.32, f"mean {np.mean(vals):.2f}", ha="center", color=INK, fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
ax.axvline(0.5, color=INK2, linestyle="--", linewidth=1)
ax.text(0.5, -0.65, "chance (no signal exists)", ha="center", color=INK2, fontsize=10,
        bbox=dict(facecolor="white", edgecolor="none", pad=2))
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(0.3, 0.9); ax.set_ylim(-0.8, 1.6)
ax.set_xlabel("Cross-validated accuracy on pure noise (one dot per random seed, 20 seeds)")
ax.set_title("Leakage invents ~25 points of accuracy from nothing", loc="left", color=INK, fontsize=12)
fig.text(0.01, 0.01, "Synthetic data", color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig("figures/leaky_vs_honest.png", dpi=160); plt.close(fig)
print("saved figures/leaky_vs_honest.png")
