"""Create the two README figures.  Run:  python make_figures.py"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import precision_score, recall_score
from data import load_data

BLUE, GREY, INK, INK2 = "#257de0", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False})

X_train, X_test, y_train, y_test = load_data()

# ---- Figure 1: the ranking problem (plain model, test set) ----
probs = LogisticRegression().fit(X_train, y_train).predict_proba(X_test)[:, 1]
rng = np.random.RandomState(0)
fig, ax = plt.subplots(figsize=(9, 3.2))
for row, (label, mask, color) in enumerate([("Healthy (190)", y_test == 0, GREY),
                                            ("Infected (10)", y_test == 1, BLUE)]):
    ax.scatter(probs[mask], row + rng.uniform(-0.12, 0.12, mask.sum()), s=42,
               color=color, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(-0.02, row, label, ha="right", va="center", color=INK)
for t in (0.2, 0.5):
    ax.axvline(t, color=INK2, linestyle="--", linewidth=1, zorder=1)
    ax.text(t, 1.45, f"threshold {t}", ha="center", color=INK2, fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))
missed = probs[(y_test == 1) & (probs < 0.5)][0]
ax.annotate(f"missed infected patient: {missed:.3f}\nranked below two healthy patients (0.131, 0.141)",
            xy=(missed + 0.008, 0.97), xytext=(0.23, 0.55), color=INK, fontsize=10,
            arrowprops=dict(arrowstyle="-", color=INK2))
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(-0.01, 1.03); ax.set_ylim(-0.5, 1.7)
ax.set_xlabel("Predicted probability of infection (plain model, test set)")
ax.set_title("Lowering the threshold to 0.2 catches no one new: the problem is ranking",
             loc="left", color=INK, fontsize=12)
fig.text(0.01, 0.01, "Synthetic data", color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig("figures/ranking.png", dpi=160); plt.close(fig)

# ---- Figure 2: threshold trade-off for the shipped pipeline (out-of-fold, training set) ----
final = Pipeline([("scaler", StandardScaler()),
                  ("model", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000))])
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)
oof = cross_val_predict(final, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
ts = np.linspace(0.05, 0.95, 91)
rec = [recall_score(y_train, oof >= t) for t in ts]
prec = [precision_score(y_train, oof >= t, zero_division=0) for t in ts]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(ts, rec, color=BLUE, linewidth=2)
ax.plot(ts, prec, color="#f47230", linewidth=2)
ax.text(0.96, rec[-1], " recall", va="center", color=INK)
ax.text(0.96, prec[-1], " precision", va="center", color=INK)
ax.axvline(0.5, color=INK2, linestyle="--", linewidth=1)
i = int(np.argmin(np.abs(ts - 0.5)))
ax.text(0.51, 0.08, f"shipped threshold 0.5\npooled out-of-fold: recall {rec[i]:.2f}, precision {prec[i]:.2f}",
        color=INK, fontsize=10)
ax.set_ylim(0, 1.05); ax.set_xlim(0.05, 1.08)
ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score (out-of-fold, 800 patients)")
ax.set_title("Shipped model (C=0.01, balanced): what each threshold would cost",
             loc="left", color=INK, fontsize=12)
fig.text(0.01, 0.01, "Synthetic data", color=INK2, fontsize=9)
fig.tight_layout(); fig.savefig("figures/threshold_tradeoff.png", dpi=160); plt.close(fig)
print("saved figures/ranking.png and figures/threshold_tradeoff.png")
