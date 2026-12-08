"""Compare baseline, class weighting, threshold adjustment and their combination.

All four use plain LogisticRegression (default C=1, no scaling) so that only the
imbalance strategy changes between rows. The shipped model is in shipped_model_cv.py.

Run:  python threshold_experiment.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, recall_score, precision_score
from data import load_data

X_train, X_test, y_train, y_test = load_data()

plain = LogisticRegression().fit(X_train, y_train)
balanced = LogisticRegression(class_weight="balanced").fit(X_train, y_train)
probs = plain.predict_proba(X_test)[:, 1]
probs_bal = balanced.predict_proba(X_test)[:, 1]

versions = {
    "baseline @0.5":           (probs >= 0.5).astype(int),
    "threshold-only @0.2":     (probs >= 0.2).astype(int),
    "balanced @0.5":           (probs_bal >= 0.5).astype(int),
    "balanced + @0.2":         (probs_bal >= 0.2).astype(int),
}
print(f"{'version':22s} recall  precision  caught  false_alarms")
for name, preds in versions.items():
    cm = confusion_matrix(y_test, preds)
    print(f"{name:22s} {recall_score(y_test, preds):5.2f}  {precision_score(y_test, preds):8.2f}"
          f"  {cm[1, 1]:4d}/10  {cm[0, 1]:6d}")

# Why threshold-only changed nothing: look at the ranking
missed = (y_test == 1) & (probs < 0.5)
print("\nmissed infected patient's probability:", probs[missed].round(3))
print("three highest healthy probabilities: ", np.sort(probs[y_test == 0])[-3:].round(3))
