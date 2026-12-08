"""Data leakage demo: getting ~76% accuracy from pure noise.

100 samples, 500 random 'genes', random labels -> honest accuracy must be ~50%.
Run:  python leakage_demo.py
"""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_score

leaky_scores, honest_scores = [], []
for seed in range(20):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(100, 500))
    y = rng.randint(0, 2, 100)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)

    # LEAKY: feature selection sees ALL labels before cross-validation
    X_sel = SelectKBest(f_classif, k=10).fit_transform(X, y)
    leaky_scores.append(cross_val_score(LogisticRegression(), X_sel, y, cv=cv).mean())

    # HONEST: selection is re-fitted inside each training fold
    pipe = Pipeline([("select", SelectKBest(f_classif, k=10)),
                     ("model", LogisticRegression())])
    honest_scores.append(cross_val_score(pipe, X, y, cv=cv).mean())

print(f"leaky  accuracy over 20 seeds: {np.mean(leaky_scores):.2f} +/- {np.std(leaky_scores):.2f}")
print(f"honest accuracy over 20 seeds: {np.mean(honest_scores):.2f} +/- {np.std(honest_scores):.2f}")
