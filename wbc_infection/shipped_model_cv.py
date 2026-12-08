"""Hyperparameter search and cross-validated evidence for the shipped model.

Run:  python shipped_model_cv.py
Writes gridsearch_results.csv as an audit trail.
"""
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_validate
from sklearn.metrics import make_scorer, fbeta_score, classification_report
from data import load_data

X_train, X_test, y_train, y_test = load_data()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=5)

# 1. Grid search on TRAINING data only, scored on F2 (recall weighted 2x)
pipe = Pipeline([("scaler", StandardScaler()),
                 ("model", LogisticRegression(max_iter=1000))])
grid = GridSearchCV(pipe,
                    {"model__C": [0.001, 0.01, 0.1, 1, 10],
                     "model__class_weight": [None, "balanced"]},
                    cv=skf, scoring=make_scorer(fbeta_score, beta=2))
grid.fit(X_train, y_train)
cols = ["param_model__C", "param_model__class_weight",
        "mean_test_score", "std_test_score", "rank_test_score"]
results = pd.DataFrame(grid.cv_results_)[cols].sort_values("rank_test_score")
results["param_model__class_weight"] = results["param_model__class_weight"].fillna("None")  # readable audit trail
results.to_csv("gridsearch_results.csv", index=False)
print(results.round(3).to_string(index=False))

# 2. Cross-validated recall/precision of the EXACT shipped configuration
final = Pipeline([("scaler", StandardScaler()),
                  ("model", LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000))])
cv = cross_validate(final, X_train, y_train, cv=skf, scoring=["recall", "precision"])
for k in ["test_recall", "test_precision"]:
    print(f"{k:15s} {cv[k].round(2)}  mean {cv[k].mean():.3f} +/- {cv[k].std():.3f}")

# 3. Test set touched ONCE, as supporting evidence only (10 infected patients)
final.fit(X_train, y_train)
print(classification_report(y_test, final.predict(X_test), digits=2))

# 4. Ship one object: scaler + model together
joblib.dump(final, "wbc_infection_v1.joblib")
print("saved wbc_infection_v1.joblib")
