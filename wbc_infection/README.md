# WBC/CRP infection screening: threshold and imbalance decision

> **Synthetic data.** The numbers have no clinical meaning. This project demonstrates the
> *decision process* for a screening model on a rare condition, not a clinical result.

## Problem
1,000 synthetic patients, two blood markers (WBC, CRP), **5% infected**. A model that calls
everyone healthy scores 95% accuracy and catches nobody, so accuracy is the wrong metric here.

## Files
| File | What it does |
|---|---|
| `data.py` | Generates the shared dataset and a stratified 80/20 split |
| `threshold_experiment.py` | Baseline vs class weighting vs threshold adjustment vs both (plain model, so only the strategy changes) |
| `shipped_model_cv.py` | F2 grid search, cross-validated evidence, saves the shipped Pipeline |
| `make_figures.py` | Regenerates the two figures in `figures/` |

```bash
pip install numpy pandas scikit-learn matplotlib joblib
python threshold_experiment.py
python shipped_model_cv.py      # also writes gridsearch_results.csv (audit trail)
python make_figures.py
```

## Decision record

**Intended use.** A screening tool that flags potentially infected patients for a doctor to
review. It does not diagnose; the doctor makes the final decision.

**Decision.** Ship logistic regression with `C=0.01, class_weight="balanced"` at threshold
0.5, packaged as a single Pipeline (StandardScaler + classifier) so new patients are always
scaled with the training statistics.

Chosen by a 10-setting grid search scored on F2 (recall weighted twice as heavily as
precision). The top six settings are statistically indistinguishable; this one was selected
for its small spread and strong regularisation, not because it had the single highest score.
Combining class weighting with a lower threshold was **not** chosen: it was not validated
with cross-validation, and on the test set it added false alarms without catching more patients.
An untested configuration is not shipped.

**Evidence.** 5-fold stratified cross-validation on the training set:

| Metric | Mean ± spread |
|---|---|
| Recall (infected) | 0.925 ± 0.061 |
| Precision (infected) | 0.868 ± 0.078 |
| F2 | 0.911 ± 0.046 |

Test set (touched once): recall 0.90, precision 1.00. This is supporting evidence only:
with 10 infected test patients, one patient moves recall by 10 points.

![Recall and precision of the shipped model at every threshold](figures/threshold_tradeoff.png)

**Trade-off.** At ~0.87 precision, about 13 of every 100 flagged patients are false alarms
that cost a doctor's review. At ~0.92 recall, about 8 of every 100 infected patients are still
missed. For a screening tool, extra reviews are an acceptable price for fewer missed infections.

**Finding: thresholds cannot fix ranking.** In the plain model, the one missed infected patient
scored 0.107, while two healthy patients scored 0.131 and 0.141. Lowering the threshold from
0.5 to 0.2 therefore changed nothing, and no threshold can catch that patient without also
flagging those healthy patients. A threshold moves the cut-off; it does not improve how the
model ranks patients. Fixing this needs better features or a better model.

![Test-set probabilities: the missed infected patient sits below two healthy patients](figures/ranking.png)

**Limitations.** This does not show the model is clinically reliable. It would need external
validation on data from another hospital, further testing and clinical review before any
deployment.
