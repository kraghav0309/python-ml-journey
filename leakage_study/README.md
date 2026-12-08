# Data leakage: 76% accuracy from pure noise

> Synthetic data: 100 samples, 500 random "gene" features, random labels.
> There is no signal, so honest accuracy must be about 50%.

```bash
python leakage_demo.py
python make_figure.py
```

![Leaky vs honest accuracy over 20 seeds](figures/leaky_vs_honest.png)

| Approach | Accuracy over 20 random seeds |
|---|---|
| **Leaky:** select 10 best features on all data, then cross-validate | 0.76 ± 0.03 |
| **Honest:** feature selection inside a Pipeline, re-fitted per fold | 0.52 ± 0.06 |

**Why it happens.** Among 500 noise features, some correlate with the labels by chance.
Selecting them on the full dataset lets the test folds influence training, so the model
"learns" luck that will not exist for a new patient.

**Lessons**
- Anything that calls `fit()` (scalers, imputers, feature selection, oversampling,
  hyperparameter search) may only see training data. A Pipeline enforces this.
- The leaky result had the *smaller* spread. A small spread proves stability, not validity.
- In medical imaging the same rule means splitting by **patient**, never by image.
