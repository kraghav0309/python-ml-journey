# python-ml-journey

My Python and ML learning journey at IIT Madras.

I'm a Biomedical Engineering undergraduate at **IIT Madras** building toward clinical and
medical-imaging AI. This repo is my working record: each project states its intended use,
reports results with a spread rather than a single number, and lists its limitations.

## Projects

| Project | What it shows |
|---|---|
| [WBC/CRP infection screening](wbc_infection/) | Rare-condition screening: class imbalance, F2 grid search, cross-validated evidence, a written threshold decision, and why a threshold cannot fix a ranking problem |
| [Data leakage study](leakage_study/) | 76% accuracy from pure noise when feature selection leaks, 52% when done inside a Pipeline |

Earlier Python, NumPy, Pandas and Matplotlib exercises are in the other files of this repo,
starting with [`first.py`](first.py).
All data in these projects is **synthetic**; numbers have no clinical meaning.

## Run

```bash
pip install -r requirements.txt
cd wbc_infection && python threshold_experiment.py
```

## Roadmap

- [x] Data foundations: Python, NumPy, Pandas, Matplotlib
- [x] Core ML: scikit-learn, validation, imbalance, leakage, model packaging
- [ ] Deep learning: PyTorch, CNNs, transfer learning on chest X-rays
- [ ] Medical imaging: DICOM, MONAI, U-Net, external validation
- [ ] Biosignals: ECG arrhythmia detection
