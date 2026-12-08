"""Synthetic WBC/CRP dataset shared by all scripts in this folder.

1,000 synthetic patients, 5% infected. Numbers have NO clinical meaning;
the structure (rare positive class, two blood markers) is what matters.
"""
import numpy as np
from sklearn.model_selection import train_test_split


def load_data():
    np.random.seed(5)
    wbc = np.concatenate([np.random.normal(7, 1.5, 950),     # healthy
                          np.random.normal(11, 2.5, 50)])    # infected
    crp = np.clip(np.concatenate([np.random.normal(5, 3, 950),
                                  np.random.normal(30, 15, 50)]), 0.1, None)
    X = np.column_stack([wbc, crp])        # rows = patients, cols = [WBC, CRP]
    y = np.array([0] * 950 + [1] * 50)     # 1 = infected
    return train_test_split(X, y, test_size=0.2, random_state=5, stratify=y)
