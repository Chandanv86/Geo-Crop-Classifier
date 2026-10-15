"""
Tests _common.py's split logic against synthetic data — does NOT require
the real reference_data parquet file (README Gap #12), so this is runnable
today.
"""
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "ml_training", "experiments"))

import numpy as np
from _common import train_val_test_split


def test_train_val_test_split_shapes_and_stratification():
    n = 300
    X = np.random.rand(n, 8)
    y = np.array([0, 1, 2] * (n // 3))

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y, test_size=0.15, val_size=0.15)

    total = len(y_train) + len(y_val) + len(y_test)
    assert total == n
    assert set(np.unique(y_train)) == {0, 1, 2}
    assert set(np.unique(y_test)) == {0, 1, 2}
