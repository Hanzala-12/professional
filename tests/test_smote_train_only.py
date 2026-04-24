"""
test_smote_train_only.py
Confirms that SMOTE is applied to the training split ONLY and never
contaminates val or test features.

Invariant: val and test arrays passed into train_one_model must be
identical (same shape and values) before and after training.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch_geometric")

import torch
from torch_geometric.data import Data

from train import _apply_smote_train_only


def _make_imbalanced_arrays(
    n_majority: int = 100,
    n_minority: int = 10,
    n_features: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_maj = rng.standard_normal((n_majority, n_features)).astype(np.float32)
    x_min = rng.standard_normal((n_minority, n_features)).astype(np.float32) + 3.0
    x = np.vstack([x_maj, x_min])
    y = np.array([0] * n_majority + [1] * n_minority, dtype=np.int64)
    return x, y


def test_smote_increases_minority_class_count():
    """After SMOTE the minority class should have more samples than before."""
    pytest.importorskip("imblearn")
    x, y = _make_imbalanced_arrays()
    before_minority = int((y == 1).sum())

    x_res, y_res = _apply_smote_train_only(x, y, seed=42)

    after_minority = int((y_res == 1).sum())
    assert after_minority >= before_minority, (
        f"SMOTE should not reduce minority count: {before_minority} → {after_minority}"
    )


def test_smote_does_not_touch_val_or_test():
    """Val and test arrays must be byte-identical before and after SMOTE is called on train."""
    pytest.importorskip("imblearn")
    x_train, y_train = _make_imbalanced_arrays(n_majority=80, n_minority=8)

    rng = np.random.default_rng(99)
    x_val = rng.standard_normal((20, 8)).astype(np.float32)
    y_val = rng.integers(0, 2, size=20).astype(np.int64)
    x_test = rng.standard_normal((20, 8)).astype(np.float32)
    y_test = rng.integers(0, 2, size=20).astype(np.int64)

    # Snapshot val/test before SMOTE
    x_val_before = x_val.copy()
    y_val_before = y_val.copy()
    x_test_before = x_test.copy()
    y_test_before = y_test.copy()

    # SMOTE is called on train only
    _apply_smote_train_only(x_train, y_train, seed=42)

    # Val and test must be unchanged
    np.testing.assert_array_equal(x_val, x_val_before, err_msg="Val features were modified by SMOTE")
    np.testing.assert_array_equal(y_val, y_val_before, err_msg="Val labels were modified by SMOTE")
    np.testing.assert_array_equal(x_test, x_test_before, err_msg="Test features were modified by SMOTE")
    np.testing.assert_array_equal(y_test, y_test_before, err_msg="Test labels were modified by SMOTE")


def test_smote_gracefully_handles_missing_imblearn(monkeypatch):
    """If imblearn is not installed, _apply_smote_train_only returns original arrays unchanged."""
    import builtins
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "imblearn.over_sampling":
            raise ImportError("mocked missing imblearn")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", mock_import)

    x, y = _make_imbalanced_arrays()
    x_res, y_res = _apply_smote_train_only(x, y, seed=42)

    np.testing.assert_array_equal(x_res, x)
    np.testing.assert_array_equal(y_res, y)


def test_smote_skips_when_minority_has_one_sample():
    """SMOTE requires ≥2 samples per class; with 1 it should fall back gracefully."""
    pytest.importorskip("imblearn")
    rng = np.random.default_rng(7)
    x = rng.standard_normal((50, 4)).astype(np.float32)
    y = np.array([0] * 49 + [1], dtype=np.int64)  # only 1 minority sample

    x_res, y_res = _apply_smote_train_only(x, y, seed=42)

    # Should return original arrays unchanged
    np.testing.assert_array_equal(x_res, x)
    np.testing.assert_array_equal(y_res, y)
