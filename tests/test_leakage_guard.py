import numpy as np
import pandas as pd
import torch
import pytest

pytest.importorskip("imblearn")
pytest.importorskip("torch_geometric")

from graph_builder import create_split_graphs


def _make_metadata(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "src_ip": [f"10.0.0.{i % 10}" for i in range(n)],
            "dst_ip": [f"10.0.1.{(i + 1) % 10}" for i in range(n)],
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="s"),
        }
    )


def test_smote_never_touches_val_or_test():
    n = 120
    x = np.random.randn(n, 8).astype(np.float32)
    y = np.array([0] * 80 + [1] * 20 + [2] * 20, dtype=np.int64)
    meta = _make_metadata(n)

    splits = create_split_graphs(
        node_features=x,
        labels=y,
        metadata=meta,
        split_mode="random",
        window_size=30,
    )

    assert bool(torch.any(splits["train"].is_synthetic))
    assert not bool(torch.any(splits["val"].is_synthetic))
    assert not bool(torch.any(splits["test"].is_synthetic))
