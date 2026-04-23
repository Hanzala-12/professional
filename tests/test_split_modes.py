import numpy as np
import pandas as pd
import pytest

pytest.importorskip("imblearn")
pytest.importorskip("torch_geometric")

from graph_builder import split_indices


def _make_metadata(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "src_ip": [f"192.168.0.{i % 24}" for i in range(n)],
            "dst_ip": [f"10.0.0.{(i * 3) % 24}" for i in range(n)],
            "timestamp": pd.date_range("2024-02-01", periods=n, freq="min"),
        }
    )


def test_time_split_monotonic_ranges():
    n = 90
    labels = np.array([0] * 30 + [1] * 30 + [2] * 30)
    meta = _make_metadata(n)

    idx_train, idx_val, idx_test = split_indices(labels, meta, split_mode="time")

    assert len(set(idx_train) & set(idx_val)) == 0
    assert len(set(idx_train) & set(idx_test)) == 0
    assert len(set(idx_val) & set(idx_test)) == 0

    assert max(idx_train) < min(idx_val)
    assert max(idx_val) < min(idx_test)


def test_host_split_disjoint_host_sets():
    n = 240
    labels = np.array(([0] * 80) + ([1] * 80) + ([2] * 80))
    meta = _make_metadata(n)

    idx_train, idx_val, idx_test = split_indices(labels, meta, split_mode="host")

    train_hosts = set(meta.iloc[idx_train]["src_ip"]).union(set(meta.iloc[idx_train]["dst_ip"]))
    val_hosts = set(meta.iloc[idx_val]["src_ip"]).union(set(meta.iloc[idx_val]["dst_ip"]))
    test_hosts = set(meta.iloc[idx_test]["src_ip"]).union(set(meta.iloc[idx_test]["dst_ip"]))

    assert train_hosts.isdisjoint(val_hosts)
    assert train_hosts.isdisjoint(test_hosts)
    assert val_hosts.isdisjoint(test_hosts)
