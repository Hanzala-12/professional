import numpy as np
import pandas as pd

from preprocess import encode_labels, handle_missing, normalise_columns


def test_normalise_columns_strips_whitespace():
    df = pd.DataFrame({" Label ": [" BENIGN "]})
    out = normalise_columns(df)
    assert "Label" in out.columns
    assert out.loc[0, "Label"] == "BENIGN"


def test_encode_labels_drops_unknown_rows():
    df = pd.DataFrame({"Label": ["BENIGN", "PortScan", "UNKNOWN"]})
    out = encode_labels(df)
    assert len(out) == 2
    assert set(out["label"].tolist()) == {0, 2}


def test_handle_missing_replaces_infinite_values():
    df = pd.DataFrame(
        {
            "f1": [1.0, np.inf, np.nan, 3.0],
            "f2": [2.0, 4.0, 5.0, np.nan],
            "label": [0, 0, 1, 1],
        }
    )
    out = handle_missing(df.copy(), ["f1", "f2"])
    assert np.isfinite(out[["f1", "f2"]].to_numpy()).all()
