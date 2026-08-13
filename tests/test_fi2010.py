import numpy as np
import pandas as pd
import pytest

from src.data.fi2010 import load_fi2010_csv


def test_load_fi2010_csv_selects_features_and_horizon(tmp_path):
    values = np.zeros((4, 149), dtype=np.float32)
    values[:, :144] = np.arange(144, dtype=np.float32)
    values[:, 145] = [1, 2, 3, 1]
    path = tmp_path / "sample.csv"
    pd.DataFrame(values).to_csv(path)

    split = load_fi2010_csv(path, horizon=2)

    assert split.features.shape == (4, 144)
    assert split.features.dtype == np.float32
    assert split.labels.tolist() == [1, 2, 3, 1]


def test_load_fi2010_csv_rejects_unknown_horizon(tmp_path):
    with pytest.raises(ValueError, match="horizon"):
        load_fi2010_csv(tmp_path / "missing.csv", horizon=4)
