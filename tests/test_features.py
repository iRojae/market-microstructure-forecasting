import pandas as pd

from src.data import load_synthetic_lob_snapshots
from src.features import build_microstructure_features


def test_feature_columns_present() -> None:
    lob = load_synthetic_lob_snapshots(n_rows=50)
    features = build_microstructure_features(lob)

    expected = {
        "mid_price",
        "spread",
        "relative_spread",
        "order_flow_imbalance",
        "mid_return",
        "target_return",
        "target_volatility",
    }
    assert expected.issubset(features.columns)


def test_order_flow_imbalance_bounds() -> None:
    lob = load_synthetic_lob_snapshots(n_rows=20)
    features = build_microstructure_features(lob)
    ofi = features["order_flow_imbalance"].dropna()

    assert ofi.between(-1, 1).all()
