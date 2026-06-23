import numpy as np
import pandas as pd


def build_microstructure_features(lob: pd.DataFrame) -> pd.DataFrame:
    """Engineer baseline microstructure features from top-of-book snapshots."""
    features = pd.DataFrame(index=lob.index)

    features["mid_price"] = (lob["bid"] + lob["ask"]) / 2
    features["spread"] = lob["ask"] - lob["bid"]
    features["relative_spread"] = features["spread"] / features["mid_price"]
    features["order_flow_imbalance"] = (
        (lob["bid_size"] - lob["ask_size"]) / (lob["bid_size"] + lob["ask_size"])
    )
    features["log_size_ratio"] = np.log(lob["bid_size"] / lob["ask_size"])

    features["mid_return"] = features["mid_price"].pct_change()
    features["spread_change"] = features["spread"].diff()

    # Placeholder target columns for future supervised learning work.
    features["target_return"] = features["mid_return"].shift(-1)
    features["target_volatility"] = features["mid_return"].rolling(10).std().shift(-1)

    return features
