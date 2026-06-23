import numpy as np
import pandas as pd


def load_synthetic_lob_snapshots(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic top-of-book snapshots for pipeline development."""
    rng = np.random.default_rng(seed)
    mid = 100 + np.cumsum(rng.normal(0, 0.02, size=n_rows))
    spread = rng.uniform(0.01, 0.05, size=n_rows)

    bid = mid - spread / 2
    ask = mid + spread / 2
    bid_size = rng.integers(50, 500, size=n_rows)
    ask_size = rng.integers(50, 500, size=n_rows)

    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=n_rows, freq="s"),
            "bid": bid,
            "ask": ask,
            "bid_size": bid_size,
            "ask_size": ask_size,
        }
    )
