"""Loading and validation helpers for the FI-2010 benchmark dataset."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


N_FEATURES = 144
HORIZON_COLUMNS = {1: 144, 2: 145, 3: 146, 5: 147, 10: 148}
VALID_LABELS = {1, 2, 3}


@dataclass(frozen=True)
class FI2010Split:
    """Features and labels from one chronological FI-2010 split."""

    features: np.ndarray
    labels: np.ndarray


def load_fi2010_csv(
    path: str | Path,
    horizon: int = 2,
    max_rows: int | None = None,
) -> FI2010Split:
    """Load a FI-2010 CSV mirror and select one prediction horizon.

    The first 144 columns are the benchmark features. The final five columns
    contain the labels for horizons 1, 2, 3, 5, and 10. Labels are encoded as
    1 (up), 2 (stationary), and 3 (down).
    """
    if horizon not in HORIZON_COLUMNS:
        raise ValueError(f"horizon must be one of {sorted(HORIZON_COLUMNS)}")

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"FI-2010 file not found: {path}")

    frame = pd.read_csv(path, index_col=0, nrows=max_rows, dtype=np.float32)
    if frame.shape[1] != 149:
        raise ValueError(
            f"expected 149 FI-2010 columns, found {frame.shape[1]} in {path}"
        )

    labels = frame.iloc[:, HORIZON_COLUMNS[horizon]].to_numpy(dtype=np.int8)
    observed = set(np.unique(labels).tolist())
    if not observed.issubset(VALID_LABELS):
        raise ValueError(f"unexpected labels {sorted(observed)} in {path}")

    features = frame.iloc[:, :N_FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise ValueError(f"non-finite feature values found in {path}")

    return FI2010Split(features=features, labels=labels)


def split_paths(data_dir: str | Path) -> tuple[Path, Path]:
    """Return the expected train and test paths beneath ``data_dir``."""
    data_dir = Path(data_dir)
    return data_dir / "FI2010_train.csv", data_dir / "FI2010_test.csv"
