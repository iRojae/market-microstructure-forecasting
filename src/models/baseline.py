from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "order_flow_imbalance",
    "relative_spread",
    "spread_change",
    "log_size_ratio",
]

TARGET_COLUMN = "target_return"


@dataclass
class BaselineResult:
    fold_metrics: pd.DataFrame
    mean_rmse: float


def prepare_modeling_frame(features: pd.DataFrame) -> pd.DataFrame:
    columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    return features[columns].replace([np.inf, -np.inf], np.nan).dropna()


def walk_forward_ridge(
    frame: pd.DataFrame,
    train_size: int = 200,
    test_size: int = 50,
) -> BaselineResult:
    """Evaluate a simple Ridge model with expanding walk-forward splits."""
    metrics = []

    for start in range(0, len(frame) - train_size - test_size + 1, test_size):
        train = frame.iloc[start : start + train_size]
        test = frame.iloc[start + train_size : start + train_size + test_size]

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        )
        model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
        predictions = model.predict(test[FEATURE_COLUMNS])
        rmse = mean_squared_error(test[TARGET_COLUMN], predictions) ** 0.5

        metrics.append(
            {
                "fold": len(metrics) + 1,
                "train_end": train.index[-1],
                "test_end": test.index[-1],
                "rmse": rmse,
            }
        )

    fold_metrics = pd.DataFrame(metrics)
    mean_rmse = float(fold_metrics["rmse"].mean()) if len(fold_metrics) else float("nan")
    return BaselineResult(fold_metrics=fold_metrics, mean_rmse=mean_rmse)
