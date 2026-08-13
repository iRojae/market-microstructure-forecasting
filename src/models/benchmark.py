"""Models and metrics used for the FI-2010 benchmark."""

from collections.abc import Mapping

import numpy as np
from sklearn.base import ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LABEL_NAMES = {1: "up", 2: "stationary", 3: "down"}


def build_models() -> dict[str, ClassifierMixin]:
    """Return the fixed models used in the final benchmark."""
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "multinomial_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=42),
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
    }


def temporal_train_validation_split(
    features: np.ndarray,
    labels: np.ndarray,
    validation_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split sequential observations without shuffling."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    split_index = int(len(features) * (1 - validation_fraction))
    if split_index < 1 or split_index >= len(features):
        raise ValueError("not enough rows for the requested temporal split")
    return (
        features[:split_index],
        features[split_index:],
        labels[:split_index],
        labels[split_index:],
    )


def evaluate_models(
    models: Mapping[str, ClassifierMixin],
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
) -> tuple[list[dict[str, float | str]], dict[str, dict[str, object]]]:
    """Fit models and return summary metrics plus diagnostic details."""
    rows: list[dict[str, float | str]] = []
    details: dict[str, dict[str, object]] = {}

    for name, model in models.items():
        model.fit(train_features, train_labels)
        predictions = model.predict(test_features)
        probabilities = model.predict_proba(test_features)
        row: dict[str, float | str] = {
            "model": name,
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(test_labels, predictions)
            ),
            "macro_f1": float(f1_score(test_labels, predictions, average="macro")),
            "weighted_f1": float(
                f1_score(test_labels, predictions, average="weighted")
            ),
            "log_loss": float(
                log_loss(test_labels, probabilities, labels=model.classes_)
            ),
        }
        row["error_rate"] = 1.0 - float(row["accuracy"])
        rows.append(row)
        details[name] = {
            "classes": [int(value) for value in model.classes_],
            "confusion_matrix": confusion_matrix(
                test_labels, predictions, labels=[1, 2, 3]
            ).tolist(),
            "classification_report": classification_report(
                test_labels,
                predictions,
                labels=[1, 2, 3],
                target_names=[LABEL_NAMES[i] for i in [1, 2, 3]],
                output_dict=True,
                zero_division=0,
            ),
        }

    baseline = next(row for row in rows if row["model"] == "majority_baseline")
    baseline_accuracy = float(baseline["accuracy"])
    baseline_error = float(baseline["error_rate"])
    for row in rows:
        accuracy = float(row["accuracy"])
        error = float(row["error_rate"])
        row["accuracy_lift_points"] = 100.0 * (accuracy - baseline_accuracy)
        row["error_reduction_vs_majority"] = (
            (baseline_error - error) / baseline_error if baseline_error else 0.0
        )

    return rows, details
