import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.models.benchmark import evaluate_models, temporal_train_validation_split


def test_temporal_split_preserves_order():
    features = np.arange(50).reshape(10, 5)
    labels = np.arange(10)

    x_train, x_validation, y_train, y_validation = temporal_train_validation_split(
        features, labels
    )

    assert x_train.shape[0] == 8
    assert x_validation[:, 0].tolist() == [40, 45]
    assert y_train.tolist() == list(range(8))
    assert y_validation.tolist() == [8, 9]


def test_evaluate_models_reports_lift_and_error_reduction():
    train_features = np.array([[0], [0.1], [1], [1.1], [2], [2.1]] * 6)
    train_labels = np.array([1, 1, 2, 2, 3, 3] * 6)
    test_features = np.array([[0.05], [1.05], [2.05]] * 3)
    test_labels = np.array([1, 2, 3] * 3)
    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=200),
    }

    rows, details = evaluate_models(
        models, train_features, train_labels, test_features, test_labels
    )

    assert len(rows) == 2
    assert rows[0]["accuracy_lift_points"] == 0
    assert rows[1]["error_reduction_vs_majority"] > 0
    assert len(details["logistic"]["confusion_matrix"]) == 3
