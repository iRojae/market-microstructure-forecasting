#!/usr/bin/env python3
"""Select gradient-boosting complexity on the final 20% of training data."""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fi2010 import load_fi2010_csv, split_paths  # noqa: E402
from src.models.benchmark import temporal_train_validation_split  # noqa: E402


CANDIDATES = [
    (50, 0.10, 15),
    (100, 0.10, 15),
    (150, 0.10, 15),
    (50, 0.10, 31),
    (100, 0.10, 31),
    (150, 0.10, 31),
    (100, 0.05, 31),
    (150, 0.05, 31),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("results/model_selection.csv"))
    parser.add_argument("--horizon", type=int, default=2, choices=[1, 2, 3, 5, 10])
    args = parser.parse_args()

    train_path, _ = split_paths(args.data_dir)
    split = load_fi2010_csv(train_path, args.horizon)
    x_train, x_validation, y_train, y_validation = temporal_train_validation_split(
        split.features, split.labels
    )

    rows = []
    for max_iter, learning_rate, max_leaf_nodes in CANDIDATES:
        started = time.perf_counter()
        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        model.fit(x_train, y_train)
        predictions = model.predict(x_validation)
        row = {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "accuracy": accuracy_score(y_validation, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_validation, predictions),
            "macro_f1": f1_score(y_validation, predictions, average="macro"),
            "fit_seconds": time.perf_counter() - started,
        }
        rows.append(row)
        print(row, flush=True)

    results = pd.DataFrame(rows)
    results["selected"] = results["macro_f1"].eq(results["macro_f1"].max())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"\nSelected:\n{results.loc[results['selected']].to_string(index=False)}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
