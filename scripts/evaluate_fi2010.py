#!/usr/bin/env python3
"""Train the selected models and evaluate once on FI-2010's held-out test set."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.fi2010 import load_fi2010_csv, split_paths  # noqa: E402
from src.models.benchmark import build_models, evaluate_models  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--horizon", type=int, default=2, choices=[1, 2, 3, 5, 10])
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()

    train_path, test_path = split_paths(args.data_dir)
    train = load_fi2010_csv(train_path, args.horizon, args.max_rows)
    test = load_fi2010_csv(test_path, args.horizon, args.max_rows)
    rows, details = evaluate_models(
        build_models(),
        train.features,
        train.labels,
        test.features,
        test.labels,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / f"fi2010_h{args.horizon}_metrics.csv"
    details_path = args.output_dir / f"fi2010_h{args.horizon}_details.json"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    details_path.write_text(json.dumps(details, indent=2) + "\n")

    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nSaved {metrics_path} and {details_path}")


if __name__ == "__main__":
    main()
