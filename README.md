# Market Microstructure Forecasting

An end-to-end, reproducible machine-learning benchmark for classifying short-horizon limit-order-book movement. The project trains and evaluates three models on real FI-2010 data and preserves the chronological order of observations during model selection.

## Result

The selected histogram gradient-boosting model is evaluated on FI-2010's held-out fold-nine test split at prediction horizon `k=2`. Labels are **up**, **stationary**, and **down**.

| Model | Three-class accuracy | Balanced accuracy | Macro F1 | Accuracy lift vs. majority | Error reduction vs. majority |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 56.93% | 33.33% | 24.19% | 0.00 pp | 0.00% |
| Multinomial logistic regression | 59.23% | 39.95% | 37.86% | +2.30 pp | 5.33% |
| **Histogram gradient boosting** | **73.25%** | **61.35%** | **64.13%** | **+16.31 pp** | **37.88%** |

Exact machine-readable results are committed in [`results/fi2010_h2_metrics.csv`](results/fi2010_h2_metrics.csv), with confusion matrices and per-class metrics in [`results/fi2010_h2_details.json`](results/fi2010_h2_details.json).

This is a classification benchmark, not a trading-performance claim. A Sharpe ratio is intentionally not reported: the public prepared FI-2010 matrices do not supply the raw timestamps, executable prices, fees, queue position, and slippage assumptions required for a credible backtest. Reporting accuracy and error reduction is defensible; manufacturing a Sharpe ratio from normalized benchmark features is not.

## Dataset

[FI-2010](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649) contains order-book data for five Nasdaq Nordic stocks across ten trading days. This project uses 144 prepared features and the five published prediction horizons. The original dataset is distributed under CC BY 4.0; the download script retrieves a convenient CSV mirror and verifies fixed SHA-256 checksums.

- Training observations: 362,400
- Held-out test observations: 31,937
- Target used for the headline result: horizon `k=2`
- Classes: `1=up`, `2=stationary`, `3=down`

The data are deliberately excluded from Git because the training CSV is hundreds of megabytes.

## Reproduce the benchmark

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_fi2010.py
python scripts/select_model.py
python scripts/evaluate_fi2010.py
pytest -q
```

`select_model.py` uses the last 20% of the training split as a chronological validation set—without shuffling—and chooses the configuration with the highest macro F1. `evaluate_fi2010.py` then refits on all 362,400 training observations and scores the held-out test split.

## Models and metrics

The comparison includes:

1. a majority-class baseline;
2. standardized multinomial logistic regression;
3. histogram gradient boosting with the complexity chosen on the validation set.

Accuracy is intuitive but can be optimistic when the stationary class dominates. Balanced accuracy and macro F1 give each movement class equal importance. Error reduction is calculated as:

```text
(majority error rate - model error rate) / majority error rate
```

## Project structure

```text
src/data/fi2010.py          validated FI-2010 loading
src/models/benchmark.py     models, temporal split, and metrics
scripts/download_fi2010.py  reproducible, checksummed download
scripts/select_model.py     chronological model selection
scripts/evaluate_fi2010.py  held-out test evaluation
results/                    committed metrics and diagnostics
tests/                      unit tests
```

The original synthetic feature-engineering and walk-forward Ridge examples remain available as compact demonstrations of bid-ask spread, order-flow imbalance, and return-feature construction.

## Limitations and next step

FI-2010 is a standard classification benchmark, but it is not sufficient for execution-aware portfolio evaluation. The natural next research phase is to ingest timestamped message-level data, build purged walk-forward splits, convert probabilities into abstaining signals, and test them after fees, spread, slippage, latency, and inventory constraints.

## Author

Rojae Mighty — [rojaemighty.com](https://rojaemighty.com) · [GitHub](https://github.com/iRojae)
