# Market Microstructure Forecasting

Early-stage research project building a Python ML pipeline on limit order book (LOB) data to forecast short-horizon mid-price returns and volatility.

**Status:** In active development. Feature engineering scaffolding is in place; model training, walk-forward validation, and transaction-cost-aware backtesting are planned next.

## Goals

- Forecast short-horizon mid-price returns and realized volatility from LOB snapshots
- Engineer microstructure features such as order-flow imbalance and spread dynamics
- Evaluate models with walk-forward validation to reduce lookahead bias
- Backtest predictions with realistic transaction costs

## Project structure

```
src/
  data/         # Data loading utilities
  features/     # Microstructure feature engineering
  models/       # Model training (planned)
  backtest/     # Backtesting utilities (planned)
scripts/
  build_features.py
tests/
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
python scripts/build_features.py
python scripts/train_baseline.py
```

The sample script uses synthetic LOB snapshots to demonstrate the current feature pipeline.

## Roadmap

- [x] Repository scaffolding and feature module stubs
- [x] Baseline Ridge model with walk-forward validation on synthetic data
- [ ] Integrate real LOB data source
- [ ] Add second model and compare information coefficient
- [ ] Add transaction-cost-aware backtesting
- [ ] Document results and evaluation metrics in README

## Author

Rojae Mighty — [rojaemighty.com](https://rojaemighty.com)
