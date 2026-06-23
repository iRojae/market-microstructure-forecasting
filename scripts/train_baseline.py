from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_synthetic_lob_snapshots
from src.features import build_microstructure_features
from src.models.baseline import prepare_modeling_frame, walk_forward_ridge


def main() -> None:
    lob = load_synthetic_lob_snapshots(n_rows=800)
    features = build_microstructure_features(lob)
    frame = prepare_modeling_frame(features)
    result = walk_forward_ridge(frame)

    print("Walk-forward Ridge baseline (synthetic LOB data)")
    print(result.fold_metrics.to_string(index=False))
    print(f"\nMean RMSE across folds: {result.mean_rmse:.6f}")


if __name__ == "__main__":
    main()
