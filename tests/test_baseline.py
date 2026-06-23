from src.data import load_synthetic_lob_snapshots
from src.features import build_microstructure_features
from src.models.baseline import prepare_modeling_frame, walk_forward_ridge


def test_walk_forward_produces_metrics() -> None:
    lob = load_synthetic_lob_snapshots(n_rows=500)
    features = build_microstructure_features(lob)
    frame = prepare_modeling_frame(features)
    result = walk_forward_ridge(frame, train_size=150, test_size=40)

    assert not result.fold_metrics.empty
    assert result.mean_rmse > 0
