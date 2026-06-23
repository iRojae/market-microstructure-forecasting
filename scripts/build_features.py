from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import load_synthetic_lob_snapshots
from src.features import build_microstructure_features


def main() -> None:
    lob = load_synthetic_lob_snapshots()
    features = build_microstructure_features(lob)

    preview = features[
        ["mid_price", "spread", "order_flow_imbalance", "mid_return", "target_return"]
    ].dropna()

    print("Synthetic LOB feature pipeline preview")
    print(preview.head().to_string(index=False))
    print(f"\nRows available for modeling: {len(preview)}")


if __name__ == "__main__":
    main()
