from pathlib import Path
import numpy as np
import pandas as pd

import config


# Load the canonical integration panel supplied by the original feature pipeline.
def load_panel(path: Path = config.STOCK_PANEL) -> dict:

    if not path.exists():
        raise FileNotFoundError("Original feature pipeline is not connected. See README.md for the panel contract.")

    with np.load(path, allow_pickle=False) as source:
        panel = {key: source[key] for key in ("dates", "tickers", "feature_names", "features", "adjusted_close")}

    dates = pd.DatetimeIndex(pd.to_datetime(panel["dates"].astype(str)))
    features = panel["features"]

    if list(panel["tickers"]) != config.TICKERS or len(set(panel["feature_names"])) != 196 or features.shape != (len(dates), 20, 196) or panel["adjusted_close"].shape != (len(dates), 20):
        raise ValueError("Panel shape, stock order or feature schema does not match Project A.")
    if not dates.is_monotonic_increasing or dates.has_duplicates or len(dates) < 120 or not np.isfinite(panel["adjusted_close"]).all() or (panel["adjusted_close"] <= 0).any():
        raise ValueError("Invalid panel dates or prices.")

    return panel


# Construct the ordered summary representation for a single forecast origin.
def build_matrix(panel: dict, date_index: int, window: int, selected_features: list[str]) -> np.ndarray:

    if date_index < window - 1 or date_index >= len(panel["dates"]):
        raise ValueError("Insufficient history for forecast origin.")

    feature_indices = [list(panel["feature_names"]).index(name) for name in selected_features]
    values = panel["features"][date_index - window + 1:date_index + 1, :, :][:, :, feature_indices]
    matrix = np.concatenate([values[-1], values[window // 2], values[0], values.mean(axis=0), values.std(axis=0), np.eye(len(config.TICKERS))], axis=1)

    if not np.isfinite(matrix).all():
        raise ValueError("Feature window contains nonfinite values.")

    return matrix.astype(np.float32)
