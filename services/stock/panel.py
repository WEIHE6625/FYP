from pathlib import Path

import numpy as np
import pandas as pd

import config


# Read the original NPZ schema and expose adjusted_close to existing application services.
def load_panel(path: Path = config.STOCK_PANEL) -> dict:

    with np.load(path, allow_pickle=False) as source:
        panel = {key: source[key] for key in ("dates", "tickers", "feature_names", "features", "prices", "min_origin_idx")}

    panel["adjusted_close"] = panel.pop("prices").astype(np.float32)
    panel["features"] = panel["features"].astype(np.float32)
    dates = pd.DatetimeIndex(panel["dates"].astype("datetime64[ns]"))
    names = panel["feature_names"]
    features = panel["features"]
    prices = panel["adjusted_close"]

    if list(panel["tickers"]) != config.TICKERS or len(names) != config.FEATURE_COUNT or len(set(names)) != len(names) or features.shape != (len(dates), len(config.TICKERS), len(names)) or prices.shape != features.shape[:2]:
        raise ValueError("Invalid feature or ticker schema.")

    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing or not np.isfinite(features).all() or not np.isfinite(prices).all() or (prices <= 0).any() or int(panel["min_origin_idx"]) != config.WARMUP_DAYS + max(config.WINDOWS) - 1:
        raise ValueError("Invalid panel values or warm-up period.")

    return panel


# Construct the original XGBoost representation for arbitrary flat ticker/date rows.
def build_rows(panel: dict, rows: np.ndarray, window: int, selected_features: list[str]) -> np.ndarray:

    stock_count = len(config.TICKERS)
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray([list(panel["feature_names"]).index(name) for name in selected_features], dtype=int)
    date_indices = rows // stock_count
    stock_indices = rows % stock_count
    minimum_origin = max(int(panel.get("min_origin_idx", 0)), window - 1)

    if not len(rows) or window not in config.WINDOWS or np.any(date_indices < minimum_origin) or np.any(date_indices >= len(panel["dates"])):
        raise ValueError("Invalid XGBoost sample origins.")

    values = panel["features"]
    last = values[date_indices, stock_indices][:, columns]
    middle = values[date_indices - window // 2, stock_indices][:, columns]
    first = values[date_indices - window + 1, stock_indices][:, columns]

    selected = values[:, :, columns].astype(np.float64)
    summed = np.cumsum(selected, axis=0)
    summed = np.concatenate([np.zeros_like(summed[:1]), summed], axis=0)
    mean = ((summed[date_indices + 1, stock_indices] - summed[date_indices - window + 1, stock_indices]) / window).astype(np.float32)
    del summed

    squared = np.cumsum(selected * selected, axis=0)
    squared = np.concatenate([np.zeros_like(squared[:1]), squared], axis=0)
    second = (squared[date_indices + 1, stock_indices] - squared[date_indices - window + 1, stock_indices]) / window
    std = np.sqrt(np.maximum(second - mean.astype(np.float64) ** 2, 0.0)).astype(np.float32)
    del squared, selected, second

    identity = np.eye(stock_count, dtype=np.float32)[stock_indices]
    matrix = np.concatenate([last, middle, first, mean, std, identity], axis=1)

    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite XGBoost input.")

    return matrix.astype(np.float32, copy=False)


# Construct the same input for all stocks on a single date.
def build_matrix(panel: dict, date_index: int, window: int, selected_features: list[str]) -> np.ndarray:

    rows = date_index * len(config.TICKERS) + np.arange(len(config.TICKERS))

    return build_rows(panel, rows, window, selected_features)
