from pathlib import Path

import numpy as np
import pandas as pd

import config
from services.stock.features.technical import engineering
from services.stock.features.additional import build_features, ADDITIONAL_FEATURES


# Rebuild the original 196-feature panel from the canonical market data.
def build_panel(raw_path: Path, output_path: Path) -> None:

    raw = pd.read_csv(raw_path, parse_dates=["date"])
    tickers = config.TICKERS
    symbols = tickers + [config.MARKET_TICKER]
    fields = ["open", "high", "low", "close", "raw_close", "volume"]
    required = {"ticker", "date", *fields}

    if not required.issubset(raw.columns) or raw.duplicated(["ticker", "date"]).any() or raw.date.isna().any():
        raise ValueError("Missing raw columns, invalid dates or duplicate ticker/date records.")

    raw = raw.loc[raw.ticker.isin(symbols)].copy()
    raw[fields] = raw[fields].apply(pd.to_numeric, errors="coerce")
    expected_dates = pd.DatetimeIndex(raw.loc[raw.ticker.eq(config.MARKET_TICKER), "date"].unique()).sort_values()

    if len(expected_dates) < 1500 or set(raw.ticker) != set(symbols):
        raise ValueError("Insufficient market history or missing tickers.")

    # Reject gaps instead of silently removing sessions from the live application.
    if not np.isfinite(raw[fields].to_numpy()).all() or (raw[fields] <= 0).any().any():
        raise ValueError("Invalid market data.")

    for ticker in symbols:
        ticker_dates = pd.DatetimeIndex(raw.loc[raw.ticker.eq(ticker), "date"]).sort_values()
        if not ticker_dates.equals(expected_dates):
            raise ValueError(f"Market dates are not aligned for {ticker}.")

    raw = raw.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Preserve the original base and additional feature order and formulas.
    base_features, names = engineering(raw.drop(columns=["raw_close"]), tickers, config.MARKET_TICKER)
    additional_features = build_features(raw)
    all_features = names + ADDITIONAL_FEATURES

    if len(names) != 188 or len(all_features) != config.FEATURE_COUNT or len(set(all_features)) != config.FEATURE_COUNT:
        raise ValueError("Original feature schema does not match.")

    full = base_features.merge(additional_features[["ticker", "date"] + ADDITIONAL_FEATURES], on=["ticker", "date"], how="left", validate="one_to_one", sort=False)
    full[all_features] = full[all_features].replace([np.inf, -np.inf], np.nan)
    full[all_features] = full.groupby("ticker", sort=False)[all_features].ffill()

    position = full.groupby("ticker", sort=False).cumcount()
    if full.loc[position >= config.WARMUP_DAYS, all_features].isna().any().any():
        raise ValueError("Unresolved feature gaps after warm-up.")

    full[all_features] = full[all_features].fillna(0.0)

    # Retain the original dates, ticker order, float32 precision and NPZ keys.
    frames, prices = [], []
    for ticker in tickers:
        stock = full.loc[full.ticker.eq(ticker)].set_index("date").reindex(expected_dates)
        frames.append(stock[all_features].to_numpy(dtype=np.float32))
        prices.append(stock["close"].to_numpy(dtype=np.float32))

    features = np.stack(frames, axis=1)
    adjusted_prices = np.stack(prices, axis=1)
    minimum_origin = config.WARMUP_DAYS + max(config.WINDOWS) - 1

    if not np.isfinite(features).all() or not np.isfinite(adjusted_prices).all() or (adjusted_prices <= 0).any() or len(expected_dates) - minimum_origin - max(config.HORIZONS) < 100:
        raise ValueError("Invalid or insufficient feature panel.")

    # Do not replace the existing panel until the new file has been written.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, features=features, prices=adjusted_prices, dates=expected_dates.to_numpy(dtype="datetime64[ns]"), tickers=np.asarray(tickers), feature_names=np.asarray(all_features), min_origin_idx=minimum_origin)
    temporary.replace(output_path)
