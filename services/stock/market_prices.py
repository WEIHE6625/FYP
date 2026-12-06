import numpy as np
import pandas as pd

import config


# Read completed market bars from the existing daily data cache.
def market_price_data(symbol: str, period: str) -> dict:

    if symbol not in config.TICKERS + [config.MARKET_TICKER] or period not in ("3m", "1y", "all"):
        raise ValueError("Unsupported stock or chart period.")
    if not config.STOCK_RAW.exists():
        raise ValueError("Market data is not available. Run Update market data first.")

    bars = pd.read_csv(config.STOCK_RAW, parse_dates=["date"])
    bars = bars[bars["ticker"] == symbol].sort_values("date").copy()
    if bars.empty or bars["date"].isna().any() or bars["date"].duplicated().any():
        raise ValueError("Missing or invalid stock price history.")

    if period != "all":
        months = 3 if period == "3m" else 12
        bars = bars[bars["date"] >= bars.iloc[-1]["date"] - pd.DateOffset(months=months)]

    fields = ["open", "high", "low", "close"]
    values = bars[fields].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid observed OHLC data. Refresh market data first.")

    # The cache retains provider close and proportionally adjusted OHLC.
    # Reverse the per-session adjustment for a market-price view when available.
    raw = "raw_close" in bars.columns
    if raw:
        raw_close = bars["raw_close"].to_numpy(dtype=float)
        if not np.isfinite(raw_close).all() or (raw_close <= 0).any():
            raise ValueError("Invalid observed closing prices. Refresh market data first.")
        values = values * (raw_close / values[:, 3])[:, None]
        values[:, 3] = raw_close

    close = values[:, 3]
    return {"dates": bars["date"].dt.strftime("%Y-%m-%d").tolist(),
            **{field: values[:, index].tolist() for index, field in enumerate(fields)},
            "latest_close": float(close[-1]), "change_pct": float((close[-1] / close[-2] - 1) * 100) if len(close) > 1 else None,
            "adjusted": not raw}
