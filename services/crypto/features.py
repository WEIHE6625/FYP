"""Model features F1 (hourly) and F3 (daily), computed in memory with the formulas of the research collection notebook.

F2 and F4 are column subsets of F1 and F3, so a model selects its own predictors from the full frame.
"""
import numpy as np
import pandas as pd

MARKET_FEATURES = ["open", "high", "low", "close", "volume", "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume"]
EXTERNAL_FEATURES = [
    "onchain_active_addresses", "onchain_balance_addresses", "onchain_transaction_count", "onchain_transfer_count", "onchain_mvrv",
    "onchain_exchange_inflow_usd", "onchain_exchange_outflow_usd", "onchain_total_fees_native", "onchain_hash_rate",
    "deriv_funding_rate", "deriv_open_interest_base", "deriv_open_interest_usdt", "deriv_top_trader_account_ratio", "deriv_top_trader_position_ratio",
    "deriv_account_long_short_ratio", "deriv_taker_long_short_volume_ratio", "deriv_perp_close", "deriv_perp_quote_volume",
]
FREQUENCIES = {
    "1h": {"unit": "h", "return_windows": (1, 2, 3, 6, 12, 24, 72, 168), "rolling_windows": (3, 6, 12, 24, 72, 168), "volume_windows": (3, 6, 24, 72, 168), "gk_window": 24},
    "1d": {"unit": "d", "return_windows": (1, 2, 3, 7, 14, 30, 60, 90), "rolling_windows": (3, 7, 14, 30, 60, 90), "volume_windows": (3, 7, 14, 30, 90), "gk_window": 30},
}


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:

    return a.astype("float64").div(b.astype("float64").replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


# Wilder RMA initialized with the arithmetic mean of the first period valid points.
def wilder_average(series: pd.Series, period: int) -> pd.Series:

    values = series.to_numpy(dtype="float64")
    output = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) < period:
        return pd.Series(output, index=series.index)
    if np.any(np.diff(valid) != 1):
        raise ValueError("Unexpected missing values inside a market segment")
    seed = int(valid[period - 1])
    output[seed] = values[valid[:period]].mean()
    for pos in range(seed + 1, len(values)):
        output[pos] = (output[pos - 1] * (period - 1) + values[pos]) / period

    return pd.Series(output, index=series.index)


def wilder_rsi(series: pd.Series, period: int = 14) -> pd.Series:

    changes = series.diff()
    gain, loss = wilder_average(changes.clip(lower=0), period), wilder_average((-changes).clip(lower=0), period)
    rsi = 100 - 100 / (1 + safe_divide(gain, loss))
    rsi = rsi.mask(loss.eq(0) & gain.gt(0), 100)
    rsi = rsi.mask(gain.eq(0) & loss.gt(0), 0)

    return rsi.mask(gain.eq(0) & loss.eq(0), 50)


# frame: one row per candle with open_time_utc, segment_id, the market columns and the 18 external columns.
def engineer(frame: pd.DataFrame, frequency: str) -> pd.DataFrame:

    cfg = FREQUENCIES[frequency]
    suffix = cfg["unit"]
    seg, close = frame["segment_id"], frame["close"]
    out: dict[str, pd.Series] = {}
    shift = lambda s, n=1: s.groupby(seg, sort=False).shift(n)
    mean = lambda s, n: s.groupby(seg, sort=False).transform(lambda x: x.rolling(n, min_periods=n).mean())
    std = lambda s, n, ddof=1: s.groupby(seg, sort=False).transform(lambda x: x.rolling(n, min_periods=n).std(ddof=ddof))
    ema = lambda s, span: s.groupby(seg, sort=False).transform(lambda x: x.ewm(span=span, adjust=False, min_periods=span).mean())

    for n in cfg["return_windows"]:
        out[f"log_return_{n}{suffix}"] = np.log(close / shift(close, n))
    out["candle_range"] = (frame["high"] - frame["low"]) / frame["open"]
    out["candle_body"] = (close - frame["open"]) / frame["open"]
    out["upper_wick"] = (frame["high"] - frame[["open", "close"]].max(axis=1)) / frame["open"]
    out["lower_wick"] = (frame[["open", "close"]].min(axis=1) - frame["low"]) / frame["open"]
    one = out[f"log_return_1{suffix}"]
    for n in cfg["rolling_windows"]:
        out[f"return_mean_{n}{suffix}"] = mean(one, n)
        out[f"return_std_{n}{suffix}"] = std(one, n)
        out[f"sma_ratio_{n}{suffix}"] = safe_divide(close, mean(close, n)) - 1
    for span in (12, 24):
        out[f"ema_ratio_{span}{suffix}"] = safe_divide(close, ema(close, span)) - 1
    out[f"rsi_14{suffix}"] = close.groupby(seg, sort=False).transform(lambda s: wilder_rsi(s, 14))
    macd = ema(close, 12) - ema(close, 26)
    signal = macd.groupby(seg, sort=False).transform(lambda s: s.ewm(span=9, adjust=False, min_periods=9).mean())
    out["macd_line"], out["macd_signal"], out["macd_histogram"] = macd, signal, macd - signal
    middle, sigma = mean(close, 20), std(close, 20, ddof=0)
    upper, lower = middle + 2 * sigma, middle - 2 * sigma
    width = upper - lower
    out[f"bollinger_width_20{suffix}"] = safe_divide(width, middle)
    out[f"bollinger_position_20{suffix}"] = safe_divide(close - lower, width).mask(width.eq(0), 0.5)
    previous = shift(close)
    true_range = pd.concat([frame["high"] - frame["low"], (frame["high"] - previous).abs(), (frame["low"] - previous).abs()], axis=1).max(axis=1)
    out[f"atr_ratio_14{suffix}"] = safe_divide(true_range.groupby(seg, sort=False).transform(lambda s: wilder_average(s, 14)), close)
    hl, co = np.log(frame["high"] / frame["low"]), np.log(close / frame["open"])
    out[f"garman_klass_volatility_{cfg['gk_window']}{suffix}"] = np.sqrt(mean(0.5 * hl.pow(2) - (2 * np.log(2) - 1) * co.pow(2), cfg["gk_window"]).clip(lower=0))
    log_volume, log_quote = np.log1p(frame["volume"]), np.log1p(frame["quote_asset_volume"])
    out["log_volume"], out["log_quote_volume"] = log_volume, log_quote
    out["volume_log_change"], out["quote_volume_log_change"] = log_volume - shift(log_volume), log_quote - shift(log_quote)
    for column, prefix in (("volume", "base_volume"), ("quote_asset_volume", "quote_volume")):
        for n in cfg["volume_windows"]:
            avg = mean(frame[column], n)
            out[f"{prefix}_mean_{n}{suffix}"], out[f"{prefix}_std_{n}{suffix}"] = avg, std(frame[column], n)
            out[f"{prefix}_relative_{n}{suffix}"] = safe_divide(frame[column], avg)
    trades = frame["number_of_trades"]
    idle = frame["volume"].eq(0) & trades.eq(0)
    size = safe_divide(frame["volume"], trades).mask(trades.eq(0), 0)
    out["log_number_of_trades"] = np.log1p(trades)
    out["zero_activity_indicator"] = idle.astype("int8")
    out["taker_buy_ratio"] = safe_divide(frame["taker_buy_base_asset_volume"], frame["volume"]).mask(idle, 0)
    out["average_trade_size_base"], out["log_average_trade_size_base"] = size, np.log1p(size)
    t = frame["open_time_utc"]
    out["day_of_week_sin"], out["day_of_week_cos"] = np.sin(2 * np.pi * t.dt.dayofweek / 7), np.cos(2 * np.pi * t.dt.dayofweek / 7)
    if frequency == "1h":
        out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * t.dt.hour / 24), np.cos(2 * np.pi * t.dt.hour / 24)
    else:
        out["month_of_year_sin"], out["month_of_year_cos"] = np.sin(2 * np.pi * (t.dt.month - 1) / 12), np.cos(2 * np.pi * (t.dt.month - 1) / 12)
    out["deriv_futures_spot_basis"] = safe_divide(frame["deriv_perp_close"], close) - 1
    oi = shift(frame["deriv_open_interest_usdt"])
    out[f"deriv_open_interest_change_1{suffix}"] = safe_divide(frame["deriv_open_interest_usdt"], oi.where(oi.gt(0))) - 1
    out["deriv_futures_spot_volume_ratio"] = safe_divide(frame["deriv_perp_quote_volume"], frame["quote_asset_volume"])

    engineered = pd.DataFrame(out, index=frame.index).replace([np.inf, -np.inf], np.nan)

    return pd.concat([frame[["open_time_utc", "segment_id", *MARKET_FEATURES, *EXTERNAL_FEATURES]], engineered], axis=1)
