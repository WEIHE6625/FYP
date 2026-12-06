from datetime import datetime, timezone

import exchange_calendars as xcals
import pandas as pd
import numpy as np

import config


# Find the latest fully completed NYSE session.
def completed_session() -> str:

    calendar = xcals.get_calendar("XNYS")
    now = pd.Timestamp(datetime.now(timezone.utc))
    today = now.tz_convert("America/New_York").strftime("%Y-%m-%d")
    session = calendar.date_to_session(pd.Timestamp(today), direction="previous")

    if calendar.session_close(session) > now:
        session = calendar.previous_session(session)

    return session.strftime("%Y-%m-%d")


# Download adjusted bars with raw close retained; reject incomplete calendars.
def download_prices() -> pd.DataFrame:

    import yfinance as yf

    cutoff = completed_session()
    end = (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tickers = config.TICKERS + ["SPY"]
    raw = yf.download(tickers, start=config.STOCK_START_DATE, end=end, auto_adjust=False, progress=False)
    calendar = xcals.get_calendar("XNYS", start=config.STOCK_START_DATE)
    expected = calendar.sessions_in_range(calendar.first_session, cutoff).tz_localize(None)
    frames = []

    for symbol in tickers:
        bars = raw.xs(symbol, axis=1, level=1).copy().reindex(expected)
        required = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        if bars[required].isna().any().any() or (bars[["Close", "Adj Close"]] <= 0).any().any():
            raise ValueError(f"Missing or invalid market sessions for {symbol}; no future fill permitted.")
        ratio = bars["Adj Close"] / bars["Close"]
        frame = pd.DataFrame({"date": bars.index.strftime("%Y-%m-%d"), "ticker": symbol, "open": bars["Open"].to_numpy() * ratio.to_numpy(), "high": bars["High"].to_numpy() * ratio.to_numpy(), "low": bars["Low"].to_numpy() * ratio.to_numpy(), "close": bars["Adj Close"].to_numpy(), "raw_close": bars["Close"].to_numpy(), "volume": bars["Volume"].to_numpy()})
        frames.append(frame)

    output = pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
    # Preserve the already-used adjusted-price basis across provider dividend revisions.
    if config.STOCK_RAW.exists():
        previous = pd.read_csv(config.STOCK_RAW, dtype={"date": str})
        output = extend_price_history(previous, output)

    config.STOCK_RAW.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.STOCK_RAW.with_suffix(".tmp")
    output.to_csv(temporary, index=False)
    temporary.replace(config.STOCK_RAW)

    return output


# Append fresh bars in the same virtual-unit price basis as the retained history.
def extend_price_history(previous: pd.DataFrame, downloaded: pd.DataFrame) -> pd.DataFrame:

    if previous.duplicated(["date", "ticker"]).any():
        raise ValueError("Stored market data contains duplicate ticker-date rows.")

    if "raw_close" not in previous:
        previous = previous.assign(raw_close=previous["close"])

    frames = []
    for symbol in config.TICKERS + [config.MARKET_TICKER]:
        old = previous[previous["ticker"] == symbol].sort_values("date")
        new = downloaded[downloaded["ticker"] == symbol].sort_values("date")
        if old.empty or new.empty:
            raise ValueError(f"Missing price history for {symbol}.")

        overlap = old.merge(new, on=["date", "ticker"], suffixes=("_old", "_new")).tail(20)
        if overlap.empty or overlap.iloc[-1]["date"] != old.iloc[-1]["date"]:
            raise ValueError(f"Cannot reconcile adjusted prices for {symbol} at the last stored session.")

        ratios = overlap["close_old"].to_numpy() / overlap["close_new"].to_numpy()
        scale = float(ratios[-1])
        if not np.isfinite(ratios).all() or scale <= 0 or not np.allclose(ratios, scale, rtol=0.001, atol=0):
            raise ValueError(f"Historical adjusted prices changed non-proportionally for {symbol}; review the price basis.")

        additions = new[new["date"] > old.iloc[-1]["date"]].copy()
        for field in ("open", "high", "low", "close"):
            additions[field] *= scale
        frames.extend([old, additions])

    return pd.concat(frames, ignore_index=True).sort_values(["date", "ticker"])
