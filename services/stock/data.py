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
    # Do not silently change the price basis of already-held virtual units.
    if config.STOCK_RAW.exists():
        previous = pd.read_csv(config.STOCK_RAW, dtype={"date": str})
        overlap = previous.merge(output, on=["date", "ticker"], suffixes=("_old", "_new"))
        if not overlap.empty and not np.allclose(overlap["close_old"], overlap["close_new"], rtol=1e-5, atol=1e-5):
            from database.connection import transaction
            with transaction() as connection:
                has_fills = connection.execute("SELECT 1 FROM fills f JOIN orders o ON f.order_id=o.order_id JOIN accounts a ON o.account_id=a.account_id WHERE a.asset_type='stock' LIMIT 1").fetchone()
            if has_fills:
                raise RuntimeError("Historical adjusted prices were revised. Reconcile the virtual-unit price basis before continuing.")

    config.STOCK_RAW.parent.mkdir(parents=True, exist_ok=True)
    temporary = config.STOCK_RAW.with_suffix(".tmp")
    output.to_csv(temporary, index=False)
    temporary.replace(config.STOCK_RAW)

    return output
