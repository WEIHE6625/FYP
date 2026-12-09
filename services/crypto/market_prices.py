from math import isfinite
from sqlite3 import Connection

import pandas as pd

import config
from services.crypto.live_data import SPOT, STEP, LiveDataError, klines

JOB_NAME = "update_crypto_prices"
HISTORY_LIMIT = 2000


def period_end(interval: str, now: pd.Timestamp) -> pd.Timestamp:
    return now.tz_convert("UTC").floor(STEP[interval])


def fetch_candles(interval: str, end: pd.Timestamp, latest: dict[str, str]) -> list[tuple]:
    """Prepare a bounded batch of completed Binance spot bars outside the write transaction."""
    step = STEP[interval]
    earliest = end - HISTORY_LIMIT * step
    rows = []
    for symbol in config.CRYPTO_SYMBOLS:
        start = max(earliest, pd.Timestamp(latest[symbol])) if symbol in latest else earliest
        if start >= end:
            continue

        frame = klines(SPOT, symbol, interval, start, end)
        frame = frame.loc[frame.open_time_utc.ge(start) & frame.open_time_utc.lt(end)]
        expected = pd.date_range(start, end, freq=step, inclusive="left")
        if not expected.equals(pd.DatetimeIndex(frame.open_time_utc)):
            raise LiveDataError(f"Binance returned an incomplete {interval} candle range for {symbol}.")

        for bar in frame.itertuples(index=False):
            close = bar.open_time_utc + step
            fields = (bar.open, bar.high, bar.low, bar.close, bar.volume)
            if (
                bar.close_time != close.value // 1_000_000 - 1
                or not all(isfinite(value) for value in fields)
                or not 0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
                or bar.volume < 0
            ):
                raise LiveDataError(f"Invalid Binance {interval} candle for {symbol} at {bar.open_time_utc}.")
            rows.append((symbol, interval, bar.open_time_utc.isoformat(timespec="seconds"),
                         close.isoformat(timespec="seconds"), *map(float, fields)))
    return rows


def latest_closes(connection: Connection, interval: str) -> dict[str, str]:
    rows = connection.execute(
        "SELECT symbol, MAX(close_at) AS close_at FROM crypto_bars WHERE interval=? GROUP BY symbol",
        (interval,),
    )
    return {row["symbol"]: row["close_at"] for row in rows}


def save_candles(connection: Connection, rows: list[tuple]) -> None:
    connection.executemany(
        """INSERT INTO crypto_bars (symbol,interval,open_at,close_at,open,high,low,close,volume)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(symbol,interval,open_at) DO NOTHING""",
        rows,
    )
