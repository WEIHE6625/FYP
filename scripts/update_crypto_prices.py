"""Refresh the crypto price dashboard from public Binance spot candles."""

import pandas as pd

from database.connection import transaction
from scripts.jobs import run_job
from services.crypto.market_prices import JOB_NAME, fetch_candles, latest_closes, period_end, save_candles


def refresh(interval: str, end: pd.Timestamp) -> bool:
    def operation() -> None:
        with transaction() as connection:
            latest = latest_closes(connection, interval)
        rows = fetch_candles(interval, end, latest)
        with transaction(write=True) as connection:
            save_candles(connection, rows)

    period = f"{interval}:{end.isoformat(timespec='seconds')}"
    return run_job(JOB_NAME, period, operation, asset_type="crypto")


def main(now: pd.Timestamp | None = None) -> None:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    failures = []
    for interval in ("1h", "1d"):
        try:
            refresh(interval, period_end(interval, now))
        except Exception as error:
            # Let the other interval finish. A failed period remains retryable.
            failures.append(error)
    if failures:
        raise ExceptionGroup("Crypto price refresh failed", failures)


if __name__ == "__main__":
    main()
