import pandas as pd
import pytest

import config
from database.connection import transaction
from scripts.update_crypto_prices import main
from services.crypto import market_prices


@pytest.fixture
def feed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "prices.db")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(market_prices, "HISTORY_LIMIT", 3)

    calls = []
    delayed = set()

    def klines(base, symbol, interval, start, end):
        assert base == market_prices.SPOT
        calls.append((symbol, interval, start, end))
        step = market_prices.STEP[interval]
        # Include the current candle to check that the updater discards it.
        opens = pd.date_range(start, end, freq=step)
        if (symbol, interval) in delayed:
            opens = opens[opens != end - step]
        return pd.DataFrame({
            "open_time_utc": opens,
            "close_time": [(stamp + step).value // 1_000_000 - 1 for stamp in opens],
            "open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 10.0,
        })

    monkeypatch.setattr(market_prices, "klines", klines)
    return calls, delayed


def test_refresh_deduplicates_each_interval_and_catches_up(feed):
    calls, _ = feed
    first = pd.Timestamp("2026-12-06T00:02:00Z")
    main(first)
    assert [interval for _, interval, _, _ in calls] == ["1h"] * 3 + ["1d"] * 3

    main(first + pd.Timedelta(minutes=20))
    assert len(calls) == 6

    main(first + pd.Timedelta(hours=2))
    assert [interval for _, interval, _, _ in calls[6:]] == ["1h"] * 3
    assert calls[-1][2:] == (first.floor("h"), first.floor("h") + pd.Timedelta(hours=2))
    with transaction() as connection:
        assert {tuple(row) for row in connection.execute(
            "SELECT interval, COUNT(*), MAX(close_at) FROM crypto_bars GROUP BY interval"
        )} == {("1h", 15, "2026-12-06T02:00:00+00:00"), ("1d", 9, "2026-12-06T00:00:00+00:00")}

    main(first + pd.Timedelta(days=2))
    assert [interval for _, interval, _, _ in calls[9:]] == ["1h"] * 3 + ["1d"] * 3
    assert calls[-1][2:] == (first.floor("D"), first.floor("D") + pd.Timedelta(days=2))


def test_missing_candle_retries_without_partial_writes(feed):
    calls, delayed = feed
    delayed.add(("ETHUSDT", "1h"))
    now = pd.Timestamp("2026-12-06T00:02:00Z")
    with pytest.raises(ExceptionGroup) as error:
        main(now)
    assert "incomplete 1h candle range for ETHUSDT" in str(error.value.exceptions[0])
    with transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM crypto_bars WHERE interval='1h'").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM crypto_bars WHERE interval='1d'").fetchone()[0] == 9

    calls.clear()
    delayed.clear()
    main(now)
    assert [interval for _, interval, _, _ in calls] == ["1h"] * 3
    with transaction() as connection:
        attempts = connection.execute(
            "SELECT attempt, status FROM job_runs WHERE period_key LIKE '1h:%' ORDER BY attempt"
        )
        assert [tuple(row) for row in attempts] == [(1, "failed"), (2, "success")]
