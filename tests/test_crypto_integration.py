import json
import math

import pytest

import config
from database.connection import initialize, transaction
from services.crypto.integration import load_adapter
from services.crypto.records import forecast_view, forecasts, model_options, prices, run_records


# A disabled adapter must not import libraries or execute any work.
def test_unconfigured_adapter(monkeypatch):
    monkeypatch.setattr(config, "CRYPTO_ADAPTER_MODULE", "")
    with pytest.raises(ValueError, match="not configured"):
        load_adapter()


# Synthetic fixtures test data contracts only; never shipped as application records.
def test_crypto_records(tmp_path, monkeypatch):
    from app import create_app

    database = tmp_path / "test.db"
    monkeypatch.setattr(config, "DATABASE_PATH", database)
    monkeypatch.setattr(config, "CRYPTO_RELEASE", None)
    monkeypatch.setattr(config, "CRYPTO_RELEASES", tmp_path / "releases")
    initialize(database)
    with transaction(database, write=True) as connection:
        for unit, interval in [("hour", "1h"), ("day", "1d")]:
            connection.execute("INSERT INTO crypto_models VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (unit, "fixture", "BTCUSDT", "log_return", 1, unit, interval, "fixture model", "fixture window", "2024-08-31", "fixture", "{}", "{}", "active"))
        connection.execute("INSERT INTO crypto_bars VALUES (?,?,?,?,?,?,?,?,?)", ("BTCUSDT", "1h", "2026-09-01T00:00:00+00:00", "2026-09-01T01:00:00+00:00", 100, 101, 99, 100, 1))
        connection.execute("INSERT INTO crypto_forecasts VALUES (?,?,?,?,?,?,?,?)", ("hour", "2026-09-01T01:00:00+00:00", "2026-09-01T02:00:00+00:00", "2026-09-01T01:00:00+00:00", 100, json.dumps({"value": math.log(1.1), "unit": "log_return"}), None, None))
        models = model_options(connection, "BTCUSDT", "log_return")
        assert [model["horizon_unit"] for model in models] == ["hour", "day"]
        history = forecasts(connection, "hour", "latest")
        assert forecast_view(connection, models[0], history[0])["chart"]["predicted_price"] == pytest.approx(110)
        chart = prices(connection, "BTCUSDT", "1h")
        assert chart["currency"] == "USDT" and chart["change_pct"] is None
        connection.execute("INSERT INTO crypto_bars VALUES (?,?,?,?,?,?,?,?,?)", ("BTCUSDT", "1h", "2026-09-01T01:00:00+00:00", "2026-09-01T02:00:00+00:00", 100, 111, 99, 110, 2))
        chart = prices(connection, "BTCUSDT", "1h")
        assert chart["latest_close"] == 110 and chart["change_pct"] == pytest.approx(10)
        assert forecasts(connection, "hour", "historical", "2026-09-01T00:00:00+00:00") == []
        for kind in ("paper", "backtest"):
            for seed in (42, 123, 2026):
                connection.execute("INSERT INTO crypto_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)", (f"{kind}-{seed}", kind, "M1", seed, "fixture", "policy", 10000, "2026-09-01T00:00:00+00:00", "{}", "{}", "active"))
        assert len(run_records(connection, "paper", "")["runs"]) == 3
        assert run_records(connection, "paper", "backtest-42")["run"] is None
        assert run_records(connection, "backtest", "backtest-42")["run"]["seed"] == 42
        assert connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0

    client = create_app().test_client()
    page = client.get("/crypto/prices?symbol=BTCUSDT&interval=1h")
    assert page.status_code == 200 and b"+10.00%" in page.data
    assert b"Latest saved candle close: 2026-09-01 10:00 MYT" in page.data
    assert b'"2026-09-01T10:00:00"' in page.data and b'"time_zone": "MYT"' in page.data
    assert b'href="/crypto/prices" aria-current="page"' in page.data
    assert client.get("/crypto/prediction?model_id=hour").status_code == 200
    paper = client.get("/crypto/portfolio?run_id=paper-42")
    assert paper.status_code == 200 and b"paper-42" in paper.data and b"backtest-42" not in paper.data
    stock = client.get("/stock/portfolio")
    assert stock.status_code == 200 and b"paper-42" not in stock.data
    with transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM crypto_runs").fetchone()[0] == 6
        assert connection.execute("SELECT COUNT(*) FROM crypto_policy_fills").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM job_runs").fetchone()[0] == 0
