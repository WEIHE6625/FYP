import numpy as np
import pandas as pd
import pytest

import config
from services.stock.backtest import rebalance_units, run_backtest, summarize_equity
from services.stock.history import historical_forecast, price_chart


# Confirm that simulated fees reduce cash without borrowing or short selling.
def test_historical_rebalance() -> None:

    prices = np.array([100.0, 200.0])
    cash, units, differences, fees = rebalance_units(10000.0, np.zeros(2), prices, np.array([0.5, 0.5]), 0.001)

    assert cash >= 0
    assert np.all(units >= 0)
    assert fees.sum() == pytest.approx(9.98)
    assert cash + units @ prices == pytest.approx(10000 - fees.sum())


# Include opening losses in drawdown and cumulative performance.
def test_historical_metrics() -> None:

    metrics = summarize_equity([9000.0, 9500.0], 10000.0, 0.0, 0.0)

    assert metrics["return_pct"] == pytest.approx(-5.0)
    assert metrics["drawdown_pct"] == pytest.approx(-10.0)


# Use the supplied local artifacts when available; never download data for tests.
@pytest.mark.skipif(not config.STOCK_PANEL.exists() or not config.STOCK_RAW.exists() or not (config.STOCK_MODELS / "releases/original/manifest.json").exists(), reason="Stored model and market artifacts required")
def test_historical_forecast_and_backtest() -> None:

    forecast = historical_forecast("AAPL", 126, "2024-01-02")["latest"]
    chart = price_chart("AAPL", 126, forecast)

    assert forecast["target_at"] == "2024-07-03"
    assert forecast["actual_return_pct"] is not None
    assert chart["predicted_price"] == pytest.approx(forecast["origin_price"] * (1 + forecast["predicted_return_pct"] / 100))
    assert len(chart["dates"]) == len(chart["open"]) == len(chart["close"])

    with pytest.raises(ValueError):
        historical_forecast("AAPL", 126, "2023-12-29")

    result = run_backtest("2024-01-02", "2024-03-28", 10000.0, 126, "monthly", 0.001)
    first = result["allocations"][-1]

    assert result["chart"][0]["portfolio"] == 10000.0
    assert first["signal"] == "2024-01-02"
    assert first["date"] == "2024-01-03"
    assert all(pd.Timestamp(item["date"]) > pd.Timestamp(item["signal"]) for item in result["allocations"])
    assert all(sum(weight["weight"] for weight in item["weights"]) == pytest.approx(1.0, abs=1e-6) for item in result["allocations"])
    assert result["summary"]["fees"] > 0
