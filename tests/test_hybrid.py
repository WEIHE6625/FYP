import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

import config
from database.connection import initialize, transaction
from services.stock import account, workflow
from services.stock.data import extend_price_history
from services.stock.training import evaluation_metrics, review_candidate
from services.trading.broker import Order
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import record_equity


@pytest.fixture
def database(tmp_path):

    path = tmp_path / "hybrid.db"
    initialize(path)
    return path


# Confirm the old schema can gain funding tables without changing records.
def test_migration(database) -> None:

    with transaction(database, write=True) as connection:
        connection.execute("UPDATE accounts SET initial_cash=1234 WHERE account_id=1")
        connection.execute("DROP TABLE cash_flows")
        connection.execute("DROP TABLE portfolio_archives")

    initialize(database)
    with transaction(database) as connection:
        assert PaperBroker(connection).ledger(1) == (1234, {})
        assert PaperBroker(connection).ledger(2) == (10000, {})
        assert connection.execute("SELECT COUNT(*) FROM cash_flows").fetchone()[0] == 0


# Test manual and month-end decisions using deterministic historical timestamps.
def test_hybrid_decisions(database, monkeypatch) -> None:

    prices = np.full((253, 20), 100.0)
    panel = {"dates": np.array(["2026-12-10"]), "adjusted_close": prices}
    monkeypatch.setattr(workflow, "utc_now", lambda: "2026-12-10T22:00:00+00:00")
    monkeypatch.setattr(workflow, "optimize_weights", lambda *args: np.full(20, .05))

    with transaction(database, write=True) as connection:
        model = connection.execute("""
            INSERT INTO model_versions(asset_type,model_name,role,horizon,horizon_unit,release_id,artifact_path,training_cutoff,trained_at,status)
            VALUES ('stock','XGBoost','forecaster',126,'trading_days','original','model.json','2023-12-31','2024-01-01','active')
        """).lastrowid
        for origin in ("2026-12-10", "2026-12-31"):
            for symbol in config.TICKERS:
                connection.execute("""
                    INSERT INTO predictions(model_version_id,asset_type,symbol,origin_at,target_at,horizon,horizon_unit,predicted_return_pct,origin_price,quote_currency,created_at)
                    VALUES (?,'stock',?,?,'2027-07-01',126,'trading_days',5,100,'USD',?)
                """, (model, symbol, origin, origin))

        assert workflow.plan_rebalance(connection, panel, 1) is None
        preview = workflow.preview_rebalance(connection, panel, 1)
        assert sum(row["target_weight"] for row in preview["allocations"]) == pytest.approx(1)
        assert connection.execute("SELECT COUNT(*) FROM rebalances").fetchone()[0] == 0
        decision = workflow.plan_rebalance(connection, panel, 1, "manual")
        assert workflow.plan_rebalance(connection, panel, 1, "manual") == decision
        assert connection.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
        bars = pd.DataFrame({"date": "2026-12-11", "ticker": config.TICKERS, "open": 100., "close": 90.})
        workflow.reconcile_and_value(connection, bars, 1, "2026-12-11")
        assert connection.execute("SELECT status FROM rebalances WHERE rebalance_id=?", (decision,)).fetchone()[0] == "filled"
        assert PaperBroker(connection).get_balance(1, dict.fromkeys(config.TICKERS, 90))["equity"] < 10000
        panel["dates"] = np.array(["2026-12-31"])
        monkeypatch.setattr(workflow, "utc_now", lambda: "2026-12-31T22:00:00+00:00")
        connection.execute("UPDATE accounts SET strategy_config_json=? WHERE account_id=1", (json.dumps({"automatic_rebalancing": False}),))
        monthly = workflow.plan_rebalance(connection, panel, 1)
        assert monthly is not None and monthly != decision
        assert workflow.plan_rebalance(connection, panel, 1, "manual") == monthly
        assert connection.execute("SELECT COUNT(*) FROM rebalances").fetchone()[0] == 2


# A deposit must not be treated as investment performance.
def test_funding_return_and_reset(database, monkeypatch) -> None:

    monkeypatch.setattr(account, "completed_session", lambda: "2026-12-10")
    monkeypatch.setattr(account, "utc_now", lambda: "2026-12-10T22:00:00+00:00")
    monkeypatch.setattr(account, "portfolio_status", lambda *args: {"pending": False, "cutoff": "2026-12-10", "last_valuation": "2026-12-10", "next_open": "2026-12-11T14:30:00+00:00"})
    with transaction(database, write=True) as connection:
        broker = PaperBroker(connection)
        broker.place_order(1, Order("initial", "AAPL", "buy", 50, 100, "2026-12-10T14:30:00+00:00"))
        record_equity(connection, 1, {"AAPL": 100}, "2026-12-10", "2026-12-10T21:00:00+00:00")
        account.change_funds(connection, 1, 5000)
        assert broker.ledger(1)[0] == 9995
        assert broker.ledger(1, "2026-12-10T21:00:00+00:00")[0] == 4995
        with pytest.raises(ValueError):
            account.change_funds(connection, 1, -20000)
        record_equity(connection, 1, {"AAPL": 110}, "2026-12-11", "2026-12-11T21:00:00+00:00")
        row = connection.execute("SELECT * FROM daily_equity ORDER BY valuation_date DESC LIMIT 1").fetchone()
        assert row["equity"] == 15495
        assert row["daily_return"] == pytest.approx(500 / 14995)
        assert row["cumulative_return_pct"] == pytest.approx(((9995 / 10000) * (15495 / 14995) - 1) * 100)
        account.reset_portfolio(connection, 1, 25000)
        assert broker.ledger(1) == (25000, {})
        archive = json.loads(connection.execute("SELECT snapshot_json FROM portfolio_archives").fetchone()[0])
        assert len(archive["fills"]) == 1
        assert len(archive["cash_flows"]) == 1
        assert broker.ledger(2) == (10000, {})


# A provider-wide proportional adjustment should not rewrite previous virtual-unit prices.
def test_adjusted_basis() -> None:

    tickers = config.TICKERS + [config.MARKET_TICKER]
    old = pd.DataFrame({"date": "2026-12-10", "ticker": tickers, "open": 100., "high": 100., "low": 100., "close": 100., "raw_close": 100., "volume": 100.})
    new = pd.concat([old.assign(open=50., high=50., low=50., close=50.), old.assign(date="2026-12-11", open=55., high=55., low=55., close=55.)])
    merged = extend_price_history(old, new)
    assert set(merged[merged.date == "2026-12-10"].close) == {100.}
    assert set(merged[merged.date == "2026-12-11"].close) == {110.}


# Directional accuracy excludes zero actual outcomes; no unregistered candidate may activate.
def test_candidate_metrics(database) -> None:

    metrics = evaluation_metrics(np.array([1., -1., 0.]), np.array([1., 1., 0.]))
    assert metrics["da"] == 50
    assert metrics["rmse"] == pytest.approx(np.sqrt(4 / 3))
    with transaction(database, write=True) as connection:
        with pytest.raises(ValueError):
            review_candidate(connection, "missing", True)
