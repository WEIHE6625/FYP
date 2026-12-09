import sqlite3

import numpy as np
import pytest

import config
from database.connection import initialize, transaction, utc_now
from services.stock.portfolio import optimize_weights
from services.stock.panel import build_matrix
from services.trading.broker import Order
from services.trading.paper_broker import PaperBroker
from services.trading.execution import execute_rebalance
from services.trading.valuation import record_equity


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.db"
    initialize(path)
    return path


# Verify schema, independent balances and persistence across connections.
def test_database(database):
    initialize(database)
    with transaction(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM accounts").fetchone()[0] == 2
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"accounts", "model_versions", "predictions", "rebalances", "allocations", "orders", "fills", "daily_equity", "job_runs", "cash_flows", "portfolio_archives",
                "crypto_policies", "crypto_equity", "crypto_policy_fills", "crypto_runs", "crypto_fills"} <= tables
        assert PaperBroker(connection).ledger(1) == (10000, {})
        assert PaperBroker(connection).ledger(2) == (10000, {})
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1


# Verify fee-on-fill accounting, duplicate prevention and no short sales.
def test_paper_broker(database):
    with transaction(database, write=True) as connection:
        broker = PaperBroker(connection)
        order = Order("test-buy", "AAPL", "buy", 10, 100, "2026-01-02T14:30:00+00:00")
        order_id = broker.place_order(1, order)
        assert broker.place_order(1, order) == order_id
        assert broker.ledger(1) == (8999, {"AAPL": 10})
        assert broker.ledger(2) == (10000, {})
        assert broker.get_order_status(order_id)["executed_quantity"] == 10
        with pytest.raises(ValueError):
            broker.place_order(1, Order("bad-sell", "AAPL", "sell", 11, 100, order.filled_at))
        with pytest.raises(ValueError):
            broker.place_order(1, Order("bad-buy", "AAPL", "buy", 1000, 100, order.filled_at))
        broker.place_order(1, Order("test-sell", "AAPL", "sell", 5, 110, order.filled_at))
        assert broker.ledger(1)[0] == pytest.approx(9548.45)
        assert broker.ledger(1)[1] == {"AAPL": 5}


# Verify optimization satisfies all allocation constraints.
def test_optimizer():
    rng = np.random.default_rng(42)
    weights = optimize_weights(np.linspace(-1, 10, 20), rng.normal(0, 0.01, (252, 20)))
    assert weights.sum() == pytest.approx(1)
    assert weights.min() >= 0
    assert weights.max() <= 0.2000001


# Verify matrix ordering and dimensions using a synthetic panel, not a parity claim.
def test_matrix():
    values = np.arange(120 * 20 * 196, dtype=float).reshape(120, 20, 196)
    panel = {"dates": np.arange(120), "features": values, "feature_names": [f"f{i}" for i in range(196)]}
    matrix = build_matrix(panel, 119, 120, ["f3", "f1"])
    assert matrix.shape == (20, 30)
    assert matrix[0, :2] == pytest.approx(values[-1, 0, [3, 1]])
    assert matrix[:, -20:] == pytest.approx(np.eye(20))


# Verify atomic monthly fills and the equity ledger.
def test_rebalance(database):
    opened = "2026-01-02T14:30:00+00:00"
    with transaction(database, write=True) as connection:
        rebalance_id = connection.execute("INSERT INTO rebalances(account_id,period_key,signal_at,planned_execution_at,status,created_at) VALUES (1,'2026-01','2025-12-31',?,'pending','2025-12-31')", (opened,)).lastrowid
        for symbol in config.TICKERS:
            connection.execute("INSERT INTO allocations(rebalance_id,symbol,pre_weight,target_weight) VALUES (?,?,0,0.05)", (rebalance_id, symbol))
        prices = {symbol: 100.0 for symbol in config.TICKERS}
        execute_rebalance(connection, rebalance_id, prices, opened)
        execute_rebalance(connection, rebalance_id, prices, opened)
        broker = PaperBroker(connection)
        cash, holdings = broker.ledger(1)
        assert cash >= 0
        assert len(holdings) == 20
        assert connection.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 20
        record_equity(connection, 1, prices, "2026-01-02", "2026-01-02T21:00:00+00:00")
        row = connection.execute("SELECT * FROM daily_equity").fetchone()
        assert row["equity"] == pytest.approx(9990.02)
        assert row["fees_today"] == pytest.approx(9.98)


# Verify transaction rollback prevents partially written rebalances.
def test_rollback(database):
    with pytest.raises(RuntimeError):
        with transaction(database, write=True) as connection:
            PaperBroker(connection).place_order(1, Order("rollback", "AAPL", "buy", 1, 100, utc_now()))
            raise RuntimeError("abort")
    with transaction(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
