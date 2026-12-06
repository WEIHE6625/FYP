import copy

import numpy as np
import pandas as pd
import pytest

import config
from database.connection import initialize, transaction
from services.stock import simulation


@pytest.fixture
def snapshot():
    dates = pd.bdate_range("2024-01-02", "2024-02-09").difference(pd.DatetimeIndex(["2024-01-15"]))
    count = len(config.TICKERS)
    prices = np.full((len(dates), count + 1), 100.0)
    return {"dates": dates.strftime("%Y-%m-%d").tolist(), "opens": prices.tolist(), "closes": prices.tolist(),
            "risk_closes": np.full((252 + len(dates), count), 100.0).tolist(), "lookback": 252,
            "predictions": np.full((len(dates), count), 1.0).tolist(), "month_ends": [date.day == 31 for date in dates],
            "tickers": config.TICKERS[:], "capital": 10000.0, "horizon": 126, "fee": 0.001,
            "cutoff": "2023-12-31", "window": 120, "release": "original"}


# Advance options resolve trading sessions, not calendar-day offsets.
def test_advance_options(snapshot):
    for mode, count, date, expected in [("1", "", "", "2024-01-03"), ("5", "", "", "2024-01-09"),
                                        ("21", "", "", "2024-02-01"), ("custom", "10", "", "2024-01-17"),
                                        ("date", "", "2024-01-13", "2024-01-16"), ("month", "", "", "2024-01-31")]:
        assert snapshot["dates"][simulation.advance_target(snapshot, 0, mode, count, date)] == expected
    with pytest.raises(ValueError):
        simulation.advance_target(snapshot, 0, "custom", "0")
    with pytest.raises(ValueError):
        simulation.advance_target(snapshot, 0, "date", date="2024-01-01")
    assert simulation.advance_target(snapshot, 0, "custom", "9999") == len(snapshot["dates"]) - 1


# Verify next-open execution, funding-neutral returns, monthly processing and full undo.
def test_simulation_lifecycle(snapshot):
    state = simulation.new_state(snapshot)
    run = {"version": 1, "snapshot": snapshot, "state": state, "checkpoint": None}
    simulation.apply_action(run, "deposit", {"amount": "2000"})
    simulation.apply_action(run, "withdraw", {"amount": "1000"})
    assert state["chart"][0]["portfolio"] == 10000
    simulation.apply_action(run, "rebalance", {})
    assert not state["trades"]
    with pytest.raises(ValueError):
        simulation.change_funds(snapshot, state, 100)
    with pytest.raises(ValueError):
        simulation.schedule(snapshot, state, "Manual")
    simulation.apply_action(run, "advance", {"advance_mode": "1"})
    assert state["trades"][0]["date"] == "2024-01-03"
    assert state["ledgers"]["portfolio"]["recorded"] == pytest.approx(11000 - state["ledgers"]["portfolio"]["fees"])
    assert state["ledgers"]["portfolio"]["index"] == pytest.approx(state["ledgers"]["portfolio"]["recorded"] / 11000)
    simulation.change_funds(snapshot, state, 500)
    simulation.schedule(snapshot, state, "Manual")
    previous = copy.deepcopy(state)
    simulation.apply_action(run, "advance", {"advance_mode": "month"})
    assert snapshot["dates"][state["cursor"]] == "2024-01-31"
    assert state["decisions"][-1]["trigger"] == "Automatic month-end"
    assert state["decisions"][-1]["status"] == "Pending"
    assert state["decisions"][-1]["date"] == "2024-02-01"
    simulation.apply_action(run, "undo", {})
    previous["hindsight"] = True
    assert run["state"] == previous
    assert run["checkpoint"] is None


# Saving and reading a simulation must not touch any current trading account.
def test_persistence_and_isolation(tmp_path, snapshot):
    path = tmp_path / "paper.db"
    initialize(path)
    with transaction(path, write=True) as connection:
        before = {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in ("accounts", "orders", "fills", "daily_equity", "cash_flows", "predictions")}
        run = {"version": 1, "snapshot": snapshot, "state": simulation.new_state(snapshot), "checkpoint": None}
        simulation.apply_action(run, "rebalance", {})
        simulation.apply_action(run, "advance", {"advance_mode": "5"})
        simulation.save_simulation(connection, run)
    initialize(path)
    with transaction(path) as connection:
        saved = simulation.load_simulation(connection)
        assert saved == run
        for table, rows in before.items():
            assert [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] == rows
        view = simulation.simulation_view(saved, inspect="2024-01-02")
        assert view["inspection"]["date"] == "2024-01-02"
        assert not view["holdings"]
        assert view["chart"][-1]["date"] == "2024-01-09"
        assert "snapshot" not in view and "predictions" not in view
        with pytest.raises(ValueError):
            simulation.simulation_view(saved, inspect="2024-02-01")
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


# A multi-day advance must match successive single-day advances exactly.
def test_sequential_advancement(snapshot):
    first = simulation.new_state(snapshot)
    simulation.schedule(snapshot, first, "Initialization")
    second = copy.deepcopy(first)
    target = len(snapshot["dates"]) - 1
    simulation.advance(snapshot, first, target)
    for day in range(1, target + 1):
        simulation.advance(snapshot, second, day)
    assert first == second
    assert first["pending"] is None
    assert len(first["chart"]) == len(snapshot["dates"])
