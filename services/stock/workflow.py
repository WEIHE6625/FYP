import sqlite3
import json

import exchange_calendars as xcals
import numpy as np
import pandas as pd

import config
from database.connection import utc_now
from services.stock.portfolio import optimize_weights
from services.trading.paper_broker import PaperBroker
from services.trading.execution import execute_rebalance
from services.trading.valuation import record_equity


# Reject a stale or incomplete inference panel.
def verify_latest_panel(panel: dict, cutoff: str) -> None:

    dates = pd.DatetimeIndex(pd.to_datetime(panel["dates"].astype(str)))
    if dates[-1].strftime("%Y-%m-%d") != cutoff:
        raise ValueError("Feature panel is stale. Regenerate using the original feature pipeline.")
    calendar = xcals.get_calendar("XNYS", start=str(dates[0].date()))
    expected = calendar.sessions_in_range(dates[0], dates[-1]).tz_localize(None)
    if not dates.equals(expected):
        raise ValueError("Feature panel contains missing or irregular trading sessions.")


# Persist one monthly allocation for the next US market open.
def plan_rebalance(connection: sqlite3.Connection, panel: dict, account_id: int) -> int:

    origin = str(panel["dates"][-1])[:10]
    calendar = xcals.get_calendar("XNYS")
    next_session = calendar.next_session(pd.Timestamp(origin))
    period = next_session.strftime("%Y-%m")
    if origin[:7] == period:
        raise ValueError("Stock rebalance signals must be generated at month-end.")
    previous = connection.execute("SELECT rebalance_id FROM rebalances WHERE account_id=? AND period_key=?", (account_id, period)).fetchone()
    if previous:
        return previous["rebalance_id"]

    forecasts = connection.execute("""
        SELECT p.* FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id
        WHERE p.asset_type='stock' AND p.horizon=126 AND p.origin_at=? AND m.status='active'
    """, (origin,)).fetchall()
    predictions = {row["symbol"]: row["predicted_return_pct"] for row in forecasts}
    if set(predictions) != set(config.TICKERS):
        raise ValueError("Complete current 126-day forecasts are required.")
    closes = panel["adjusted_close"]
    returns = closes[1:] / closes[:-1] - 1
    weights = optimize_weights(np.array([predictions[symbol] for symbol in config.TICKERS]), returns)
    prices = dict(zip(config.TICKERS, closes[-1]))
    broker = PaperBroker(connection)
    holdings = broker.get_holdings(account_id, prices)
    equity = broker.get_balance(account_id, prices)["equity"]
    if equity <= 0:
        raise ValueError("Account has no positive equity.")
    signal = calendar.session_close(pd.Timestamp(origin)).isoformat()
    planned = calendar.session_open(next_session).isoformat()
    cursor = connection.execute("""
        INSERT INTO rebalances(account_id,model_version_id,period_key,signal_at,planned_execution_at,status,strategy_details_json,created_at)
        VALUES (?,?,?,?,?,'pending',?,?)
    """, (account_id, forecasts[0]["model_version_id"], period, signal, planned, json.dumps({"strategy": "max_sharpe", "forecast_horizon": 126, "max_weight": config.MAX_WEIGHT}), utc_now()))
    rebalance_id = cursor.lastrowid

    for symbol, weight in zip(config.TICKERS, weights):
        pre_weight = holdings.get(symbol, {}).get("value", 0) / equity
        connection.execute("""
            INSERT INTO allocations(rebalance_id,symbol,pre_weight,target_weight,predicted_return_pct) VALUES (?,?,?,?,?)
        """, (rebalance_id, symbol, pre_weight, float(weight), predictions[symbol]))

    return rebalance_id


# Reconcile planned opens using observed completed bars; skip decisions made after the open.
def reconcile_and_value(connection: sqlite3.Connection, bars: pd.DataFrame, account_id: int, cutoff: str) -> None:

    calendar = xcals.get_calendar("XNYS")
    current_bars = bars[bars["date"] == cutoff].set_index("symbol")
    rebalances = connection.execute("SELECT * FROM rebalances WHERE account_id=? AND status='pending' ORDER BY planned_execution_at", (account_id,)).fetchall()
    for rebalance in rebalances:
        planned = rebalance["planned_execution_at"]
        if planned[:10] > cutoff:
            continue
        if rebalance["created_at"] >= planned or planned[:10] != cutoff:
            connection.execute("UPDATE rebalances SET status='skipped',reason=? WHERE rebalance_id=?", ("Missed execution session or decision created after open; no retrospective fills.", rebalance["rebalance_id"]))
            continue
        prices = current_bars["open"].to_dict()
        execute_rebalance(connection, rebalance["rebalance_id"], prices, planned)

    record_equity(connection, account_id, current_bars["close"].to_dict(), cutoff, calendar.session_close(pd.Timestamp(cutoff)).isoformat())
