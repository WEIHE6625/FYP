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


# Calculate target weights without writing allocations or orders.
def preview_rebalance(connection: sqlite3.Connection, panel: dict, account_id: int) -> dict:

    origin = str(panel["dates"][-1])[:10]
    forecasts = connection.execute("""
        SELECT p.* FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id
        WHERE p.asset_type='stock' AND p.horizon=? AND p.origin_at=? AND m.status='active'
    """, (config.PORTFOLIO_HORIZON, origin)).fetchall()
    predictions = {row["symbol"]: row["predicted_return_pct"] for row in forecasts}

    if set(predictions) != set(config.TICKERS):
        raise ValueError("Complete current 126-day forecasts are required. Update market data first.")

    closes = panel["adjusted_close"]
    returns = closes[1:] / closes[:-1] - 1
    weights = optimize_weights(np.array([predictions[symbol] for symbol in config.TICKERS]), returns)
    prices = dict(zip(config.TICKERS, closes[-1]))
    broker = PaperBroker(connection)
    holdings = broker.get_holdings(account_id, prices)
    equity = broker.get_balance(account_id, prices)["equity"]

    if equity <= 0:
        raise ValueError("Account has no positive equity.")

    allocations = []
    for symbol, weight in zip(config.TICKERS, weights):
        allocations.append({
            "symbol": symbol,
            "pre_weight": holdings.get(symbol, {}).get("value", 0) / equity,
            "target_weight": float(weight),
            "predicted_return_pct": predictions[symbol],
            "target_value": float(weight) * equity,
        })

    return {"origin": origin, "equity": equity, "model_version_id": forecasts[0]["model_version_id"], "allocations": allocations}


# Share one decision per signal session across manual and automatic triggers.
def plan_rebalance(connection: sqlite3.Connection, panel: dict, account_id: int, trigger: str = "automatic") -> int | None:

    origin = str(panel["dates"][-1])[:10]
    calendar = xcals.get_calendar("XNYS")
    next_session = calendar.next_session(pd.Timestamp(origin))
    planned = calendar.session_open(next_session).isoformat()
    signal = calendar.session_close(pd.Timestamp(origin)).isoformat()
    if trigger == "automatic" and next_session.strftime("%Y-%m") == origin[:7]:
        return None

    previous = connection.execute("""
        SELECT rebalance_id FROM rebalances WHERE account_id=? AND substr(signal_at,1,10)=?
        
    """, (account_id, origin)).fetchone()

    if previous:
        return previous["rebalance_id"]

    pending = connection.execute("""
        SELECT 1 FROM rebalances WHERE account_id=? AND status IN ('planned','pending','partial')
    """, (account_id,)).fetchone()

    if pending:
        raise ValueError("A previous allocation is awaiting execution. Update market data first.")

    if pd.Timestamp(utc_now()) >= pd.Timestamp(planned):
        raise ValueError("The next opening price is no longer in the future. Wait for the next completed session.")

    preview = preview_rebalance(connection, panel, account_id)
    if trigger == "manual" and not connection.execute("SELECT 1 FROM fills f JOIN orders o ON f.order_id=o.order_id WHERE o.account_id=? LIMIT 1", (account_id,)).fetchone():
        trigger = "initialization"

    details = {"strategy": "max_sharpe", "forecast_horizon": config.PORTFOLIO_HORIZON, "max_weight": config.MAX_WEIGHT, "trigger": trigger}
    cursor = connection.execute("""
        INSERT INTO rebalances(account_id,model_version_id,period_key,signal_at,planned_execution_at,status,strategy_details_json,created_at)
        VALUES (?,?,?,?,?,'pending',?,?)
    """, (account_id, preview["model_version_id"], origin, signal, planned, json.dumps(details), utc_now()))
    rebalance_id = cursor.lastrowid

    for row in preview["allocations"]:
        connection.execute("""
            INSERT INTO allocations(rebalance_id,symbol,pre_weight,target_weight,predicted_return_pct) VALUES (?,?,?,?,?)
        """, (rebalance_id, row["symbol"], row["pre_weight"], row["target_weight"], row["predicted_return_pct"]))

    return rebalance_id


# Reconcile planned opens using observed completed bars; skip decisions made after the open.
def reconcile_and_value(connection: sqlite3.Connection, bars: pd.DataFrame, account_id: int, cutoff: str) -> None:

    calendar = xcals.get_calendar("XNYS")
    latest = connection.execute("SELECT MAX(valuation_date) FROM daily_equity WHERE account_id=?", (account_id,)).fetchone()[0]
    # Catch up missing completed sessions and execute only pre-existing decisions.
    dates = sorted(bars.loc[bars["date"] <= cutoff, "date"].unique())
    sessions = [date for date in dates if date > latest] if latest else [cutoff]
    if not sessions and latest == cutoff:
        sessions = [cutoff]

    for session in sessions:
        current_bars = bars[bars["date"] == session].set_index("ticker")
        rebalances = connection.execute("""
            SELECT * FROM rebalances WHERE account_id=? AND status='pending'
            ORDER BY planned_execution_at
        """, (account_id,)).fetchall()

        for rebalance in rebalances:
            planned = rebalance["planned_execution_at"]
            if planned[:10] > session:
                continue

            if pd.Timestamp(rebalance["created_at"]) >= pd.Timestamp(planned) or planned[:10] != session:
                connection.execute("UPDATE rebalances SET status='skipped',reason=? WHERE rebalance_id=?", ("Execution session unavailable or decision created after open.", rebalance["rebalance_id"]))
                continue

            execute_rebalance(connection, rebalance["rebalance_id"], current_bars["open"].to_dict(), planned)

        record_equity(connection, account_id, current_bars["close"].to_dict(), session, calendar.session_close(pd.Timestamp(session)).isoformat())
