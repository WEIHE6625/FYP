from datetime import datetime, timezone
import json
import math
import sqlite3

import exchange_calendars as xcals
import pandas as pd

import config
from database.connection import utc_now
from services.stock.data import completed_session
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import record_equity


# Return the single stock paper account.
def stock_account(connection: sqlite3.Connection) -> sqlite3.Row:

    return connection.execute("""
        SELECT * FROM accounts WHERE asset_type='stock' AND trading_mode='paper'
    """).fetchone()


# Determine the next scheduled month-end decision and manual eligibility.
def portfolio_status(connection: sqlite3.Connection, account_id: int) -> dict:

    cutoff = completed_session()
    calendar = xcals.get_calendar("XNYS")
    next_session = calendar.next_session(pd.Timestamp(cutoff))
    now = pd.Timestamp(datetime.now(timezone.utc))
    end = pd.Timestamp(cutoff) + pd.offsets.MonthEnd(0)
    month_end = calendar.date_to_session(end, direction="previous")
    last = connection.execute("""
        SELECT * FROM rebalances WHERE account_id=? ORDER BY rebalance_id DESC LIMIT 1
    """, (account_id,)).fetchone()
    pending = connection.execute("""
        SELECT 1 FROM rebalances WHERE account_id=? AND status IN ('pending','planned','partial')
    """, (account_id,)).fetchone()
    duplicate = connection.execute("""
        SELECT 1 FROM rebalances WHERE account_id=? AND substr(signal_at,1,10)=?
        
    """, (account_id, cutoff)).fetchone()
    latest = connection.execute("SELECT MAX(valuation_date) FROM daily_equity WHERE account_id=?", (account_id,)).fetchone()[0]
    forecast_count = connection.execute("""
        SELECT COUNT(*) FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id
        WHERE p.asset_type='stock' AND p.horizon=? AND p.origin_at=? AND m.status='active'
    """, (config.PORTFOLIO_HORIZON, cutoff)).fetchone()[0]
    if month_end == pd.Timestamp(cutoff) and (duplicate or now >= calendar.session_open(next_session)):
        month_end = calendar.date_to_session(end + pd.offsets.MonthEnd(1), direction="previous")

    reason = None
    if pending:
        reason = "A previous allocation is awaiting execution."
    elif duplicate:
        reason = "A decision already exists for this trading session."
    elif latest != cutoff or forecast_count != len(config.TICKERS):
        reason = "Update market data and forecasts first."
    elif now >= calendar.session_open(next_session):
        reason = "The next market session has opened; wait for its completed data."

    initialized = connection.execute("SELECT 1 FROM fills f JOIN orders o ON f.order_id=o.order_id WHERE o.account_id=? LIMIT 1", (account_id,)).fetchone() is not None
    return {"automatic": True, "cutoff": cutoff,
            "next_auto": month_end.strftime("%Y-%m-%d"), "next_open": calendar.session_open(next_session).isoformat(),
            "last": last, "pending": bool(pending), "initialized": initialized, "reason": reason,
            "last_valuation": latest}


# Add or withdraw virtual cash at the previous close marking convention.
def change_funds(connection: sqlite3.Connection, account_id: int, amount: float) -> None:

    if not math.isfinite(amount) or amount == 0 or abs(amount) > 1_000_000_000:
        raise ValueError("Enter a valid nonzero amount up to USD 1 billion.")

    state = portfolio_status(connection, account_id)
    if state["pending"] or state["last_valuation"] != state["cutoff"] or pd.Timestamp(utc_now()) >= pd.Timestamp(state["next_open"]):
        raise ValueError("Funds can change only after a current valuation, before the next open, with no pending allocation.")

    cash, _ = PaperBroker(connection).ledger(account_id)
    if cash + amount < -1e-8:
        raise ValueError("Withdrawal exceeds available cash.")

    connection.execute("""
        INSERT INTO cash_flows(account_id,amount,created_at,effective_session) VALUES (?,?,?,?)
    """, (account_id, amount, utc_now(), state["next_open"][:10]))


# Archive the complete trading history before starting a fresh virtual simulation.
def reset_portfolio(connection: sqlite3.Connection, account_id: int, capital: float) -> None:

    if not math.isfinite(capital) or not 1 <= capital <= 1_000_000_000:
        raise ValueError("Initial capital must be between USD 1 and USD 1 billion.")

    account = PaperBroker(connection).account(account_id)
    snapshot = {"account": dict(account)}
    queries = {
        "fills": "SELECT f.* FROM fills f JOIN orders o ON f.order_id=o.order_id WHERE o.account_id=?",
        "allocations": "SELECT a.* FROM allocations a JOIN rebalances r ON a.rebalance_id=r.rebalance_id WHERE r.account_id=?",
        "orders": "SELECT * FROM orders WHERE account_id=?",
        "rebalances": "SELECT * FROM rebalances WHERE account_id=?",
        "daily_equity": "SELECT * FROM daily_equity WHERE account_id=?",
        "cash_flows": "SELECT * FROM cash_flows WHERE account_id=?",
    }
    for name, query in queries.items():
        snapshot[name] = [dict(row) for row in connection.execute(query, (account_id,))]

    connection.execute("INSERT INTO portfolio_archives(account_id,archived_at,snapshot_json) VALUES (?,?,?)", (account_id, utc_now(), json.dumps(snapshot)))
    connection.execute("DELETE FROM fills WHERE order_id IN (SELECT order_id FROM orders WHERE account_id=?)", (account_id,))
    connection.execute("DELETE FROM allocations WHERE rebalance_id IN (SELECT rebalance_id FROM rebalances WHERE account_id=?)", (account_id,))
    for table in ("orders", "rebalances", "daily_equity", "cash_flows"):
        connection.execute(f"DELETE FROM {table} WHERE account_id=?", (account_id,))

    connection.execute("UPDATE accounts SET initial_cash=?,created_at=? WHERE account_id=?", (capital, utc_now(), account_id))
    latest = completed_session()
    if snapshot["daily_equity"] and max(row["valuation_date"] for row in snapshot["daily_equity"]) == latest:
        close = xcals.get_calendar("XNYS").session_close(pd.Timestamp(latest)).isoformat()
        record_equity(connection, account_id, {}, latest, close)
