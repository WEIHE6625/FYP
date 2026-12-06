import sqlite3
import math

import numpy as np

from services.trading.paper_broker import PaperBroker


# Persist a completed daily paper valuation from actual fills.
def record_equity(connection: sqlite3.Connection, account_id: int, prices: dict[str, float], session: str, valued_at: str) -> None:

    broker = PaperBroker(connection)
    cash, holdings = broker.ledger(account_id, valued_at)
    initial = broker.account(account_id)["initial_cash"]
    if any(symbol not in prices or not math.isfinite(prices[symbol]) or prices[symbol] <= 0 for symbol in holdings):
        raise ValueError("Cannot value holdings with missing prices.")

    holdings_value = sum(quantity * prices[symbol] for symbol, quantity in holdings.items())
    equity = cash + holdings_value
    previous = connection.execute("""
        SELECT * FROM daily_equity WHERE account_id=? AND valuation_date<? AND status='complete'
        ORDER BY valuation_date DESC LIMIT 1
    """, (account_id, session)).fetchone()
    later = connection.execute("SELECT 1 FROM daily_equity WHERE account_id=? AND valuation_date>?", (account_id, session)).fetchone()

    if later:
        raise ValueError("Historical valuation cannot be overwritten after later valuations exist.")

    prior_session = previous["valuation_date"] if previous else "0000-00-00"
    flows = connection.execute("""
        SELECT COALESCE(SUM(amount),0) FROM cash_flows
        WHERE account_id=? AND effective_session>? AND effective_session<=?
    """, (account_id, prior_session, session)).fetchone()[0]
    starting_equity = (previous["equity"] if previous else initial) + flows
    daily_return = equity / starting_equity - 1 if starting_equity > 0 else None
    prior_index = 1 + previous["cumulative_return_pct"] / 100 if previous else 1.0
    return_index = prior_index * (1 + (daily_return or 0))
    prior_peak = connection.execute("""
        SELECT MAX(1 + cumulative_return_pct / 100.0) FROM daily_equity
        WHERE account_id=? AND valuation_date<?
    """, (account_id, session)).fetchone()[0]
    peak = max(1.0, return_index, prior_peak or 0)
    fees, notional = connection.execute("""
        SELECT COALESCE(SUM(f.fee_base),0),COALESCE(SUM(f.notional_base),0) FROM fills f JOIN orders o ON f.order_id=o.order_id
        WHERE o.account_id=? AND substr(f.filled_at,1,10)=?
    """, (account_id, session)).fetchone()
    turnover = notional / starting_equity if starting_equity > 0 else 0.0

    connection.execute("""
        INSERT INTO daily_equity(account_id,valuation_date,valued_at,cash,holdings_value,equity,daily_return,cumulative_return_pct,drawdown_pct,fees_today,turnover,status)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,'complete') ON CONFLICT(account_id,valuation_date) DO UPDATE SET
        valued_at=excluded.valued_at,cash=excluded.cash,holdings_value=excluded.holdings_value,equity=excluded.equity,daily_return=excluded.daily_return,cumulative_return_pct=excluded.cumulative_return_pct,drawdown_pct=excluded.drawdown_pct,fees_today=excluded.fees_today,turnover=excluded.turnover,status='complete'
    """, (account_id, session, valued_at, cash, holdings_value, equity, daily_return, (return_index - 1) * 100, (return_index / peak - 1) * 100, fees, turnover))


# Calculate realized risk and return measures from recorded daily equity.
def performance(rows: list, periods_per_year: int) -> dict:

    returns = np.array([row["daily_return"] for row in rows if row["daily_return"] is not None], dtype=float)
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else None
    annualized = float(np.prod(1 + returns) ** (periods_per_year / len(returns)) - 1) if len(returns) else None

    return {"annualized_return": annualized, "volatility": volatility * np.sqrt(periods_per_year) if volatility is not None else None, "sharpe": float(returns.mean() / volatility * np.sqrt(periods_per_year)) if volatility and volatility > 0 else None, "drawdown": min((row["drawdown_pct"] for row in rows), default=None), "fees": sum(row["fees_today"] for row in rows), "turnover": sum(row["turnover"] or 0 for row in rows)}
