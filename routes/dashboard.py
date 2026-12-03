from flask import Blueprint, render_template
import pandas as pd

import config
from database.connection import transaction
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import performance

routes = Blueprint("dashboard", __name__)


# Display current paper accounts without mixing in historical simulations.
@routes.get("/")
def dashboard() -> str:

    with transaction() as connection:
        accounts = []

        for account in connection.execute("SELECT * FROM accounts WHERE trading_mode='paper' ORDER BY account_id"):
            account_id = account["account_id"]
            equity = connection.execute("SELECT * FROM daily_equity WHERE account_id=? ORDER BY valuation_date", (account_id,)).fetchall()
            latest = equity[-1] if equity else None
            cash, holdings = PaperBroker(connection).ledger(account_id)
            cutoff = connection.execute("SELECT MAX(training_cutoff) FROM model_versions WHERE asset_type=? AND status='active'", (account["asset_type"],)).fetchone()[0]
            pending = connection.execute("SELECT planned_execution_at FROM rebalances WHERE account_id=? AND status='pending' ORDER BY planned_execution_at LIMIT 1", (account_id,)).fetchone()
            accounts.append({"name": account["name"], "asset_type": account["asset_type"], "equity": latest["equity"] if latest else cash if not holdings else None, "cash": cash, "valuation": latest["valuation_date"] if latest else None, "return_pct": latest["cumulative_return_pct"] if latest else None, "model": cutoff, "next_rebalance": pending[0] if pending else None, "metrics": performance(equity, 252 if account["asset_type"] == "stock" else 365), "chart": [dict(row) for row in equity]})

        jobs = connection.execute("SELECT * FROM job_runs ORDER BY job_run_id DESC LIMIT 5").fetchall()

    crypto = next(account for account in accounts if account["asset_type"] == "crypto")
    try:  # Crypto paper trading keeps one portfolio per PPO policy; show the default (best) strategy, read from the database only.
        from services.crypto.paper import overview

        view = overview()
        if view["started"]:
            best = next(row for row in view["summary"] if row["strategy"] == view["best"])
            crypto.update(equity=best["equity"], model=f"{best['strategy']} {best['label']} · {best['return_pct']:+.2f}% since {view['started_at'][:10]}")
    except (ValueError, OSError, KeyError):
        pass

    return render_template("dashboard.html", stock=next(account for account in accounts if account["asset_type"] == "stock"), crypto=crypto, jobs=jobs)


# Show stored data coverage and registered model releases.
@routes.get("/status")
def status() -> str:

    coverage = None
    if config.STOCK_RAW.exists():
        bars = pd.read_csv(config.STOCK_RAW, usecols=["date", "ticker"], dtype=str)
        coverage = {"start": bars["date"].min(), "end": bars["date"].max(), "symbols": bars["ticker"].nunique(), "rows": len(bars)}

    with transaction() as connection:
        models = connection.execute("SELECT * FROM model_versions WHERE asset_type='stock' ORDER BY status='active' DESC,trained_at DESC,horizon LIMIT 36").fetchall()
        jobs = connection.execute("SELECT * FROM job_runs ORDER BY job_run_id DESC LIMIT 20").fetchall()

    return render_template("status.html", coverage=coverage, models=models, jobs=jobs)
