import json

from flask import Blueprint, render_template
import pandas as pd

import config
from database.connection import transaction
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import performance
from services.stock.automation import scheduler_status
from services.stock.account import portfolio_status
from services.crypto.integration import integration_status, local_release_available

routes = Blueprint("dashboard", __name__)


# Display current paper accounts without mixing in historical simulations.
@routes.get("/")
def dashboard() -> str:

    with transaction() as connection:
        accounts = []

        for account in connection.execute("SELECT * FROM accounts WHERE trading_mode='paper' AND asset_type='stock' ORDER BY account_id"):
            account_id = account["account_id"]
            equity = connection.execute("SELECT * FROM daily_equity WHERE account_id=? ORDER BY valuation_date", (account_id,)).fetchall()
            latest = equity[-1] if equity else None
            cash, holdings = PaperBroker(connection).ledger(account_id)
            cutoff = connection.execute("SELECT MAX(training_cutoff) FROM model_versions WHERE asset_type=? AND status='active'", (account["asset_type"],)).fetchone()[0]
            pending = connection.execute("SELECT planned_execution_at FROM rebalances WHERE account_id=? AND status='pending' ORDER BY planned_execution_at LIMIT 1", (account_id,)).fetchone()
            accounts.append({"name": account["name"], "asset_type": account["asset_type"], "equity": cash + latest["holdings_value"] if latest else cash if not holdings else None, "cash": cash, "valuation": latest["valuation_date"] if latest else None, "return_pct": latest["cumulative_return_pct"] if latest else None, "model": cutoff, "next_rebalance": pending[0] if pending else None, "metrics": performance(equity, 252 if account["asset_type"] == "stock" else 365), "chart": [dict(row) for row in equity]})

        jobs = connection.execute("SELECT * FROM job_runs ORDER BY job_run_id DESC LIMIT 5").fetchall()
        crypto = {"models": connection.execute("SELECT COUNT(*) FROM crypto_models WHERE status='active'").fetchone()[0], "runs": connection.execute("SELECT COUNT(*) FROM crypto_runs WHERE run_kind='paper' AND status='active'").fetchone()[0], "status": integration_status()}
        stock_running = connection.execute("SELECT 1 FROM job_runs WHERE asset_type='stock' AND status='running' LIMIT 1").fetchone() is not None
        stock_id = connection.execute("SELECT account_id FROM accounts WHERE asset_type='stock' AND trading_mode='paper'").fetchone()[0]
        state = portfolio_status(connection, stock_id)

    crypto["local_policy"] = None
    if local_release_available():
        try:
            from services.crypto.paper import overview

            view = overview()
            if view["started"]:
                crypto["local_policy"] = next(row for row in view["summary"] if row["strategy"] == view["best"])
        except (ValueError, OSError, KeyError, RuntimeError):
            pass  # Imported records and stock data can still be displayed.

    return render_template("dashboard.html", stock=next(account for account in accounts if account["asset_type"] == "stock"), crypto=crypto, jobs=jobs, state=state, stock_running=stock_running)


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

        crypto_models = connection.execute("SELECT * FROM crypto_models ORDER BY symbol,target,horizon_unit,horizon").fetchall()
        crypto_coverage = connection.execute("SELECT symbol,interval,COUNT(*) AS rows,MAX(close_at) AS last_close FROM crypto_bars GROUP BY symbol,interval ORDER BY symbol,interval").fetchall()
        stock_running = connection.execute("SELECT 1 FROM job_runs WHERE asset_type='stock' AND status='running' LIMIT 1").fetchone() is not None
        candidates = {}
        for row in connection.execute("SELECT * FROM model_versions WHERE asset_type='stock' AND status='candidate' ORDER BY trained_at DESC,horizon"):
            candidate = candidates.setdefault(row["release_id"], {"cutoff": row["training_cutoff"], "rows": []})
            candidate["rows"].append({"horizon": row["horizon"], **json.loads(row["metrics_json"] or "{}")})
        last_success = connection.execute("SELECT MAX(finished_at) FROM job_runs WHERE job_name='update_data' AND asset_type='stock' AND status='success'").fetchone()[0]

    return render_template("status.html", coverage=coverage, models=models, jobs=jobs, candidates=candidates, last_success=last_success, scheduler=scheduler_status(), crypto_models=crypto_models, crypto_coverage=crypto_coverage, crypto_status=integration_status(), stock_running=stock_running)
