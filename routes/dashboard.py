from flask import Blueprint, render_template

from database.connection import transaction
from services.trading.paper_broker import PaperBroker

routes = Blueprint("dashboard", __name__)


# Display independent accounts and recent job status.
@routes.get("/")
def dashboard() -> str:

    with transaction() as connection:
        accounts = []
        for account in connection.execute("SELECT * FROM accounts WHERE trading_mode='paper' ORDER BY account_id"):
            latest = connection.execute("SELECT * FROM daily_equity WHERE account_id=? ORDER BY valuation_date DESC LIMIT 1", (account["account_id"],)).fetchone()
            cash, holdings = PaperBroker(connection).ledger(account["account_id"])
            model = connection.execute("SELECT MAX(training_cutoff) FROM model_versions WHERE asset_type=? AND status='active'", (account["asset_type"],)).fetchone()[0]
            pending = connection.execute("SELECT planned_execution_at FROM rebalances WHERE account_id=? AND status='pending' ORDER BY planned_execution_at LIMIT 1", (account["account_id"],)).fetchone()
            accounts.append({"name": account["name"], "asset_type": account["asset_type"], "equity": latest["equity"] if latest else cash if not holdings else None, "cash": cash, "valuation": latest["valuation_date"] if latest else None, "return_pct": latest["cumulative_return_pct"] if latest else None, "model": model, "next_rebalance": pending[0] if pending else None})
        jobs = connection.execute("SELECT * FROM job_runs ORDER BY job_run_id DESC LIMIT 8").fetchall()

    return render_template("dashboard.html", accounts=accounts, jobs=jobs)
