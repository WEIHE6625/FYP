import csv
import io
import logging
import secrets

from filelock import FileLock, Timeout
from flask import Blueprint, Response, abort, flash, redirect, request, session, url_for

import config
from database.connection import transaction
from services.stock.account import change_funds, reset_portfolio, stock_account
from services.stock.automation import launch_job
from services.stock.backtest import run_backtest
from services.stock.simulation import apply_action, load_simulation, new_state, prepare_snapshot, save_simulation
from services.stock.data import completed_session
from services.stock.history import historical_forecast
from services.stock.panel import load_panel
from services.stock.prediction import predict_latest
from services.stock.training import review_candidate
from services.stock.workflow import plan_rebalance, verify_latest_panel

routes = Blueprint("actions", __name__)
logger = logging.getLogger(__name__)


# Use a local session token for all state-changing forms.
@routes.app_context_processor
def form_token() -> dict:

    if "form_token" not in session:
        session["form_token"] = secrets.token_urlsafe(32)

    return {"form_token": session["form_token"]}


# Prevent cross-site form submissions to the local application.
@routes.before_request
def validate_form() -> None:

    if request.method == "POST":
        token = session.get("form_token", "")
        if not token or not secrets.compare_digest(token, request.form.get("form_token", "")):
            abort(403)


# Use the same lock as scheduled stock jobs for all ledger mutations.
@routes.post("/stock/account/<action>")
def account_action(action: str):

    try:
        directory = config.ROOT / "logs"
        directory.mkdir(exist_ok=True)
        with FileLock(str(directory / "stock_jobs.lock"), timeout=0):
            with transaction(write=True) as connection:
                account = stock_account(connection)
                account_id = account["account_id"]
                if action == "rebalance":
                    panel = load_panel()
                    verify_latest_panel(panel, completed_session())
                    latest = connection.execute("SELECT MAX(valuation_date) FROM daily_equity WHERE account_id=?", (account_id,)).fetchone()[0]
                    if latest != completed_session():
                        raise ValueError("Update market data and valuations before rebalancing.")
                    predict_latest(connection, panel)
                    decision = plan_rebalance(connection, panel, account_id, "manual")
                    flash(f"Allocation {decision} scheduled or already recorded. Trades await the next open.")
                elif action in ("deposit", "withdraw"):
                    amount = float(request.form.get("amount", "0"))
                    if amount <= 0:
                        raise ValueError("Enter a positive amount.")
                    change_funds(connection, account_id, amount if action == "deposit" else -amount)
                    flash("Virtual funds updated. Investment return is not changed by funding.")
                elif action == "reset":
                    if request.form.get("confirm") != "RESET":
                        raise ValueError("Type RESET to confirm the new simulation.")
                    reset_portfolio(connection, account_id, float(request.form.get("capital", "0")))
                    flash("Previous simulation archived; new virtual balance created.")
                else:
                    abort(404)
    except (Timeout, ValueError, OSError, RuntimeError, KeyError) as error:
        logger.warning("Account action failed: %s", error)
        flash(str(error), "error")

    return redirect(url_for("stock.portfolio"))


# Queue manual data refresh or candidate training; existing job lock prevents overlapping work.
@routes.post("/system/job/<action>")
def start_job(action: str):

    jobs = {"update": ("scripts.daily_jobs", []), "train": ("scripts.retrain_models", ["--manual"])}
    if action not in jobs:
        abort(404)

    try:
        directory = config.ROOT / "logs"
        directory.mkdir(exist_ok=True)
        with FileLock(str(directory / "stock_jobs.lock"), timeout=0):
            pass
        module, arguments = jobs[action]
        launch_job(module, arguments)
        flash("Job requested. Refresh this page to check its execution history.")
    except (Timeout, OSError, ValueError) as error:
        flash(f"Cannot start job: {error}", "error")

    return redirect(url_for("dashboard.status"))


# Review a complete candidate bundle using its recorded validation results.
@routes.post("/system/model/<release_id>/<action>")
def model_action(release_id: str, action: str):

    if action not in ("approve", "reject"):
        abort(404)

    try:
        with FileLock(str(config.ROOT / "logs/stock_jobs.lock"), timeout=0):
            panel = load_panel() if action == "approve" else None
            if panel is not None:
                verify_latest_panel(panel, completed_session())
            with transaction(write=True) as connection:
                review_candidate(connection, release_id, action == "approve", panel)
        flash("Model review recorded.")
    except (Timeout, ValueError, OSError, RuntimeError, KeyError) as error:
        logger.warning("Model review failed: %s", error)
        flash(str(error), "error")

    return redirect(url_for("dashboard.status"))


# Return a CSV attachment with a stable header even if no records exist.
def csv_response(filename: str, rows: list[dict], columns: list[str]) -> Response:

    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": f'attachment; filename="{filename}.csv"'})


# Export stored stock records only; never mix cryptocurrency or historical simulations.
@routes.get("/stock/export/<kind>")
def export_stock(kind: str) -> Response:

    queries = {
        "predictions": "SELECT p.*,m.release_id FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id WHERE p.asset_type='stock' ORDER BY p.origin_at,p.symbol,p.horizon",
        "allocations": "SELECT r.signal_at,r.planned_execution_at,r.status,r.strategy_details_json,a.* FROM allocations a JOIN rebalances r ON a.rebalance_id=r.rebalance_id WHERE r.account_id=? ORDER BY r.signal_at,a.symbol",
        "transactions": "SELECT o.symbol,o.side,f.* FROM fills f JOIN orders o ON f.order_id=o.order_id WHERE o.account_id=? ORDER BY f.filled_at,f.fill_id",
        "daily_equity": "SELECT * FROM daily_equity WHERE account_id=? ORDER BY valuation_date",
        "cash_flows": "SELECT * FROM cash_flows WHERE account_id=? ORDER BY flow_id",
        "job_runs": "SELECT * FROM job_runs WHERE asset_type='stock' ORDER BY job_run_id",
        "archives": "SELECT * FROM portfolio_archives WHERE account_id=? ORDER BY archive_id",
    }
    if kind not in queries:
        abort(404)

    with transaction() as connection:
        account_id = stock_account(connection)["account_id"]
        parameters = () if kind in ("predictions", "job_runs") else (account_id,)
        cursor = connection.execute(queries[kind], parameters)
        columns = [item[0] for item in cursor.description]
        rows = [dict(row) for row in cursor]

    return csv_response(kind, rows, columns)


# Recreate a historical result from the submitted settings, without changing the ledger.
@routes.get("/stock/export-backtest")
def export_backtest() -> Response:

    try:
        result = run_backtest(request.args["start"], request.args["end"], float(request.args["capital"]),
                              int(request.args["horizon"]), request.args["frequency"], float(request.args["fee"]) / 100)
    except (ValueError, OSError, KeyError, RuntimeError, OverflowError) as error:
        abort(400, str(error))

    kind = request.args.get("kind", "chart")
    if kind == "trades":
        return csv_response("backtest_transactions", result["trades"], ["date", "symbol", "side", "quantity", "price", "fee"])
    if kind != "chart":
        abort(400)

    return csv_response("backtest_results", result["chart"], ["date", "portfolio", "equal", "spy", "drawdown"])


# Export a historical forecast series for the selected symbol and horizon.
@routes.get("/stock/export-historical")
def export_historical() -> Response:

    try:
        result = historical_forecast(request.args["symbol"], int(request.args["horizon"]), request.args.get("origin") or None)
        rows = [{"symbol": request.args["symbol"], "horizon": int(request.args["horizon"]), **row} for row in result["history"]]
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        abort(400, str(error))

    columns = list(rows[0]) if rows else ["symbol", "origin_at", "target_at", "predicted_return_pct", "actual_return_pct"]
    return csv_response("historical_predictions", rows, columns)


# Manage a separate saved historical simulation using the existing CSRF protection.
@routes.post("/stock/simulation/<action>")
def simulation_action(action: str):

    if action not in ("start", "advance", "undo", "rebalance", "deposit", "withdraw"):
        abort(404)

    try:
        version = int(request.form.get("version", "0"))
        with transaction(write=True) as connection:
            simulation = load_simulation(connection)
            if version != (simulation["version"] if simulation else 0):
                raise ValueError("The simulation has changed. Refresh the page before submitting again.")
            if action == "start":
                if simulation and request.form.get("confirm") != "RESET":
                    raise ValueError("Type RESET to replace the saved historical simulation.")
                snapshot = prepare_snapshot(request.form["start"], request.form["end"], float(request.form["capital"]), int(request.form["horizon"]), float(request.form["fee"]) / 100)
                simulation = {"version": version + 1, "snapshot": snapshot, "state": new_state(snapshot), "checkpoint": None}
            elif simulation is None:
                raise ValueError("Start a historical simulation first.")
            else:
                if action == "undo" and request.form.get("confirm") != "UNDO":
                    raise ValueError("Confirm that all changes since the last advance will be discarded.")
                apply_action(simulation, action, request.form)
            save_simulation(connection, simulation)
        flash({"start": "Historical simulation saved. Initialize the portfolio to schedule its first trade.",
               "advance": "Simulation advanced through every intervening trading session.",
               "undo": "Previous checkpoint restored. Future prices were previously observed; this is an exploratory simulation, not an independent research result.",
               "rebalance": "Allocation scheduled for the next simulated open.",
               "deposit": "Virtual funding recorded.", "withdraw": "Virtual funding recorded."}[action], "error" if action == "undo" else "message")
    except (ValueError, OSError, KeyError, RuntimeError, OverflowError) as error:
        flash(str(error), "error")

    return redirect(url_for("stock.backtesting", mode="interactive"))


# Export observed simulation records only; do not expose the frozen future inputs.
@routes.get("/stock/export-simulation/<kind>")
def export_simulation(kind: str) -> Response:

    columns = {"chart": ["date", "portfolio", "equal", "spy", "portfolio_index", "equal_index", "spy_index", "drawdown"],
               "trades": ["date", "signal", "symbol", "side", "quantity", "price", "fee"],
               "flows": ["date", "effective_date", "amount"],
               "decisions": ["signal", "date", "trigger", "status", "symbol", "weight", "forecast", "fee", "turnover_pct"],
               "holdings": ["date", "symbol", "quantity", "cash", "equity"]}
    if kind not in columns:
        abort(404)
    with transaction() as connection:
        simulation = load_simulation(connection)
    if simulation is None:
        abort(404)

    state = simulation["state"]
    if kind == "decisions":
        rows = [{**{key: value for key, value in decision.items() if key != "weights"}, **weight} for decision in state["decisions"] for weight in decision["weights"]]
    elif kind == "holdings":
        rows = [{"date": row["date"], "symbol": symbol, "quantity": quantity, "cash": row["cash"], "equity": row["equity"]}
                for row in state["holdings_history"] for symbol, quantity in zip(simulation["snapshot"]["tickers"], row["units"])]
    else:
        rows = state[kind]
    # Export provenance, including the hindsight marker, with every row.
    metadata = {"exploratory": True, "undo_used": state["hindsight"], "release": simulation["snapshot"]["release"],
                "training_cutoff": simulation["snapshot"]["cutoff"], "horizon": simulation["snapshot"]["horizon"]}
    return csv_response("simulation_" + kind, [{**row, **metadata} for row in rows], columns[kind] + list(metadata))
