from flask import Blueprint, render_template, request, abort
import numpy as np
import pandas as pd

import config
from database.connection import transaction
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import performance

routes = Blueprint("stock", __name__, url_prefix="/stock")


# Display forecasts and mature-label metrics for a selected symbol and horizon.
@routes.get("/prediction")
def prediction() -> str:

    symbol = request.args.get("symbol", "AAPL")
    horizon = request.args.get("horizon", default=126, type=int)
    if symbol not in config.TICKERS or horizon not in config.HORIZONS:
        abort(400, "Unsupported stock or horizon.")

    with transaction() as connection:
        history = connection.execute("""
            SELECT p.*,m.release_id,m.status AS model_status FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id
            WHERE p.asset_type='stock' AND p.symbol=? AND p.horizon=? ORDER BY p.origin_at DESC,p.prediction_id DESC LIMIT 250
        """, (symbol, horizon)).fetchall()
        latest = next((row for row in history if row["model_status"] == "active"), None)
        # Use the first issued version per origin rather than counting multiple refits twice.
        matured = connection.execute("""
            SELECT predicted_return_pct,actual_return_pct FROM predictions p WHERE asset_type='stock' AND symbol=? AND horizon=? AND actual_return_pct IS NOT NULL
            AND prediction_id=(SELECT MIN(prediction_id) FROM predictions WHERE asset_type=p.asset_type AND symbol=p.symbol AND horizon=p.horizon AND origin_at=p.origin_at)
        """, (symbol, horizon)).fetchall()

    metrics = None
    if matured:
        predicted = np.array([row[0] for row in matured])
        actual = np.array([row[1] for row in matured])
        positive, negative = actual > 0, actual < 0
        balanced = float((np.mean(predicted[positive] > 0) + np.mean(predicted[negative] < 0)) / 2 * 100) if positive.any() and negative.any() else None
        metrics = {"count": len(actual), "mae": float(np.mean(abs(predicted - actual))), "rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))), "da": float(np.mean(np.sign(predicted) == np.sign(actual)) * 100), "balanced": balanced}

    return render_template("stock_prediction.html", symbol=symbol, horizon=horizon, tickers=config.TICKERS, horizons=config.HORIZONS, latest=latest, history=history, metrics=metrics)


# Display actual ledger balances separately from target weights.
@routes.get("/portfolio")
def portfolio() -> str:

    with transaction() as connection:
        account = connection.execute("SELECT * FROM accounts WHERE asset_type='stock' AND trading_mode='paper'").fetchone()
        account_id = account["account_id"]
        cash, holdings = PaperBroker(connection).ledger(account_id)
        equity = connection.execute("SELECT * FROM daily_equity WHERE account_id=? ORDER BY valuation_date", (account_id,)).fetchall()
        rebalance = connection.execute("SELECT * FROM rebalances WHERE account_id=? ORDER BY rebalance_id DESC LIMIT 1", (account_id,)).fetchone()
        allocations = connection.execute("SELECT * FROM allocations WHERE rebalance_id=? ORDER BY target_weight DESC", (rebalance["rebalance_id"],)).fetchall() if rebalance else []
        trades = PaperBroker(connection).get_transactions(account_id, "")[-50:][::-1]
        jobs = connection.execute("SELECT * FROM job_runs WHERE asset_type='stock' ORDER BY job_run_id DESC LIMIT 5").fetchall()

    actual_weights = {}
    if holdings and equity and config.STOCK_RAW.exists():
        bars = pd.read_csv(config.STOCK_RAW, dtype={"date": str})
        prices = bars[bars["date"] == equity[-1]["valuation_date"]].set_index("symbol")["close"].to_dict()
        if equity[-1]["equity"] > 0 and all(symbol in prices for symbol in holdings):
            actual_weights = {symbol: quantity * prices[symbol] / equity[-1]["equity"] for symbol, quantity in holdings.items()}

    return render_template("stock_portfolio.html", actual_weights=actual_weights, account=account, cash=cash, holdings=holdings, equity=equity, rebalance=rebalance, allocations=allocations, trades=trades, metrics=performance(equity, 252), chart_data=[dict(row) for row in equity], jobs=jobs)
