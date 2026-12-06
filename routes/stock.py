import json

from flask import Blueprint, render_template, request, abort
import pandas as pd

import config
from database.connection import transaction
from services.stock.backtest import run_backtest
from services.stock.simulation import load_simulation, simulation_view
from services.stock.account import portfolio_status
from services.stock.panel import load_panel
from services.stock.workflow import preview_rebalance, verify_latest_panel
from services.stock.history import forecast_metrics, historical_forecast, price_chart
from services.stock.market_prices import market_price_data
from services.trading.paper_broker import PaperBroker
from services.trading.valuation import performance

routes = Blueprint("stock", __name__, url_prefix="/stock")


# Display historical model forecasts or the latest stored paper-account forecasts.
@routes.get("/prediction")
def prediction() -> str:

    symbol = request.args.get("symbol", "AAPL")
    horizon = request.args.get("horizon", default=126, type=int)
    mode = request.args.get("mode", "historical")
    origin = request.args.get("origin") or None

    if symbol not in config.TICKERS or horizon not in config.HORIZONS or mode not in ("historical", "current"):
        abort(400, "Unsupported stock, forecast horizon or prediction mode.")

    latest, metrics, chart = None, None, None
    history = []
    error, chart_error = None, None
    minimum_date, maximum_date = None, None

    try:
        if mode == "historical":
            result = historical_forecast(symbol, horizon, origin)
            latest, history = result["latest"], result["history"]
            origin = result["origin"]
            minimum_date, maximum_date = result["minimum_date"], result["maximum_date"]
        else:
            with transaction() as connection:
                history = [dict(row) for row in connection.execute("""
                    SELECT p.*,m.release_id,m.status AS model_status,m.training_cutoff
                    FROM predictions p JOIN model_versions m ON p.model_version_id=m.model_version_id
                    WHERE p.asset_type='stock' AND p.symbol=? AND p.horizon=?
                    ORDER BY p.origin_at DESC,p.prediction_id DESC LIMIT 250
                """, (symbol, horizon))]

            latest = next((row for row in history if row["model_status"] == "active"), None)
            # Count each origin only once, using the first issued version.
            unique = {row["origin_at"]: row for row in history}
            history = list(unique.values())

        metrics = forecast_metrics(history)
    except (ValueError, OSError, KeyError, RuntimeError) as exception:
        error = str(exception)

    if latest:
        try:
            chart = price_chart(symbol, horizon, latest)
        except (ValueError, OSError, KeyError) as exception:
            chart_error = str(exception)

    return render_template("stock_prediction.html", symbol=symbol, horizon=horizon, tickers=config.TICKERS, horizons=config.HORIZONS, latest=latest, history=history, metrics=metrics, chart=chart, chart_error=chart_error, error=error, mode=mode, origin=origin, minimum_date=minimum_date, maximum_date=maximum_date, input_windows={key: value[0] for key, value in config.MODEL_CONFIGS.items()})


# Display the latest cached observed market prices without generating a forecast.
@routes.get("/prices")
def market_prices() -> str:

    tickers = config.TICKERS + [config.MARKET_TICKER]
    symbol = request.args.get("symbol", "AAPL")
    period = request.args.get("period", "1y")
    if symbol not in tickers or period not in ("3m", "1y", "all"):
        abort(400, "Unsupported stock or chart period.")

    chart, error = None, None
    try:
        chart = market_price_data(symbol, period)
    except (ValueError, OSError, KeyError) as exception:
        error = str(exception)

    return render_template("stock_prices.html", tickers=tickers, symbol=symbol, period=period, chart=chart, error=error)


# Run an isolated historical simulation only when the user submits the settings.
@routes.get("/backtesting")
def backtesting() -> str:

    if request.args.get("mode") == "interactive":
        settings = {"start": "2024-01-02", "end": "2025-12-31", "capital": "10000", "horizon": "126", "fee": "0.10"}
        view, error = None, None
        with transaction() as connection:
            simulation = load_simulation(connection)
        if simulation:
            try:
                view = simulation_view(simulation, request.args.get("inspect"), request.args.get("preview") == "1")
            except (ValueError, RuntimeError, KeyError) as exception:
                error = str(exception)
                view = simulation_view(simulation)
        return render_template("stock_simulation.html", settings=settings, horizons=config.HORIZONS, sim=view, error=error)

    settings = {"start": request.args.get("start", "2024-01-02"), "end": request.args.get("end", "2025-12-31"), "capital": request.args.get("capital", "10000"), "horizon": request.args.get("horizon", "126"), "frequency": request.args.get("frequency", "monthly"), "fee": request.args.get("fee", "0.10")}
    result, error = None, None

    if request.args.get("run") == "1":
        try:
            result = run_backtest(settings["start"], settings["end"], float(settings["capital"]), int(settings["horizon"]), settings["frequency"], float(settings["fee"]) / 100)
        except (ValueError, OSError, KeyError, RuntimeError, OverflowError) as exception:
            error = str(exception)

    return render_template("stock_backtesting.html", settings=settings, horizons=config.HORIZONS, result=result, error=error)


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
        state = portfolio_status(connection, account_id)
        history = [dict(row) for row in connection.execute("SELECT * FROM rebalances WHERE account_id=? ORDER BY rebalance_id DESC LIMIT 50", (account_id,))]
        for row in history:
            row["trigger"] = json.loads(row["strategy_details_json"] or "{}").get("trigger", "automatic")
        flows = connection.execute("SELECT * FROM cash_flows WHERE account_id=? ORDER BY flow_id DESC", (account_id,)).fetchall()
        net_capital = account["initial_cash"] + sum(row["amount"] for row in flows)
        preview, preview_error = None, None
        if request.args.get("preview") == "1":
            try:
                panel = load_panel()
                verify_latest_panel(panel, state["cutoff"])
                preview = preview_rebalance(connection, panel, account_id)
            except (ValueError, OSError, RuntimeError, KeyError) as error:
                preview_error = str(error)

    actual_weights = {}
    if holdings and equity and config.STOCK_RAW.exists():
        bars = pd.read_csv(config.STOCK_RAW, dtype={"date": str})
        prices = bars[bars["date"] == equity[-1]["valuation_date"]].set_index("ticker")["close"].to_dict()
        if equity[-1]["holdings_value"] + cash > 0 and all(symbol in prices for symbol in holdings):
            actual_weights = {symbol: quantity * prices[symbol] / (equity[-1]["holdings_value"] + cash) for symbol, quantity in holdings.items()}

    marked_equity = cash + equity[-1]["holdings_value"] if equity else cash if not holdings else None
    return render_template("stock_portfolio.html", state=state, history=history, flows=flows, net_capital=net_capital, marked_equity=marked_equity, preview=preview, preview_error=preview_error, actual_weights=actual_weights, account=account, cash=cash, holdings=holdings, equity=equity, rebalance=rebalance, allocations=allocations, trades=trades, metrics=performance(equity, 252), chart_data=[dict(row) for row in equity])
