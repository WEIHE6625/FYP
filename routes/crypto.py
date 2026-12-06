import csv
import io
import json
from datetime import datetime, timezone

from flask import Blueprint, Response, abort, render_template, request

import pandas as pd

import config
from database.connection import transaction
from services.crypto.backtest import LABELS, policy_detail, run_backtest
from services.crypto.bundle import load_release
from services.crypto.forecasts import forecast_options, forecast_view as release_forecast_view
from services.crypto.integration import integration_status
from services.crypto.records import forecast_view, forecasts, model_options, prices, run_records

routes = Blueprint("crypto", __name__, url_prefix="/crypto")
TARGETS = {"log_return": "Log return", "mfe": "Maximum favourable excursion", "mae": "Maximum adverse excursion", "triple_barrier": "TP / Hold / SL", "trend_direction": "Trend direction"}

RELEASE_ERRORS = (ValueError, OSError, KeyError, RuntimeError)


def crypto_source(*record_args: str) -> str:

    source = request.args.get("source")
    if source is not None:
        if source not in ("records", "release"):
            abort(400, "Unknown crypto data source.")
        return source
    if any(arg in request.args for arg in record_args):
        return "records"
    if any(arg in request.args for arg in ("coin", "horizon", "strategy", "seed", "run", "start", "end", "capital")):
        return "release"
    return "records"


def selection() -> tuple[str, str]:

    symbol = request.args.get("symbol", config.CRYPTO_SYMBOLS[0])
    target = request.args.get("target", "log_return")
    if symbol not in config.CRYPTO_SYMBOLS or target not in TARGETS:
        abort(400)

    return symbol, target


@routes.get("/prices")
def market_prices() -> str:

    symbol, _ = selection()
    interval = request.args.get("interval", "1h")
    if interval not in ("1h", "1d"):
        abort(400)

    with transaction() as connection:
        chart = prices(connection, symbol, interval)

    return render_template("crypto_prices.html", symbols=config.CRYPTO_SYMBOLS, symbol=symbol, interval=interval, chart=chart, status=integration_status())


@routes.get("/prediction")
def prediction() -> str:

    source = crypto_source("symbol", "model_id", "mode", "origin")
    if source == "release":
        return release_prediction()

    symbol, target = selection()
    model_id = request.args.get("model_id", "")
    mode = request.args.get("mode", "latest")
    origin = request.args.get("origin", "")
    if mode not in ("latest", "historical"):
        abort(400)
    if mode == "historical" and origin:
        try:
            stamp = datetime.fromisoformat(origin)
            if stamp.tzinfo is None:
                raise ValueError("Timezone required")
            origin = stamp.astimezone(timezone.utc).isoformat(timespec="seconds")
        except ValueError:
            abort(400, "Enter a valid ISO timestamp with a timezone.")

    with transaction() as connection:
        models = model_options(connection, symbol, target)
        model = next((item for item in models if item["model_id"] == model_id), None)
        history = forecasts(connection, model_id, mode, origin) if model else []
        view = forecast_view(connection, model, history[0]) if history else {}

    return render_template("crypto_prediction.html", source=source, symbols=config.CRYPTO_SYMBOLS, targets=TARGETS, symbol=symbol, target=target, models=models, model=model, history=history, mode=mode, origin=origin, metrics=json.loads(model["metrics_json"]) if model else {}, status=integration_status(), view=view)


@routes.get("/portfolio")
def portfolio() -> str:

    source = crypto_source("run_id")
    if source == "release":
        return release_portfolio()

    with transaction() as connection:
        records = run_records(connection, "paper", request.args.get("run_id", ""))

    return render_template("crypto_portfolio.html", source=source, status=integration_status(), **records)


@routes.get("/backtesting")
def backtesting() -> str:

    source = crypto_source("run_id")
    if source == "release":
        return release_backtesting()

    with transaction() as connection:
        records = run_records(connection, "backtest", request.args.get("run_id", ""))

    return render_template("crypto_backtesting.html", source=source, status=integration_status(), **records)


# Export only the explicitly selected crypto model or run.
@routes.get("/export/<kind>")
def export(kind: str) -> Response:

    with transaction() as connection:
        if kind == "forecasts":
            rows = connection.execute("SELECT * FROM crypto_forecasts WHERE model_id=? ORDER BY origin_at", (request.args.get("model_id", ""),)).fetchall()
        elif kind == "valuations":
            rows = connection.execute("SELECT * FROM crypto_valuations WHERE run_id=? ORDER BY valued_at", (request.args.get("run_id", ""),)).fetchall()
        elif kind == "jobs":
            rows = connection.execute("SELECT * FROM job_runs WHERE asset_type='crypto' ORDER BY job_run_id").fetchall()
        else:
            abort(404)

    if not rows:
        abort(404)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(rows[0].keys())
    writer.writerows(rows)
    return Response(buffer.getvalue(), mimetype="text/csv", headers={"Content-Disposition": f"attachment; filename=crypto_{kind}.csv"})


# Live forecasts: the best model for each coin, target and horizon, run on the latest completed candle.
def release_prediction() -> str:

    release, view, options, error = None, None, {}, None
    coin, target, horizon = request.args.get("coin", "BTC"), request.args.get("target", "log_return"), request.args.get("horizon", "")

    try:
        release = load_release()
        options = forecast_options(release)
        if not options:
            raise ValueError("This release contains no forecasting models.")
        # Keep each choice valid for the one before it: only combinations with a model are offered.
        coin = coin if coin in options else next(iter(options))
        target = target if target in options[coin] else next(iter(options[coin]))
        horizons = [item["horizon"] for item in options[coin][target]]
        horizon = horizon if horizon in horizons else horizons[0]
        view = release_forecast_view(coin, target, horizon)
    except RELEASE_ERRORS as exception:
        error = str(exception)

    return render_template("crypto_release_prediction.html", source="release", release=release.manifest if release else None, view=view, options=options, targets=TARGETS, coin=coin, target=target, horizon=horizon, error=error)


# Replay every saved PPO policy over the holdout; never touches the paper account.
def release_backtesting() -> str:

    release, result, detail, error = None, None, None, None
    settings = {key: request.args.get(key, "") for key in ("start", "end", "capital")}
    view_strategy, view_seed = request.args.get("strategy", "M1"), request.args.get("seed", type=int)

    try:
        release = load_release()
        first, last = release.period
        defaults = {"start": f"{first:%Y-%m-%d}", "end": f"{last - pd.Timedelta(days=1):%Y-%m-%d}", "capital": f"{release.manifest['trading']['initial_capital']:g}"}
        settings = {key: settings[key] or defaults[key] for key in defaults}
        if request.args.get("run") == "1":
            result = run_backtest(settings["start"], settings["end"], settings["capital"])
            if view_strategy not in ("B1", *release.strategies):
                view_strategy = release.strategies[0]
            view_seed = view_seed if view_seed in release.seeds else release.seeds[0]
            detail = policy_detail(result, view_strategy, view_seed)
    except RELEASE_ERRORS as exception:
        error = str(exception)

    return render_template("crypto_release_backtesting.html", source="release", release=release.manifest if release else None, settings=settings, result=result, detail=detail, labels=LABELS, view_strategy=view_strategy, view_seed=view_seed, error=error)


# Display the local portfolios last saved by the crypto update CLI.
def release_portfolio() -> str:

    from services.crypto.paper import overview

    notice, view = None, None
    try:
        view = overview(request.args.get("strategy"), request.args.get("seed", type=int))
    except RELEASE_ERRORS as exception:
        notice = str(exception)

    return render_template("crypto_release_portfolio.html", source="release", view=view, notice=notice, labels=LABELS)
