import csv
import io
import json
from datetime import datetime, timezone

from flask import Blueprint, Response, abort, render_template, request

import config
from database.connection import transaction
from services.crypto.integration import integration_status
from services.crypto.records import forecast_view, forecasts, model_options, prices, run_records

routes = Blueprint("crypto", __name__, url_prefix="/crypto")
TARGETS = {"log_return": "Log return", "mfe": "Maximum favourable excursion", "mae": "Maximum adverse excursion", "triple_barrier": "TP / Hold / SL", "trend_direction": "Trend direction"}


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

    return render_template("crypto_prediction.html", symbols=config.CRYPTO_SYMBOLS, targets=TARGETS, symbol=symbol, target=target, models=models, model=model, history=history, mode=mode, origin=origin, metrics=json.loads(model["metrics_json"]) if model else {}, status=integration_status(), view=view)


@routes.get("/portfolio")
def portfolio() -> str:

    with transaction() as connection:
        records = run_records(connection, "paper", request.args.get("run_id", ""))

    return render_template("crypto_portfolio.html", status=integration_status(), **records)


@routes.get("/backtesting")
def backtesting() -> str:

    with transaction() as connection:
        records = run_records(connection, "backtest", request.args.get("run_id", ""))

    return render_template("crypto_backtesting.html", status=integration_status(), **records)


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
