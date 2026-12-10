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
from services.crypto.integration import integration_status
from services.crypto.live_data import STEP
from services.crypto.market_prices import period_end
from services.crypto.prediction_grid import HORIZONS, eligible_targets, forecast_grid
from services.crypto.records import forecast_view, forecasts, model_options, prices, run_records

routes = Blueprint("crypto", __name__, url_prefix="/crypto")
TARGETS = {"mfe": "Maximum favourable excursion", "mae": "Maximum adverse excursion", "triple_barrier": "TP / Hold / SL", "trend_direction": "Trend direction"}

RELEASE_ERRORS = (ValueError, OSError, KeyError, RuntimeError)
MALAYSIA_TZ = "Asia/Kuala_Lumpur"


def malaysia_chart(chart: dict) -> dict:
    # Plotly uses wall-clock coordinates for the displayed dates and linked zoom.
    dates = pd.to_datetime(chart["dates"], utc=True).tz_convert(MALAYSIA_TZ)
    local = {**chart, "dates": dates.strftime("%Y-%m-%dT%H:%M:%S").tolist(), "time_zone": "MYT"}

    def local_points(points):
        return [
            {**point, "date": pd.Timestamp(point["date"]).tz_convert(MALAYSIA_TZ).strftime("%Y-%m-%dT%H:%M:%S")}
            for point in points
        ]

    if chart.get("forecast"):
        local["forecast"] = {
            target: local_points(points)
            for target, points in chart["forecast"].items()
        }
    if chart.get("actual"):
        local["actual"] = local_points(chart["actual"])
    return local


def crypto_source(*record_args: str) -> str:

    source = request.args.get("source")
    if source is not None:
        if source not in ("records", "release"):
            abort(400, "Unknown crypto data source.")
        return source
    if any(arg in request.args for arg in record_args):
        return "records"
    return "release"  # The local PPO release is the dashboard's crypto source; imported records only by an explicit link.


def selection() -> tuple[str, str]:

    symbol = request.args.get("symbol", config.CRYPTO_SYMBOLS[0])
    target = request.args.get("target", "mfe")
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

    expected = period_end(interval, pd.Timestamp.now(tz="UTC"))
    stale = chart is not None and pd.Timestamp(chart["last_close_at"]) < expected
    closed_at = pd.Timestamp(chart["last_close_at"]).tz_convert(MALAYSIA_TZ) if chart is not None else None
    return render_template("crypto_prices.html", symbols=config.CRYPTO_SYMBOLS, symbol=symbol,
                           interval=interval, chart=malaysia_chart(chart) if chart is not None else None,
                           closed_at=closed_at, stale=stale)


@routes.get("/prediction")
def prediction() -> str:

    source = request.args.get("source")
    if source not in (None, "release", "records"):
        abort(400, "Unknown crypto data source.")
    if source != "records" and "model_id" not in request.args:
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

    return render_template("crypto_prediction.html", source="records", symbols=config.CRYPTO_SYMBOLS, targets=TARGETS, symbol=symbol, target=target, models=models, model=model, history=history, mode=mode, origin=origin, metrics=json.loads(model["metrics_json"]) if model else {}, status=integration_status(), view=view)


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


# Group the release's exported validation winners over one UTC origin.
def release_prediction() -> str:

    coin = request.args.get("coin") or request.args.get("symbol", "BTC")
    coin = coin.removesuffix("USDT")
    legacy_horizon = request.args.get("horizon", "")
    interval = request.args.get("interval", "1d" if legacy_horizon.endswith("d") else "1h")
    if coin + "USDT" not in config.CRYPTO_SYMBOLS or interval not in HORIZONS:
        abort(400, "Unsupported cryptocurrency or horizon group.")
    origin_text = request.args.get("origin_myt", "")
    origin_hour = request.args.get("origin_hour")
    legacy_origin = request.args.get("origin", "")
    historical = request.args.get("mode") == "historical"
    error, view, release, closed_at = None, None, None, None
    try:
        origin = None
        if historical:
            if origin_text:
                if interval == "1d":
                    local_close = pd.Timestamp(datetime.strptime(origin_text, "%Y-%m-%d")) + pd.Timedelta(hours=8)
                elif origin_hour is not None:
                    if origin_hour not in {f"{hour:02d}" for hour in range(24)}:
                        raise ValueError("Choose an hour between 00:00 and 23:00 MYT.")
                    local_close = pd.Timestamp(datetime.strptime(origin_text, "%Y-%m-%d")) + pd.Timedelta(hours=int(origin_hour))
                else:
                    # Older links provide the date and time in one parameter.
                    local_close = pd.Timestamp(origin_text)
                if local_close.tzinfo is not None:
                    raise ValueError("Enter the Malaysia date and time shown by the picker.")
                origin = local_close.tz_localize(MALAYSIA_TZ).tz_convert("UTC")
            elif legacy_origin:
                origin = pd.to_datetime(legacy_origin, utc=True)
            else:
                raise ValueError("Choose a historical candle close in Malaysia time.")
            if pd.isna(origin) or origin != origin.floor(STEP[interval]):
                raise ValueError("Choose an hourly candle close or an 8:00 AM daily close in Malaysia time.")
            origin_text = origin.tz_convert(MALAYSIA_TZ).strftime("%Y-%m-%dT%H:%M")
            origin_hour = origin_text[11:13]
        release = load_release()
        view = forecast_grid(release, coin, interval, origin)
        if view["origin"] is not None:
            closed_at = view["origin"].tz_convert(MALAYSIA_TZ)
        if view.get("price_chart"):
            view["price_chart"] = malaysia_chart(view["price_chart"])
    except RELEASE_ERRORS as exception:
        error = str(exception)

    return render_template(
        "crypto_prediction_grouped.html", source="release", release=release, view=view,
        coins=[symbol.removesuffix("USDT") for symbol in config.CRYPTO_SYMBOLS],
        targets={"mfe": "MFE", "mae": "MAE", "triple_barrier": "TP / Hold / SL",
                 "trend_direction": "Trend direction"},
        horizons=HORIZONS[interval], eligible={h: eligible_targets(h) for h in HORIZONS[interval]},
        coin=coin, interval=interval, historical=historical, origin_text=origin_text,
        origin_hour=origin_hour, closed_at=closed_at, error=error,
    )


# Replay every saved PPO policy over the holdout; never touches the paper account.
def release_backtesting() -> str:

    release, result, detail, error, yesterday = None, None, None, None, None
    settings = {key: request.args.get(key, "") for key in ("start", "end", "capital")}
    until_yesterday = request.args.get("until_yesterday") == "1"
    view_strategy, view_seed = request.args.get("strategy", "M1"), request.args.get("seed", type=int)

    try:
        release = load_release()
        from services.crypto.extension import last_full_day

        first, last = release.period
        yesterday = max(last, last_full_day(release)) - pd.Timedelta(days=1)  # Last whole UTC day with saved inputs.
        defaults = {"start": f"{first:%Y-%m-%d}", "end": f"{last - pd.Timedelta(days=1):%Y-%m-%d}", "capital": f"{release.manifest['trading']['initial_capital']:g}"}
        settings = {key: settings[key] or defaults[key] for key in defaults}
        if request.args.get("run") == "1":
            result = run_backtest(settings["start"], settings["end"], settings["capital"], until_yesterday=until_yesterday)
            if view_strategy not in ("B1", *release.strategies):
                view_strategy = release.strategies[0]
            view_seed = view_seed if view_seed in release.seeds else release.seeds[0]
            detail = policy_detail(result, view_strategy, view_seed)
    except RELEASE_ERRORS as exception:
        error = str(exception)

    return render_template("crypto_release_backtesting.html", source="release", release=release.manifest if release else None, settings=settings, until_yesterday=until_yesterday, yesterday=yesterday, result=result, detail=detail, labels=release.labels if release else LABELS, view_strategy=view_strategy, view_seed=view_seed, error=error)


# Display the local portfolios last saved by the crypto update CLI.
def release_portfolio() -> str:

    from services.crypto.paper import overview

    notice, view = None, None
    try:
        view = overview(request.args.get("strategy"), request.args.get("seed", type=int))
    except RELEASE_ERRORS as exception:
        notice = str(exception)

    return render_template("crypto_release_portfolio.html", source="release", view=view, notice=notice, labels=view["labels"] if view else LABELS)
