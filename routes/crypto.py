from flask import Blueprint, render_template, request
import pandas as pd

from database.connection import transaction
from services.crypto.backtest import LABELS, policy_detail, run_backtest
from services.crypto.bundle import load_release
from services.crypto.forecasts import TARGETS, forecast_options, forecast_view
from services.crypto.integration import integration_status

routes = Blueprint("crypto", __name__, url_prefix="/crypto")
RELEASE_ERRORS = (ValueError, OSError, KeyError, RuntimeError)


# Historical forecasts of the frozen winners that feed the PPO policies.
@routes.get("/prediction")
def prediction() -> str:

    release, view, options, error = None, None, {}, None
    coin, target, horizon = request.args.get("coin", "BTC"), request.args.get("target", "log_return"), request.args.get("horizon", "")

    try:
        release = load_release()
        options = forecast_options(release)
        if not options:
            raise ValueError("This release contains no forecasters.")
        # Keep each choice valid for the one before it: only combinations that were exported are offered.
        coin = coin if coin in options else next(iter(options))
        target = target if target in options[coin] else next(iter(options[coin]))
        horizons = [item["horizon"] for item in options[coin][target]]
        horizon = horizon if horizon in horizons else next((item["horizon"] for item in options[coin][target] if item["ppo_group"]), horizons[0])
        view = forecast_view(coin, target, horizon)
    except RELEASE_ERRORS as exception:
        error = str(exception)

    return render_template("crypto_prediction.html", release=release.manifest if release else None, view=view, options=options, targets=TARGETS, coin=coin, target=target, horizon=horizon, error=error)


# Replay every saved PPO policy over the holdout; never touches the paper account.
@routes.get("/backtesting")
def backtesting() -> str:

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

    return render_template("crypto_backtesting.html", release=release.manifest if release else None, settings=settings, result=result, detail=detail, labels=LABELS, view_strategy=view_strategy, view_seed=view_seed, error=error)


# Display the separate crypto paper account and integration status.
@routes.get("/portfolio")
def portfolio() -> str:

    with transaction() as connection:
        account = connection.execute("SELECT * FROM accounts WHERE asset_type='crypto' AND trading_mode='paper'").fetchone()

    return render_template("crypto_portfolio.html", status=integration_status(), account=account)
