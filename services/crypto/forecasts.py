import math

import numpy as np
import pandas as pd

from services.crypto.bundle import Release, load_release
from services.crypto.environment import COINS, HOUR

TARGETS = {"log_return": "Log return", "mfe": "Maximum favourable excursion (MFE)", "mae": "Maximum adverse excursion (MAE)", "triple_barrier": "TP / Hold / SL", "trend_direction": "Trend direction", "event_direction": "TP vs SL given an event"}
REGRESSION = {"log_return", "mfe", "mae"}
CLASS_LABELS = {"p_tp": "Take profit", "p_hold": "Hold", "p_sl": "Stop loss", "p_up": "Up", "p_neutral": "Sideways", "p_down": "Down"}


def horizon_hours(text: str) -> int:

    number, unit = int(str(text)[:-1]), str(text)[-1].lower()
    if unit not in "hd" or number <= 0:
        raise ValueError(f"Unsupported forecast horizon: {text}")

    return number * (24 if unit == "d" else 1)


CATALOGUE_FIELDS = ["coin", "target", "horizon", "key", "model", "feature_set", "training_window", "threshold", "metric", "score"]


# Every exported forecaster, one row per coin, target and horizon. The PPO inputs are always included and
# tagged with their Short/Long group; optional dashboard forecasters add the other horizons.
def catalogue(release: Release) -> pd.DataFrame:

    ppo = release.selection.assign(ppo_group=release.selection.group)
    rows = ppo if release.dashboard is None else pd.concat([ppo, release.dashboard.assign(ppo_group="")], ignore_index=True)
    rows = rows.reindex(columns=[*CATALOGUE_FIELDS, "ppo_group"]).fillna("")
    rows = rows.loc[rows.key.isin(set(release.forecasts.key))]  # Only forecasters whose predictions were exported.
    rows = rows.sort_values("ppo_group", ascending=False).drop_duplicates(["coin", "target", "horizon"], keep="first")
    rows["hours"] = rows.horizon.map(horizon_hours)

    return rows.reset_index(drop=True)


# Options for the prediction page filters: only the coins, targets and horizons that actually exist.
def forecast_options(release: Release) -> dict:

    rows = catalogue(release)
    coin_order, target_order = {c: i for i, c in enumerate(COINS)}, {t: i for i, t in enumerate(TARGETS)}
    rows = rows.assign(c=rows.coin.map(lambda c: coin_order.get(c, 99)), t=rows.target.map(lambda t: target_order.get(t, 99))).sort_values(["c", "t", "hours"])
    options = {}
    for row in rows.itertuples():
        options.setdefault(row.coin, {}).setdefault(row.target, []).append({"horizon": row.horizon, "ppo_group": row.ppo_group})

    return options


# Realized value at each forecast origin. The origin price is the close of the candle that ended at available_at.
def realized(market: pd.DataFrame, origins: pd.Series, target: str, hours: int) -> np.ndarray:

    close, high, low = (market[k].to_numpy() for k in ("close", "high", "low"))
    index = pd.Index(market.open_time_utc)
    values = np.full(len(origins), np.nan)
    for n, at in enumerate(origins):
        first = index.get_indexer([at - HOUR])[0]
        last = first + hours
        if first < 0 or last >= len(market) or market.open_time_utc.iloc[last] - market.open_time_utc.iloc[first] != pd.Timedelta(hours=hours):
            continue  # Not matured inside the exported window, or the hourly path has a gap.
        base = close[first]
        if target == "log_return":
            values[n] = math.log(close[last] / base)
        elif target == "mfe":
            values[n] = max(0.0, 100 * (high[first + 1:last + 1].max() / base - 1))
        elif target == "mae":
            values[n] = max(0.0, 100 * (1 - low[first + 1:last + 1].min() / base))

    return values


# Forecasts of one frozen winner over the holdout, with realized outcomes for matured regression origins.
def forecast_view(coin: str, target: str, horizon: str, release_id: str | None = None) -> dict:

    release = load_release(release_id)
    rows = catalogue(release)
    rows = rows.loc[rows.coin.eq(coin) & rows.target.eq(target) & rows.horizon.eq(horizon)]
    if rows.empty:
        raise ValueError("No exported forecaster matches this coin, target and horizon.")
    row = rows.iloc[0]
    hours = int(row.hours)
    forecasts = release.forecasts.loc[release.forecasts.key.eq(row.key)].dropna(axis=1, how="all").sort_values("available_at_utc").reset_index(drop=True)
    value_columns = [c for c in forecasts.columns if c not in ("available_at_utc", "key")]
    market = _market(release, coin)
    start, end = release.period
    forecasts = forecasts.loc[forecasts.available_at_utc.gt(start - HOUR) & forecasts.available_at_utc.le(end)].reset_index(drop=True)
    times = forecasts.available_at_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    view = {"coin": coin, "target": target, "target_label": TARGETS.get(target, target), "horizon": horizon, "ppo_group": row.ppo_group, "hours": hours, "selection": row.to_dict(), "count": len(forecasts),
            "price": {"times": market.open_time_utc.add(HOUR).dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(), "close": market.close.round(6).tolist()}, "regression": target in REGRESSION}

    if target in REGRESSION:
        predicted = forecasts[value_columns[0]].to_numpy(dtype=float)
        actual = realized(market, forecasts.available_at_utc, target, hours)
        matured = ~np.isnan(actual)
        error = predicted[matured] - actual[matured]
        metrics = None
        if matured.sum() >= 2:
            metrics = {"matured": int(matured.sum()), "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))), "correlation": float(np.corrcoef(predicted[matured], actual[matured])[0, 1]) if np.std(predicted[matured]) > 0 and np.std(actual[matured]) > 0 else None}
            if target == "log_return":
                zero = float(np.sqrt(np.mean(actual[matured] ** 2)))
                metrics.update(zero_rmse=zero, rmse_reduction_pct=100 * (1 - metrics["rmse"] / zero) if zero > 0 else None, direction_accuracy=float(np.mean(np.sign(predicted[matured]) == np.sign(actual[matured]))))
        view.update(metrics=metrics, unit="log units" if target == "log_return" else "% points",
                    chart={"times": times, "predicted": np.round(predicted, 6).tolist(), "actual": [None if np.isnan(x) else round(float(x), 6) for x in actual]},
                    table=[{"origin": t[:16].replace("T", " "), "predicted": p, "actual": None if np.isnan(a) else float(a)} for t, p, a in zip(times[::-1], predicted[::-1], actual[::-1])][:48])
    else:
        probabilities = forecasts[value_columns].to_numpy(dtype=float)
        predicted = np.array(value_columns)[probabilities.argmax(axis=1)]
        shares = pd.Series(predicted).value_counts(normalize=True).mul(100).round(2)
        view.update(metrics={"classes": [{"label": CLASS_LABELS.get(c, c), "predicted_share_pct": float(shares.get(c, 0.0)), "mean_probability": float(forecasts[c].mean())} for c in value_columns]},
                    chart={"times": times, "classes": {CLASS_LABELS.get(c, c): forecasts[c].round(5).tolist() for c in value_columns}},
                    table=[{"origin": t[:16].replace("T", " "), "predicted": CLASS_LABELS.get(p, p), **{CLASS_LABELS.get(c, c): float(v) for c, v in zip(value_columns, probs)}} for t, p, probs in zip(times[::-1], predicted[::-1], probabilities[::-1])][:48],
                    class_names=[CLASS_LABELS.get(c, c) for c in value_columns])

    return view


def _market(release: Release, coin: str) -> pd.DataFrame:

    market = release.market.loc[:, ["open_time_utc", f"{coin}_open", f"{coin}_high", f"{coin}_low", f"{coin}_close"]]

    return market.rename(columns=lambda c: c.replace(f"{coin}_", "")).sort_values("open_time_utc").reset_index(drop=True)
