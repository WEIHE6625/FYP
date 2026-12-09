"""Live crypto forecasts: the best model for each coin, target and horizon, run on the latest completed candle.

Market and external data are fetched on demand and kept in memory only (services.crypto.live_data).
"""
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd

from services.crypto.bundle import Release, load_release
from services.crypto.environment import COINS
from services.crypto.live_data import STEP, fetched_at, live_frame
from services.crypto.live_models import LiveModel, load_models

TARGETS = {"log_return": "Log return", "mfe": "Maximum favourable excursion (MFE)", "mae": "Maximum adverse excursion (MAE)", "triple_barrier": "TP / Hold / SL", "trend_direction": "Trend direction"}
REGRESSION = {"log_return", "mfe", "mae"}
CLASS_LABELS = {"p_tp": "Take profit", "p_hold": "Hold", "p_sl": "Stop loss", "p_up": "Up", "p_neutral": "Sideways", "p_down": "Down"}
TRACK = {"1h": 72, "1d": 60}  # Recent origins re-forecast to show how the model has been doing.
PRICE_WINDOW = {"1h": 168, "1d": 120}


def horizon_hours(text: str) -> int:

    number, unit = int(str(text)[:-1]), str(text)[-1].lower()
    if unit not in "hd" or number <= 0:
        raise ValueError(f"Unsupported forecast horizon: {text}")

    return number * (24 if unit == "d" else 1)


@lru_cache(maxsize=4)
def _models(folder: Path) -> dict[str, LiveModel]:

    if not (folder / "live" / "models.json").is_file():
        raise ValueError("This crypto release has no live forecasting models. Export it again with scripts.crypto_dashboard_forecasts.")

    return load_models(folder / "live")


def models(release: Release) -> dict[str, LiveModel]:

    return _models(release.folder)


@lru_cache(maxsize=4)
def _inputs(folder: Path) -> dict[str, LiveModel]:

    specs = json.loads((folder / "inputs" / "models.json").read_text(encoding="utf-8"))

    return {spec["key"]: LiveModel(spec, folder / "inputs") for spec in specs}


# Forecasters that feed the policies, keyed like the policy columns (e.g. BTC_triple_barrier_short). Releases of the
# portfolio-level agent have none; their policies read the prediction-page model of the same coin, target and horizon.
def input_models(release: Release) -> dict[str, LiveModel]:

    return _inputs(release.folder) if (release.folder / "inputs" / "models.json").is_file() else {}


# The horizon group of the 30 models that feed the PPO policies, marked on the page.
def ppo_groups(release: Release) -> dict[tuple, str]:

    return {(r.coin, r.target, r.horizon): r.group for r in release.selection.itertuples()}


# Options for the page filters: only the coins, targets and horizons that have a model.
def forecast_options(release: Release) -> dict:

    groups = ppo_groups(release)
    coin_order, target_order = {c: i for i, c in enumerate(COINS)}, {t: i for i, t in enumerate(TARGETS)}
    specs = sorted((m.spec for m in models(release).values()), key=lambda s: (coin_order.get(s["coin"], 99), target_order.get(s["target"], 99), s["hours"]))
    options = {}
    for s in specs:
        options.setdefault(s["coin"], {}).setdefault(s["target"], []).append({"horizon": s["horizon"], "ppo_group": groups.get((s["coin"], s["target"], s["horizon"]), "")})

    return options


# Realized value for each origin row, k candles ahead within the same contiguous segment; NaN until it has happened.
def realized(frame: pd.DataFrame, positions: np.ndarray, target: str, steps: int) -> np.ndarray:

    close, high, low, segment = (frame[c].to_numpy(dtype=float) for c in ("close", "high", "low", "segment_id"))
    values = np.full(len(positions), np.nan)
    for n, p in enumerate(positions):
        last = p + steps
        if last >= len(frame) or segment[last] != segment[p]:
            continue
        if target == "log_return":
            values[n] = math.log(close[last] / close[p])
        elif target == "mfe":
            values[n] = max(0.0, 100 * (high[p + 1:last + 1].max() / close[p] - 1))
        elif target == "mae":
            values[n] = max(0.0, 100 * (1 - low[p + 1:last + 1].min() / close[p]))

    return values


def _iso(values) -> list[str]:

    return pd.DatetimeIndex(values).strftime("%Y-%m-%dT%H:%M:%SZ").tolist()


# Forecast of one model from the latest completed candle, plus its recent forecasts and how they turned out.
def forecast_view(coin: str, target: str, horizon: str, release_id: str | None = None, now: pd.Timestamp | None = None) -> dict:

    release = load_release(release_id)
    key = f"{coin}_{target}_{horizon}"
    model = models(release).get(key)
    if model is None:
        raise ValueError("No model matches this coin, target and horizon.")
    spec = model.spec
    frequency = spec["frequency"]
    step = STEP[frequency]
    steps = spec["hours"] // (1 if frequency == "1h" else 24)
    frame = live_frame(coin, frequency, now)
    positions = np.arange(max(0, len(frame) - TRACK[frequency]), len(frame))
    predictions = model.predict(frame, positions)
    latest = positions[-1]
    if not np.isfinite(predictions[-1]).all():
        raise ValueError("The latest candle does not have a complete input window for this model yet.")
    origin_open = frame.open_time_utc.iloc[latest]
    made_at = origin_open + step
    close = float(frame.close.iloc[latest])
    inputs = frame[model.predictors].iloc[latest]
    view = {"coin": coin, "target": target, "target_label": TARGETS.get(target, target), "horizon": horizon, "hours": spec["hours"], "spec": spec,
            "ppo_group": ppo_groups(release).get((coin, target, horizon), ""), "frequency": frequency, "regression": target in REGRESSION,
            "origin_open": origin_open, "made_at": made_at, "target_time": made_at + pd.Timedelta(hours=spec["hours"]), "close": close,
            "missing_inputs": sorted(inputs.index[inputs.isna()]), "input_count": len(model.predictors), "fetched_at": fetched_at(coin, frequency)}
    times = frame.open_time_utc.iloc[positions] + step
    window = frame.iloc[-PRICE_WINDOW[frequency]:]
    price = {
        "dates": _iso(window.open_time_utc + step),
        **{field: window[field].tolist() for field in ("open", "high", "low", "close")},
        "currency": "USDT",
        "interval_ms": int(step / pd.Timedelta(milliseconds=1)),
        "adjusted": False,
        "origin": _iso([made_at])[0],
        "target": _iso([view["target_time"]])[0],
        "origin_price": close,
        "predicted_price": None,
        "excursion": target in ("mfe", "mae"),
    }

    if target in REGRESSION:
        value = float(predictions[-1, 0])
        if target == "log_return":
            view.update(prediction=value, change_pct=100 * math.expm1(value), implied_price=close * math.exp(value), unit="log units")
        else:
            level = close * (1 + value / 100) if target == "mfe" else close * (1 - value / 100)
            view.update(prediction=value, implied_price=level, unit="% points")
        if math.isfinite(view["implied_price"]) and view["implied_price"] > 0:
            price["predicted_price"] = view["implied_price"]
        actual = realized(frame, positions, target, steps)
        matured = np.isfinite(actual) & np.isfinite(predictions[:, 0])
        error = predictions[matured, 0] - actual[matured]
        track = None
        if matured.sum() >= 2:
            track = {"matured": int(matured.sum()), "rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}
            if target == "log_return":
                track["direction_accuracy"] = float(np.mean(np.sign(predictions[matured, 0]) == np.sign(actual[matured])))
        view.update(track=track, chart={"times": _iso(times), "predicted": np.round(predictions[:, 0], 6).tolist(), "actual": [None if not np.isfinite(x) else round(float(x), 6) for x in actual]},
                    table=[{"made_at": t[:16].replace("T", " "), "predicted": float(p), "actual": None if not np.isfinite(a) else float(a)}
                           for t, p, a in zip(_iso(times)[::-1], predictions[::-1, 0], actual[::-1])][:24])
    else:
        columns = list(model.columns)
        latest_probs = predictions[-1]
        view.update(classes=[{"label": CLASS_LABELS.get(c, c), "probability": float(p)} for c, p in zip(columns, latest_probs)],
                    predicted_class=CLASS_LABELS.get(columns[int(np.argmax(latest_probs))]),
                    chart={"times": _iso(times), "classes": {CLASS_LABELS.get(c, c): np.round(predictions[:, i], 5).tolist() for i, c in enumerate(columns)}},
                    class_names=[CLASS_LABELS.get(c, c) for c in columns],
                    table=[{"made_at": t[:16].replace("T", " "), "predicted": CLASS_LABELS.get(columns[int(np.nanargmax(p))]), **{CLASS_LABELS.get(c, c): float(v) for c, v in zip(columns, p)}}
                           for t, p in zip(_iso(times)[::-1], predictions[::-1]) if np.isfinite(p).all()][:24])
    view["price"] = price

    return view
