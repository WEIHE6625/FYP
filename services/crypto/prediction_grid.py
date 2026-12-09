"""Grouped forecasts from the frozen dashboard release."""

from functools import lru_cache
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

import config
from services.crypto.bundle import Release, sha256_file
from services.crypto.forecasts import CLASS_LABELS, PRICE_WINDOW, REGRESSION, TARGETS, models, realized
from services.crypto.live_data import SPOT, STEP, klines, live_frame

HORIZONS = {"1h": ("1h", "3h", "6h", "12h"), "1d": ("1d", "7d", "30d")}
DISPLAY_TARGETS = set(TARGETS) - {"log_return"}
HOURLY_TARGETS = {
    "1h": {"triple_barrier"},
    "3h": {"mfe", "mae", "trend_direction"},
    "6h": DISPLAY_TARGETS,
    "12h": DISPLAY_TARGETS,
}
BAR_FIELDS = ("open", "high", "low", "close")
BAR_COLUMNS = ("open_time_utc", "segment_id", *BAR_FIELDS)
CLASS_TONES = {"p_tp": "positive", "p_up": "positive", "p_sl": "negative", "p_down": "negative"}


def eligible_targets(horizon: str) -> set[str]:
    return HOURLY_TARGETS.get(horizon, DISPLAY_TARGETS)


def selected_models(release: Release, coin: str, interval: str) -> dict:
    """Read the validation winners exported in the release, keyed by target and horizon."""
    exported = models(release)
    return {
        (target, horizon): exported[f"{coin}_{target}_{horizon}"]
        for horizon in HORIZONS[interval]
        for target in eligible_targets(horizon)
        if f"{coin}_{target}_{horizon}" in exported
        and exported[f"{coin}_{target}_{horizon}"].spec["frequency"] == interval
    }


@lru_cache(maxsize=8)
def _read_history(path: Path, _modified: int) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    frame["open_time_utc"] = pd.to_datetime(frame["open_time_utc"], utc=True)
    if not frame["open_time_utc"].is_monotonic_increasing or frame["open_time_utc"].duplicated().any():
        raise ValueError("Historical feature rows must have unique, increasing UTC timestamps.")
    missing = set(BAR_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Historical features are missing: {', '.join(sorted(missing))}.")
    return frame


def historical_frame(coin: str, interval: str) -> pd.DataFrame:
    feature_set = "F1" if interval == "1h" else "F3"
    pattern = f"{coin}USDT_{interval}_*_{feature_set}.csv"
    roots = [config.ROOT / "data/processed/features"]
    roots += sorted((config.ROOT / "data/trading_data/runs").glob("*/data/processed/features"), reverse=True)
    files = [path for root in roots for path in (root / feature_set).glob(pattern)]
    if not files:
        raise FileNotFoundError(f"No local {interval} historical features for {coin}.")
    # A trading-data capture includes the earlier feature history for model lookback.
    path = max(files, key=lambda entry: entry.stem.split("_")[-2])
    return _read_history(path, path.stat().st_mtime_ns)


def _position(frame: pd.DataFrame, opened_at: pd.Timestamp) -> int | None:
    index = frame["open_time_utc"].searchsorted(opened_at)
    if index == len(frame) or frame["open_time_utc"].iat[index] != opened_at:
        return None
    return int(index)


def _complete_window(frame: pd.DataFrame, index: int, steps: int, interval: str) -> bool:
    end = index + steps
    return (
        end < len(frame)
        and frame["segment_id"].iat[end] == frame["segment_id"].iat[index]
        and frame["open_time_utc"].iat[end] - frame["open_time_utc"].iat[index] == steps * STEP[interval]
    )


def _outcome_candles(coin: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    bars = klines(SPOT, f"{coin}USDT", interval, start, end)
    valid = np.isfinite(bars[list(BAR_FIELDS)]).all(axis=1) & bars[list(BAR_FIELDS)].gt(0).all(axis=1)
    bars = bars.loc[valid & bars.open_time_utc.ge(start) & (bars.open_time_utc + STEP[interval]).le(end),
                    ["open_time_utc", *BAR_FIELDS]].copy()
    return bars


# Candles after the last row of `frame` up to `end`, downloaded from Binance, so a replay is scored up to the present
# even when the local history stops earlier. Returns the extended frame and whether the download failed.
def _with_outcomes(frame: pd.DataFrame, coin: str, interval: str, end: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
    start = frame["open_time_utc"].iat[-1] + STEP[interval]
    if start + STEP[interval] > end:
        return frame, False
    try:
        outcome = _outcome_candles(coin, interval, start, end)
    except (OSError, ValueError, RuntimeError):
        return frame, True
    if outcome.empty:
        return frame, False
    frame = pd.concat([frame, outcome], ignore_index=True)
    frame["segment_id"] = frame.open_time_utc.diff().ne(STEP[interval]).cumsum()
    return frame, False


@lru_cache(maxsize=1)
def _archived_trend_calibration() -> dict:
    return json.loads((Path(__file__).parent / "trend_replay_calibration.json").read_text(encoding="utf-8"))


def _trend_actual(model, frame, index, origin, steps, hourly_reference) -> str | None:
    spec = model.spec
    calibration = spec.get("trend_calibration")
    if calibration is None:
        calibration = _archived_trend_calibration().get(model.key)
        if calibration is None or calibration["sha256"] != sha256_file(model.folder / spec["file"]):
            return None

    interval = spec["frequency"]
    reference = calibration["reference"]
    if reference == interval:
        prices = frame["close"].iloc[index:index + steps + 1].to_numpy()
    elif reference == "1h" and interval == "1d" and hourly_reference is not None:
        anchor = _position(hourly_reference, origin - STEP["1h"])
        if anchor is None or not _complete_window(hourly_reference, anchor, steps * 24, "1h"):
            return None
        prices = hourly_reference["close"].iloc[anchor:anchor + steps * 24 + 1].to_numpy()
        if not math.isclose(prices[0], frame["close"].iat[index], rel_tol=1e-5):
            return None
    else:
        return None
    if not np.isfinite(prices).all() or (prices <= 0).any():
        return None

    log_prices = np.log(prices) - math.log(prices[0])
    best = 0.0
    for window in range(calibration["minimum_steps"], len(prices), calibration["step"]):
        y = log_prices[:window + 1]
        x = np.arange(window + 1) - window / 2
        sxx = np.dot(x, x)
        slope = np.dot(x, y) / sxx
        residual = y - y.mean() - slope * x
        error = math.sqrt(np.dot(residual, residual) / ((window - 1) * sxx))
        t = slope / error if error > 1e-14 else math.copysign(1e6, slope) if abs(slope) > 1e-12 else 0.0
        t = max(-1e6, min(1e6, t))
        if abs(t) > abs(best):
            best = t
    threshold = calibration["threshold"]
    return "Up" if best > threshold else "Down" if best < -threshold else "Sideways"


def _tp_actual(frame, index, steps, threshold) -> str | None:
    limits = re.fullmatch(r"TP (\d+(?:\.\d+)?)% / SL (\d+(?:\.\d+)?)%", threshold)
    if limits is None:
        return None
    tp, sl = (float(value) / 100 for value in limits.groups())
    close = frame["close"].iat[index]
    for high, low in frame[["high", "low"]].iloc[index + 1:index + steps + 1].itertuples(index=False, name=None):
        hits_tp, hits_sl = high >= close * (1 + tp), low <= close * (1 - sl)
        if hits_tp or hits_sl:
            if hits_tp and hits_sl:
                return "Take profit" if high / close - 1 > 1 - low / close else "Stop loss"
            return "Take profit" if hits_tp else "Stop loss"
    return "Hold"


def _display_value(value: float, target: str) -> str:
    if target == "log_return":
        return f"{100 * math.expm1(value):+.3f}%"
    return f"{value:.3f}%"


def _price_level(close: float, value: float, target: str) -> float | None:
    if target == "log_return":
        price = close * math.exp(value)
    elif value < 0:
        return None
    else:
        price = close * (1 + value / 100 * (1 if target == "mfe" else -1))
    return price if math.isfinite(price) and price > 0 else None


def _barrier_rates(threshold: str) -> tuple[float, float]:
    limits = re.fullmatch(r"TP (\d+(?:\.\d+)?)% / SL (\d+(?:\.\d+)?)%", threshold or "")
    return tuple(float(value) / 100 for value in limits.groups()) if limits else (0.01, 0.01)


def _scenario_path(close: float, origin: pd.Timestamp, interval: str, values: dict) -> tuple[list[dict], list[str]]:
    """Build trend endpoints within MFE/MAE, adding barrier events where available."""
    points, warnings = [], []
    previous_hours, previous_price = 0, close
    required = {"mfe", "mae", "trend_direction"}
    for horizon in HORIZONS[interval]:
        forecast = values.get(horizon, {})
        barrier = forecast.get("triple_barrier")
        if horizon == "1h" and barrier is not None:
            event = barrier["label"]
            tp_rate, sl_rate = _barrier_rates(barrier["threshold"])
            change = {"Take profit": tp_rate, "Stop loss": -sl_rate, "Hold": 0.0}[event]
            previous_hours, previous_price = 1, close * (1 + change)
            points.append({
                "horizon": horizon, "date": (origin + STEP["1h"]).isoformat(),
                "price": previous_price, "phase": event, "event": event,
                "event_confidence": barrier["confidence"],
            })
            continue
        if not required <= forecast.keys():
            continue
        mfe, mae = forecast["mfe"]["value"], forecast["mae"]["value"]
        hours = forecast["mfe"]["hours"]
        if not all(math.isfinite(value) and value >= 0 for value in (mfe, mae)) or hours <= previous_hours:
            continue
        lower, upper = close * (1 - mae / 100), close * (1 + mfe / 100)
        if lower <= 0:
            warnings.append(f"{horizon}: the MAE bound would imply a non-positive price.")
            continue
        break_before = not lower <= previous_price <= upper
        if break_before and previous_hours != 1:
            warnings.append(f"{horizon}: excursion bounds conflict with the earlier scenario point.")
            continue
        if break_before:
            warnings.append(f"{horizon}: the 1h barrier point lies outside these MFE/MAE bounds, so the line has a gap.")
        direction = forecast["trend_direction"]
        trend, trend_confidence = direction["label"], direction["confidence"]
        middle = (upper + lower) / 2
        if trend == "Up":
            endpoint = (max(close, middle) + upper) / 2
        elif trend == "Down":
            endpoint = (min(close, middle) + lower) / 2
        else:
            endpoint = min(upper, max(lower, middle))

        common = {"horizon": horizon, "trend": trend, "trend_confidence": trend_confidence,
                  "lower": lower, "upper": upper}
        if barrier is None:
            if trend in {"Up", "Down"}:
                endpoint = close + (endpoint - close) * trend_confidence
            points.append({
                **common, "date": (origin + pd.Timedelta(hours=hours)).isoformat(),
                "price": endpoint, "phase": f"{trend} by {horizon}", "break_before": break_before,
            })
            previous_hours, previous_price = hours, endpoint
            continue

        event, event_confidence = barrier["label"], barrier["confidence"]
        tp_rate, sl_rate = _barrier_rates(barrier["threshold"])
        if trend in {"Up", "Down"} and trend_confidence < event_confidence:
            # Scale the directional move, while preserving its sign and the barrier price.
            endpoint = close + (endpoint - close) * (trend_confidence / event_confidence)

        if event == "Take profit":
            event_price = close * (1 + tp_rate)
            if event_price > upper + 1e-9:
                warnings.append(f"{horizon}: take-profit prediction exceeds the MFE bound.")
                continue
        elif event == "Stop loss":
            event_price = close * (1 - sl_rate)
            if event_price < lower - 1e-9:
                warnings.append(f"{horizon}: stop-loss prediction exceeds the MAE bound.")
                continue
        else:
            # A Hold scenario stays inside both barriers while still reflecting the trend class.
            hold_lower = max(lower, close * (1 - sl_rate * 0.9))
            hold_upper = min(upper, close * (1 + tp_rate * 0.9))
            endpoint = min(hold_upper, max(hold_lower, endpoint))
            event_price = previous_price

        segment_hours = hours - previous_hours
        event_hours = previous_hours + 0.4 * segment_hours
        common.update(event=event, event_confidence=event_confidence)
        points.append({
            **common, "date": (origin + pd.Timedelta(hours=event_hours)).isoformat(),
            "price": min(upper, max(lower, event_price)), "phase": event, "break_before": break_before,
        })
        points.append({
            **common, "date": (origin + pd.Timedelta(hours=hours)).isoformat(),
            "price": min(upper, max(lower, endpoint)), "phase": f"{trend} by {horizon}",
        })
        previous_hours, previous_price = hours, endpoint
    return points, warnings


def _actual(model, frame, index, origin, now, hourly_reference) -> str:
    spec = model.spec
    target, interval = spec["target"], spec["frequency"]
    horizon = pd.Timedelta(hours=spec["hours"])
    steps = int(horizon / STEP[interval])
    if origin + horizon > now:
        return "Pending"
    if not _complete_window(frame, index, steps, interval):
        return "Unavailable"
    if target in REGRESSION:
        value = realized(frame, np.array([index]), target, steps)[0]
        return _display_value(value, target) if math.isfinite(value) else "Unavailable"
    if target == "triple_barrier":
        return _tp_actual(frame, index, steps, spec.get("threshold", "")) or "Unavailable"
    return _trend_actual(model, frame, index, origin, steps, hourly_reference) or "Unavailable"


def forecast_grid(release: Release, coin: str, interval: str, origin: pd.Timestamp | None = None, *, now=None) -> dict:
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    selected = selected_models(release, coin, interval)
    if not selected:
        return {"cells": {}, "origin": origin, "count": 0}
    is_replay = origin is not None
    reference = None
    reconstructed = False
    outcome_error = False
    if is_replay:
        opened_at = origin - STEP[interval]
        if origin > now or opened_at < pd.to_datetime(release.manifest["train_start"], utc=True):
            raise ValueError("Choose a completed candle after the model training period.")
        try:
            frame = historical_frame(coin, interval)
        except FileNotFoundError:
            frame = None
        index = _position(frame, opened_at) if frame is not None else None
        if index is None:
            frame = live_frame(coin, interval, origin)
            index = _position(frame, opened_at)
            if index is None:
                raise ValueError("The selected completed candle could not be found in the downloaded history.")
            reconstructed = True
        if interval == "1d" and not reconstructed:
            try:
                reference = historical_frame(coin, "1h")
            except (OSError, ValueError):
                pass
    else:
        frame = live_frame(coin, interval, now)
        if frame.empty:
            raise ValueError("No completed candles are available.")
        index = len(frame) - 1
        origin = frame["open_time_utc"].iat[index] + STEP[interval]

    context = max(model.context for model in selected.values())
    inputs = frame.iloc[max(0, index + 1 - context):index + 1]
    position = np.array([len(inputs) - 1])
    close = float(frame["close"].iat[index])
    if is_replay:
        # Later candles are read separately for evaluation, after the model inputs are fixed. Local history may end
        # before the horizon (e.g. a daily replay near its last row), so missing candles come from Binance.
        horizon_end = origin + pd.Timedelta(hours=max(model.spec["hours"] for model in selected.values()))
        completed_end = min(horizon_end, now.floor("h" if interval == "1h" else "D"))
        if reconstructed:
            frame = frame.iloc[:index + 1]
        if completed_end > origin:
            frame, failed = _with_outcomes(frame, coin, interval, completed_end)
            outcome_error = outcome_error or failed
        if interval == "1d" and completed_end > origin:
            if reference is None or reference.empty:
                try:
                    reference = _outcome_candles(coin, "1h", origin - STEP["1h"], completed_end)
                    reference["segment_id"] = reference.open_time_utc.diff().ne(STEP["1h"]).cumsum()
                except (OSError, ValueError, RuntimeError):
                    outcome_error = True
            else:
                reference, failed = _with_outcomes(reference, coin, "1h", completed_end)
                outcome_error = outcome_error or failed
    cells = {}
    overlays = {}
    scenario_values = {}
    for (target, horizon), model in selected.items():
        if target == "log_return":
            continue
        cell = {"spec": model.spec, "probabilities": []}
        cells[target, horizon] = cell
        try:
            values = model.predict(inputs, position)[0]
            if not np.isfinite(values).all():
                raise ValueError("Model inputs are incomplete at this candle.")
            point = {"date": (origin + pd.Timedelta(hours=model.spec["hours"])).isoformat(), "horizon": horizon}
            if target in REGRESSION:
                value = float(values[0])
                cell["prediction"] = _display_value(value, target)
                if value > 0 or (target == "log_return" and value < 0):
                    cell["tone"] = "negative" if value < 0 or target == "mae" else "positive"
                price = _price_level(close, value, target)
                if price is not None:
                    overlays.setdefault(target, []).append({**point, "price": price, "change": cell["prediction"]})
                scenario_values.setdefault(horizon, {})[target] = {
                    "value": value, "hours": model.spec["hours"],
                }
            else:
                probabilities = [(CLASS_LABELS[column], float(value)) for column, value in zip(model.columns, values)]
                winner = int(np.argmax(values))
                column = model.columns[winner]
                cell["probabilities"] = [(label, f"{value:.1%}") for label, value in probabilities]
                cell["prediction"] = CLASS_LABELS[column]
                cell["tone"] = CLASS_TONES.get(column, "")
                overlays.setdefault(target, []).append({
                    **point, "label": cell["prediction"], "tone": cell["tone"],
                    "confidence": probabilities[winner][1], "probabilities": probabilities,
                })
                scenario_values.setdefault(horizon, {})[target] = {
                    "label": cell["prediction"], "hours": model.spec["hours"],
                    "confidence": probabilities[winner][1],
                    "threshold": model.spec.get("threshold", ""),
                }
        except (ValueError, OSError, RuntimeError, KeyError, ArithmeticError) as error:
            cell["error"] = str(error)
        if is_replay:
            cell["actual"] = _actual(model, frame, index, origin, now, reference)
    market = frame.iloc[max(0, index + 1 - PRICE_WINDOW[interval]):index + 1]
    price_chart = {
        "dates": (market["open_time_utc"] + STEP[interval]).dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(),
        **{field: market[field].tolist() for field in BAR_FIELDS},
        "currency": "USDT", "interval_ms": int(STEP[interval] / pd.Timedelta(milliseconds=1)), "adjusted": False,
    }
    scenario, warnings = _scenario_path(close, origin, interval, scenario_values)
    if scenario:
        overlays["scenario"] = scenario
    if overlays:
        price_chart["forecast"] = overlays
        if is_replay:
            last_target = max(pd.Timestamp(point["date"]) for points in overlays.values() for point in points)
            steps = (min(now, last_target) - origin) // STEP[interval]
            actual = [{"date": origin.isoformat(), "price": close}]
            for step in range(1, steps + 1):
                if not _complete_window(frame, index, step, interval):
                    break
                price = float(frame["close"].iat[index + step])
                if not math.isfinite(price) or price <= 0:
                    break
                actual.append({"date": (origin + step * STEP[interval]).isoformat(), "price": price})
            if len(actual) > 1:
                price_chart["actual"] = actual
    if warnings:
        price_chart["scenario_warnings"] = warnings
    return {"cells": cells, "origin": origin, "count": len(cells), "price_chart": price_chart,
            "reconstructed": reconstructed, "outcome_error": outcome_error}
