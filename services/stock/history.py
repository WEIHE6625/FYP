import math

import numpy as np
import pandas as pd
import xgboost as xgb

import config
from services.stock.panel import build_rows, load_panel
from services.stock.prediction import inspect_release, load_settings, target_session


# Load the frozen model release for reproducible historical simulations.
def historical_model(horizon: int) -> tuple[xgb.Booster, dict, str]:

    if horizon not in config.HORIZONS:
        raise ValueError("Unsupported forecast horizon.")

    folder = config.STOCK_MODELS / "releases/original"
    manifest, entries = inspect_release(folder)
    entry = next(item for item in entries if item["horizon"] == horizon)
    settings = load_settings(folder / entry["settings"])
    model = xgb.Booster(params={"nthread": config.N_JOBS})
    model.load_model(str(folder / entry["artifact"]))

    return model, settings, manifest["training_cutoff"]


# Return eligible dates after the frozen model's training cutoff.
def eligible_dates(panel: dict, cutoff: str) -> pd.DatetimeIndex:

    dates = pd.DatetimeIndex(panel["dates"])
    first_index = int(panel["min_origin_idx"])

    return dates[first_index:][dates[first_index:] > pd.Timestamp(cutoff)]


# Forecast all stocks on selected historical origins using the saved feature order.
def forecast_origins(panel: dict, model: xgb.Booster, settings: dict, origins: np.ndarray) -> np.ndarray:

    stock_count = len(config.TICKERS)
    rows = (origins[:, None] * stock_count + np.arange(stock_count)[None, :]).reshape(-1)
    matrix = build_rows(panel, rows, settings["window"], settings["refit_selected_features"])
    predictions = model.predict(xgb.DMatrix(matrix)).reshape(len(origins), stock_count)

    if not np.isfinite(predictions).all():
        raise ValueError("Forecast contains nonfinite values.")

    return predictions


# Read adjusted OHLC and verify it matches the processed closing-price panel.
def aligned_bars(panel: dict, fields: list[str], tickers: list[str]) -> dict[str, np.ndarray]:

    bars = pd.read_csv(config.STOCK_RAW, parse_dates=["date"])
    dates = pd.DatetimeIndex(panel["dates"])
    bars = bars[bars["ticker"].isin(tickers)]
    result = {}

    for field in fields:
        values = bars.pivot(index="date", columns="ticker", values=field).reindex(index=dates, columns=tickers).to_numpy(dtype=float)

        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Missing or invalid adjusted market prices. Refresh market data and features together.")

        result[field] = values

    if "close" in result:
        for column, ticker in enumerate(tickers):
            if ticker in config.TICKERS and not np.allclose(result["close"][:, column], panel["adjusted_close"][:, config.TICKERS.index(ticker)], rtol=1e-6, atol=1e-6):
                raise ValueError("Market prices and feature panel do not match.")

    return result


# Build a selected forecast and recent historical comparisons, without changing the live ledger.
def historical_forecast(symbol: str, horizon: int, origin: str | None) -> dict:

    panel = load_panel()
    model, settings, cutoff = historical_model(horizon)
    dates = pd.DatetimeIndex(panel["dates"])
    eligible = eligible_dates(panel, cutoff)

    if eligible.empty:
        raise ValueError("No dates are available after the model training cutoff.")

    if not origin:
        default_index = max(dates.get_loc(eligible[0]), len(dates) - horizon - 1)
        origin = dates[default_index].strftime("%Y-%m-%d")

    origin_date = pd.Timestamp(origin)
    if origin_date not in eligible:
        raise ValueError("Choose a completed trading date after the training cutoff.")

    origin_index = int(dates.get_loc(origin_date))
    first_index = int(dates.get_loc(eligible[0]))
    # Show up to 12 recent origins ending at the requested date.
    origins = np.arange(max(first_index, origin_index - 11), origin_index + 1)
    predictions = forecast_origins(panel, model, settings, origins)
    stock_index = config.TICKERS.index(symbol)
    prices = panel["adjusted_close"][:, stock_index]
    history = []

    for row_index, index in enumerate(origins):
        target_index = index + horizon
        origin_at = dates[index].strftime("%Y-%m-%d")
        target_at = dates[target_index].strftime("%Y-%m-%d") if target_index < len(dates) else target_session(origin_at, horizon)
        predicted_return = float(predictions[row_index, stock_index])
        origin_price = float(prices[index])
        actual_return = float((prices[target_index] / prices[index] - 1) * 100) if target_index < len(dates) else None
        history.append({"origin_at": origin_at, "target_at": target_at, "origin_price": origin_price, "predicted_return_pct": predicted_return, "actual_return_pct": actual_return, "release_id": "original", "training_cutoff": cutoff})

    return {"latest": history[-1], "history": history[::-1], "minimum_date": eligible[0].strftime("%Y-%m-%d"), "maximum_date": eligible[-1].strftime("%Y-%m-%d"), "origin": origin}


# Build a display chart using observed OHLC and one direct endpoint forecast.
def price_chart(symbol: str, horizon: int, forecast: dict) -> dict:

    bars = pd.read_csv(config.STOCK_RAW, dtype={"date": str})
    bars = bars[bars["ticker"] == symbol].sort_values("date")
    origin = forecast["origin_at"]
    target = forecast["target_at"]
    previous = bars[bars["date"] <= origin].tail(min(126, max(30, horizon)))
    subsequent = bars[(bars["date"] > origin) & (bars["date"] <= target)]
    visible = pd.concat([previous, subsequent])

    if previous.empty or previous.iloc[-1]["date"] != origin:
        raise ValueError("Forecast origin price is missing from the market data.")

    origin_price = float(forecast["origin_price"])
    predicted_price = origin_price * (1 + float(forecast["predicted_return_pct"]) / 100)

    if not math.isclose(float(previous.iloc[-1]["close"]), origin_price, rel_tol=1e-6):
        raise ValueError("Stored forecast uses a different adjusted price basis; chart is unavailable for this forecast.")

    return {"dates": visible["date"].tolist(), "open": visible["open"].tolist(), "high": visible["high"].tolist(), "low": visible["low"].tolist(), "close": visible["close"].tolist(), "origin": origin, "target": target, "origin_price": origin_price, "predicted_price": predicted_price if predicted_price > 0 else None}


# Summarize only forecasts whose target sessions have been observed.
def forecast_metrics(history: list[dict]) -> dict | None:

    matured = [row for row in history if row["actual_return_pct"] is not None]

    if not matured:
        return None

    predicted = np.asarray([row["predicted_return_pct"] for row in matured])
    actual = np.asarray([row["actual_return_pct"] for row in matured])
    errors = predicted - actual

    return {"count": len(matured), "mae": float(np.mean(np.abs(errors))), "rmse": float(np.sqrt(np.mean(errors ** 2))), "da": float(np.mean(np.sign(predicted) == np.sign(actual)) * 100)}
