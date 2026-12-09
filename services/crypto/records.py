import json
import math
from datetime import datetime, timedelta
from sqlite3 import Connection


# Chart completed candles only; the adapter is responsible for source validation.
def prices(connection: Connection, symbol: str, interval: str) -> dict | None:

    rows = connection.execute("SELECT * FROM crypto_bars WHERE symbol=? AND interval=? ORDER BY open_at DESC LIMIT 2000", (symbol, interval)).fetchall()[::-1]
    if not rows:
        return None

    close = [row["close"] for row in rows]
    return {
        "dates": [row["close_at"] for row in rows],
        **{key: [row[key] for row in rows] for key in ("open", "high", "low")},
        "close": close,
        "currency": "USDT",
        "interval_ms": 3600000 if interval == "1h" else 86400000,
        "latest_close": close[-1],
        "change_pct": (close[-1] / close[-2] - 1) * 100 if len(close) > 1 else None,
        "last_close_at": rows[-1]["close_at"],
        "adjusted": False,
    }


# Read only published model metadata and saved predictions, not invented options.
def model_options(connection: Connection, symbol: str, target: str) -> list[dict]:

    return [dict(row) for row in connection.execute("SELECT * FROM crypto_models WHERE symbol=? AND target=? AND status='active' ORDER BY CASE horizon_unit WHEN 'hour' THEN 0 ELSE 1 END,horizon", (symbol, target))]


# Display saved results without invoking inference or mutating paper accounts.
def forecasts(connection: Connection, model_id: str, mode: str, origin: str = "") -> list[dict]:

    query = "SELECT * FROM crypto_forecasts WHERE model_id=?"
    parameters = [model_id]
    if mode == "historical" and origin:
        query += " AND origin_at<=?"
        parameters.append(origin)

    rows = connection.execute(query + " ORDER BY origin_at DESC LIMIT 200", parameters).fetchall()
    return [dict(row) for row in rows]


# Interpret only the agreed display payload; preserve the original saved prediction.
def forecast_view(connection: Connection, model: dict, row: dict) -> dict:

    payload = json.loads(row["prediction_json"])
    result = {"chart": None, "probabilities": [], "description": None}
    if not isinstance(payload, dict):
        return result

    if model["target"] in ("triple_barrier", "trend_direction"):
        labels = ("take_profit", "hold", "stop_loss") if model["target"] == "triple_barrier" else ("up", "sideways", "down")
        probabilities = payload.get("probabilities", {})
        if isinstance(probabilities, dict) and set(probabilities) == set(labels) and all(type(probabilities[key]) in (int, float) and math.isfinite(probabilities[key]) and 0 <= probabilities[key] <= 1 for key in labels) and math.isclose(sum(probabilities.values()), 1, abs_tol=1e-5):
            result["probabilities"] = [{"label": key.replace("_", " ").title(), "pct": probabilities[key] * 100} for key in labels]
        return result

    value = payload.get("value")
    if type(value) not in (int, float) or not math.isfinite(value):
        return result

    if model["target"] == "log_return" and payload.get("unit") == "log_return":
        try:
            predicted = row["origin_price"] * math.exp(value)
        except OverflowError:
            return result
        result["description"] = "Implied endpoint from the saved natural-log return, not a daily price path."
    elif model["target"] in ("mfe", "mae") and payload.get("unit") == "percent" and value >= 0:
        predicted = row["origin_price"] * (1 + value / 100 * (1 if model["target"] == "mfe" else -1))
        result["description"] = "Estimated excursion level over the forecast window, not an endpoint or confidence interval."
    else:
        return result

    if not math.isfinite(predicted) or predicted <= 0:
        return result

    # Include observed bars before the origin and through the target, never beyond it.
    origin = datetime.fromisoformat(row["origin_at"])
    interval = 3600000 if model["input_interval"] == "1h" else 86400000
    start = (origin - timedelta(milliseconds=interval * 180)).isoformat(timespec="seconds")
    bars = connection.execute("SELECT * FROM crypto_bars WHERE symbol=? AND interval=? AND close_at>=? AND close_at<=? ORDER BY close_at", (model["symbol"], model["input_interval"], start, row["target_at"])).fetchall()
    if not bars:
        return result

    result["chart"] = {"dates": [bar["close_at"] for bar in bars], **{key: [bar[key] for bar in bars] for key in ("open", "high", "low", "close")}, "currency": "USDT", "interval_ms": interval, "adjusted": False, "origin": row["origin_at"], "target": row["target_at"], "origin_price": row["origin_price"], "predicted_price": predicted, "excursion": model["target"] in ("mfe", "mae")}
    return result


# The strategy/seed selection is explicit; do not silently select a winning run.
def run_records(connection: Connection, kind: str, run_id: str) -> dict:

    runs = [dict(row) for row in connection.execute("SELECT * FROM crypto_runs WHERE run_kind=? ORDER BY strategy,seed,created_at", (kind,))]
    selected = next((row for row in runs if row["run_id"] == run_id), None)
    if selected is None:
        return {"runs": runs, "run": None, "valuations": [], "decisions": [], "fills": [], "metrics": {}}

    valuations = [dict(row) for row in connection.execute("SELECT * FROM crypto_valuations WHERE run_id=? ORDER BY valued_at", (run_id,))]
    decisions = [dict(row) for row in connection.execute("SELECT * FROM crypto_decisions WHERE run_id=? ORDER BY signal_at DESC LIMIT 100", (run_id,))]
    fills = [dict(row) for row in connection.execute("SELECT * FROM crypto_fills WHERE run_id=? ORDER BY filled_at DESC LIMIT 100", (run_id,))]
    return {"runs": runs, "run": selected, "valuations": valuations, "decisions": decisions, "fills": fills, "metrics": json.loads(selected["metrics_json"])}
