from pathlib import Path
import hashlib
import json
import sqlite3

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import xgboost as xgb

import config
from database.connection import utc_now
from services.stock.panel import build_matrix


# Resolve a US trading-session target without using future prices.
def target_session(origin: str, horizon: int) -> str:

    origin_date = pd.Timestamp(origin)

    calendar_start = origin_date - pd.Timedelta(days=7)
    calendar_end = origin_date + pd.DateOffset(years=2)

    calendar = xcals.get_calendar("XNYS", start=calendar_start, end=calendar_end)

    target = calendar.session_offset(origin_date, horizon)

    return target.strftime("%Y-%m-%d")


# Read either original exported settings or application-generated settings.
def load_settings(path: Path) -> dict:

    settings = json.loads(path.read_text())
    if "input_window_days" in settings:
        settings["window"] = settings["input_window_days"]
    if "parameters" in settings:
        settings["params"] = settings["parameters"]

    return settings


# Check a release's files and expected dimensions before activation.
def inspect_release(folder: Path) -> tuple[dict, list[dict]]:

    manifest = json.loads((folder / "manifest.json").read_text())

    if "ticker_order" in manifest:
        original = manifest
        entries = []
        for horizon, entry in original["models"].items():
            artifact, settings_path = entry["model"], entry["settings"]
            entries.append({"horizon": int(horizon), "artifact": artifact, "settings": settings_path, "artifact_sha256": original["hashes"][artifact], "settings_sha256": original["hashes"][settings_path]})

        # The export records an exclusive fitting cutoff, but no exact training timestamp.
        cutoff = (pd.Timestamp(original["training_cutoff_exclusive"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        manifest = {"release_id": folder.name, "tickers": original["ticker_order"], "return_unit": original["return_unit"], "training_cutoff": cutoff, "trained_at": utc_now(), "models": entries, "parity_verified": False}
        marker = folder / "parity_check.json"
        if marker.exists():
            evidence = json.loads(marker.read_text())
            manifest["parity_verified"] = evidence.get("manifest_sha256") == hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest() and evidence.get("passed") is True


    if manifest["tickers"] != config.TICKERS or manifest["return_unit"] != "percentage_points":
        raise ValueError("Release stock order or return unit is incompatible.")

    entries = manifest["models"]

    if sorted(entry["horizon"] for entry in entries) != config.HORIZONS:
        raise ValueError("Release must contain exactly six stock horizons.")

    for entry in entries:
        for key in ("artifact", "settings"):
            path = (folder / entry[key]).resolve()
            if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != entry[f"{key}_sha256"]:
                raise ValueError(f"Invalid artifact path or checksum: {entry[key]}")

        settings = load_settings(folder / entry["settings"])
        window, count, rounds = config.MODEL_CONFIGS[entry["horizon"]]
        names = settings["refit_selected_features"]
        if settings["window"] != window or len(names) != count or len(set(names)) != count or settings["selected_step"] != rounds:
            raise ValueError("Saved model configuration does not match the selected research configuration.")

        model = xgb.Booster()
        model.load_model(str(folder / entry["artifact"]))
        if model.num_features() != 5 * count + 20:
            raise ValueError("Model input dimension mismatch.")

    return manifest, entries


# Atomically register and activate all six verified model versions.
def activate_release(connection: sqlite3.Connection, folder: Path) -> None:

    manifest, entries = inspect_release(folder)
    if manifest.get("parity_verified") is not True:
        raise ValueError("Frozen prediction parity must be verified before activation.")

    if "ticker_order" in json.loads((folder / "manifest.json").read_text()):
        marker = json.loads((folder / "parity_check.json").read_text())
        if hashlib.sha256(config.STOCK_PANEL.read_bytes()).hexdigest() != marker.get("panel_sha256"):
            raise ValueError("Import the verified original release before refreshing historical data.")

    connection.execute("UPDATE model_versions SET status='retired' WHERE asset_type='stock' AND status='active'")

    for entry in entries:
        connection.execute("""
            INSERT INTO model_versions(asset_type,model_name,role,horizon,horizon_unit,release_id,artifact_path,settings_path,training_cutoff,trained_at,status,metrics_json)
            VALUES ('stock','XGBoost','forecaster',?,'trading_days',?,?,?,?,?,'active',?)
            ON CONFLICT(asset_type,release_id,role,horizon) DO UPDATE SET status='active'
        """, (entry["horizon"], manifest["release_id"], str((folder / entry["artifact"]).resolve()), str((folder / entry["settings"]).resolve()), manifest["training_cutoff"], manifest["trained_at"], json.dumps(entry.get("metrics", {}))))


# Predict all stocks and horizons from the last available panel date.
def predict_latest(connection: sqlite3.Connection, panel: dict) -> int:

    models = connection.execute("SELECT * FROM model_versions WHERE asset_type='stock' AND status='active' ORDER BY horizon").fetchall()
    if [row["horizon"] for row in models] != config.HORIZONS:
        raise RuntimeError("No complete active stock release. Import the verified stock models first.")

    date_index = len(panel["dates"]) - 1
    origin = str(panel["dates"][date_index])[:10]
    count = 0

    for row in models:
        if row["training_cutoff"][:10] > origin:
            raise ValueError("Model training cutoff is later than forecast origin.")
        settings = load_settings(Path(row["settings_path"]))
        matrix = build_matrix(panel, date_index, settings["window"], settings["refit_selected_features"])
        model = xgb.Booster()
        model.load_model(row["artifact_path"])
        predictions = model.predict(xgb.DMatrix(matrix))
        target = target_session(origin, row["horizon"])

        if predictions.shape != (20,) or not np.isfinite(predictions).all():
            raise ValueError("Unexpected prediction output.")

        for index, symbol in enumerate(config.TICKERS):
            cursor = connection.execute("""
                INSERT OR IGNORE INTO predictions(model_version_id,asset_type,symbol,origin_at,target_at,horizon,horizon_unit,predicted_return_pct,origin_price,quote_currency,created_at)
                VALUES (?,'stock',?,?,?,?,'trading_days',?,?,'USD',?)
            """, (row["model_version_id"], symbol, origin, target, row["horizon"], float(predictions[index]), float(panel["adjusted_close"][date_index, index]), utc_now()))
            count += cursor.rowcount

    return count


# Populate actual returns only for observed target sessions.
def mature_predictions(connection: sqlite3.Connection, panel: dict) -> int:

    date_indices = {str(date)[:10]: index for index, date in enumerate(panel["dates"])}
    rows = connection.execute("SELECT * FROM predictions WHERE asset_type='stock' AND actual_return_pct IS NULL").fetchall()
    count = 0

    for row in rows:
        if row["target_at"] not in date_indices or row["origin_at"] not in date_indices:
            continue
        stock_index = config.TICKERS.index(row["symbol"])
        origin = panel["adjusted_close"][date_indices[row["origin_at"]], stock_index]
        target = panel["adjusted_close"][date_indices[row["target_at"]], stock_index]
        actual_return = (target / origin - 1) * 100
        connection.execute("UPDATE predictions SET actual_return_pct=?,evaluated_at=? WHERE prediction_id=?", (float(actual_return), utc_now(), row["prediction_id"]))
        count += 1

    return count
