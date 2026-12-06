from pathlib import Path
import json
import hashlib
import uuid
import sqlite3

import numpy as np
import xgboost as xgb

import config
from database.connection import utc_now
from services.stock.panel import build_rows
from services.stock.prediction import inspect_release, load_settings, predict_latest


# Construct supervised samples only when the target is already observed.
def training_samples(panel: dict, window: int, horizon: int, selected_features: list[str], cutoff_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    first_origin = max(int(panel["min_origin_idx"]), window - 1)
    date_indices = np.arange(first_origin, cutoff_index - horizon + 1)

    if not len(date_indices):
        raise ValueError("No mature training samples available.")

    stock_count = len(config.TICKERS)
    rows = (date_indices[:, None] * stock_count + np.arange(stock_count)[None, :]).reshape(-1)
    matrices = build_rows(panel, rows, window, selected_features)
    prices = panel["adjusted_close"]
    targets = (100.0 * (prices[date_indices + horizon] / prices[date_indices] - 1.0)).astype(np.float32).reshape(-1)

    return matrices, targets, np.repeat(date_indices, stock_count)


# Fit six candidates and compare with the incumbent on a chronological holdout.
def train_candidate(connection: sqlite3.Connection, panel: dict) -> Path:

    # Default to no deterioration in RMSE at any horizon; approval remains manual.
    threshold = float(config.MAX_VALIDATION_RMSE_RATIO or "1.0")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid validation RMSE ratio threshold.")
    active = connection.execute("SELECT * FROM model_versions WHERE asset_type='stock' AND status='active' ORDER BY horizon").fetchall()
    if [row["horizon"] for row in active] != config.HORIZONS:
        raise RuntimeError("Import the original complete release before retraining.")

    cutoff_index = len(panel["dates"]) - 1
    for row in active:
        holdout_start = cutoff_index - row["horizon"] - 20
        if holdout_start < 0 or row["training_cutoff"][:10] >= str(panel["dates"][holdout_start])[:10]:
            raise RuntimeError(f"Not enough independently matured observations for {row['horizon']}d. Keep the active release; try again when more labels mature.")
    cutoff = str(panel["dates"][-1])[:10]
    release_id = f"{cutoff}-{uuid.uuid4().hex[:10]}"
    folder = config.STOCK_MODELS / "releases" / release_id
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {"release_id": release_id, "tickers": config.TICKERS, "return_unit": "percentage_points", "training_cutoff": cutoff, "trained_at": utc_now(), "parity_verified": False, "models": []}

    for row in active:
        horizon = row["horizon"]
        settings = load_settings(Path(row["settings_path"]))
        window, _, rounds = config.MODEL_CONFIGS[horizon]
        matrices, targets, origins = training_samples(panel, window, horizon, settings["refit_selected_features"], cutoff_index)

        # Hold out the final 21 mature forecast origins; purge overlapping labels.
        holdout_start = cutoff_index - horizon - 20
        fit_mask = origins + horizon < holdout_start
        validation_mask = origins >= holdout_start
        if not fit_mask.any() or not validation_mask.any():
            raise ValueError("Insufficient history for chronological validation.")
        if row["training_cutoff"][:10] >= str(panel["dates"][holdout_start])[:10]:
            raise RuntimeError(f"Incumbent {horizon}d model overlaps holdout; independent candidate validation is unavailable.")

        parameters = {key: settings["params"][key] for key in ("max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "gamma")}
        parameters.update({"device": "cpu", "tree_method": "hist", "objective": "reg:squarederror", "seed": config.SEED, "nthread": config.N_JOBS, "eval_metric": "rmse"})
        candidate = xgb.train(parameters, xgb.DMatrix(matrices[fit_mask], label=targets[fit_mask]), num_boost_round=rounds)
        incumbent = xgb.Booster()
        incumbent.load_model(row["artifact_path"])
        validation = xgb.DMatrix(matrices[validation_mask])
        actual = targets[validation_mask]
        candidate_predictions = candidate.predict(validation)
        incumbent_predictions = incumbent.predict(validation)
        candidate_metrics = evaluation_metrics(actual, candidate_predictions)
        incumbent_metrics = evaluation_metrics(actual, incumbent_predictions)
        candidate_rmse = candidate_metrics["rmse"]
        incumbent_rmse = incumbent_metrics["rmse"]
        passed = candidate_rmse <= threshold * incumbent_rmse

        final_model = xgb.train(parameters, xgb.DMatrix(matrices, label=targets), num_boost_round=rounds)
        artifact = folder / f"return_{horizon}d/model.json"
        artifact.parent.mkdir()
        settings_path = artifact.parent / "settings.json"
        final_model.save_model(str(artifact))
        settings_path.write_text(json.dumps(settings, indent=2))
        manifest["models"].append({"horizon": horizon, "artifact": str(artifact.relative_to(folder)), "settings": str(settings_path.relative_to(folder)), "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "settings_sha256": hashlib.sha256(settings_path.read_bytes()).hexdigest(), "metrics": {"validation_rmse": candidate_rmse, "incumbent_rmse": incumbent_rmse,
            "candidate_mae": candidate_metrics["mae"], "active_mae": incumbent_metrics["mae"],
            "candidate_da": candidate_metrics["da"], "active_da": incumbent_metrics["da"],
            "holdout_start": str(panel["dates"][holdout_start])[:10],
            "holdout_end": str(panel["dates"][cutoff_index - horizon])[:10],
            "sample_count": int(len(actual)), "passed": bool(passed), "threshold": threshold,
            "incumbent_release": row["release_id"]}})

    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    verified, entries = inspect_release(folder)
    for entry in entries:
        connection.execute("""
            INSERT INTO model_versions(asset_type,model_name,role,horizon,horizon_unit,release_id,artifact_path,settings_path,training_cutoff,trained_at,status,metrics_json)
            VALUES ('stock','XGBoost','forecaster',?,'trading_days',?,?,?,?,?,'candidate',?)
        """, (entry["horizon"], release_id, str((folder / entry["artifact"]).resolve()),
              str((folder / entry["settings"]).resolve()), cutoff, verified["trained_at"], json.dumps(entry["metrics"])))

    return folder


# Evaluate both development fits on exactly the same mature holdout.
def evaluation_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite validation targets or predictions.")

    error = predicted - actual
    nonzero = actual != 0
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error))),
            "da": float(np.mean(np.sign(actual[nonzero]) == np.sign(predicted[nonzero])) * 100) if nonzero.any() else None}


# Approve a complete candidate only if the reviewed incumbent is still active.
def review_candidate(connection: sqlite3.Connection, release_id: str, approve: bool, panel: dict | None = None) -> None:

    rows = connection.execute("""
        SELECT * FROM model_versions WHERE asset_type='stock' AND release_id=? AND status='candidate' ORDER BY horizon
    """, (release_id,)).fetchall()
    if [row["horizon"] for row in rows] != config.HORIZONS:
        raise ValueError("No complete pending candidate with that release ID.")

    if not approve:
        connection.execute("UPDATE model_versions SET status='failed',message='Rejected during review' WHERE asset_type='stock' AND release_id=? AND status='candidate'", (release_id,))
        return

    folder = Path(rows[0]["artifact_path"]).parent.parent
    manifest, entries = inspect_release(folder)
    active = connection.execute("SELECT DISTINCT release_id FROM model_versions WHERE asset_type='stock' AND status='active'").fetchall()
    if len(active) != 1 or manifest["release_id"] != release_id:
        raise ValueError("Candidate release or incumbent is inconsistent.")

    threshold = float(config.MAX_VALIDATION_RMSE_RATIO or "1.0")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid validation RMSE ratio threshold.")

    for row, entry in zip(rows, sorted(entries, key=lambda item: item["horizon"])):
        metrics = json.loads(row["metrics_json"])
        if metrics != entry["metrics"] or metrics["incumbent_release"] != active[0][0] or not metrics["passed"] or metrics["validation_rmse"] > threshold * metrics["incumbent_rmse"]:
            raise ValueError("Candidate did not pass the configured gate against the current active release.")
        if Path(row["artifact_path"]).resolve() != (folder / entry["artifact"]).resolve() or Path(row["settings_path"]).resolve() != (folder / entry["settings"]).resolve():
            raise ValueError("Candidate artifact registration is inconsistent.")

    if panel is None:
        raise ValueError("A current feature panel is required for approval.")

    connection.execute("UPDATE model_versions SET status='retired' WHERE asset_type='stock' AND status='active'")
    connection.execute("UPDATE model_versions SET status='active' WHERE asset_type='stock' AND release_id=? AND status='candidate'", (release_id,))
    predict_latest(connection, panel)

