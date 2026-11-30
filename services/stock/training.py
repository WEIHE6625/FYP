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
from services.stock.prediction import inspect_release, load_settings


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

    if not config.MAX_VALIDATION_RMSE_RATIO:
        raise RuntimeError("Set an approved MAX_VALIDATION_RMSE_RATIO before candidate training.")

    threshold = float(config.MAX_VALIDATION_RMSE_RATIO)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Invalid validation RMSE ratio threshold.")
    active = connection.execute("SELECT * FROM model_versions WHERE asset_type='stock' AND status='active' ORDER BY horizon").fetchall()
    if [row["horizon"] for row in active] != config.HORIZONS:
        raise RuntimeError("Import the original complete release before retraining.")

    cutoff_index = len(panel["dates"]) - 1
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
        candidate_rmse = float(np.sqrt(np.mean((candidate.predict(validation) - targets[validation_mask]) ** 2)))
        incumbent_rmse = float(np.sqrt(np.mean((incumbent.predict(validation) - targets[validation_mask]) ** 2)))

        if not np.isfinite(candidate_rmse) or not np.isfinite(incumbent_rmse) or candidate_rmse > threshold * incumbent_rmse:
            raise RuntimeError(f"Candidate {horizon}d failed validation. Active bundle remains unchanged.")

        final_model = xgb.train(parameters, xgb.DMatrix(matrices, label=targets), num_boost_round=rounds)
        artifact = folder / f"return_{horizon}d/model.json"
        artifact.parent.mkdir()
        settings_path = artifact.parent / "settings.json"
        final_model.save_model(str(artifact))
        settings_path.write_text(json.dumps(settings, indent=2))
        manifest["models"].append({"horizon": horizon, "artifact": str(artifact.relative_to(folder)), "settings": str(settings_path.relative_to(folder)), "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "settings_sha256": hashlib.sha256(settings_path.read_bytes()).hexdigest(), "metrics": {"validation_rmse": candidate_rmse, "incumbent_rmse": incumbent_rmse}})

    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    inspect_release(folder)

    return folder
