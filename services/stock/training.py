from pathlib import Path
import json
import hashlib
import uuid
import sqlite3

import numpy as np
import xgboost as xgb

import config
from database.connection import utc_now
from services.stock.panel import build_matrix
from services.stock.prediction import inspect_release


# Construct supervised samples only when the target is already observed.
def training_samples(panel: dict, window: int, horizon: int, selected_features: list[str], cutoff_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    matrices, targets, origins = [], [], []

    for origin_index in range(window - 1, cutoff_index - horizon + 1):
        try:
            matrix = build_matrix(panel, origin_index, window, selected_features)
        except ValueError:
            # Early warm-up rows may be unavailable; never impute future values.
            continue
        origin = panel["adjusted_close"][origin_index]
        target = panel["adjusted_close"][origin_index + horizon]
        matrices.append(matrix)
        targets.append((target / origin - 1) * 100)
        origins.extend([origin_index] * len(config.TICKERS))

    if not matrices:
        raise ValueError("No mature training samples available.")

    return np.concatenate(matrices), np.concatenate(targets), np.asarray(origins)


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
        settings = json.loads(Path(row["settings_path"]).read_text())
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

        parameters = dict(settings["params"])
        parameters.update({"device": "cpu", "tree_method": "hist"})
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
