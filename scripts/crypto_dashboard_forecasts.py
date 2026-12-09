"""Best validation model per coin, target and horizon -> holdout forecasts for the crypto prediction page.

Writes dashboard_selection.csv and dashboard_forecasts.csv.gz into a notebook-02 simulation folder; scripts.export_crypto_bundle
then packages them with the PPO policies. Selection ranks every validation configuration in FYP_Final_Results.xlsx as notebook 01
does (RMSE reduction for regression, macro-F1 for classification) and takes the best one whose saved files exist. Inference reuses
notebook 02's own XGBoost and PatchTST code, so forecasts match the PPO inputs exactly. Chronos-2 and Kronos weights are not saved
locally; where one of them ranked first, the best XGBoost/PatchTST configuration is used and listed in dashboard_replaced.csv.

It also exports these models to live_models/ for the live prediction page (XGBoost files, PatchTST as NumPy arrays) and checks
that the dashboard runtime reproduces the notebook forecasts on the holdout.

Run with the research environment from the folder containing app.py:

    python -m scripts.crypto_dashboard_forecasts <folder with 01_ppo_trading.ipynb, 02_trading_simulation.ipynb, FYP_Best_Results.xlsx, FYP_Final_Results.xlsx> <simulation folder>
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

source, simulation = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
run = simulation.parent.parent
holdout = json.loads((simulation / "holdout_config.json").read_text(encoding="utf-8"))


def cells(name):
    return ["".join(c["source"]) for c in json.loads((source / name).read_text(encoding="utf-8"))["cells"]]


def run_cells(code_list, notebook):
    namespace = {"display": lambda *a, **k: None}
    for code in code_list:
        exec(compile(code, notebook, "exec"), namespace)
    return namespace


# Notebook 01: selection helpers (normalize_results, expected_artifacts, config_id).
c01 = cells("01_ppo_trading.ipynb")
setup01 = c01[1].replace("RESULTS_WORKBOOK = None", f"RESULTS_WORKBOOK = r'{source / 'FYP_Best_Results.xlsx'}'")
assert str(source) in setup01
nb01 = run_cells([setup01, c01[3]], "01_ppo_trading.ipynb")

# Every validation configuration, ranked as notebook 01 ranks them, then the best per coin, target and horizon.
sheets = pd.read_excel(source / "FYP_Final_Results.xlsx", sheet_name=None)
names = [f"{coin} {kind}" for coin in nb01["COINS"] for kind in ("Regression", "Classification")]
results = pd.concat([nb01["normalize_results"](sheets[n], n) for n in names], ignore_index=True)
targets = {t for ts in nb01["STRATEGIES"].values() for t in ts}
results = results.loc[results.target.isin(targets)].dropna(subset=["score"])
results = results.sort_values(["score", "samples", "Model", "Horizon", "Training Window", "Feature Set"], ascending=[False, False, True, True, True, True])
ROOT = nb01["ROOT"]


def artifacts(row):
    """Saved files of one configuration, or None. PatchTST TP/SL files of ETH/ADA can sit in either experiment folder."""
    if row.model not in ("XGBoost", "PatchTST"):
        return None  # Chronos-2 / Kronos weights are not saved locally.
    checkpoint, mapping, _, report = nb01["expected_artifacts"](row)
    options = [(checkpoint, report)]
    if row.model == "PatchTST" and row.target == "triple_barrier":
        folder = ROOT / "models" / f"{row.coin}USDT" / "patchtst" / "tp_sl_directional_1p"
        options.append((folder / "saved_models" / checkpoint.name, folder / "reports" / "experiment_manifest.json"))
    for checkpoint, report in options:
        if checkpoint.is_file() and report.is_file() and (mapping is None or mapping.is_file()):
            return checkpoint, mapping, report
    return None


rows, replaced = [], []
for (coin, target, horizon), pool in results.groupby(["coin", "target", "horizon"], sort=False):
    top = pool.iloc[0]
    for _, r in pool.iterrows():
        threshold = r.get("Label Threshold", "")
        row = pd.Series(dict(strategy="", coin=coin, target=target, group=r.group, key=f"{coin}_{target}_{horizon}", model=r.Model, horizon=horizon,
                             training_window=r["Training Window"], feature_set=r["Feature Set"],
                             threshold="" if pd.isna(threshold) else str(threshold).strip(), metric=r.metric, score=float(r.score), samples=int(r.samples)))
        found = artifacts(row)
        if found:
            break
    else:
        raise FileNotFoundError(f"No saved model for {coin} {target} {horizon}")
    checkpoint, mapping, report = found
    if r.name != top.name:
        replaced.append(dict(coin=coin, target=target, horizon=horizon, best_model=top.Model, best_window=top["Training Window"], best_features=top["Feature Set"], best_score=top.score,
                             used_model=row.model, used_window=row.training_window, used_features=row.feature_set, used_score=row.score))
    row["checkpoint_path"] = checkpoint.relative_to(ROOT).as_posix()
    row["class_mapping_path"] = mapping.relative_to(ROOT).as_posix() if mapping else ""
    row["experiment_manifest_path"] = report.relative_to(ROOT).as_posix()
    row["config_id"] = nb01["config_id"](row)
    rows.append(row)
selection = pd.DataFrame(rows)
print(f"{len(selection)} forecasters"); print(pd.DataFrame(replaced).to_string())

# Notebook 02: holdout data paths and read_forecast, pointed at the same training run and collection as the simulation.
c02 = cells("02_trading_simulation.ipynb")
setup02 = c02[1].replace("HOLDOUT_RUN_OVERRIDE = None", f"HOLDOUT_RUN_OVERRIDE = r'{holdout['collection']}'").replace("\nRUN_OVERRIDE = None", f"\nRUN_OVERRIDE = r'{run}'")
assert f"r'{run}'" in setup02
nb02 = run_cells([setup02, c02[3]], "02_trading_simulation.ipynb")
start, end = nb02["PERIODS"][holdout["period"]]
assert str(start) == holdout["start"] and str(end) == holdout["end_exclusive"]

forecasts = []
for i, row in selection.iterrows():
    row = row.copy()
    row["frozen_artifact_id"] = nb02["model_identity"](row)
    frame, columns, _ = nb02["read_forecast"](row, start - nb02["HOUR"], end)
    forecasts.append(frame.rename(columns=lambda c: c.removeprefix(f"{row.key}_")).assign(key=row.key))
    print(f"{i + 1:>2}/{len(selection)} {row.key:<32} {row.model:<9} {len(frame):>5} forecasts")

fields = ["coin", "target", "horizon", "key", "model", "feature_set", "training_window", "threshold", "metric", "score"]
selection[fields].to_csv(simulation / "dashboard_selection.csv", index=False)
pd.concat(forecasts, ignore_index=True).to_csv(simulation / "dashboard_forecasts.csv.gz", index=False)
pd.DataFrame(replaced).to_csv(simulation / "dashboard_replaced.csv", index=False)
print("Wrote", simulation / "dashboard_selection.csv")


# Live models: copy each XGBoost booster and convert each PatchTST checkpoint to NumPy arrays, then check that the
# dashboard's runtime (services.crypto.live_models) reproduces the notebook forecasts above on the same holdout inputs.
import shutil
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.crypto.live_models import LiveModel, save_patch

live = simulation / "live_models"
if live.exists():
    shutil.rmtree(live)
live.mkdir()
specs, worst = [], {}
for (_, row), predicted in zip(selection.iterrows(), forecasts):
    hourly = row.feature_set in ("F1", "F2")
    meta = json.loads((ROOT / row.experiment_manifest_path).read_text(encoding="utf-8-sig"))
    predictors = list((meta.get("predictors") or meta["feature_names"])[row.feature_set])
    spec = dict(key=row.key, coin=row.coin, target=row.target, horizon=row.horizon, hours=int(row.horizon[:-1]) * (24 if row.horizon.endswith("d") else 1),
                model=row.model, feature_set=row.feature_set, frequency="1h" if hourly else "1d", training_window=row.training_window, threshold=row.threshold,
                metric=row.metric, score=row.score, predictors=predictors)
    if row.model == "XGBoost":
        spec["file"] = f"{row.key}.json"
        shutil.copy2(ROOT / row.checkpoint_path, live / spec["file"])
        if row.class_mapping_path:
            spec["class_labels"] = json.loads((ROOT / row.class_mapping_path).read_text(encoding="utf-8-sig"))["labels_in_encoded_order"]
    else:
        state = torch.load(ROOT / row.checkpoint_path, map_location="cpu", weights_only=True)
        if "model_config" not in state:
            raise ValueError(f"{row.key}: masked log-return PatchTST checkpoints are not supported by the dashboard runtime.")
        if list(state["predictors"]) != predictors:
            raise ValueError(f"{row.key}: checkpoint and report predictor order differ.")
        config = dict(state["model_config"])
        spec.update(file=f"{row.key}.npz", context_length=int(config["context_length"]), clip=10.0,
                    normalization="zero_fill" if row.target == "log_return" else "center_fill")
        weights = {k: v.numpy() for k, v in state["model_state_dict"].items()}
        if row.target in ("log_return", "mfe", "mae"):
            norm, target = state["feature_normalizer"], state["target_normalizer"]
            save_patch(live / spec["file"], weights, config, norm["center"], norm["scale"], target["center"], target["scale"])
        else:
            spec["class_labels"] = [int(x) for x in state["classes"]]
            save_patch(live / spec["file"], weights, config, state["normalizer_center"], state["normalizer_scale"])
    specs.append(spec)

    # Parity on the holdout: same feature file as read_forecast (full set when a reduced file lacks predictors).
    feature = nb02["feature_path"](row, nb02["SOURCE_ROOT"], nb02["FEATURE_END"])
    if not set(predictors) <= set(pd.read_csv(feature, nrows=0).columns):
        feature = nb02["feature_path"](pd.Series({**row.to_dict(), "feature_set": {"F2": "F1", "F4": "F3"}[row.feature_set]}), nb02["SOURCE_ROOT"], nb02["FEATURE_END"])
    frame = pd.read_csv(feature, usecols=["open_time_utc", "segment_id", *predictors], low_memory=False)
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
    cadence = pd.Timedelta(hours=1) if hourly else pd.Timedelta(days=1)
    index = pd.Index(frame.open_time_utc + cadence)
    positions = index.get_indexer(predicted.available_at_utc)
    model = LiveModel(spec, live)
    ours = model.predict(frame, positions)
    theirs = predicted[list(model.columns)].to_numpy(dtype=float)
    worst[row.key] = float(np.nanmax(np.abs(ours - theirs)))
    if not np.isfinite(ours).all() or worst[row.key] > (1e-3 if row.model == "PatchTST" else 1e-6):
        raise ValueError(f"{row.key}: dashboard runtime differs from the notebook by {worst[row.key]:.2e}")
(live / "models.json").write_text(json.dumps(specs, indent=1), encoding="utf-8")
print(f"Live models: {len(specs)} exported; largest difference from the notebook forecasts {max(worst.values()):.2e} ({max(worst, key=worst.get)})")
