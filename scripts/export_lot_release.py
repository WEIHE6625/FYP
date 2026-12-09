"""Package per-lot PPO agents of notebook 01_7b (loss-weight experiment) into a dashboard release.

Run with the research environment (stable-baselines3, joblib, torch) from the folder containing app.py:

    python -m scripts.export_lot_release --loss-weight 1.5 --strategies B2 M3 M4 M6

Inputs (defaults are the local copies used for the report):
  rf-learning/results/ppo_loss_weights                    trained policies, scalers, run_config.json and evaluation/
  rf-learning/_work/kaggle_upload/fyp-ppo-lots-inputs     market data, feature files, Kronos weights (Kaggle dataset)
  rf-learning/_work/kaggle_lots/local_forecasts           holdout forecasts written by notebook 01_7a

The release holds the holdout frame the policies were evaluated on, so the backtest page needs only NumPy and pandas.
For paper trading it also holds the selected XGBoost/PatchTST forecasters of the strategies (inputs/) and, for Kronos
strategies, the fine-tuned Kronos models (kronos/). Every policy is checked against PPO.predict, every forecaster
against the 01_7a forecasts, and the full holdout replay against the notebook's final equity.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import shutil
import tempfile

import numpy as np
import pandas as pd

import config
from services.crypto.bundle import BUNDLE_FORMAT, sha256_file
from services.crypto.environment import COINS, HOUR
from services.crypto.live_models import LiveModel, save_patch
from services.crypto.policy import NumpyPolicy
from scripts.export_crypto_bundle import export_policy

OHLCV = ("open", "high", "low", "close", "volume")
ROOT = config.ROOT
LABELS = {"B1": "Buy and hold", "B2": "PPO lots, market only", "M1": "PPO lots + log return", "M2": "PPO lots + MFE/MAE",
          "M3": "PPO lots + TP/Hold/SL", "M4": "PPO lots + trend direction", "M5": "PPO lots + M2, M3 and M4",
          "M6": "PPO lots + Kronos", "M7": "PPO lots + TP/Hold/SL, four horizons"}
KRONOS = {"1h": {"lookback": 168, "steps": 12, "horizons": {"1h": 1, "6h": 6, "12h": 12}},
          "1d": {"lookback": 90, "steps": 30, "horizons": {"1d": 1, "7d": 7, "30d": 30}}}


def read_market(dataset: Path, manifest: dict, coin: str) -> pd.DataFrame:

    path = dataset / manifest["paths"]["eval_processed"] / f"{coin}USDT_1h_{manifest['start_dates'][coin]}_{manifest['eval_feature_end']}_clean.csv"
    frame = pd.read_csv(path, usecols=["open_time_utc", *OHLCV])
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)

    return frame.sort_values("open_time_utc").rename(columns={k: f"{coin}_{k}" for k in OHLCV})


# The evaluation frame of notebook 01_7b: hourly market rows, log market inputs and every strategy's forecasts,
# each visible from its availability time for one cadence; only hours where every strategy has all inputs are kept.
def evaluation_frame(dataset: Path, forecasts: Path, run: dict) -> tuple[pd.DataFrame, dict]:

    manifest = json.loads((dataset / "kaggle_manifest.json").read_text(encoding="utf-8"))
    market = read_market(dataset, manifest, COINS[0])
    for coin in COINS[1:]:
        market = market.merge(read_market(dataset, manifest, coin), on="open_time_utc", validate="one_to_one")
    start, end = pd.Timestamp(run["eval_start"]) - HOUR, pd.Timestamp(run["eval_end_exclusive"])
    market = market.loc[market.open_time_utc.ge(start) & market.open_time_utc.lt(end)].sort_values("open_time_utc").reset_index(drop=True)
    market["decision_time_utc"] = market.open_time_utc + HOUR
    for coin in COINS:
        for field in OHLCV:
            values = market[f"{coin}_{field}"]
            market[f"obs_{coin}_{field}"] = np.log1p(values) if field == "volume" else np.log(values)
    meta = {}
    for key in sorted({k for keys in run["strategy_inputs"].values() for k in keys}):
        info = json.loads((forecasts / "eval" / f"{key}.json").read_text(encoding="utf-8"))
        forecast = pd.read_csv(forecasts / "eval" / f"{key}.csv")
        forecast["available_at_utc"] = pd.to_datetime(forecast.available_at_utc, utc=True)
        if list(forecast.columns) != ["available_at_utc", *info["columns"]]:
            raise ValueError(f"{key}: forecast columns differ from its metadata.")
        cadence = pd.Timedelta(hours=info["cadence_hours"])
        market = pd.merge_asof(market.sort_values("decision_time_utc"), forecast, left_on="decision_time_utc", right_on="available_at_utc",
                               direction="backward", tolerance=cadence - pd.Timedelta(nanoseconds=1)).drop(columns="available_at_utc")
        meta[key] = {**info, "frame": forecast}
    required = list(dict.fromkeys(c for cols in run["columns"].values() for c in cols))
    frame = market.dropna(subset=required).sort_values("open_time_utc").reset_index(drop=True)
    if len(frame) != run["evaluation_rows"]:
        raise ValueError(f"Rebuilt holdout has {len(frame)} rows; notebook 01_7b used {run['evaluation_rows']}.")

    return frame, meta


# One selected XGBoost/PatchTST forecaster as a dashboard model, checked against the 01_7a holdout forecasts.
def export_forecaster(row, folder: Path, dataset: Path, manifest: dict, forecast: pd.DataFrame) -> tuple[dict, float]:

    import torch

    hourly = row.feature_set in ("F1", "F2")
    report = json.loads((ROOT / row.experiment_manifest_path).read_text(encoding="utf-8-sig"))
    predictors = list((report.get("predictors") or report["feature_names"])[row.feature_set])
    spec = dict(key=row.key, coin=row.coin, target=row.target, horizon=row.horizon, group=row.group,
                hours=int(row.horizon[:-1]) * (24 if row.horizon.endswith("d") else 1), model=row.model, feature_set=row.feature_set,
                frequency="1h" if hourly else "1d", training_window=row.training_window, threshold=row.threshold, metric=row.metric,
                score=float(row.score), predictors=predictors)
    if row.model == "XGBoost":
        spec["file"] = f"{row.key}.json"
        shutil.copy2(ROOT / row.checkpoint_path, folder / spec["file"])
        if row.class_mapping_path:
            spec["class_labels"] = json.loads((ROOT / row.class_mapping_path).read_text(encoding="utf-8-sig"))["labels_in_encoded_order"]
    else:
        state = torch.load(ROOT / row.checkpoint_path, map_location="cpu", weights_only=True)
        if "model_config" not in state or list(state["predictors"]) != predictors:
            raise ValueError(f"{row.key}: unsupported PatchTST checkpoint.")
        cfg = dict(state["model_config"])
        spec.update(file=f"{row.key}.npz", context_length=int(cfg["context_length"]), clip=10.0,
                    normalization="zero_fill" if row.target == "log_return" else "center_fill")
        weights = {k: v.numpy() for k, v in state["model_state_dict"].items()}
        if row.target in ("log_return", "mfe", "mae"):
            norm, target = state["feature_normalizer"], state["target_normalizer"]
            save_patch(folder / spec["file"], weights, cfg, norm["center"], norm["scale"], target["center"], target["scale"])
        else:
            spec["class_labels"] = [int(x) for x in state["classes"]]
            save_patch(folder / spec["file"], weights, cfg, state["normalizer_center"], state["normalizer_scale"])

    features = dataset / manifest["paths"]["eval_processed"] / "features"
    frequency = "1h" if hourly else "1d"
    path = features / row.feature_set / f"{row.coin}USDT_{frequency}_{manifest['start_dates'][row.coin]}_{manifest['eval_feature_end']}_{row.feature_set}.csv"
    if not set(predictors) <= set(pd.read_csv(path, nrows=0).columns):
        full = {"F2": "F1", "F4": "F3"}[row.feature_set]
        path = features / full / path.name.replace(f"_{row.feature_set}.csv", f"_{full}.csv")
    frame = pd.read_csv(path, usecols=["open_time_utc", "segment_id", *predictors], low_memory=False)
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
    cadence = HOUR if hourly else pd.Timedelta(days=1)
    positions = pd.Index(frame.open_time_utc + cadence).get_indexer(forecast.available_at_utc)
    if (positions < 0).any():
        raise ValueError(f"{row.key}: feature rows missing for some holdout forecasts.")
    model = LiveModel(spec, folder)
    ours = model.predict(frame, positions)
    theirs = forecast[[f"{row.key}_{c}" for c in model.columns]].to_numpy(dtype=float)
    worst = float(np.nanmax(np.abs(ours - theirs)))
    if not np.isfinite(ours).all() or worst > (1e-3 if row.model == "PatchTST" else 1e-6):
        raise ValueError(f"{row.key}: dashboard runtime differs from notebook 01_7a by {worst:.2e}.")

    return spec, worst


def main() -> None:

    parser = argparse.ArgumentParser(description="Export per-lot PPO agents (notebook 01_7b) as a dashboard release.")
    parser.add_argument("--results", type=Path, default=ROOT / "rf-learning/results/ppo_loss_weights")
    parser.add_argument("--dataset", type=Path, default=ROOT / "rf-learning/_work/kaggle_upload/fyp-ppo-lots-inputs")
    parser.add_argument("--forecasts", type=Path, default=ROOT / "rf-learning/_work/kaggle_lots/local_forecasts")
    parser.add_argument("--selection", type=Path, help="forecast_selection.csv of the reference run (default: from run_config.json)")
    parser.add_argument("--display", type=Path, help="Folder with live/ and dashboard_selection.csv for the prediction page (default: newest release that has them)")
    parser.add_argument("--loss-weight", type=float, default=1.5)
    parser.add_argument("--strategies", nargs="+", default=["B2", "M3", "M4", "M6"])
    parser.add_argument("--release-id")
    parser.add_argument("--force", action="store_true", help="Replace an existing release with the same id")
    args = parser.parse_args()

    results = args.results.resolve()
    run = json.loads((results / "run_config.json").read_text(encoding="utf-8"))
    if run.get("smoke_test"):
        raise ValueError("This is a smoke-test run.")
    if run["exit_rules"].get("sl_rate") is not None:
        raise ValueError("The dashboard replays per-lot agents without a stop-loss only.")
    if tuple(run["coins"]) != COINS:
        raise ValueError("Unexpected coin order.")
    weight = args.loss_weight
    if weight not in run["loss_weights"]:
        raise ValueError(f"Loss weight {weight} was not trained; choose from {run['loss_weights']}.")
    strategies = list(args.strategies)
    unknown = set(strategies) - set(run["strategies"])
    if unknown:
        raise ValueError(f"Unknown strategies: {sorted(unknown)}")
    seeds = run["seeds"]
    weight_dir = results / f"loss_{weight:g}"
    dataset, forecasts = args.dataset.resolve(), args.forecasts.resolve()
    manifest_in = json.loads((dataset / "kaggle_manifest.json").read_text(encoding="utf-8"))

    frame, forecast_meta = evaluation_frame(dataset, forecasts, run)
    columns = {s: run["columns"][s] for s in strategies}
    keep = ["open_time_utc", *[f"{c}_{k}" for c in COINS for k in OHLCV], *dict.fromkeys(c for s in strategies for c in columns[s])]
    inputs = sorted({k for s in strategies for k in run["strategy_inputs"][s]})
    classic = [k for k in inputs if "_kronos_" not in k]
    kronos = [k for k in inputs if "_kronos_" in k]

    evaluation = pd.read_csv(results / "evaluation" / "metrics_by_seed.csv")
    reference = evaluation.loc[(evaluation.strategy.eq("B1") | (evaluation.loss_weight.eq(weight) & evaluation.strategy.isin(strategies)))]
    reference = reference[["strategy", "seed", "final_usdt", "net_return_pct", "max_drawdown_pct"]]
    if len(reference) != 1 + len(strategies) * len(seeds):
        raise ValueError("Notebook 01_7b metrics are incomplete for the chosen strategies.")

    selection_path = args.selection or ROOT / "rf-learning/results/multi_asset_ppo_frozen_2024_2026/training_runs" / run["reference_run"] / "forecast_selection.csv"
    selection = pd.read_csv(selection_path, keep_default_na=False)
    selection = selection.loc[selection.key.isin(classic)].drop_duplicates("key").reset_index(drop=True)
    if sorted(selection.key) != classic:
        raise ValueError(f"The reference selection lacks {sorted(set(classic) - set(selection.key))}.")

    display = args.display
    if display is None:
        candidates = sorted((p for p in config.CRYPTO_RELEASES.glob("*/live/models.json")), key=lambda p: p.stat().st_mtime, reverse=True)
        display = candidates[0].parent.parent if candidates else None

    release_id = args.release_id or f"lots_loss{weight:g}_{'_'.join(strategies)}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    target = config.CRYPTO_RELEASES / release_id
    if target.exists() and not args.force:
        raise FileExistsError(f"{target} exists. Use --force to replace it.")
    config.CRYPTO_RELEASES.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{release_id}.", dir=config.CRYPTO_RELEASES))
    try:
        for name in ("policies", "scalers", "inputs"):
            (staging / name).mkdir()
        frame[keep].to_csv(staging / "frame.csv.gz", index=False)
        frame[["open_time_utc", *[f"{c}_{k}" for c in COINS for k in OHLCV]]].to_csv(staging / "market.csv.gz", index=False)
        long = []
        for key in inputs:
            part = forecast_meta[key]["frame"]
            long.append(part.rename(columns=lambda c: c.removeprefix(f"{key}_")).assign(key=key))
        pd.concat(long, ignore_index=True).to_csv(staging / "forecasts.csv.gz", index=False)
        reference.to_csv(staging / "reference_metrics.csv", index=False)

        # Selected forecasters that feed the policies (paper trading), keyed like the policy columns.
        specs, worst_forecast = [], 0.0
        for row in selection.itertuples():
            spec, worst = export_forecaster(row, staging / "inputs", dataset, manifest_in, forecast_meta[row.key]["frame"])
            specs.append(spec)
            worst_forecast = max(worst_forecast, worst)
            print(f"  forecaster {row.key:<28} {row.model:<9} largest difference from 01_7a {worst:.1e}")
        (staging / "inputs" / "models.json").write_text(json.dumps(specs, indent=1), encoding="utf-8")
        selection_out = selection[["strategy", "coin", "target", "group", "key", "model", "horizon", "training_window", "feature_set", "threshold", "metric", "score", "samples"]]
        selection_out.to_csv(staging / "forecast_selection.csv", index=False)

        # Fine-tuned Kronos models, tokenizer and model code for strategies that read Kronos paths.
        kronos_specs = {}
        if kronos:
            kronos_dir = staging / "kronos"
            shutil.copytree(dataset / manifest_in["paths"]["kronos_vendor"], kronos_dir / "vendor", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(dataset / manifest_in["paths"]["kronos_tokenizer"], kronos_dir / "tokenizer")
            for key in kronos:
                spec = manifest_in["kronos"][key]
                shutil.copytree(dataset / spec["checkpoint"], kronos_dir / key, ignore=shutil.ignore_patterns("README.md"))
                info = forecast_meta[key]
                kronos_specs[key] = {"coin": spec["coin"], "frequency": spec["freq"], "path": f"kronos/{key}", **KRONOS[spec["freq"]],
                                     "columns": info["columns"], "sampling": info.get("sampling", "T=1.0, top_p=0.9, top_k=0, one path"),
                                     "train_end": spec["train_end"]}

        # Prediction page models (best validation model per coin, target and horizon), carried over unchanged.
        if display is not None and (display / "live" / "models.json").is_file():
            shutil.copytree(display / "live", staging / "live")
            shutil.copy2(display / "dashboard_selection.csv", staging / "dashboard_selection.csv")
        else:
            print("No prediction-page models found: the prediction page will be empty for this release.")

        rng = np.random.default_rng(0)
        worst_policy = 0.0
        slots = len(COINS) * run["slots_per_coin"]
        for strategy in strategies:
            import joblib

            bundle = joblib.load(results / f"{strategy}_scaler.joblib")
            scaler = bundle["scaler"]
            if bundle["columns"] != columns[strategy] or list(scaler.feature_names_in_) != columns[strategy]:
                raise ValueError(f"Scaler column order differs for {strategy}.")
            (staging / "scalers" / f"{strategy}.json").write_text(json.dumps({"columns": columns[strategy], "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}), encoding="utf-8")
            scaled = ((frame[columns[strategy]].to_numpy(dtype=np.float64) - scaler.mean_) / scaler.scale_).astype(np.float32)
            for seed in seeds:
                actor, model = export_policy(weight_dir / f"{strategy}_seed{seed}.zip")
                low, high = float(model.action_space.low.min()), float(model.action_space.high.max())
                actor = NumpyPolicy(actor.layers, actor.action, low, high)
                if actor.observation_size != len(columns[strategy]) + 5 + 6 * slots or actor.action_size != len(COINS) + slots:
                    raise ValueError(f"{strategy} seed {seed}: unexpected policy shape.")
                rows = scaled[rng.choice(len(scaled), size=min(200, len(scaled)), replace=False)]
                portfolio = rng.uniform(0, 1, size=(len(rows), 5 + 6 * slots))
                samples = np.vstack([np.hstack([rows, portfolio]), rng.normal(0, 3, size=(100, actor.observation_size))]).astype(np.float32)
                worst = 0.0
                for observation in samples:
                    expected, _ = model.predict(observation, deterministic=True)
                    worst = max(worst, float(np.abs(actor.act(observation) - expected).max()))
                if worst > 1e-5:
                    raise ValueError(f"{strategy} seed {seed}: exported policy differs from Stable-Baselines3 by {worst:.2e}.")
                worst_policy = max(worst_policy, worst)
                actor.save(staging / "policies" / f"{strategy}_seed{seed}.npz")

        files = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file())
        light = [f for f in files if not f.startswith("kronos/")]
        heavy = [f for f in files if f.startswith("kronos/")]
        out = {"format": BUNDLE_FORMAT, "release_id": release_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "source": {"notebook": "01_7b_kaggle_ppo_loss_weights", "results": results.relative_to(ROOT).as_posix() if results.is_relative_to(ROOT) else str(results),
                          "reference_run": run["reference_run"], "loss_weight": weight},
               "training_run": f"ppo_loss_weights/loss_{weight:g}", "simulation": "evaluation",
               "period": {"name": "Holdout_Sep_Nov_2026", "start": run["eval_start"], "end_exclusive": run["eval_end_exclusive"]},
               "train_start": run["train_start"], "train_end": run["train_end"], "coins": list(COINS), "strategies": strategies, "seeds": seeds,
               "columns": columns, "labels": {k: LABELS[k] for k in ("B1", *strategies)},
               "agent": {"type": "lots", "slots_per_coin": run["slots_per_coin"], "min_hold_hours": run["exit_rules"]["min_hold_hours"], "sl_rate": None, "loss_weight": weight},
               "strategy_inputs": {s: run["strategy_inputs"][s] for s in strategies}, "kronos": kronos_specs,
               "trading": {**run["trading"], "episode_length": None}, "reward": {**run["reward"], "loss_weight": weight},
               "timesteps": run["timesteps"], "ppo": run["ppo"],
               "files": {name: sha256_file(staging / name) for name in light}, "model_files": {name: sha256_file(staging / name) for name in heavy}}
        (staging / "manifest.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(f"Exported {len(strategies) * len(seeds)} policies to {target} (largest policy difference {worst_policy:.1e}, forecaster {worst_forecast:.1e}).")
    from services.crypto.backtest import run_backtest

    result = run_backtest(release_id=release_id)
    check = result["reference"]
    print(f"Replay check against notebook 01_7b: {check['compared']} runs, largest final equity difference {check['max_difference_usdt']:.6f} USDT.")
    if check["compared"] != len(reference) or check["max_difference_usdt"] > 0.01:
        raise SystemExit("The dashboard replay does not reproduce notebook 01_7b; do not use this release.")


if __name__ == "__main__":
    main()
