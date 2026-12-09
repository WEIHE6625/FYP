"""Package one evaluated PPO training run from the research notebooks into a frozen dashboard release.

Run with the research environment (it needs stable-baselines3 and joblib to read the saved files):

    python -m scripts.export_crypto_bundle <training_run>/simulations/<evaluation>

The evaluation folder must contain holdout_frame.csv.gz and holdout_forecasts.csv.gz written by notebook 02, and
live_models/ written by scripts.crypto_dashboard_forecasts for the live prediction page.
The dashboard itself only needs NumPy and pandas to replay the exported policies.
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
from services.crypto.environment import COINS, HOUR, TradingConfig
from services.crypto.policy import NumpyPolicy

OHLCV = ("open", "high", "low", "close", "volume")


# Copy the deterministic actor of a Stable-Baselines3 PPO MlpPolicy into plain arrays.
def export_policy(path: Path) -> tuple[NumpyPolicy, object]:

    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    policy = model.policy
    if type(policy.features_extractor).__name__ != "FlattenExtractor" or policy.squash_output:
        raise ValueError(f"{path.name}: only unsquashed MlpPolicy actors are supported.")
    layers, activations = [], set()
    for module in policy.mlp_extractor.policy_net:
        name = type(module).__name__
        if name == "Linear":
            layers.append((module.weight.detach().numpy().copy(), module.bias.detach().numpy().copy()))
        else:
            activations.add(name)
    if activations - {"Tanh"}:
        raise ValueError(f"{path.name}: unsupported activation {activations}.")
    action = (policy.action_net.weight.detach().numpy().copy(), policy.action_net.bias.detach().numpy().copy())

    return NumpyPolicy(layers, action), model


# The exported actor must reproduce PPO.predict(deterministic=True) on real and random inputs.
def check_parity(numpy_policy: NumpyPolicy, model, samples: np.ndarray) -> float:

    worst = 0.0
    for observation in samples.astype(np.float32):
        expected, _ = model.predict(observation, deterministic=True)
        worst = max(worst, float(np.abs(numpy_policy.act(observation) - expected).max()))
    if worst > 1e-5:
        raise ValueError(f"Exported policy differs from Stable-Baselines3 by {worst:.2e}.")

    return worst


def read_market(collection: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    market = None
    for coin in COINS:
        files = sorted((collection / "data" / "processed").glob(f"{coin}USDT_1h_*_clean.csv"))
        if not files:
            raise FileNotFoundError(f"No hourly clean file for {coin} in {collection}.")
        frame = pd.read_csv(files[-1], usecols=["open_time_utc", *OHLCV])
        frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
        frame = frame.rename(columns={k: f"{coin}_{k}" for k in OHLCV})
        market = frame if market is None else market.merge(frame, on="open_time_utc", how="inner", validate="one_to_one")

    return market.loc[market.open_time_utc.ge(start - HOUR) & market.open_time_utc.lt(end)].sort_values("open_time_utc").reset_index(drop=True)


def main() -> None:

    parser = argparse.ArgumentParser(description="Export a crypto PPO evaluation as a dashboard release.")
    parser.add_argument("simulation", type=Path, help="Folder <training_run>/simulations/<evaluation> written by notebook 02")
    parser.add_argument("--release-id", help="Release id stored in the manifest (default: run and evaluation timestamps)")
    parser.add_argument("--force", action="store_true", help="Replace the release installed in models/crypto")
    args = parser.parse_args()

    simulation = args.simulation.resolve()
    run = simulation.parent.parent
    checksums = json.loads((run / "completed.json").read_text())
    for name, expected in checksums.items():
        if sha256_file(run / name) != expected:
            raise ValueError(f"Training artifact changed after completion: {name}")
    settings = json.loads((run / "run_config.json").read_text())
    holdout = json.loads((simulation / "holdout_config.json").read_text())
    # Notebook 02 replays every portfolio with its own starting capital; the policies see equity relative to it.
    trading = {**settings["trading"], "initial_capital": holdout.get("initial_capital", settings["trading"]["initial_capital"])}
    TradingConfig.from_saved(trading)  # Fails early for runs trained with the retired stop-loss / take-profit rules.
    for name in ("holdout_frame.csv.gz", "holdout_forecasts.csv.gz"):
        if not (simulation / name).exists():
            raise FileNotFoundError(f"{simulation / name} is missing. Run the export cell at the end of notebook 02 first.")

    start, end = pd.Timestamp(holdout["start"]), pd.Timestamp(holdout["end_exclusive"])
    strategies, seeds = settings["strategies"], settings["seeds"]
    columns = settings["columns"]
    needed = ["open_time_utc", *[f"{c}_{k}" for c in COINS for k in OHLCV]]
    frame = pd.read_csv(simulation / "holdout_frame.csv.gz")
    missing = sorted({c for cols in columns.values() for c in cols} - set(frame.columns))
    if missing:
        raise ValueError(f"Holdout frame lacks policy inputs: {missing[:5]}")
    frame = frame[needed + sorted({c for cols in columns.values() for c in cols}, key=list(frame.columns).index)]
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
    forecasts = pd.read_csv(simulation / "holdout_forecasts.csv.gz")
    live = simulation / "live_models"
    if not (live / "models.json").is_file():
        print("No live_models folder: the release will have no live forecasts. Run scripts.crypto_dashboard_forecasts first.")
    market = read_market(Path(holdout["collection"]), start, end)

    release_id = args.release_id or f"{run.name}__{simulation.name}"
    target = config.CRYPTO_MODELS
    if (target / "manifest.json").exists() and not args.force:
        raise FileExistsError(f"{target} already holds a release. Use --force to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".crypto-{release_id}.", dir=target.parent))
    try:
        (staging / "policies").mkdir()
        (staging / "scalers").mkdir()
        frame.to_csv(staging / "frame.csv.gz", index=False)
        market.to_csv(staging / "market.csv.gz", index=False)
        forecasts.to_csv(staging / "forecasts.csv.gz", index=False)
        shutil.copy2(run / "forecast_selection.csv", staging / "forecast_selection.csv")
        if (live / "models.json").is_file():
            shutil.copytree(live, staging / "live")  # Best model per coin, target and horizon, for the live prediction page.
            shutil.copy2(simulation / "dashboard_selection.csv", staging / "dashboard_selection.csv")
        if (simulation / "metrics_by_seed.csv").exists():
            pd.read_csv(simulation / "metrics_by_seed.csv")[["strategy", "seed", "final_usdt", "net_return_pct", "max_drawdown_pct"]].to_csv(staging / "reference_metrics.csv", index=False)

        import joblib

        rng = np.random.default_rng(0)
        worst = 0.0
        for strategy in strategies:
            bundle = joblib.load(run / f"{strategy}_scaler.joblib")
            scaler = bundle["scaler"]
            if bundle["columns"] != columns[strategy] or list(scaler.feature_names_in_) != columns[strategy]:
                raise ValueError(f"Scaler column order differs for {strategy}.")
            (staging / "scalers" / f"{strategy}.json").write_text(json.dumps({"columns": columns[strategy], "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}), encoding="utf-8")
            scaled = scaler.transform(frame[columns[strategy]]).astype(np.float32)
            for seed in seeds:
                numpy_policy, model = export_policy(run / f"{strategy}_seed{seed}.zip")
                extra = numpy_policy.observation_size - len(columns[strategy])
                rows = scaled[rng.choice(len(scaled), size=min(200, len(scaled)), replace=False)]
                portfolio = rng.uniform(0, 1, size=(len(rows), extra))
                samples = np.vstack([np.hstack([rows, portfolio]), rng.normal(0, 3, size=(100, numpy_policy.observation_size))])
                worst = max(worst, check_parity(numpy_policy, model, samples))
                numpy_policy.save(staging / "policies" / f"{strategy}_seed{seed}.npz")

        files = sorted(p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file())
        manifest = {"format": BUNDLE_FORMAT, "release_id": release_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "training_run": run.name, "simulation": simulation.name, "period": {"name": holdout.get("period"), "start": str(start), "end_exclusive": str(end)},
                    "train_start": settings["train_start"], "train_end": settings["train_end"], "coins": list(COINS), "strategies": strategies, "seeds": seeds, "columns": columns,
                    "trading": trading, "reward": settings.get("reward"), "timesteps": settings.get("timesteps"), "ppo": settings.get("ppo"),
                    "files": {name: sha256_file(staging / name) for name in files}}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    print(f"Exported {len(strategies) * len(seeds)} policies to {target} (largest policy difference {worst:.1e}).")
    from services.crypto.backtest import run_backtest

    result = run_backtest(release_id=release_id)
    if result["reference"]:
        print(f"Replay check against notebook 02: {result['reference']['compared']} runs, largest final equity difference {result['reference']['max_difference_usdt']:.6f} USDT.")


if __name__ == "__main__":
    main()
