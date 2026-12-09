from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import config
from services.crypto.environment import COINS, LotEnvironment, SpotEnvironment, TradingConfig
from services.crypto.policy import NumpyPolicy

BUNDLE_FORMAT = 2  # 1: portfolio-level agent (notebook 01); 2 adds the per-lot agent (notebook 01_7b) and large model files.
SUPPORTED_FORMATS = (1, 2)
DEFAULT_LABELS = {"B1": "Buy and hold", "B2": "PPO market only", "M1": "PPO + log return", "M2": "PPO + MFE/MAE", "M4": "PPO + triple barrier", "M5": "PPO + trend direction"}


# A frozen research run: PPO policies, scalers and the holdout replay data it was evaluated on.
@dataclass(frozen=True)
class Release:
    folder: Path
    manifest: dict
    frame: pd.DataFrame
    market: pd.DataFrame
    forecasts: pd.DataFrame
    selection: pd.DataFrame
    reference: pd.DataFrame | None
    dashboard: pd.DataFrame | None = None  # Optional extra forecasters, one per coin, target and horizon.

    @property
    def release_id(self) -> str:

        return self.manifest["release_id"]

    @property
    def strategies(self) -> list[str]:

        return self.manifest["strategies"]

    @property
    def seeds(self) -> list[int]:

        return self.manifest["seeds"]

    @property
    def period(self) -> tuple[pd.Timestamp, pd.Timestamp]:

        return pd.Timestamp(self.manifest["period"]["start"]), pd.Timestamp(self.manifest["period"]["end_exclusive"])

    def trading_config(self, **changes) -> TradingConfig:

        return TradingConfig.from_saved(self.manifest["trading"], **{"episode_length": None, **changes})

    def columns(self, strategy: str) -> list[str]:

        return self.manifest["columns"][strategy]

    def policy(self, strategy: str, seed: int) -> NumpyPolicy:

        return _policy(self.folder, strategy, seed)

    def scale(self, strategy: str) -> pd.DataFrame:

        return _scaled(self.folder, strategy)

    @property
    def agent(self) -> dict:

        return self.manifest.get("agent") or {"type": "portfolio"}

    @property
    def is_lots(self) -> bool:

        return self.agent["type"] == "lots"

    @property
    def labels(self) -> dict[str, str]:

        return {**DEFAULT_LABELS, **self.manifest.get("labels", {})}

    def environment(self, frame: pd.DataFrame, columns: list[str], config: TradingConfig) -> SpotEnvironment:

        if self.is_lots:
            return LotEnvironment(frame, columns, config, self.agent["slots_per_coin"], self.agent["min_hold_hours"])
        return SpotEnvironment(frame, columns, config)

    # Large model files (Kronos weights) are checked when first used, not on every page load.
    def verify_model_files(self, prefix: str) -> Path:

        _verify_model_files(self.folder, prefix, (self.folder / "manifest.json").stat().st_mtime_ns)

        return self.folder / prefix


def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


# Return release folders that contain a manifest, newest first.
def available_releases() -> list[Path]:

    folders = [p.parent for p in config.CRYPTO_RELEASES.glob("*/manifest.json")]

    return sorted(folders, key=lambda p: json.loads((p / "manifest.json").read_text(encoding="utf-8")).get("created_at", ""), reverse=True)


# Load the configured release, or the newest one, after verifying every file checksum.
def load_release(release_id: str | None = None) -> Release:

    release_id = release_id or config.CRYPTO_RELEASE
    folders = available_releases()
    if not folders:
        raise FileNotFoundError(f"No crypto release found under {config.CRYPTO_RELEASES}. Export one with: python -m scripts.export_crypto_bundle <simulation folder>")
    folder = next((p for p in folders if p.name == release_id), None) if release_id else folders[0]
    if folder is None:
        raise FileNotFoundError(f"Crypto release '{release_id}' was not found.")

    return _load(folder, (folder / "manifest.json").stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _load(folder: Path, _version: int) -> Release:

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") not in SUPPORTED_FORMATS or tuple(manifest.get("coins", ())) != COINS:
        raise ValueError("Unsupported crypto release format or coin order.")
    agent = manifest.get("agent") or {"type": "portfolio"}
    if agent["type"] not in ("portfolio", "lots") or (agent["type"] == "lots" and agent.get("sl_rate") is not None):
        raise ValueError("This crypto release uses an agent the dashboard cannot replay.")
    for name, expected in manifest["files"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"Crypto release file changed after export: {name}")

    frame = pd.read_csv(folder / "frame.csv.gz")
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
    market = pd.read_csv(folder / "market.csv.gz")
    market["open_time_utc"] = pd.to_datetime(market.open_time_utc, utc=True)
    forecasts = pd.read_csv(folder / "forecasts.csv.gz")
    forecasts["available_at_utc"] = pd.to_datetime(forecasts.available_at_utc, utc=True)
    selection = pd.read_csv(folder / "forecast_selection.csv", keep_default_na=False)
    reference = pd.read_csv(folder / "reference_metrics.csv") if (folder / "reference_metrics.csv").exists() else None
    dashboard = pd.read_csv(folder / "dashboard_selection.csv", keep_default_na=False) if (folder / "dashboard_selection.csv").exists() else None

    return Release(folder, manifest, frame, market, forecasts, selection, reference, dashboard)


@lru_cache(maxsize=16)
def _verify_model_files(folder: Path, prefix: str, _version: int) -> None:

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files = {name: digest for name, digest in manifest.get("model_files", {}).items() if name.startswith(prefix.rstrip("/") + "/")}
    if not files:
        raise FileNotFoundError(f"The crypto release has no model files under {prefix}.")
    for name, expected in files.items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"Crypto release model file changed after export: {name}")


@lru_cache(maxsize=64)
def _policy(folder: Path, strategy: str, seed: int) -> NumpyPolicy:

    return NumpyPolicy.load(folder / "policies" / f"{strategy}_seed{seed}.npz")


@lru_cache(maxsize=16)
def _scaled(folder: Path, strategy: str) -> pd.DataFrame:

    release = _load(folder, (folder / "manifest.json").stat().st_mtime_ns)
    scaler = json.loads((folder / "scalers" / f"{strategy}.json").read_text(encoding="utf-8"))
    columns = release.columns(strategy)
    if scaler["columns"] != columns:
        raise ValueError(f"Saved scaler column order differs for {strategy}.")
    result = release.frame.copy()
    values = result[columns].to_numpy(dtype=np.float64)
    result[columns] = ((values - np.array(scaler["mean"])) / np.array(scaler["scale"])).astype(np.float32)

    return result
