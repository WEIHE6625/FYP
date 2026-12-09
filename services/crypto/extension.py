"""Policy inputs after the research holdout, so a backtest can run up to the latest closed hour ("until now").

The release holds the holdout frame (September–November 2026). Later hours are rebuilt from live Binance data with
the release's own forecasters, exactly as paper trading does, and saved in data/crypto_live/<release_id>.csv.gz.
`python -m scripts.update_crypto` extends the file; the web app only reads it, because Kronos (M6) needs PyTorch.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import config
from services.crypto.bundle import Release
from services.crypto.environment import HOUR


def path(release: Release) -> Path:

    return config.ROOT / "data" / "crypto_live" / f"{release.release_id}.csv.gz"


@lru_cache(maxsize=4)
def _read(file: Path, _modified: int) -> pd.DataFrame:

    frame = pd.read_csv(file)
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)

    return frame


# Saved hours after the holdout (same columns as the release frame), or an empty frame.
def saved(release: Release) -> pd.DataFrame:

    file = path(release)
    if not file.is_file():
        return release.frame.iloc[0:0]
    frame = _read(file, file.stat().st_mtime_ns)
    if list(frame.columns) != list(release.frame.columns):
        raise ValueError("Saved inputs after the holdout do not match this release; delete the file and run the update again.")

    return frame


# Holdout frame plus the saved later hours, unscaled.
def full_frame(release: Release) -> pd.DataFrame:

    later = saved(release)
    later = later.loc[later.open_time_utc.gt(release.frame.open_time_utc.iat[-1])]

    return pd.concat([release.frame, later], ignore_index=True) if len(later) else release.frame


# Same as Release.scale, over the holdout plus the saved later hours.
def scaled(release: Release, strategy: str) -> pd.DataFrame:

    from services.crypto.paper import scaler

    columns, mean, scale = scaler(release, strategy)
    result = full_frame(release).copy()
    result[columns] = ((result[columns].to_numpy(dtype=np.float64) - mean) / scale).astype(np.float32)

    return result


# End (exclusive) of the hours a backtest can use: the end of the last saved candle.
def last_hour(release: Release) -> pd.Timestamp:

    return full_frame(release).open_time_utc.iat[-1] + HOUR


# End (exclusive, UTC midnight) of the last whole day a backtest can use: yesterday, or earlier if newer hours are not saved yet.
def last_full_day(release: Release, now: pd.Timestamp | None = None) -> pd.Timestamp:

    now = pd.Timestamp.now(tz="UTC") if now is None else now

    return min(now.floor("D"), last_hour(release).floor("D"))


# Add the hours closed since the last saved one. Returns the number of hours added.
def extend(release: Release, now: pd.Timestamp | None = None) -> int:

    from services.crypto.paper import policy_frame

    now = pd.Timestamp.now(tz="UTC") if now is None else now
    since = last_hour(release)
    if since + HOUR > now.floor("h"):
        return 0
    rows = policy_frame(release, since, now)
    rows = rows.loc[rows.open_time_utc.ge(since) & (rows.open_time_utc + HOUR).le(now.floor("h")), list(release.frame.columns)]
    if rows.empty:
        return 0
    file = path(release)
    file.parent.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([saved(release), rows], ignore_index=True).drop_duplicates("open_time_utc", keep="first").sort_values("open_time_utc")
    staging = file.with_suffix(".tmp.gz")
    combined.to_csv(staging, index=False)
    staging.replace(file)

    return len(rows)
