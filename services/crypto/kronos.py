"""Live forecasts of the fine-tuned Kronos models for per-lot strategies that read Kronos paths (M6).

As in notebook 01_7a, each origin gets one sampled OHLC path (temperature 1.0, top-p 0.9) from the last 168 hourly or
90 daily candles, and the log return, MFE and MAE at each horizon are read from that path. Each origin is sampled with
its own seed derived from its candle time, so a forecast does not change when the paper portfolios are updated late.
Needs PyTorch, einops and huggingface_hub; only paper trading of a Kronos strategy loads them.
"""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SEED = 42
STEP = {"1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}


@lru_cache(maxsize=1)
def _vendor(vendor: Path, tokenizer: Path):

    if str(vendor) not in sys.path:
        sys.path.insert(0, str(vendor))
    from model import Kronos, KronosPredictor, KronosTokenizer  # Kronos's own package name.

    return Kronos, KronosPredictor, KronosTokenizer.from_pretrained(str(tokenizer)).eval()


@lru_cache(maxsize=8)
def _predictor(folder: Path, vendor: Path, tokenizer: Path, device: str):

    kronos, predictor, tok = _vendor(vendor, tokenizer)

    return predictor(kronos.from_pretrained(str(folder)).eval(), tok, device=device, max_context=512)


def _device() -> str:

    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# Kronos forecasts of one release key (e.g. BTC_kronos_1h) for the candles at `positions` of a live feature frame.
# Returns available_at_utc plus the key's columns; origins without a complete contiguous lookback are left out.
def forecast(release, key: str, candles: pd.DataFrame, positions: np.ndarray) -> pd.DataFrame:

    import torch

    spec = release.manifest["kronos"][key]
    root = release.verify_model_files("kronos")
    frequency, lookback, steps = spec["frequency"], int(spec["lookback"]), int(spec["steps"])
    cadence = STEP[frequency]
    predictor = _predictor(root / key, root / "vendor", root / "tokenizer", _device())

    times = candles.open_time_utc.reset_index(drop=True)
    ohlcv = pd.DataFrame({k: candles[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close", "volume")})
    ohlcv["amount"] = candles["quote_asset_volume"].to_numpy(dtype=float)
    close_times = times + cadence - pd.Timedelta(milliseconds=1)  # Binance close time, as in the research candle files.
    good = np.isfinite(ohlcv.to_numpy()).all(axis=1) & (ohlcv[["open", "high", "low", "close"]] > 0).all(axis=1).to_numpy()
    run = (times.diff().ne(cadence) | candles.segment_id.reset_index(drop=True).ne(candles.segment_id.reset_index(drop=True).shift()) | ~pd.Series(good)).cumsum()
    position_in_run = pd.Series(np.arange(len(times))).groupby(run).cumcount().to_numpy()
    positions = np.asarray([p for p in positions if position_in_run[p] >= lookback - 1 and good[p]], dtype=int)
    rows = []
    with torch.random.fork_rng(devices=[0] if _device() == "cuda" else []), torch.inference_mode():
        for p in positions:
            torch.manual_seed(SEED + int(times.iat[p].timestamp() // 3600))
            window = slice(p - lookback + 1, p + 1)
            future = pd.Series([close_times.iat[p] + cadence * s for s in range(1, steps + 1)])
            path = predictor.predict_batch([ohlcv.iloc[window].reset_index(drop=True)], [close_times.iloc[window].reset_index(drop=True)], [future],
                                           pred_len=steps, T=1.0, top_k=0, top_p=0.9, sample_count=1, verbose=False)[0]
            anchor = float(ohlcv.close.iat[p])
            values = path[["open", "high", "low", "close"]].to_numpy(dtype=float)
            if len(values) != steps or not np.isfinite(values).all() or (values <= 0).any():
                values = np.full((steps, 4), anchor)  # Flat path for an invalid sample, as in notebook 01_7a.
            high = np.maximum.accumulate(np.maximum.reduce([values[:, 0], values[:, 1], values[:, 3]]))
            low = np.minimum.accumulate(np.minimum.reduce([values[:, 0], values[:, 2], values[:, 3]]))
            out = []
            for step in spec["horizons"].values():
                out += [np.log(values[step - 1, 3] / anchor), max(0.0, 100 * (high[step - 1] / anchor - 1)), max(0.0, 100 * (1 - low[step - 1] / anchor))]
            rows.append([times.iat[p] + cadence, *out])

    return pd.DataFrame(rows, columns=["available_at_utc", *spec["columns"]])
