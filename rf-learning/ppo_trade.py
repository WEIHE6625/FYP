#!/usr/bin/env python3
"""BTCUSDT PPO month-ahead paper-trading simulator.

Replays a full new calendar month of *historical* Binance BTCUSDT spot 1h candles
through the SAME target-allocation environment and observation pipeline as the
uploaded PPO baseline notebook. This does not submit orders to any exchange.

Requires the original history used for feature scaling plus the saved *centered*
PPO checkpoint: rf-learning/results/ppo_baseline_target_allocation_centered/best_model.zip.

Examples (Windows Command Prompt):
    python ppo_trade.py --month 2026-09
    python ppo_trade.py --month 2026-09 --new-data "D:\\data\\BTCUSDT-1h-2026-09.zip"
    python ppo_trade.py --history "D:\\FYP\\data\\processed\\BTCUSDT_1h_2017-09-01_2026-09-01_features.csv" --checkpoint "D:\\FYP\\rf-learning\\results\\ppo_baseline_target_allocation_centered\\best_model.zip" --month 2026-09
    python ppo_trade.py --month auto --delay 0.02 --progress-every 24
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

INITIAL_CAPITAL_USDT = 1_000.0
EPISODE_LENGTH = None
MIN_TRADE_USDT = 10.0
REBALANCE_TOLERANCE = 0.05
SEED = 42
FEE_RATE = 0.001
HALF_SPREAD_RATE = 0.0001
SLIPPAGE_RATE = 0.0001
TRAIN_END_EXCLUSIVE = pd.Timestamp("2024-09-01", tz="UTC")
VALID_END_EXCLUSIVE = pd.Timestamp("2025-09-01", tz="UTC")
FEATURE_COLUMNS = ["market_ret_1h", "market_ret_6h", "market_ret_24h", "market_range_pct",
                   "market_ma_gap_24h", "market_volatility_24h", "market_volume_change_1h"]
OBS_MARKET_COLUMNS = [f"scaled_{c}" for c in FEATURE_COLUMNS]
KLINE_COLUMNS = ["open_time_utc", "open", "high", "low", "close", "volume", "close_time",
                 "quote_volume", "n_trades", "taker_buy_base_volume", "taker_buy_quote_volume", "ignore"]


def locate_repo_root():
    for base in [Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parent,
                 *Path(__file__).resolve().parents]:
        if (base / "BTCUSDT" / "xgboost").is_dir() or (base / "data" / "processed").is_dir():
            return base
    return Path.cwd()


def find_history(root, explicit):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Historical features CSV does not exist: {path}")
        return path
    filename = "BTCUSDT_1h_2017-09-01_2026-09-01_features.csv"
    candidates = [root / "data" / "processed" / filename, root / filename,
                  root / "data" / filename, root / "BTCUSDT" / filename]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Cannot find historical BTCUSDT feature CSV. Supply --history PATH. "
                            "Use the SAME historical source used in your PPO notebook to reconstruct its scaler.")


def find_checkpoint(root, explicit):
    path = Path(explicit).expanduser().resolve() if explicit else (root / "rf-learning" / "results" / "ppo_baseline_target_allocation_centered" / "best_model.zip")
    if not path.is_file():
        raise FileNotFoundError(f"PPO checkpoint not found: {path}\n"
            "Supply --checkpoint PATH. This script cannot simulate a learned PPO policy without its saved checkpoint.")
    return path


def utc_timestamp(series):
    """Parse one timestamp column, including Binance milliseconds/microseconds."""
    if isinstance(series, pd.DataFrame) or np.ndim(series) != 1:
        raise ValueError("Expected ONE timestamp column, but received a 2D table. "
                         "Check for repeated open_time_utc/open_time columns in the CSV.")
    values = pd.Series(series).reset_index(drop=True)
    if pd.api.types.is_datetime64_any_dtype(values):
        parsed = pd.to_datetime(values, utc=True, errors="raise")
    else:
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().all():
            median = float(numeric.abs().median())
            unit = "us" if median > 1e14 else ("ms" if median > 1e11 else "s")
            parsed = pd.to_datetime(numeric, unit=unit, utc=True, errors="raise")
        else:
            parsed = pd.to_datetime(values, utc=True, errors="raise")
    if parsed.isna().any():
        raise ValueError("Missing timestamp values in candle data")
    return parsed


def read_candles_file(path):
    """Read only necessary OHLCV columns, even from a large engineered features CSV."""
    path = Path(path)
    required = ["open_time_utc", "open", "high", "low", "close", "volume"]
    alias = {"open_time": "open_time_utc", "timestamp": "open_time_utc"}
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [n for n in archive.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one CSV in {path}, found {members}")
            with archive.open(members[0]) as f:
                raw = pd.read_csv(io.BytesIO(f.read()), header=None, low_memory=False)
    else:
        # Preflight the file header without loading the full historical features table.
        header = pd.read_csv(path, nrows=0).columns.tolist()
        names = {str(col).strip().lower(): col for col in header}
        # Feature CSVs can contain BOTH open_time_utc and open_time (or timestamp).
        # Prefer the canonical UTC column; do not rename both to the same name.
        timestamp_source = next((names[name] for name in ("open_time_utc", "open_time", "timestamp")
                                 if name in names), None)
        has_named_ohlcv = all(name in names for name in required[1:])
        if timestamp_source is not None and has_named_ohlcv:
            selected = [timestamp_source, *(names[name] for name in required[1:])]
            raw = pd.read_csv(path, usecols=selected, low_memory=False)
            raw = raw.loc[:, selected].copy()
            raw = raw.rename(columns={timestamp_source: "open_time_utc", **{names[name]: name for name in required[1:]}})
            if "open_time_utc" not in names:
                print(f"Using timestamp column {timestamp_source!r} from {path.name}.")
            elif "open_time" in names or "timestamp" in names:
                print("Using open_time_utc; ignoring alternative timestamp column(s).")
        else:
            raw = pd.read_csv(path, header=None, low_memory=False)
    # Binance archive format: 12 positional columns and potentially a header row.
    if all(isinstance(c, (int, np.integer)) for c in raw.columns):
        if raw.shape[1] < 6:
            raise ValueError(f"Expected at least 6 OHLCV columns in {path}")
        raw = raw.iloc[:, :min(12, raw.shape[1])].copy()
        raw.columns = KLINE_COLUMNS[:raw.shape[1]]
        if str(raw.iloc[0]["open_time_utc"]).strip().lower() in {"open time", "open_time", "open_time_utc"}:
            raw = raw.iloc[1:].reset_index(drop=True)
    else:
        raw = raw.rename(columns=alias)
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {path}")
    if raw.columns.duplicated().any():
        raise ValueError(f"Duplicated CSV columns after normalization: {raw.columns[raw.columns.duplicated()].tolist()}")
    raw = raw.loc[:, required].copy()
    print(f"Reading {len(raw):,} candles from {path.name} ...", flush=True)
    raw["open_time_utc"] = utc_timestamp(raw["open_time_utc"])
    for col in required[1:]:
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    if raw["open_time_utc"].duplicated().any():
        raise ValueError(f"Duplicate hourly timestamps in {path}")
    return raw.sort_values("open_time_utc").reset_index(drop=True)


def infer_month(history):
    last = pd.Timestamp(history["open_time_utc"].max())
    first = last.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # If a file ends at exactly midnight of the first day, assume it contains a
    # boundary candle; the next *full* calendar month starts right there.
    if last == first:
        return first.strftime("%Y-%m")
    return (first + pd.DateOffset(months=1)).strftime("%Y-%m")


def fetch_binance_month(month, output_dir):
    """Fetch official Binance SPOT monthly 1h ZIP. No API key or orders."""
    url = ("https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/"
           f"BTCUSDT-1h-{month}.zip")
    target = output_dir / "market_data" / f"BTCUSDT-1h-{month}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        print(f"Reusing downloaded market data: {target}")
        return target
    print(f"Downloading public historical candles: {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PPO-Paper-Simulator/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            content = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not download {url}: {exc}. "
                           "Download it manually and pass --new-data path_to_zip_or_csv") from exc
    # The public archive publishes SHA-256 checksum files; check when reachable.
    try:
        checksum_request = urllib.request.Request(url + ".CHECKSUM", headers={"User-Agent": "PPO-Paper-Simulator/1.0"})
        with urllib.request.urlopen(checksum_request, timeout=20) as response:
            checksum_text = response.read().decode("utf8").strip()
        expected = checksum_text.split()[0].lower()
        if re.fullmatch(r"[0-9a-f]{64}", expected):
            actual = hashlib.sha256(content).hexdigest()
            if actual != expected:
                raise ValueError("Binance market-data SHA-256 checksum mismatch; rejecting download")
            print("Market-data SHA-256 checksum verified.")
        else:
            print("Warning: checksum file had unexpected format; download ZIP CRC will still be checked.")
    except (urllib.error.URLError, TimeoutError):
        print("Warning: checksum file unavailable; ZIP archive CRC will still be checked.")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt Binance archive member: {bad}")
    target.write_bytes(content)
    print(f"Saved monthly dataset: {target}")
    return target


def prepare_market_frame(frame):
    """Verbatim validation and gap rules used by the notebook."""
    frame = frame.copy()
    frame["open_time_utc"] = utc_timestamp(frame["open_time_utc"])
    frame = frame.sort_values("open_time_utc").reset_index(drop=True)
    if frame["open_time_utc"].duplicated().any():
        raise ValueError("Duplicate candle open_time_utc detected")
    hour = pd.Timedelta(hours=1)
    deltas = frame["open_time_utc"].diff()
    invalid = deltas.notna() & ((deltas < hour) | (deltas.mod(hour) != pd.Timedelta(0)))
    if invalid.any():
        raise ValueError(f"Non-hourly timestamps: {frame.loc[invalid, 'open_time_utc'].head(3).tolist()}")
    frame["market_segment_id"] = deltas.ne(hour).cumsum().astype("int64") - 1
    price_cols = ["open", "high", "low", "close", "volume"]
    if not np.isfinite(frame[price_cols].to_numpy(dtype=float)).all():
        raise ValueError("Market OHLCV includes NaN or infinite values")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any() or (frame["volume"] < 0).any():
        raise ValueError("Prices must be positive and volume must be nonnegative")
    if ((frame["high"] < frame[["open", "close", "low"]].max(axis=1)) |
        (frame["low"] > frame[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("High/low must contain open and close")
    return frame


def causal_market_features(frame):
    """Exact seven causal feature formulas from rf_trading_environment notebook."""
    f = frame.copy()
    runs = f.groupby("market_segment_id", sort=False)
    f["market_ret_1h"] = runs["close"].transform(lambda s: np.log(s).diff())
    f["market_ret_6h"] = runs["close"].transform(lambda s: np.log(s).diff(6))
    f["market_ret_24h"] = runs["close"].transform(lambda s: np.log(s).diff(24))
    f["market_range_pct"] = (f["high"] - f["low"]) / f["close"]
    f["market_ma_gap_24h"] = runs["close"].transform(lambda s: s / s.rolling(24, min_periods=24).mean() - 1)
    f["market_volatility_24h"] = f["market_ret_1h"].groupby(f["market_segment_id"]).transform(lambda s: s.rolling(24, min_periods=24).std())
    f["market_volume_change_1h"] = runs["volume"].transform(lambda s: np.log1p(s).diff())
    return f.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

@dataclass(frozen=True)
class TradingConfig:
    initial_capital: float = INITIAL_CAPITAL_USDT
    fee_rate: float = FEE_RATE
    half_spread_rate: float = HALF_SPREAD_RATE
    slippage_rate: float = SLIPPAGE_RATE
    episode_length: int | None = EPISODE_LENGTH
    random_start: bool = True
    min_trade_value: float = MIN_TRADE_USDT
    rebalance_tolerance: float = REBALANCE_TOLERANCE

    def __post_init__(self):
        if self.initial_capital <= 0 or self.min_trade_value < 0:
            raise ValueError("Capital must be positive and minimum trade notional non-negative")
        if not 0 <= self.rebalance_tolerance < 1:
            raise ValueError("Rebalancing tolerance must be in [0, 1)")
        if any(not 0 <= x < 0.5 for x in (self.fee_rate, self.half_spread_rate, self.slippage_rate)):
            raise ValueError("Trading friction rates must be in [0, 0.5)")
        if self.episode_length is not None and self.episode_length < 1:
            raise ValueError("episode_length must be positive or None")

class BTCSpotTradingEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 1}
    HOLD, BUY, SELL = 0, 1, -1

    def __init__(self, dataframe, market_columns, config=None):
        super().__init__()
        self.data = dataframe.reset_index(drop=True).copy()
        self.market_columns = list(market_columns)
        self.config = config or TradingConfig()
        if len(self.data) < 3:
            raise ValueError("At least three candles are required")
        if len(set(self.market_columns)) != len(self.market_columns):
            raise ValueError("Duplicate observation columns")
        unsafe = [col for col in self.market_columns if any(x in col.lower() for x in ("target", "future", "label", "lead"))]
        if unsafe:
            raise ValueError(f"Potentially forward-looking observation fields: {unsafe}")
        required = ["open_time_utc", "open", "close", *self.market_columns]
        if any(col not in self.data.columns for col in required):
            raise ValueError(f"Missing trading fields: {sorted(set(required) - set(self.data.columns))}")
        if not np.isfinite(self.data[["open", "close", *self.market_columns]].to_numpy(dtype=float)).all():
            raise ValueError("Trading prices or observations contain non-finite values")
        if (self.data[["open", "close"]] <= 0).any().any():
            raise ValueError("Trading prices must be positive")
        t = pd.to_datetime(self.data["open_time_utc"], utc=True)
        delta = t.diff()
        if t.isna().any() or t.duplicated().any() or (delta.dropna() < pd.Timedelta(hours=1)).any():
            raise ValueError("Trading timestamps must be unique and strictly increasing")
        breaks = delta.ne(pd.Timedelta(hours=1))
        if "market_segment_id" in self.data:
            breaks |= self.data["market_segment_id"].ne(self.data["market_segment_id"].shift())
        segments = breaks.cumsum()
        self.contiguous_runs = [(int(g.index[0]), int(g.index[-1])) for _, g in self.data.groupby(segments, sort=False) if len(g) >= 3]
        if not self.contiguous_runs:
            raise ValueError("No continuous segment has at least three candles")
        length = self.config.episode_length
        if length is not None:
            eligible = [np.arange(a, b - length + 1, dtype=int) for a, b in self.contiguous_runs if b - a >= length]
            self.eligible_starts = np.concatenate(eligible) if eligible else np.empty(0, dtype=int)
            if not len(self.eligible_starts):
                longest = max(b - a for a, b in self.contiguous_runs)
                raise ValueError(f"No uninterrupted run supports {length} transitions; maximum {longest}")
        else:
            self.eligible_starts = np.array([], dtype=int)
        self.default_run_index = max(range(len(self.contiguous_runs)), key=lambda i: self.contiguous_runs[i][1] - self.contiguous_runs[i][0])
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(self.market_columns) + 4,), dtype=np.float32)
        self.reset()

    def _net_equity(self, mark_price):
        return float(self.cash + self.btc * mark_price)

    def _gross_equity(self, mark_price):
        return float(self.gross_cash + self.gross_btc * mark_price)

    def _observation(self):
        mark = float(self.data.at[self.cursor, "close"])
        equity = self._net_equity(mark)
        state = np.array([
            *self.data.loc[self.cursor, self.market_columns].to_numpy(dtype=float),
            self.cash / equity, self.btc * mark / equity,
            equity / self.config.initial_capital, float(self.previous_executed_action),
        ], dtype=np.float32)
        if not np.isfinite(state).all():
            raise RuntimeError("Observation contains non-finite values")
        return state

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        length = self.config.episode_length
        if "start_index" in options:
            start = int(options["start_index"])
            run = next(((a, b) for a, b in self.contiguous_runs if a <= start <= b), None)
            if run is None or (length is not None and start + length > run[1]):
                raise ValueError("start_index cannot cross a candle gap or episode boundary")
            segment_end = run[1]
        elif "run_index" in options:
            run_index = int(options["run_index"])
            if not 0 <= run_index < len(self.contiguous_runs):
                raise ValueError(f"run_index must be 0..{len(self.contiguous_runs) - 1}")
            start, segment_end = self.contiguous_runs[run_index]
            if length is not None and start + length > segment_end:
                raise ValueError("Chosen segment cannot support episode length")
        elif length is not None and self.config.random_start:
            start = int(self.np_random.choice(self.eligible_starts))
            segment_end = next(b for a, b in self.contiguous_runs if a <= start <= b)
        elif length is not None:
            start = int(self.eligible_starts[0])
            segment_end = next(b for a, b in self.contiguous_runs if a <= start <= b)
        else:
            start, segment_end = self.contiguous_runs[self.default_run_index]
        self.cursor = start
        self.last_index = segment_end if length is None else start + length
        self.cash, self.btc = self.config.initial_capital, 0.0
        self.gross_cash, self.gross_btc = self.config.initial_capital, 0.0
        self.previous_executed_action = self.HOLD
        self.orders = []
        self.history = [{
            "timestamp": self.data.at[self.cursor, "open_time_utc"],
            "net_value": self.config.initial_capital, "gross_value": self.config.initial_capital,
            "btc_weight": 0.0, "cash_weight": 1.0, "cash": self.cash, "btc": self.btc,
            "target_btc_weight": 0.0, "btc_weight_before_open": 0.0, "btc_weight_after_open": 0.0,
            "executed_action": self.HOLD, "btc_quantity": 0.0,
            "fee_usdt": 0.0, "spread_slippage_usdt": 0.0, "traded_notional_usdt": 0.0,
            "reward": 0.0,
        }]
        return self._observation(), {"start_timestamp": self.data.at[start, "open_time_utc"]}

    def step(self, action):
        if self.cursor >= self.last_index:
            raise RuntimeError("Episode finished. Call reset() first")
        arr = np.asarray(action, dtype=float).reshape(-1)
        if arr.size != 1 or not np.isfinite(arr[0]) or not -0.000001 <= arr[0] <= 1.000001:
            raise ValueError("Action must be one finite allocation in [0, 1]")
        target_btc_weight = float(np.clip(arr[0], 0.0, 1.0))
        current_close = float(self.data.at[self.cursor, "close"])
        equity_before = self._net_equity(current_close)
        next_idx = self.cursor + 1
        next_open = float(self.data.at[next_idx, "open"])
        next_close = float(self.data.at[next_idx, "close"])
        exec_time = self.data.at[next_idx, "open_time_utc"]
        open_equity = self._net_equity(next_open)
        btc_weight_before_open = self.btc * next_open / open_equity
        friction = self.config.half_spread_rate + self.config.slippage_rate
        fee_usdt = spread_slippage_usdt = traded_notional_usdt = 0.0
        executed_action = self.HOLD
        fill_price, quantity_btc = np.nan, 0.0
        if abs(target_btc_weight - btc_weight_before_open) > self.config.rebalance_tolerance:
            if target_btc_weight > btc_weight_before_open:
                # Solve for the post-friction BTC weight at the next-open reference price.
                # g = (1+friction)*(1+fee). Buy notional n satisfies (B+n)/(E-n*(g-1))=target.
                all_in_cost_factor = (1 + friction) * (1 + self.config.fee_rate)
                desired_notional = (target_btc_weight * open_equity - self.btc * next_open) / (1 + target_btc_weight * (all_in_cost_factor - 1))
                traded_notional_usdt = min(max(desired_notional, 0.0), self.cash / all_in_cost_factor)
                if traded_notional_usdt >= self.config.min_trade_value and traded_notional_usdt > 0:
                    executed_action = self.BUY
                    fill_price = next_open * (1 + friction)
                    quantity_btc = traded_notional_usdt / next_open
                    spread_slippage_usdt = quantity_btc * (fill_price - next_open)
                    fee_usdt = quantity_btc * fill_price * self.config.fee_rate
                    self.cash = max(0.0, self.cash - traded_notional_usdt - spread_slippage_usdt - fee_usdt)
                    self.btc += quantity_btc
                else:
                    traded_notional_usdt = 0.0
            else:
                # Selling n = qty * next_open results in E - n * (1-(1-friction)*(1-fee)).
                loss_rate = 1 - (1 - friction) * (1 - self.config.fee_rate)
                desired_notional = (self.btc * next_open - target_btc_weight * open_equity) / (1 - target_btc_weight * loss_rate)
                traded_notional_usdt = min(max(desired_notional, 0.0), self.btc * next_open)
                if traded_notional_usdt >= self.config.min_trade_value and traded_notional_usdt > 0:
                    executed_action = self.SELL
                    fill_price = next_open * (1 - friction)
                    quantity_btc = traded_notional_usdt / next_open
                    spread_slippage_usdt = quantity_btc * (next_open - fill_price)
                    fee_usdt = quantity_btc * fill_price * self.config.fee_rate
                    self.btc = max(0.0, self.btc - quantity_btc)
                    self.cash += traded_notional_usdt - spread_slippage_usdt - fee_usdt
                else:
                    traded_notional_usdt = 0.0
        if executed_action != self.HOLD:
            # Counterfactual frictionless portfolio follows the SAME target and trade timestamps.
            gross_open_equity = self._gross_equity(next_open)
            gross_delta = target_btc_weight * gross_open_equity - self.gross_btc * next_open
            self.gross_cash -= gross_delta
            self.gross_btc += gross_delta / next_open
            if not (-1e-6 <= self.gross_cash <= gross_open_equity + 1e-6) or self.gross_btc < -1e-9:
                raise RuntimeError("Frictionless reference portfolio exceeded holdings")
            self.gross_cash = max(0.0, self.gross_cash)
            self.gross_btc = max(0.0, self.gross_btc)
            after_equity_open = self._net_equity(next_open)
            btc_weight_after_open = self.btc * next_open / after_equity_open
            self.orders.append({
                "execution_timestamp": exec_time,
                "action": "BUY" if executed_action == self.BUY else "SELL",
                "target_btc_weight": target_btc_weight,
                "btc_weight_before_open": btc_weight_before_open,
                "btc_weight_after_open": btc_weight_after_open,
                "reference_open": next_open, "fill_price": fill_price,
                "btc_quantity": quantity_btc, "notional_usdt": traded_notional_usdt,
                "fee_usdt": fee_usdt, "spread_slippage_usdt": spread_slippage_usdt,
            })
        else:
            btc_weight_after_open = btc_weight_before_open
        if self.cash < -1e-8 or self.btc < -1e-10:
            raise RuntimeError("Long-only cash or BTC balance became negative")
        # Never transition across an hourly gap: last_index stops at the run boundary.
        self.cursor = next_idx
        self.previous_executed_action = executed_action
        net_after = self._net_equity(next_close)
        gross_after = self._gross_equity(next_close)
        if net_after <= 0 or not np.isfinite(net_after):
            raise RuntimeError("Portfolio has non-positive or non-finite equity")
        reward = float(np.log(net_after / equity_before))
        btc_weight = self.btc * next_close / net_after
        self.history.append({
            "timestamp": exec_time, "net_value": net_after, "gross_value": gross_after,
            "btc_weight": btc_weight, "cash_weight": self.cash / net_after, "cash": self.cash, "btc": self.btc,
            "target_btc_weight": target_btc_weight,
            "btc_weight_before_open": btc_weight_before_open,
            "btc_weight_after_open": btc_weight_after_open,
            "executed_action": executed_action,
            "btc_quantity": quantity_btc if executed_action != self.HOLD else 0.0,
            "fee_usdt": fee_usdt, "spread_slippage_usdt": spread_slippage_usdt,
            "traded_notional_usdt": traded_notional_usdt, "reward": reward,
        })
        terminated = self.cursor == len(self.data) - 1
        truncated = self.cursor == self.last_index and not terminated
        info = {
            "observation_timestamp": self.data.at[self.cursor, "open_time_utc"],
            "execution_timestamp": exec_time,
            "executed_action": executed_action, "target_btc_weight": target_btc_weight,
            "btc_weight_before_open": btc_weight_before_open, "btc_weight_after_open": btc_weight_after_open,
            "btc_quantity": quantity_btc if executed_action != self.HOLD else 0.0,
            "net_value": net_after, "gross_value": gross_after,
            "fee_usdt": fee_usdt, "spread_slippage_usdt": spread_slippage_usdt,
        }
        return self._observation(), reward, terminated, truncated, info

    def history_frame(self):
        return pd.DataFrame(self.history).copy()

    def orders_frame(self):
        return pd.DataFrame(self.orders, columns=["execution_timestamp", "action", "target_btc_weight", "btc_weight_before_open", "btc_weight_after_open", "reference_open", "fill_price", "btc_quantity", "notional_usdt", "fee_usdt", "spread_slippage_usdt"]).copy()

    def render(self):
        latest = self.history[-1]
        print(f"{latest['timestamp']} net={latest['net_value']:.2f} USDT, BTC allocation={latest['btc_weight']:.1%}, USDT allocation={latest['cash_weight']:.1%}, trades={len(self.orders)}")



def performance_summary(history, orders):
    """Same metric definitions as the PPO notebook; downside drawdown is negative."""
    equity = history["net_value"].to_numpy(dtype=float)
    gross = history["gross_value"].to_numpy(dtype=float)
    hourly_returns = np.diff(np.log(equity))
    mean_return = float(np.mean(hourly_returns))
    sd_return = float(np.std(hourly_returns, ddof=1)) if len(hourly_returns) > 1 else np.nan
    downside = float(np.sqrt(np.mean(np.minimum(hourly_returns, 0) ** 2)))
    drawdown = equity / np.maximum.accumulate(equity) - 1
    return {
        "net_return_pct": 100 * (equity[-1] / equity[0] - 1),
        "gross_return_pct": 100 * (gross[-1] / gross[0] - 1),
        "annualized_volatility": sd_return * np.sqrt(8760) if np.isfinite(sd_return) else np.nan,
        "sharpe_0rf": np.sqrt(8760) * mean_return / sd_return if sd_return > 0 else np.nan,
        "sortino_0mar": np.sqrt(8760) * mean_return / downside if downside > 0 else np.nan,
        "max_drawdown_pct": 100 * np.min(drawdown),
        "avg_btc_exposure_pct": 100 * history["btc_weight"].mean(),
        "num_trades": len(orders),
        "turnover": history["traded_notional_usdt"].sum() / history["net_value"].mean(),
        "total_fee_usdt": history["fee_usdt"].sum(),
        "total_spread_slippage_usdt": history["spread_slippage_usdt"].sum(),
        "final_cash_usdt": float(history["cash"].iloc[-1]),
        "final_btc": float(history["btc"].iloc[-1]),
        "final_net_equity_usdt": float(equity[-1]),
    }


def simulate(env, policy, *, label, report_orders=False, delay=0.0, progress_every=0, seed=SEED):
    obs, _ = env.reset(seed=seed, options={"run_index": 0})
    steps = 0
    while True:
        target = float(np.asarray(policy(obs, env)).reshape(-1)[0])
        if not np.isfinite(target):
            raise RuntimeError(f"{label}: policy returned a nonfinite target")
        obs, reward, terminated, truncated, info = env.step(np.asarray([target], dtype=np.float32))
        steps += 1
        latest = env.history[-1]
        if report_orders and latest["executed_action"] != 0:
            order = env.orders[-1]
            print(f"{steps:>4} | {order['execution_timestamp']:%Y-%m-%d %H:%M} UTC | "
                  f"{order['action']:4} | target={100 * target:6.2f}% BTC | "
                  f"qty={order['btc_quantity']:.8f} BTC | "
                  f"fill={order['fill_price']:,.2f} | "
                  f"notional={order['notional_usdt']:,.2f} USDT | "
                  f"fee={order['fee_usdt']:.4f} | "
                  f"equity={latest['net_value']:,.2f} USDT", flush=True)
        elif report_orders and progress_every and steps % progress_every == 0:
            print(f"{steps:>4} | {latest['timestamp']:%Y-%m-%d %H:%M} UTC | "
                  f"HOLD/current | target={100 * target:5.1f}% BTC | "
                  f"equity={latest['net_value']:,.2f} USDT | orders={len(env.orders)}", flush=True)
        if report_orders and delay > 0:
            time.sleep(delay)
        if terminated or truncated:
            break
    return env.history_frame(), env.orders_frame()


def validate_new_month(month_data, start, end):
    month_data = month_data.sort_values("open_time_utc").reset_index(drop=True)
    in_range = month_data.loc[(month_data["open_time_utc"] >= start) & (month_data["open_time_utc"] < end)].copy()
    expected = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    found = pd.DatetimeIndex(in_range["open_time_utc"])
    missing = expected.difference(found)
    if len(in_range) != len(expected) or len(missing):
        raise ValueError(f"Requested month has {len(in_range)} of {len(expected)} hourly candles; "
                         f"missing={len(missing)}. First missing: {list(missing[:5])}. "
                         "Supply complete 1h candles; this script never fills missing prices or crosses gaps.")
    if ((in_range["open_time_utc"].diff().dropna()) != pd.Timedelta(hours=1)).any():
        raise ValueError("Requested month has nonconsecutive hourly candles")
    return in_range


def build_month_environment(historical, new_month, start, end, args):
    # Training scaler is constructed ONLY on timestamps earlier than 2024-09-01.
    # This exactly reproduces StandardScaler.fit(partitions['train'][features])
    # in the baseline notebook, assuming --history is the same original dataset.
    history_market = prepare_market_frame(historical)
    train_features = causal_market_features(history_market)
    train_features = train_features.loc[train_features["open_time_utc"] < TRAIN_END_EXCLUSIVE]
    if len(train_features) < 500:
        raise ValueError("Historical CSV lacks pre-2024-09 data required to recreate PPO feature scaling")
    scaler = StandardScaler().fit(train_features[FEATURE_COLUMNS])
    # Keep only a recent warmup tail, but require it to be uninterrupted to the new month.
    # 72h suffices for the notebook's 24h rolling features.
    history_before = history_market.loc[history_market["open_time_utc"] < start].tail(96).copy()
    anchor = start - pd.Timedelta(hours=1)
    if history_before.empty or history_before["open_time_utc"].max() != anchor:
        raise ValueError(f"Historical CSV must include the immediately preceding candle {anchor}. "
                         "Pass --history with the full previous dataset, including this timestamp.")
    if len(history_before) < 30:
        raise ValueError("Need at least 30 historical hourly candles before the target month")
    combined = pd.concat([history_before[["open_time_utc", "open", "high", "low", "close", "volume"]],
                          new_month[["open_time_utc", "open", "high", "low", "close", "volume"]]],
                         ignore_index=True)
    combined = prepare_market_frame(combined)
    combined = causal_market_features(combined)
    feature_names = OBS_MARKET_COLUMNS
    scaled = scaler.transform(combined[FEATURE_COLUMNS])
    for index, col in enumerate(feature_names):
        combined[col] = scaled[:, index]
    start_origin = start - pd.Timedelta(hours=1)
    sim = combined.loc[(combined["open_time_utc"] >= start_origin) &
                       (combined["open_time_utc"] < end)].copy().reset_index(drop=True)
    if len(sim) != len(new_month) + 1 or sim["open_time_utc"].iloc[0] != start_origin:
        raise ValueError("Missing causal warmup origin or new-month candles after feature construction")
    if sim["market_segment_id"].nunique() != 1:
        raise ValueError("Trading month crosses a missing-candle gap. Refusing unsafe next-open fills")
    conf = TradingConfig(initial_capital=args.capital, fee_rate=args.fee_rate,
                         half_spread_rate=args.half_spread_rate, slippage_rate=args.slippage_rate,
                         episode_length=None, random_start=False, min_trade_value=args.min_trade,
                         rebalance_tolerance=args.rebalance_tolerance)
    return BTCSpotTradingEnv(sim, feature_names, conf), len(train_features)


def main():
    parser = argparse.ArgumentParser(description="Offline PPO BTCUSDT paper-trade simulation of one new calendar month (no real orders).")
    parser.add_argument("--history", help="Original BTCUSDT historical features CSV used by the PPO notebook (auto-detect otherwise)")
    parser.add_argument("--checkpoint", help="Saved PPO centered target-allocation best_model.zip (auto-detect otherwise)")
    parser.add_argument("--month", default="auto", help="UTC calendar month YYYY-MM, or auto (default) to infer the next month")
    parser.add_argument("--new-data", help="Local CSV or Binance monthly ZIP for the selected month. Omit to auto-download public Binance spot data")
    parser.add_argument("--output", default="ppo_results", help="Directory for CSV/JSON reports and downloaded monthly data")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL_USDT, help="Initial paper USDT (default 1000)")
    parser.add_argument("--fee-rate", type=float, default=FEE_RATE, help="Trading fee fraction per execution (default 0.001)")
    parser.add_argument("--half-spread-rate", type=float, default=HALF_SPREAD_RATE)
    parser.add_argument("--slippage-rate", type=float, default=SLIPPAGE_RATE)
    parser.add_argument("--rebalance-tolerance", type=float, default=REBALANCE_TOLERANCE, help="Absolute BTC allocation tolerance (0.05=5 percentage points)")
    parser.add_argument("--min-trade", type=float, default=MIN_TRADE_USDT, help="Minimum simulated order reference notional in USDT")
    parser.add_argument("--delay", type=float, default=0.0, help="Optional seconds between hourly replay steps (visual playback only)")
    parser.add_argument("--progress-every", type=int, default=24, help="Print portfolio status every N candles (0 disables)")
    args = parser.parse_args()
    if args.delay < 0 or args.progress_every < 0:
        parser.error("--delay and --progress-every must be nonnegative")
    root = locate_repo_root()
    history_path = find_history(root, args.history)
    checkpoint = find_checkpoint(root, args.checkpoint)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("PPO PAPER TRADING — NO REAL EXCHANGE ORDERS")
    print(f"Historical source: {history_path}")
    print(f"PPO checkpoint:   {checkpoint}")
    historical = read_candles_file(history_path)
    if args.month == "auto":
        month = infer_month(historical)
        print(f"Auto-selected next month from last historical candle: {month}")
    else:
        month = args.month
    if not re.fullmatch(r"\d{4}-\d{2}", month):
        parser.error("--month must be YYYY-MM or auto")
    start = pd.Timestamp(f"{month}-01", tz="UTC")
    end = start + pd.DateOffset(months=1)
    if start < VALID_END_EXCLUSIVE:
        raise ValueError("Chosen month overlaps the PPO training/checkpoint selection periods. Choose September 2025 or later")
    # Do not simulate incomplete or future calendar months with nonexistent candles.
    if end > pd.Timestamp.now(tz="UTC"):
        raise ValueError(f"Month {month} is not yet complete. This tool replays fully observed historical candles only")
    monthly_path = Path(args.new_data).expanduser().resolve() if args.new_data else fetch_binance_month(month, output)
    if not monthly_path.is_file():
        raise FileNotFoundError(f"New monthly dataset not found: {monthly_path}")
    new_data = validate_new_month(read_candles_file(monthly_path), start, end)
    print(f"NEW unseen test month: {month} | {len(new_data)} actual 1h candles, {start} to {end} (exclusive)")
    original_overlap = historical.loc[(historical["open_time_utc"] >= start) & (historical["open_time_utc"] < end)]
    if len(original_overlap) > 1:
        print(f"Note: original history contains {len(original_overlap)} bars in this month; "
              "the *new-data* file is used exclusively for monthly execution prices.")
    env, train_count = build_month_environment(historical, new_data, start, end, args)
    print(f"Reconstructed StandardScaler from {train_count:,} pre-2024-09 feature rows (no future-data fitting).")
    from stable_baselines3 import PPO
    model = PPO.load(str(checkpoint), device="cpu")
    low = np.asarray(model.action_space.low).reshape(-1)
    high = np.asarray(model.action_space.high).reshape(-1)
    obs_shape = model.observation_space.shape
    if not (len(low) == 1 and np.allclose(low, -1.0) and np.allclose(high, 1.0)):
        raise ValueError("Checkpoint action space is not the centered [-1,1] PPO action space. Use the matching best_model.zip")
    if obs_shape != env.observation_space.shape:
        raise ValueError(f"Checkpoint observation shape {obs_shape} does not match environment {env.observation_space.shape}")
    print("Loaded centered PPO model. Raw -1 -> 0% BTC, 0 -> 50%, +1 -> 100% BTC.")
    def ppo_policy(obs, simulation_env):
        raw, _ = model.predict(obs, deterministic=True)
        a = float(np.asarray(raw).reshape(-1)[0])
        return (float(np.clip(a, -1, 1)) + 1.0) / 2.0
    print("\nSimulated PPO executions (orders are PAPER-ONLY):")
    ppo_history, ppo_orders = simulate(env, ppo_policy, label="PPO", report_orders=True,
                                       delay=args.delay, progress_every=args.progress_every)
    benchmark_policies = {
        "Cash only": lambda obs, e: 0.0,
        "Buy and hold": lambda obs, e: 1.0,
        "Constant 60/40": lambda obs, e: 0.6,
    }
    summary = [{"strategy": "PPO allocation", **performance_summary(ppo_history, ppo_orders)}]
    for name, policy in benchmark_policies.items():
        compare_env = BTCSpotTradingEnv(env.data, OBS_MARKET_COLUMNS, env.config)
        h, orders = simulate(compare_env, policy, label=name)
        summary.append({"strategy": name, **performance_summary(h, orders)})
    comparison = pd.DataFrame(summary).set_index("strategy")
    print("\nOne-month performance (after the configured transaction costs):")
    show = ["net_return_pct", "max_drawdown_pct", "sharpe_0rf", "avg_btc_exposure_pct", "num_trades", "total_fee_usdt", "total_spread_slippage_usdt", "final_net_equity_usdt"]
    print(comparison[show].round(4).to_string())
    ppo_history = ppo_history.copy()
    ppo_history["drawdown_pct"] = 100 * (ppo_history["net_value"] / ppo_history["net_value"].cummax() - 1)
    ppo_history.to_csv(output / f"equity_{month}.csv", index=False)
    ppo_orders.to_csv(output / f"orders_{month}.csv", index=False)
    comparison.to_csv(output / f"comparison_{month}.csv")
    with (output / f"run_config_{month}.json").open("w", encoding="utf8") as fh:
        json.dump({"month": month, "new_data": str(monthly_path), "history": str(history_path),
                   "checkpoint": str(checkpoint), "historical_scaler_train_rows": train_count,
                   "total_candles": len(new_data), "initial_capital_usdt": args.capital,
                   "fee_rate": args.fee_rate, "half_spread_rate": args.half_spread_rate,
                   "slippage_rate": args.slippage_rate, "rebalance_tolerance": args.rebalance_tolerance,
                   "min_trade_usdt": args.min_trade, "deterministic": True,
                   "order_submission": False, "market": "Binance SPOT BTCUSDT 1h", "utc": True}, fh, indent=2)
    print(f"\nSaved paper orders, portfolio equity, strategy comparison and settings to: {output}")
    if len(ppo_orders) == 0:
        print("PPO made no simulated orders. Inspect equity CSV target_btc_weight column; "
              "an all-cash policy is possible and is not necessarily a software error.")
    print("No actual exchange orders were created.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        print(f"ERROR: {exc}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
