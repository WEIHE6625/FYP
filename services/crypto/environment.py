from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

COINS = ("BTC", "ETH", "ADA")
HOUR = pd.Timedelta(hours=1)
ORDER_FIELDS = ["timestamp", "coin", "side", "quantity", "price", "reference_notional", "fee", "friction_cost"]
RETIRED_RULES = ("stop_loss", "take_profit", "trailing_stop", "risk_observation")  # Rules of older research runs, no longer replayed.


# Trading rules saved with a training run. The coin cap is the only rule; 1.0 switches it off.
@dataclass(frozen=True)
class TradingConfig:
    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    half_spread_rate: float = 0.0001
    slippage_rate: float = 0.0001
    min_trade: float = 10.0
    dead_zone: float = 0.02
    episode_length: int | None = None
    max_coin_weight: float = 1.0

    def __post_init__(self):

        if not (self.initial_capital > 0 and self.min_trade >= 0 and 0 <= self.dead_zone < 1):
            raise ValueError("Invalid capital, minimum trade or dead zone.")
        if not (all(0 <= x < 0.5 for x in (self.fee_rate, self.half_spread_rate, self.slippage_rate)) and self.half_spread_rate + self.slippage_rate < 1):
            raise ValueError("Invalid trading costs.")
        if not 0 < self.max_coin_weight <= 1:
            raise ValueError("Invalid coin cap.")

    @classmethod
    def from_saved(cls, trading: dict, **changes) -> "TradingConfig":

        if any(trading.get(rule) for rule in RETIRED_RULES):
            raise ValueError("This release was trained with the older stop-loss / take-profit rules. Export a run trained with the simplified notebook 01.")
        known = {f.name for f in fields(cls)}

        return cls(**{**{k: v for k, v in trading.items() if k in known}, **changes})


# Hourly BTC/ETH/ADA spot account replayed with the same rules as the training notebooks.
# Observe a completed candle, trade at the next open, mark equity at the next close.
class SpotEnvironment:

    def __init__(self, frame: pd.DataFrame, columns: list[str], config: TradingConfig) -> None:

        self.config, self.columns = config, list(columns)
        self.times = pd.DatetimeIndex(frame.open_time_utc)
        self.opens = frame[[f"{c}_open" for c in COINS]].to_numpy(dtype=np.float64)
        self.closes = frame[[f"{c}_close" for c in COINS]].to_numpy(dtype=np.float64)
        self.features = frame[self.columns].to_numpy(dtype=np.float32)
        if len(frame) < 2 or not self.times.is_monotonic_increasing or self.times.has_duplicates:
            raise ValueError("Replay data needs at least two ordered, unique hourly rows.")
        if not (np.isfinite(self.features).all() and np.isfinite(self.opens).all() and np.isfinite(self.closes).all() and (self.opens > 0).all() and (self.closes > 0).all()):
            raise ValueError("Replay data contains missing or non-positive values.")
        self.contiguous = np.asarray((self.times[1:] - self.times[:-1]) == HOUR)
        self.observation_size = len(self.columns) + 5  # Strategy inputs, cash weight, three coin weights, equity / initial capital.

    def equity(self, prices: np.ndarray) -> float:

        return float(self.cash + np.dot(self.qty, prices))

    def observation(self) -> np.ndarray:

        mark = self.closes[self.cursor]
        value = self.equity(mark)
        portfolio = [self.cash / value, *(self.qty * mark / value), value / self.config.initial_capital]

        return np.r_[self.features[self.cursor], portfolio].astype(np.float32)

    def record(self, gap: bool = False) -> dict:

        mark = self.closes[self.cursor]
        value = self.equity(mark)

        return {"timestamp": self.times[self.cursor] + HOUR, "equity": value, "cash": self.cash, "cash_weight": self.cash / value, **{f"{c}_weight": self.qty[i] * mark[i] / value for i, c in enumerate(COINS)}, "gap_transition": gap}

    def reset(self) -> np.ndarray:

        self.cursor, self.end = 0, len(self.times) - 1
        self.cash, self.qty = float(self.config.initial_capital), np.zeros(3, dtype=np.float64)
        self.orders, self.history = [], [self.record()]

        return self.observation()

    def execute(self, action: np.ndarray, prices: np.ndarray, timestamp: pd.Timestamp) -> None:

        c = self.config
        friction = c.half_spread_rate + c.slippage_rate
        action = np.where(np.abs(action) <= c.dead_zone, 0.0, action)
        for i in np.flatnonzero(action < 0):  # Sell a fraction of the coin held.
            qty = self.qty[i] * -action[i]
            notional = qty * prices[i]
            if notional < c.min_trade:
                continue
            fill = prices[i] * (1 - friction)
            fee = qty * fill * c.fee_rate
            self.cash += qty * fill - fee
            self.qty[i] -= qty
            self.orders.append(dict(timestamp=timestamp, coin=COINS[i], side="sell", quantity=qty, price=fill, reference_notional=notional, fee=fee, friction_cost=qty * (prices[i] - fill)))
        # Buy with a fraction of the cash after sales, scaled down if the fractions add up to more than 1.
        requests = np.maximum(action, 0.0)
        budgets = self.cash * requests / max(1.0, float(requests.sum()))
        if c.max_coin_weight < 1:  # Coin cap: a buy never lifts one coin above max_coin_weight of equity. Price rises can carry it higher; nothing is sold for that.
            budgets = np.minimum(budgets, np.maximum(c.max_coin_weight * self.equity(prices) - self.qty * prices, 0.0))
        for i, budget in enumerate(budgets):
            if budget <= 0:
                continue
            fill = prices[i] * (1 + friction)
            qty = budget / (fill * (1 + c.fee_rate))
            notional = qty * prices[i]
            if notional < c.min_trade:
                continue
            fee = qty * fill * c.fee_rate
            self.cash -= qty * fill + fee
            self.qty[i] += qty
            self.orders.append(dict(timestamp=timestamp, coin=COINS[i], side="buy", quantity=qty, price=fill, reference_notional=notional, fee=fee, friction_cost=qty * (fill - prices[i])))
        if self.cash < -1e-8 or (self.qty < -1e-12).any():
            raise RuntimeError("Simulation produced a negative balance.")
        self.cash = max(self.cash, 0.0)
        self.qty = np.maximum(self.qty, 0.0)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, dict]:

        if self.cursor >= self.end:
            raise RuntimeError("Replay finished; reset required.")
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all() or (np.abs(action) > 1.000001).any():
            raise ValueError("Invalid action vector.")
        nxt = self.cursor + 1
        gap = not self.contiguous[self.cursor]
        if not gap:
            self.execute(np.clip(action, -1, 1), self.opens[nxt], self.times[nxt])
        self.cursor = nxt
        after = self.equity(self.closes[nxt])
        self.history.append(self.record(gap))

        return self.observation(), {"equity": after, "gap_transition": gap}
