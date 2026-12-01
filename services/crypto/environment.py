from dataclasses import dataclass

import numpy as np
import pandas as pd

COINS = ("BTC", "ETH", "ADA")
HOUR = pd.Timedelta(hours=1)
ORDER_FIELDS = ["timestamp", "coin", "side", "quantity", "price", "reference_notional", "fee", "friction_cost", "reason"]


# Trading rules saved with a training run. Defaults switch every risk rule off.
@dataclass(frozen=True)
class TradingConfig:
    initial_capital: float = 1000.0
    fee_rate: float = 0.001
    half_spread_rate: float = 0.0001
    slippage_rate: float = 0.0001
    min_trade: float = 10.0
    dead_zone: float = 0.02
    episode_length: int | None = None
    max_coin_weight: float = 1.0
    cap_tolerance: float = 0.05
    stop_loss: float = 0.0
    stop_cooldown_hours: int = 0
    take_profit: float = 0.0
    take_profit_fraction: float = 0.5
    risk_observation: bool = False

    def __post_init__(self):

        if not (self.initial_capital > 0 and self.min_trade >= 0 and 0 <= self.dead_zone < 1):
            raise ValueError("Invalid capital, minimum trade or dead zone.")
        if not (all(0 <= x < 0.5 for x in (self.fee_rate, self.half_spread_rate, self.slippage_rate)) and self.half_spread_rate + self.slippage_rate < 1):
            raise ValueError("Invalid trading costs.")
        if not (0 < self.max_coin_weight <= 1 and self.cap_tolerance >= 0 and 0 <= self.stop_loss < 1 and self.stop_cooldown_hours >= 0 and self.take_profit >= 0 and 0 < self.take_profit_fraction <= 1):
            raise ValueError("Invalid risk rule settings.")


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
        self.observation_size = len(self.columns) + 5 + 4 * config.risk_observation

    def equity(self, prices: np.ndarray) -> float:

        return float(self.cash + np.dot(self.qty, prices))

    def observation(self) -> np.ndarray:

        mark = self.closes[self.cursor]
        value = self.equity(mark)
        portfolio = [self.cash / value, *(self.qty * mark / value), value / self.config.initial_capital]
        if self.config.risk_observation:  # Profit since buy per coin (0 when not held) and drop from the equity peak.
            portfolio += [*np.where(self.qty > 0, mark / np.where(self.cost > 0, self.cost, mark) - 1, 0.0), 1 - value / self.peak]

        return np.r_[self.features[self.cursor], portfolio].astype(np.float32)

    def record(self, gap: bool = False) -> dict:

        mark = self.closes[self.cursor]
        value = self.equity(mark)

        return {"timestamp": self.times[self.cursor] + HOUR, "equity": value, "cash": self.cash, "cash_weight": self.cash / value, **{f"{c}_weight": self.qty[i] * mark[i] / value for i, c in enumerate(COINS)}, "gap_transition": gap}

    def reset(self) -> np.ndarray:

        self.cursor, self.end = 0, len(self.times) - 1
        self.cash, self.qty = float(self.config.initial_capital), np.zeros(3, dtype=np.float64)
        self.cost = np.zeros(3, dtype=np.float64)  # Average buy price per coin, including fee and friction.
        self.blocked_until = [None] * 3  # No re-buy of a stopped-out coin before this timestamp.
        self.tp_done = np.zeros(3, dtype=bool)  # Take-profit already used for the current position.
        self.peak = float(self.config.initial_capital)
        self.orders, self.history = [], [self.record()]

        return self.observation()

    def sell(self, i: int, qty: float, prices: np.ndarray, timestamp: pd.Timestamp, reason: str) -> bool:

        c = self.config
        notional = qty * prices[i]
        if qty <= 0 or notional < c.min_trade:
            return False
        fill = prices[i] * (1 - c.half_spread_rate - c.slippage_rate)
        fee = qty * fill * c.fee_rate
        self.cash += qty * fill - fee
        self.qty[i] -= qty
        if self.qty[i] <= 0:
            self.cost[i], self.tp_done[i] = 0.0, False
        self.orders.append(dict(timestamp=timestamp, coin=COINS[i], side="sell", quantity=qty, price=fill, reference_notional=notional, fee=fee, friction_cost=qty * (prices[i] - fill), reason=reason))

        return True

    def execute(self, action: np.ndarray, prices: np.ndarray, timestamp: pd.Timestamp, marks: np.ndarray) -> None:

        c = self.config
        friction = c.half_spread_rate + c.slippage_rate
        action = np.where(np.abs(action) <= c.dead_zone, 0.0, action)
        # Stop-loss: the last completed close is at least stop_loss below the average buy price, so sell the whole coin.
        stopped = (c.stop_loss > 0) & (self.qty > 0) & (self.cost > 0) & (marks <= self.cost * (1 - c.stop_loss))
        blocked = np.array([b is not None and timestamp < b for b in self.blocked_until])
        action = np.where(stopped, -1.0, np.where(blocked & (action > 0), 0.0, action))
        # Take-profit: the last completed close is at least take_profit above the average buy price, once per position.
        took = (c.take_profit > 0) & (self.qty > 0) & (self.cost > 0) & ~self.tp_done & (marks >= self.cost * (1 + c.take_profit))
        for i in np.flatnonzero(took):
            if self.sell(i, self.qty[i] * c.take_profit_fraction, prices, timestamp, "take_profit"):
                self.tp_done[i] = True
        for i in range(3):
            if action[i] < 0 and self.sell(i, self.qty[i] * -action[i], prices, timestamp, "stop_loss" if stopped[i] else "agent") and stopped[i]:
                self.blocked_until[i] = timestamp + pd.Timedelta(hours=c.stop_cooldown_hours)
        # Concentration cap: trim a coin back to max_coin_weight once it drifts above max_coin_weight + cap_tolerance.
        if c.max_coin_weight < 1:
            value = self.equity(prices)
            for i in range(3):
                held = self.qty[i] * prices[i]
                if held > (c.max_coin_weight + c.cap_tolerance) * value:
                    self.sell(i, (held - c.max_coin_weight * value) / prices[i], prices, timestamp, "cap")
        requests = np.maximum(action, 0.0)
        budgets = self.cash * requests / max(1.0, float(requests.sum()))
        if c.max_coin_weight < 1:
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
            self.cost[i] = (self.qty[i] * self.cost[i] + qty * fill * (1 + c.fee_rate)) / (self.qty[i] + qty)
            self.qty[i] += qty
            self.tp_done[i] = False
            self.orders.append(dict(timestamp=timestamp, coin=COINS[i], side="buy", quantity=qty, price=fill, reference_notional=notional, fee=fee, friction_cost=qty * (fill - prices[i]), reason="agent"))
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
            self.execute(np.clip(action, -1, 1), self.opens[nxt], self.times[nxt], self.closes[self.cursor])
        self.cursor = nxt
        after = self.equity(self.closes[nxt])
        self.peak = max(self.peak, after)
        self.history.append(self.record(gap))

        return self.observation(), {"equity": after, "gap_transition": gap}
