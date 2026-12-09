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
        self.action_size = len(COINS)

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


LOT_ORDER_FIELDS = [*ORDER_FIELDS, "lot_id", "lot_slot", "realised_pnl"]


# One purchase of one coin, held until the agent sells it (fully or in parts).
@dataclass
class EntryLot:
    lot_id: int
    opened_at: pd.Timestamp
    quantity: float
    unit_cost: float  # USDT paid per coin, including the buy fee, spread and slippage.
    entry_price: float

    def to_json(self) -> dict:

        return {"lot_id": self.lot_id, "opened_at": self.opened_at.isoformat(), "quantity": self.quantity, "unit_cost": self.unit_cost, "entry_price": self.entry_price}

    @classmethod
    def from_json(cls, data: dict) -> "EntryLot":

        return cls(int(data["lot_id"]), pd.Timestamp(data["opened_at"]), float(data["quantity"]), float(data["unit_cost"]), float(data["entry_price"]))


# Per-lot account of notebook 01_7b (LotSpotEnv without stop-loss): up to `slots_per_coin` open lots per coin.
# Action: one buy request per coin (share of cash, opens a new lot), then one sell request per lot slot (share of that lot).
# A lot cannot be sold before `min_hold_hours`; a coin is not bought in the hour one of its lots was sold.
class LotEnvironment(SpotEnvironment):

    LOT_FEATURES = 6  # Open flag, size / equity, P&L after exit costs, log1p(age in hours), hold passed, stop flag (always 0).

    def __init__(self, frame: pd.DataFrame, columns: list[str], config: TradingConfig, slots_per_coin: int = 4, min_hold_hours: float = 2) -> None:

        super().__init__(frame, columns, config)
        self.slots_per_coin, self.min_hold_hours = int(slots_per_coin), float(min_hold_hours)
        self.action_size = len(COINS) * (1 + self.slots_per_coin)
        self.observation_size = len(self.columns) + 5 + self.LOT_FEATURES * len(COINS) * self.slots_per_coin

    def reset(self) -> np.ndarray:

        self.lots = [[None] * self.slots_per_coin for _ in COINS]
        self.next_lot_id = 1

        return super().reset()

    # Resume from a saved account (paper trading): cash, open lots and the next lot number.
    def restore(self, cash: float, lots: list[list[dict | None]], next_lot_id: int) -> None:

        self.cash = float(cash)
        self.lots = [[EntryLot.from_json(lot) if lot else None for lot in slots] for slots in lots]
        if len(self.lots) != len(COINS) or any(len(slots) != self.slots_per_coin for slots in self.lots):
            raise ValueError("Saved lots do not match the release's lot slots.")
        self.next_lot_id = int(next_lot_id)
        self._sync_quantities()
        self.history = [self.record()]

    def saved_lots(self) -> list[list[dict | None]]:

        return [[lot.to_json() if lot else None for lot in slots] for slots in self.lots]

    def observation(self) -> np.ndarray:

        base = super().observation()
        marks = self.closes[self.cursor]
        equity = self.equity(marks)
        now = self.times[self.cursor] + HOUR
        c = self.config
        exit_factor = (1 - c.half_spread_rate - c.slippage_rate) * (1 - c.fee_rate)
        features = []
        for mark, slots in zip(marks, self.lots):
            for lot in slots:
                if lot is None:
                    features.extend((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
                else:
                    hours = max(0.0, (now - lot.opened_at) / HOUR)
                    features.extend((1.0, lot.quantity * mark / equity, mark * exit_factor / lot.unit_cost - 1.0, np.log1p(hours), float(hours >= self.min_hold_hours), 0.0))

        return np.r_[base, features].astype(np.float32)

    def record(self, gap: bool = False) -> dict:

        row = super().record(gap)
        row["open_lots"] = sum(lot is not None for slots in self.lots for lot in slots)

        return row

    def step(self, action: np.ndarray) -> tuple[np.ndarray, dict]:

        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_size,) or not np.isfinite(action).all() or (action < 0).any() or (action > 1).any():
            raise ValueError("Invalid lot action vector.")
        if self.cursor >= self.end:
            raise RuntimeError("Replay finished; reset required.")
        nxt = self.cursor + 1
        gap = not self.contiguous[self.cursor]
        if not gap:
            self.execute(action, self.opens[nxt], self.times[nxt])
        self.cursor = nxt
        after = self.equity(self.closes[nxt])
        self.history.append(self.record(gap))

        return self.observation(), {"equity": after, "gap_transition": gap}

    def execute(self, action: np.ndarray, prices: np.ndarray, timestamp: pd.Timestamp) -> None:

        c = self.config
        friction = c.half_spread_rate + c.slippage_rate
        buy_requests = action[:len(COINS)].copy()
        sell_requests = action[len(COINS):].reshape(len(COINS), self.slots_per_coin)
        minimum_age = self.min_hold_hours * HOUR
        sold = set()
        for i, (price, slots) in enumerate(zip(prices, self.lots)):
            for slot, lot in enumerate(slots):
                if lot is None:
                    continue
                fraction = sell_requests[i, slot]
                if timestamp - lot.opened_at < minimum_age or fraction <= c.dead_zone:
                    continue
                quantity = lot.quantity * fraction
                if quantity * price < c.min_trade:
                    continue
                if (lot.quantity - quantity) * price < c.min_trade:  # Never leave a lot below the minimum order.
                    quantity = lot.quantity
                fill = price * (1 - friction)
                fee = quantity * fill * c.fee_rate
                proceeds = quantity * fill - fee
                self.cash += proceeds
                self._order(timestamp, i, "sell", slot, lot, quantity, fill, price, fee, proceeds - quantity * lot.unit_cost)
                if quantity == lot.quantity:
                    slots[slot] = None
                else:
                    lot.quantity -= quantity
                sold.add(i)
        self._sync_quantities()
        for i, slots in enumerate(self.lots):  # No buy without a free slot, or in the hour the coin was sold.
            if i in sold or None not in slots or buy_requests[i] <= c.dead_zone:
                buy_requests[i] = 0.0
        budgets = self.cash * buy_requests / max(1.0, float(buy_requests.sum()))
        if c.max_coin_weight < 1:
            budgets = np.minimum(budgets, np.maximum(c.max_coin_weight * self.equity(prices) - self.qty * prices, 0.0))
        for i, budget in enumerate(budgets):
            if budget <= 0:
                continue
            price = prices[i]
            fill = price * (1 + friction)
            unit_cost = fill * (1 + c.fee_rate)
            quantity = budget / unit_cost
            if quantity * price < c.min_trade:
                continue
            fee = quantity * fill * c.fee_rate
            self.cash -= budget
            slot = self.lots[i].index(None)
            lot = EntryLot(self.next_lot_id, timestamp, quantity, unit_cost, fill)
            self.next_lot_id += 1
            self.lots[i][slot] = lot
            self._order(timestamp, i, "buy", slot, lot, quantity, fill, price, fee, None)
        self._sync_quantities()
        if self.cash < -1e-8:
            raise RuntimeError("Simulation produced a negative balance.")
        self.cash = max(self.cash, 0.0)

    def _sync_quantities(self) -> None:

        self.qty = np.array([sum(lot.quantity for lot in slots if lot is not None) for slots in self.lots], dtype=np.float64)

    def _order(self, timestamp, i, side, slot, lot, quantity, fill, reference, fee, realised) -> None:

        self.orders.append(dict(timestamp=timestamp, coin=COINS[i], side=side, quantity=quantity, price=fill, reference_notional=quantity * reference, fee=fee,
                                friction_cost=quantity * abs(fill - reference), lot_id=lot.lot_id, lot_slot=slot + 1, realised_pnl=realised))

    # Open lots with their value after estimated exit costs, as notebook 01_7b reports them.
    def open_lots(self) -> list[dict]:

        marks = self.closes[self.cursor]
        c = self.config
        exit_factor = (1 - c.half_spread_rate - c.slippage_rate) * (1 - c.fee_rate)

        return [dict(coin=coin, lot_id=lot.lot_id, slot=slot + 1, opened_at=lot.opened_at, quantity=lot.quantity, unit_cost=lot.unit_cost, mark=mark,
                     unrealised_pnl=lot.quantity * (mark * exit_factor - lot.unit_cost))
                for coin, mark, slots in zip(COINS, marks, self.lots) for slot, lot in enumerate(slots) if lot is not None]
