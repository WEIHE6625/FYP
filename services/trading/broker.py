from dataclasses import dataclass
from typing import Protocol
import sqlite3


@dataclass(frozen=True)
class Order:
    client_order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    filled_at: str
    rebalance_id: int | None = None


class Broker(Protocol):
    def get_balance(self, account_id: int, prices: dict[str, float]) -> dict: ...
    def get_holdings(self, account_id: int, prices: dict[str, float]) -> dict: ...
    def place_order(self, account_id: int, order: Order) -> int: ...
    def get_order_status(self, order_id: int) -> dict: ...
    def get_transactions(self, account_id: int, since: str) -> list[dict]: ...
    def get_market_rules(self, symbol: str) -> dict: ...
