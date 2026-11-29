import math
import sqlite3
import json

import config
from services.trading.broker import Order
from services.trading.paper_broker import PaperBroker


# Execute a persisted target allocation at its planned open using one transaction.
def execute_rebalance(connection: sqlite3.Connection, rebalance_id: int, prices: dict[str, float], opened_at: str) -> None:

    rebalance = connection.execute("SELECT * FROM rebalances WHERE rebalance_id=?", (rebalance_id,)).fetchone()

    if rebalance is None:
        raise ValueError("Rebalance not found.")
    if rebalance["status"] == "filled":
        return
    if rebalance["status"] not in ("planned", "pending") or opened_at != rebalance["planned_execution_at"]:
        raise ValueError("Rebalance is not eligible for this execution timestamp.")

    allocations = connection.execute("SELECT symbol,target_weight FROM allocations WHERE rebalance_id=?", (rebalance_id,)).fetchall()
    weights = {row["symbol"]: row["target_weight"] for row in allocations}

    if set(weights) != set(config.TICKERS) or any(weight is None or not math.isfinite(weight) or not 0 <= weight <= config.MAX_WEIGHT + 1e-8 for weight in weights.values()) or abs(sum(weights.values()) - 1) > 1e-7:
        raise ValueError("Invalid stock target weights.")

    broker = PaperBroker(connection)
    account_id = rebalance["account_id"]
    cash, holdings = broker.ledger(account_id)
    fee_rate = json.loads(broker.account(account_id)["strategy_config_json"])["fee_rate"]

    if any(symbol not in prices or not math.isfinite(prices[symbol]) or prices[symbol] <= 0 for symbol in set(weights) | set(holdings)):
        raise ValueError("All execution prices must be present and positive.")

    equity = cash + sum(quantity * prices[symbol] for symbol, quantity in holdings.items())
    # Conservative reserve covers sales and purchases, without leverage.
    target_equity = equity * (1 - 2 * fee_rate)
    differences = {symbol: weights[symbol] * target_equity / prices[symbol] - holdings.get(symbol, 0.0) for symbol in weights}

    for side in ("sell", "buy"):
        for symbol, difference in differences.items():
            if (side == "sell" and difference >= -1e-8) or (side == "buy" and difference <= 1e-8):
                continue
            order = Order(f"rebalance:{rebalance_id}:{symbol}:{side}", symbol, side, abs(difference), prices[symbol], opened_at, rebalance_id)
            broker.place_order(account_id, order)

    connection.execute("UPDATE rebalances SET status='filled',reason=NULL WHERE rebalance_id=?", (rebalance_id,))
