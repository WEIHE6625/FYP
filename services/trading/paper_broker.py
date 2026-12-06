import json
import math
import sqlite3

import config
from database.connection import utc_now
from services.trading.broker import Order
from services.trading.fees import calculate_fee


class PaperBroker:
    # Use the caller's transaction for atomic execution.
    def __init__(self, connection: sqlite3.Connection) -> None:

        self.connection = connection

    # Reject non-paper or paused accounts.
    def account(self, account_id: int) -> sqlite3.Row:

        account = self.connection.execute("SELECT * FROM accounts WHERE account_id=? AND trading_mode='paper'", (account_id,)).fetchone()

        if account is None:
            raise ValueError("Paper account does not exist.")

        return account

    # Derive cash and quantities from confirmed fills only.
    def ledger(self, account_id: int, as_of: str | None = None) -> tuple[float, dict[str, float]]:

        account = self.account(account_id)
        cash = account["initial_cash"]
        cash += self.connection.execute("""
            SELECT COALESCE(SUM(amount), 0) FROM cash_flows
            WHERE account_id=? AND (? IS NULL OR effective_session<=substr(?,1,10))
        """, (account_id, as_of, as_of)).fetchone()[0]
        holdings = {}
        fills = self.connection.execute("""
            SELECT o.symbol,o.side,f.quantity,f.notional_base,f.fee_base
            FROM fills f JOIN orders o ON f.order_id=o.order_id
            WHERE o.account_id=? AND (? IS NULL OR f.filled_at<=?) ORDER BY f.filled_at,f.fill_id
        """, (account_id, as_of, as_of))

        for fill in fills:
            sign = 1 if fill["side"] == "buy" else -1
            holdings[fill["symbol"]] = holdings.get(fill["symbol"], 0.0) + sign * fill["quantity"]
            cash -= sign * fill["notional_base"] + fill["fee_base"]

        if cash < -1e-7 or any(quantity < -1e-8 for quantity in holdings.values()):
            raise ValueError("Ledger contains negative cash or holdings.")

        return max(cash, 0.0), {symbol: quantity for symbol, quantity in holdings.items() if quantity > 1e-8}

    # Value current holdings using supplied prices.
    def get_holdings(self, account_id: int, prices: dict[str, float]) -> dict:

        _, quantities = self.ledger(account_id)

        return {symbol: {"quantity": quantity, "value": quantity * prices[symbol]} for symbol, quantity in quantities.items()}

    # Return available cash and marked equity.
    def get_balance(self, account_id: int, prices: dict[str, float]) -> dict:

        cash, _ = self.ledger(account_id)
        holdings = self.get_holdings(account_id, prices)

        return {"cash": cash, "equity": cash + sum(item["value"] for item in holdings.values()), "currency": "USD"}

    # Return the baseline simulation market rules.
    def get_market_rules(self, symbol: str) -> dict:

        return {"min_notional": 0.0, "precision": None, "tradable": symbol in config.TICKERS}

    # Validate and record one simulated fill without duplicate execution.
    def place_order(self, account_id: int, order: Order) -> int:

        previous = self.connection.execute("SELECT * FROM orders WHERE client_order_id=?", (order.client_order_id,)).fetchone()

        if previous:
            if previous["account_id"] != account_id or previous["symbol"] != order.symbol or previous["side"] != order.side or abs(previous["requested_quantity"] - order.quantity) > 1e-8:
                raise ValueError("Order ID was reused with different instructions.")
            return previous["order_id"]

        account = self.account(account_id)

        if account["status"] != "active" or account["asset_type"] != "stock" or not self.get_market_rules(order.symbol)["tradable"]:
            raise ValueError("Account or asset is not enabled for this paper broker.")

        if order.side not in ("buy", "sell") or not math.isfinite(order.quantity) or not math.isfinite(order.price) or order.quantity <= 0 or order.price <= 0:
            raise ValueError("Invalid paper order.")

        cash, holdings = self.ledger(account_id)
        notional = order.quantity * order.price
        fee = calculate_fee(notional, json.loads(account["strategy_config_json"])["fee_rate"])

        if order.side == "buy" and notional + fee > cash + 1e-8:
            raise ValueError("Insufficient cash including fee.")
        if order.side == "sell" and order.quantity > holdings.get(order.symbol, 0.0) + 1e-8:
            raise ValueError("Insufficient holdings; short selling is disabled.")

        cursor = self.connection.execute("""
            INSERT INTO orders(account_id,rebalance_id,client_order_id,symbol,side,order_type,requested_quantity,quote_currency,estimated_fee,submitted_at,status,updated_at)
            VALUES (?,?,?,?,?,'market',?,'USD',?,?,'filled',?)
        """, (account_id, order.rebalance_id, order.client_order_id, order.symbol, order.side, order.quantity, fee, order.filled_at, utc_now()))
        order_id = cursor.lastrowid
        self.connection.execute("""
            INSERT INTO fills(order_id,execution_id,filled_at,quantity,price,gross_notional,fee_amount,fee_currency,fx_to_base,fee_base,notional_base)
            VALUES (?,?,?,?,?,?,?,'USD',1,?,?)
        """, (order_id, f"paper:{order.client_order_id}", order.filled_at, order.quantity, order.price, notional, fee, fee, notional))

        return order_id

    # Return order status and total confirmed quantity.
    def get_order_status(self, order_id: int) -> dict:

        row = self.connection.execute("""
            SELECT o.status,COALESCE(SUM(f.quantity),0) AS executed_quantity FROM orders o
            LEFT JOIN fills f ON o.order_id=f.order_id WHERE o.order_id=? GROUP BY o.order_id
        """, (order_id,)).fetchone()

        if row is None:
            raise ValueError("Order not found.")

        return dict(row)

    # Return confirmed transactions from a given timestamp.
    def get_transactions(self, account_id: int, since: str) -> list[dict]:

        rows = self.connection.execute("""
            SELECT o.symbol,o.side,f.* FROM fills f JOIN orders o ON f.order_id=o.order_id
            WHERE o.account_id=? AND f.filled_at>=? ORDER BY f.filled_at,f.fill_id
        """, (account_id, since))

        return [dict(row) for row in rows]
