import copy
import hashlib
import json
import math

import exchange_calendars as xcals
import numpy as np
import pandas as pd

import config
from database.connection import utc_now
from services.stock.backtest import rebalance_units
from services.stock.history import aligned_bars, eligible_dates, forecast_origins, historical_model
from services.stock.panel import load_panel
from services.stock.portfolio import optimize_weights


# Freeze the original release, forecasts and adjusted bars for a repeatable simulation.
# Future rows remain server-side; only processed sessions are exposed by the view.
def prepare_snapshot(start: str, end: str, capital: float, horizon: int, fee: float) -> dict:

    if not math.isfinite(capital) or not 1 <= capital <= 1e9 or not math.isfinite(fee) or not 0 <= fee <= 0.02:
        raise ValueError("Enter capital between $1 and $1 billion and a fee between 0 and 2%.")
    if horizon not in config.HORIZONS:
        raise ValueError("Unsupported forecast horizon.")

    panel = load_panel()
    model, settings, cutoff = historical_model(horizon)
    eligible = eligible_dates(panel, cutoff)
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)

    if eligible.empty or start_date not in eligible or end_date not in eligible or start_date >= end_date:
        raise ValueError("Choose two different completed trading dates after the original model cutoff.")

    dates = pd.DatetimeIndex(panel["dates"])
    first, last = int(dates.get_loc(start_date)), int(dates.get_loc(end_date))
    lookback = config.RISK_LOOKBACK
    if first < lookback:
        raise ValueError("Insufficient covariance history.")

    calendar = xcals.get_calendar("XNYS", start=dates[first - lookback] - pd.Timedelta(days=7), end=end_date + pd.Timedelta(days=14))
    expected = calendar.sessions_in_range(dates[first - lookback], end_date)
    expected = pd.DatetimeIndex(expected).tz_localize(None)
    if not dates[first - lookback:last + 1].equals(expected):
        raise ValueError("Historical market data contain missing trading sessions.")

    bars = aligned_bars(panel, ["open", "close"], config.TICKERS + [config.MARKET_TICKER])
    predictions = forecast_origins(panel, model, settings, np.arange(first, last + 1))
    month_ends = [calendar.next_session(date).month != date.month for date in dates[first:last + 1]]
    return {"dates": dates[first:last + 1].strftime("%Y-%m-%d").tolist(),
            "opens": bars["open"][first:last + 1].tolist(),
            "closes": bars["close"][first:last + 1].tolist(),
            "risk_closes": bars["close"][first - lookback:last + 1, :-1].tolist(),
            "lookback": lookback, "predictions": predictions.tolist(), "month_ends": month_ends,
            "tickers": list(config.TICKERS), "capital": capital, "horizon": horizon, "fee": fee,
            "cutoff": cutoff, "release": "original", "window": settings["window"],
            "manifest_sha256": hashlib.sha256((config.STOCK_MODELS / "releases/original/manifest.json").read_bytes()).hexdigest()}


# Each strategy has its own virtual ledger and funding-neutral return index.
def new_ledger(capital: float, count: int) -> dict:

    return {"cash": capital, "units": [0.0] * count, "recorded": capital, "index": 1.0,
            "peak": 1.0, "returns": [], "fees": 0.0, "turnover": 0.0, "flow": 0.0, "drawdown": 0.0}


def market_equity(ledger: dict, prices: list | np.ndarray) -> float:

    return ledger["cash"] + float(np.asarray(ledger["units"]) @ np.asarray(prices))


# Optimize only with the current forecast and the trailing covariance window.
def preview(snapshot: dict, cursor: int) -> list[dict]:

    if cursor >= len(snapshot["dates"]) - 1:
        raise ValueError("There is no remaining execution session in this simulation.")

    prices = np.asarray(snapshot["risk_closes"])[cursor:cursor + snapshot["lookback"] + 1]
    returns = prices[1:] / prices[:-1] - 1
    predictions = np.asarray(snapshot["predictions"][cursor], dtype=np.float32)
    weights = optimize_weights(predictions, returns, horizon=snapshot["horizon"])

    return [{"symbol": symbol, "weight": float(weight), "forecast": float(prediction)}
            for symbol, weight, prediction in zip(snapshot["tickers"], weights, predictions)]


# Keep one decision per close; it is never filled at the signal close.
def schedule(snapshot: dict, state: dict, trigger: str) -> None:

    cursor = state["cursor"]
    if state["pending"] is not None or any(row["signal"] == snapshot["dates"][cursor] for row in state["decisions"]):
        raise ValueError("An allocation is already recorded for this session.")

    decision = {"signal": snapshot["dates"][cursor], "date": snapshot["dates"][cursor + 1] if cursor + 1 < len(snapshot["dates"]) else None,
                "trigger": trigger, "status": "Pending", "weights": preview(snapshot, cursor), "fee": None, "turnover_pct": None}
    state["decisions"].append(decision)
    state["pending"] = len(state["decisions"]) - 1


# Record a closing valuation and preserve the holdings for read-only historical inspection.
def record(snapshot: dict, state: dict) -> None:

    cursor = state["cursor"]
    prices = snapshot["closes"][cursor]
    row = {"date": snapshot["dates"][cursor]}
    for key, ledger in state["ledgers"].items():
        equity = market_equity(ledger, prices[-1:] if key == "spy" else prices[:-1])
        if cursor:
            base = ledger["recorded"] + ledger["flow"]
            if base <= 0 or equity <= 0:
                raise ValueError("A positive portfolio value is required for return calculations.")
            daily_return = equity / base - 1
            ledger["returns"].append(daily_return)
            ledger["index"] *= 1 + daily_return
        else:
            ledger["returns"].append(0.0)
        ledger["recorded"] = equity
        ledger["flow"] = 0.0
        ledger["peak"] = max(ledger["peak"], ledger["index"])
        ledger["drawdown"] = min(ledger["drawdown"], (ledger["index"] / ledger["peak"] - 1) * 100)
        row[key] = equity
        row[key + "_index"] = ledger["index"]
    portfolio = state["ledgers"]["portfolio"]
    row["drawdown"] = (portfolio["index"] / portfolio["peak"] - 1) * 100
    state["chart"].append(row)
    state["holdings_history"].append({"date": row["date"], "cash": portfolio["cash"], "equity": row["portfolio"], "units": portfolio["units"][:]})


def new_state(snapshot: dict) -> dict:

    capital = snapshot["capital"]
    count = len(snapshot["tickers"])
    state = {"cursor": 0, "ledgers": {"portfolio": new_ledger(capital, count), "equal": new_ledger(capital, count), "spy": new_ledger(capital, 1)},
             "pending": None, "decisions": [], "trades": [], "flows": [], "chart": [], "holdings_history": [], "hindsight": False}
    record(snapshot, state)
    return state


# Reuse the automatic backtest's fee-aware fractional-unit execution.
def fill(ledger: dict, prices: np.ndarray, weights: np.ndarray, fee: float) -> tuple[np.ndarray, np.ndarray, float]:

    before = market_equity(ledger, prices)
    cash, units, differences, fees = rebalance_units(ledger["cash"], np.asarray(ledger["units"]), prices, weights, fee)
    turnover = float(np.abs(differences) @ prices / before)
    ledger.update(cash=cash, units=units.tolist(), fees=ledger["fees"] + float(fees.sum()), turnover=ledger["turnover"] + turnover)
    return differences, fees, turnover


# Apply pending orders at the next open; benchmarks use the same decision dates.
def execute(snapshot: dict, state: dict) -> None:

    index = state["cursor"]
    decision = state["decisions"][state["pending"]]
    if decision["date"] != snapshot["dates"][index]:
        raise ValueError("Pending execution date does not match the next trading session.")

    prices = np.asarray(snapshot["opens"][index])
    weights = np.asarray([row["weight"] for row in decision["weights"]])
    ledgers = state["ledgers"]
    differences, fees, turnover = fill(ledgers["portfolio"], prices[:-1], weights, snapshot["fee"])
    for symbol, difference, price, fee in zip(snapshot["tickers"], differences, prices[:-1], fees):
        if abs(difference) > 1e-8:
            state["trades"].append({"date": decision["date"], "signal": decision["signal"], "symbol": symbol, "side": "Buy" if difference > 0 else "Sell",
                                    "quantity": abs(float(difference)), "price": float(price), "fee": float(fee)})
    fill(ledgers["equal"], prices[:-1], np.full(len(weights), 1 / len(weights)), snapshot["fee"])
    if not any(row["status"] == "Filled" for row in state["decisions"]):
        fill(ledgers["spy"], prices[-1:], np.ones(1), snapshot["fee"])
    decision.update(status="Filled", fee=float(fees.sum()), turnover_pct=turnover * 100)
    state["pending"] = None


# Translate a dropdown choice to a session index, never beyond the saved end date.
def advance_target(snapshot: dict, cursor: int, mode: str, count: str = "", date: str = "") -> int:

    dates = snapshot["dates"]
    if mode in ("1", "5", "21", "custom"):
        number = int(count if mode == "custom" else mode)
        if number < 1:
            raise ValueError("Enter a positive number of trading days.")
        target = min(len(dates) - 1, cursor + number)
    elif mode == "date":
        if not date or date <= dates[cursor] or date > dates[-1]:
            raise ValueError("Select a date after the current session and within the simulation range.")
        target = next(index for index in range(cursor + 1, len(dates)) if dates[index] >= date)
    elif mode == "month":
        target = next((index for index in range(cursor + 1, len(dates)) if snapshot["month_ends"][index]), None)
        if target is None:
            raise ValueError("No further month-end is available in this simulation.")
    else:
        raise ValueError("Unsupported advance option.")
    if target <= cursor:
        raise ValueError("The simulation has reached its final session.")
    return target


# Every intermediate session is executed and valued; automatic month-end remains fixed.
def advance(snapshot: dict, state: dict, target: int) -> None:

    if not state["cursor"] < target < len(snapshot["dates"]):
        raise ValueError("Invalid simulation target.")
    for index in range(state["cursor"] + 1, target + 1):
        state["cursor"] = index
        if state["pending"] is not None:
            execute(snapshot, state)
        record(snapshot, state)
        if state["decisions"] and snapshot["month_ends"][index] and index < len(snapshot["dates"]) - 1:
            schedule(snapshot, state, "Automatic month-end")


# Cash changes are effective after the current close. Benchmarks receive matching
# synthetic unit subscriptions/redemptions at that close, not discretionary trades.
def change_funds(snapshot: dict, state: dict, amount: float) -> None:

    cursor = state["cursor"]
    if cursor == len(snapshot["dates"]) - 1 or state["pending"] is not None:
        raise ValueError("Funds cannot change at the final session or while an allocation is pending.")
    if not math.isfinite(amount) or abs(amount) < 0.01 or abs(amount) > 1e9:
        raise ValueError("Enter a valid funding amount of at least $0.01.")
    ledgers = state["ledgers"]
    portfolio = ledgers["portfolio"]
    prices = snapshot["closes"][cursor]
    if portfolio["cash"] + amount < -1e-8:
        raise ValueError("Withdrawals are limited to available cash.")
    equities = {key: market_equity(ledger, prices[-1:] if key == "spy" else prices[:-1]) for key, ledger in ledgers.items()}
    if any(not 0 < equity + amount <= 1e9 for equity in equities.values()):
        raise ValueError("Funding must leave every comparison portfolio positive and at most $1 billion.")
    portfolio["cash"] = max(0.0, portfolio["cash"] + amount)
    portfolio["flow"] += amount
    for key in ("equal", "spy"):
        ledger = ledgers[key]
        factor = (equities[key] + amount) / equities[key]
        ledger["cash"] *= factor
        ledger["units"] = [unit * factor for unit in ledger["units"]]
        ledger["flow"] += amount
    state["flows"].append({"date": snapshot["dates"][cursor], "effective_date": snapshot["dates"][cursor + 1], "amount": amount})


# Summarize TWR, excluding cash flows and using the same 252-session annualization.
def metrics(ledger: dict, equity: float) -> dict:

    returns = np.asarray(ledger["returns"])
    volatility = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    annualized = None
    if len(returns) > 1 and ledger["index"] > 0:
        exponent = math.log(ledger["index"]) * 252 / len(returns)
        if exponent < 700:
            annualized = math.expm1(exponent) * 100
    return {"final_value": equity, "return_pct": (ledger["index"] - 1) * 100, "annualized_pct": annualized,
            "volatility_pct": volatility * math.sqrt(252) * 100 if len(returns) > 1 else None,
            "sharpe": float(returns.mean() / volatility * math.sqrt(252)) if volatility > 0 else None,
            "drawdown_pct": ledger["drawdown"], "fees": ledger["fees"], "turnover_pct": ledger["turnover"] * 100}


# Retrieve only one local simulation; version checks prevent repeated stale submissions.
def load_simulation(connection) -> dict | None:

    row = connection.execute("SELECT * FROM stock_simulation WHERE simulation_id=1").fetchone()
    if row is None:
        return None
    return {"version": row["version"], "snapshot": json.loads(row["snapshot_json"]), "state": json.loads(row["state_json"]),
            "checkpoint": json.loads(row["checkpoint_json"]) if row["checkpoint_json"] else None}


def save_simulation(connection, simulation: dict) -> None:

    connection.execute("""
        INSERT INTO stock_simulation(simulation_id,version,snapshot_json,state_json,checkpoint_json,updated_at)
        VALUES (1,?,?,?,?,?) ON CONFLICT(simulation_id) DO UPDATE SET version=excluded.version,
        snapshot_json=excluded.snapshot_json,state_json=excluded.state_json,
        checkpoint_json=excluded.checkpoint_json,updated_at=excluded.updated_at
    """, (simulation["version"], json.dumps(simulation["snapshot"], allow_nan=False), json.dumps(simulation["state"], allow_nan=False),
          json.dumps(simulation["checkpoint"], allow_nan=False) if simulation["checkpoint"] is not None else None, utc_now()))


def apply_action(simulation: dict, action: str, form) -> None:

    snapshot, state = simulation["snapshot"], simulation["state"]
    if action == "advance":
        target = advance_target(snapshot, state["cursor"], form.get("advance_mode", "1"), form.get("days", ""), form.get("target_date", ""))
        simulation["checkpoint"] = copy.deepcopy(state)
        advance(snapshot, state, target)
    elif action == "undo":
        if simulation["checkpoint"] is None:
            raise ValueError("No advance is available to undo.")
        simulation["state"] = simulation["checkpoint"]
        simulation["state"]["hindsight"] = True
        simulation["checkpoint"] = None
    elif action == "rebalance":
        schedule(snapshot, state, "Manual" if state["decisions"] else "Initialization")
    elif action in ("deposit", "withdraw"):
        amount = float(form.get("amount", "0"))
        if amount <= 0:
            raise ValueError("Enter a positive funding amount.")
        change_funds(snapshot, state, amount if action == "deposit" else -amount)
    else:
        raise ValueError("Unsupported simulation action.")
    simulation["version"] += 1


# Build a public view from observed history only, not the stored future snapshot.
def simulation_view(simulation: dict, inspect: str | None = None, show_preview: bool = False) -> dict:

    snapshot, state = simulation["snapshot"], simulation["state"]
    cursor = state["cursor"]
    dates = snapshot["dates"]
    ledgers = state["ledgers"]
    prices = snapshot["closes"][cursor]
    current = dates[cursor]
    if inspect and inspect not in dates[:cursor + 1]:
        raise ValueError("Choose an already processed session to inspect.")
    history = state["holdings_history"]
    recorded = history[dates.index(inspect)] if inspect else history[-1]
    view_prices = snapshot["closes"][dates.index(recorded["date"])][:-1]
    holdings = [{"symbol": symbol, "quantity": quantity, "price": price, "value": quantity * price,
                 "weight": quantity * price / recorded["equity"] if recorded["equity"] else 0}
                for symbol, quantity, price in zip(snapshot["tickers"], recorded["units"], view_prices) if quantity > 1e-8]
    summary = {key: metrics(ledger, market_equity(ledger, prices[-1:] if key == "spy" else prices[:-1])) for key, ledger in ledgers.items()}
    capital = snapshot["capital"] + sum(row["amount"] for row in state["flows"])
    return {"version": simulation["version"], "current": current, "start": dates[0], "end": dates[-1], "cursor": cursor,
            "total": len(dates), "initial_capital": snapshot["capital"], "observed_dates": dates[:cursor + 1], "next_date": dates[cursor + 1] if cursor + 1 < len(dates) else None,
            "next_month": next((dates[i] for i in range(cursor + 1, len(dates)) if snapshot["month_ends"][i]), None),
            "cutoff": snapshot["cutoff"], "horizon": snapshot["horizon"], "window": snapshot["window"], "fee": snapshot["fee"],
            "cash": ledgers["portfolio"]["cash"], "capital": capital, "profit": summary["portfolio"]["final_value"] - capital,
            "summary": summary["portfolio"], "equal": summary["equal"], "spy": summary["spy"], "chart": state["chart"],
            "decisions": state["decisions"][::-1], "trades": state["trades"][::-1], "flows": state["flows"][::-1],
            "pending": state["decisions"][state["pending"]] if state["pending"] is not None else None,
            "can_rebalance": cursor < len(dates) - 1 and not any(row["signal"] == current for row in state["decisions"]),
            "can_fund": cursor < len(dates) - 1 and state["pending"] is None, "can_undo": simulation["checkpoint"] is not None,
            "hindsight": state["hindsight"], "holdings": holdings, "inspection": recorded,
            "preview": preview(snapshot, cursor) if show_preview else None}
