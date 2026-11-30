import math

import numpy as np
import pandas as pd

import config
from services.stock.history import aligned_bars, eligible_dates, forecast_origins, historical_model
from services.stock.panel import load_panel
from services.stock.portfolio import optimize_weights


# Rebalance fractional virtual units and reserve cash for both sides of the fee.
def rebalance_units(cash: float, units: np.ndarray, prices: np.ndarray, weights: np.ndarray, fee_rate: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:

    equity = cash + float(units @ prices)
    target_units = weights * equity * (1 - 2 * fee_rate) / prices
    differences = target_units - units
    fees = np.abs(differences) * prices * fee_rate
    new_cash = cash - float(differences @ prices) - float(fees.sum())

    if new_cash < -1e-7 or np.any(target_units < -1e-9):
        raise ValueError("Simulated allocation would require borrowing or short selling.")

    return max(0.0, new_cash), target_units, differences, fees


# Summarize a complete daily equity history using the starting cash as its baseline.
def summarize_equity(values: list[float], capital: float, fees: float, turnover: float) -> dict:

    equity = np.asarray([capital] + values)
    returns = equity[1:] / equity[:-1] - 1
    peaks = np.maximum.accumulate(equity)
    volatility = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    annualized = float((equity[-1] / capital) ** (252 / len(returns)) - 1)

    return {"final_value": float(equity[-1]), "return_pct": float((equity[-1] / capital - 1) * 100), "annualized_pct": annualized * 100, "volatility_pct": volatility * np.sqrt(252) * 100, "sharpe": float(np.mean(returns) / volatility * np.sqrt(252)) if volatility > 0 else None, "drawdown_pct": float(np.min(equity / peaks - 1) * 100), "fees": fees, "turnover_pct": turnover * 100}


# Simulate a fixed-model strategy independently of current paper accounts.
def run_backtest(start: str, end: str, capital: float, horizon: int, frequency: str, fee_rate: float) -> dict:

    if not math.isfinite(capital) or not 0 < capital <= 1e9 or not math.isfinite(fee_rate) or not 0 <= fee_rate <= 0.02:
        raise ValueError("Capital must be positive and the fee must be between 0 and 2%.")
    if frequency not in ("monthly", "daily") or horizon not in config.HORIZONS:
        raise ValueError("Unsupported backtest settings.")

    panel = load_panel()
    model, settings, cutoff = historical_model(horizon)
    dates = pd.DatetimeIndex(panel["dates"])
    eligible = eligible_dates(panel, cutoff)
    start_date, end_date = pd.Timestamp(start), pd.Timestamp(end)

    if eligible.empty or start_date < eligible[0] or end_date > eligible[-1] or start_date >= end_date:
        raise ValueError("Select a date range within the available out-of-sample history.")

    indices = np.flatnonzero((dates >= start_date) & (dates <= end_date))
    if len(indices) < 2:
        raise ValueError("Select at least two completed trading sessions.")

    # Start with a signal at the first selected close, then use month-end or daily closes.
    origins = np.array([index for index in indices[:-1] if index == indices[0] or frequency == "daily" or dates[index].month != dates[index + 1].month], dtype=int)
    predicted_returns = forecast_origins(panel, model, settings, origins)
    market = aligned_bars(panel, ["open", "close"], config.TICKERS + [config.MARKET_TICKER])
    opens = market["open"]
    closes = market["close"]
    stock_count = len(config.TICKERS)
    returns = closes[1:, :stock_count] / closes[:-1, :stock_count] - 1
    decisions = {}

    # Every allocation sees only the signal day's forecast and past covariance data.
    for index, predictions in zip(origins, predicted_returns):
        weights = optimize_weights(predictions, returns[:index], horizon=horizon)
        decisions[index + 1] = (index, weights, predictions)

    cash, equal_cash, spy_cash = capital, capital, capital
    units = np.zeros(stock_count)
    equal_units = np.zeros(stock_count)
    spy_units = np.zeros(1)
    equal_weights = np.full(stock_count, 1 / stock_count)
    equity_values, equal_values, spy_values = [], [], []
    allocations, trades, chart = [], [], []
    total_fees, total_turnover, equal_fees, equal_turnover, spy_fees, spy_turnover = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    peak = capital

    for index in indices:
        date = dates[index].strftime("%Y-%m-%d")
        open_prices = opens[index, :stock_count]
        close_prices = closes[index, :stock_count]

        if index in decisions:
            origin, weights, predictions = decisions[index]
            pre_equity = cash + float(units @ open_prices)
            cash, units, differences, fees = rebalance_units(cash, units, open_prices, weights, fee_rate)
            turnover = float(np.abs(differences) @ open_prices / pre_equity)
            total_fees += float(fees.sum())
            total_turnover += turnover
            allocations.append({"date": date, "signal": dates[origin].strftime("%Y-%m-%d"), "turnover_pct": turnover * 100, "fee": float(fees.sum()), "weights": [{"symbol": symbol, "weight": float(weight), "forecast": float(prediction)} for symbol, weight, prediction in zip(config.TICKERS, weights, predictions) if weight > 1e-7]})

            for stock_index, difference in enumerate(differences):
                if abs(difference) > 1e-8:
                    trades.append({"date": date, "symbol": config.TICKERS[stock_index], "side": "Buy" if difference > 0 else "Sell", "quantity": abs(float(difference)), "price": float(open_prices[stock_index]), "fee": float(fees[stock_index])})

            equal_pre_equity = equal_cash + float(equal_units @ open_prices)
            equal_cash, equal_units, equal_differences, equal_trade_fees = rebalance_units(equal_cash, equal_units, open_prices, equal_weights, fee_rate)
            equal_fees += float(equal_trade_fees.sum())
            equal_turnover += float(np.abs(equal_differences) @ open_prices / equal_pre_equity)

            # Buy SPY once at the same first execution open, then hold.
            if len(allocations) == 1:
                spy_open = opens[index, -1:]
                spy_cash, spy_units, spy_differences, spy_trade_fees = rebalance_units(spy_cash, spy_units, spy_open, np.ones(1), fee_rate)
                spy_fees += float(spy_trade_fees.sum())
                spy_turnover += float(np.abs(spy_differences) @ spy_open / capital)

        equity = cash + float(units @ close_prices)
        equal_equity = equal_cash + float(equal_units @ close_prices)
        spy_equity = spy_cash + float(spy_units @ closes[index, -1:])
        peak = max(peak, equity)
        equity_values.append(equity)
        equal_values.append(equal_equity)
        spy_values.append(spy_equity)
        chart.append({"date": date, "portfolio": equity, "equal": equal_equity, "spy": spy_equity, "drawdown": (equity / peak - 1) * 100})

    return {"summary": summarize_equity(equity_values, capital, total_fees, total_turnover), "spy": summarize_equity(spy_values, capital, spy_fees, spy_turnover), "equal": summarize_equity(equal_values, capital, equal_fees, equal_turnover), "chart": chart, "allocations": allocations[::-1], "trades": trades[::-1], "cutoff": cutoff, "start": chart[0]["date"], "end": chart[-1]["date"]}
