from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd

from services.crypto.bundle import Release, load_release
from services.crypto.environment import COINS, HOUR, ORDER_FIELDS, SpotEnvironment

# Table rows with missing values as None, so templates can show a dash.
def records(frame: pd.DataFrame) -> list[dict]:

    return frame.astype(object).where(frame.notna(), None).to_dict("records")


LABELS = {"B1": "Buy and hold", "B2": "PPO market only", "M1": "PPO + log return", "M2": "PPO + MFE/MAE", "M4": "PPO + triple barrier", "M5": "PPO + trend direction"}


# Replay one policy (or buy-and-hold when policy is None) with costs, and the same actions without costs.
def simulate(frame: pd.DataFrame, columns: list[str], config, policy) -> tuple[pd.DataFrame, pd.DataFrame]:

    if policy is None:  # B1 is a pure buy-and-hold benchmark without the cap, stop-loss or take-profit.
        config = replace(config, max_coin_weight=1.0, stop_loss=0.0, take_profit=0.0)
    net = SpotEnvironment(frame, columns, config)
    gross = SpotEnvironment(frame, columns, replace(config, fee_rate=0, half_spread_rate=0, slippage_rate=0))
    if policy is not None and policy.observation_size != net.observation_size:
        raise ValueError("Saved policy input size differs from the replay environment.")
    observation = net.reset()
    gross.reset()
    entered = False
    while net.cursor < net.end:
        if policy is None:
            action = np.zeros(len(COINS)) if entered else np.ones(len(COINS))
        else:
            action = policy.act(observation)
        observation, info = net.step(action)
        gross.step(action)
        entered = entered or not info["gap_transition"]
    history = pd.DataFrame(net.history)
    history["gross_equity"] = [row["equity"] for row in gross.history]
    orders = pd.DataFrame(net.orders, columns=ORDER_FIELDS)

    return history, orders


# Same measures as notebook 02: daily marks, 365-day annualization, zero risk-free rate.
def metrics_for(history: pd.DataFrame, orders: pd.DataFrame) -> dict:

    equity = history.equity
    marked = history.set_index("timestamp").equity.copy()
    marked.index -= pd.Timedelta(nanoseconds=1)
    daily = marked.resample("D").last().pct_change(fill_method=None).dropna()
    vol = daily.std()
    downside = np.sqrt(np.mean(np.minimum(daily, 0) ** 2)) if len(daily) else np.nan
    years = (history.timestamp.iloc[-1] - history.timestamp.iloc[0]).total_seconds() / (365 * 86400)
    annual = np.expm1(np.log(equity.iloc[-1] / equity.iloc[0]) / years) if years > 0 else np.nan
    drawdown = (equity / equity.cummax() - 1).min()
    reasons = orders.reason.value_counts() if len(orders) else pd.Series(dtype=int)

    return dict(final_usdt=equity.iloc[-1], net_return_pct=100 * (equity.iloc[-1] / equity.iloc[0] - 1), gross_return_pct=100 * (history.gross_equity.iloc[-1] / equity.iloc[0] - 1), annual_return_pct=100 * annual,
                max_drawdown_pct=100 * drawdown, sharpe=daily.mean() / vol * np.sqrt(365) if vol > 0 else np.nan, sortino=daily.mean() / downside * np.sqrt(365) if downside > 0 else np.nan, annual_vol_pct=100 * vol * np.sqrt(365),
                fills=len(orders), fees_usdt=float(orders.fee.sum()), friction_usdt=float(orders.friction_cost.sum()), turnover=float(orders.reference_notional.sum() / equity.mean()),
                mean_invested_pct=100 * (1 - history.cash_weight.mean()), stop_losses=int(reasons.get("stop_loss", 0)), take_profits=int(reasons.get("take_profit", 0)), cap_trims=int(reasons.get("cap", 0)))


def parse_settings(release: Release, start: str | None, end: str | None, capital: str | float | None) -> tuple[pd.Timestamp, pd.Timestamp, float]:

    first, last = release.period
    start_at = pd.Timestamp(start, tz="UTC") if start else first
    end_at = pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1) if end else last
    capital = float(capital) if capital not in (None, "") else float(release.manifest["trading"]["initial_capital"])
    if not first <= start_at < end_at <= last:
        raise ValueError(f"Choose dates between {first:%Y-%m-%d} and {(last - pd.Timedelta(days=1)):%Y-%m-%d} (UTC).")
    if end_at - start_at < pd.Timedelta(days=2):
        raise ValueError("Choose at least two days.")
    if not 100 <= capital <= 1e9:
        raise ValueError("Initial capital must be between 100 and 1,000,000,000 USDT.")

    return start_at, end_at, capital


# Replay every saved policy over the selected holdout window. Results are cached per release and settings.
def run_backtest(start: str | None = None, end: str | None = None, capital: str | float | None = None, release_id: str | None = None) -> dict:

    release = load_release(release_id)
    start_at, end_at, capital = parse_settings(release, start, end, capital)

    return _run(release.folder, release.release_id, start_at, end_at, capital)


@lru_cache(maxsize=8)
def _run(folder, release_id: str, start_at: pd.Timestamp, end_at: pd.Timestamp, capital: float) -> dict:

    release = load_release(release_id)
    config = release.trading_config(initial_capital=capital)
    window = lambda f: f.loc[f.open_time_utc.ge(start_at - HOUR) & f.open_time_utc.lt(end_at)].reset_index(drop=True)
    histories, orders, rows = {}, {}, []
    histories["B1", -1], orders["B1", -1] = simulate(window(release.frame), [], config, None)
    for strategy in release.strategies:
        scaled = window(release.scale(strategy))
        for seed in release.seeds:
            histories[strategy, seed], orders[strategy, seed] = simulate(scaled, release.columns(strategy), config, release.policy(strategy, seed))
    for (strategy, seed), history in histories.items():
        rows.append({"strategy": strategy, "label": LABELS.get(strategy, strategy), "seed": seed, **metrics_for(history, orders[strategy, seed])})
    by_seed = pd.DataFrame(rows)
    b1 = by_seed.loc[by_seed.strategy.eq("B1"), "net_return_pct"].iloc[0]
    b2 = by_seed.loc[by_seed.strategy.eq("B2")].set_index("seed").net_return_pct
    by_seed["excess_b1_pp"] = by_seed.net_return_pct - b1
    by_seed["excess_b2_pp"] = [r.net_return_pct - (b2.mean() if r.strategy == "B1" else b2.get(r.seed, np.nan)) for r in by_seed.itertuples()] if len(b2) else np.nan
    numeric = by_seed.drop(columns=["label", "seed"]).groupby("strategy", sort=False)
    summary = numeric.mean().add_suffix("_mean").join(numeric.std().add_suffix("_std")).reset_index()
    summary.insert(1, "label", summary.strategy.map(lambda s: LABELS.get(s, s)))

    # Mean equity and drawdown per strategy, price indices for the same hours.
    times = histories["B1", -1].timestamp
    equity_chart = {"times": times.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(), "series": []}
    for strategy in ["B1", *release.strategies]:
        curves = pd.concat([h.equity.reset_index(drop=True) for (s, _), h in histories.items() if s == strategy], axis=1)
        drawdown = (curves / curves.cummax() - 1).mean(axis=1) * 100
        equity_chart["series"].append({"strategy": strategy, "label": LABELS.get(strategy, strategy), "equity": curves.mean(axis=1).round(4).tolist(), "drawdown": drawdown.round(4).tolist()})
    closes = window(release.frame)[[f"{c}_close" for c in COINS]]
    equity_chart["prices"] = {c: (closes[f"{c}_close"] / closes[f"{c}_close"].iloc[0] * 100).round(4).tolist() for c in COINS}

    reference = None
    full_period = (start_at, end_at) == release.period and capital == float(release.manifest["trading"]["initial_capital"])
    if full_period and release.reference is not None:
        merged = by_seed.merge(release.reference[["strategy", "seed", "final_usdt"]], on=["strategy", "seed"], suffixes=("", "_notebook"))
        reference = {"compared": len(merged), "max_difference_usdt": float((merged.final_usdt - merged.final_usdt_notebook).abs().max()) if len(merged) else None}

    return {"release": release.manifest, "start": start_at, "end": end_at - pd.Timedelta(days=1), "capital": capital, "hours": len(times) - 1,
            "summary": records(summary), "by_seed": records(by_seed), "chart": equity_chart, "reference": reference,
            "histories": histories, "orders": orders}


# One policy's allocation, cost drag and trades, from an already computed backtest.
def policy_detail(result: dict, strategy: str, seed: int) -> dict:

    key = (strategy, -1 if strategy == "B1" else seed)
    if key not in result["histories"]:
        raise ValueError("Select a strategy and seed from this release.")
    history, orders = result["histories"][key], result["orders"][key]
    trades = orders.sort_values("timestamp", ascending=False).head(100).assign(timestamp=lambda f: pd.to_datetime(f.timestamp).dt.strftime("%Y-%m-%d %H:%M"))

    return {"strategy": strategy, "label": LABELS.get(strategy, strategy), "seed": key[1],
            "chart": {"times": history.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist(), "net": history.equity.round(4).tolist(), "gross": history.gross_equity.round(4).tolist(),
                      "weights": {name: (history[f"{name}_weight"] * 100).round(3).tolist() for name in ["cash", *COINS]}},
            "reasons": orders.reason.value_counts().to_dict(), "trades": records(trades), "trade_count": len(orders)}
