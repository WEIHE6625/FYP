"""Crypto paper trading: every PPO policy of the release trades its own virtual 10,000 USDT portfolio, hour by hour.

A run catches up on every hour since the last one. Each decision uses only candles that had closed at that hour and fills
at the next hourly open, so a late run gives the same result as running on time. Market data is fetched live and kept in
memory; only the portfolios (cash, coins, fills and hourly equity) are stored, in SQLite.
"""
from dataclasses import replace
import json
import math

import numpy as np
import pandas as pd

import config
from database.connection import transaction, utc_now
from services.crypto.backtest import hold_action, records
from services.crypto.bundle import Release, load_release
from services.crypto.environment import COINS, HOUR, LotEnvironment, SpotEnvironment
from services.crypto.forecasts import input_models, models
from services.crypto.live_data import STEP, live_frame

OHLCV = ("open", "high", "low", "close", "volume")
BENCHMARK = ("B1", -1)


def _iso(t: pd.Timestamp) -> str:

    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def scaler(release: Release, strategy: str) -> tuple[list[str], np.ndarray, np.ndarray]:

    saved = json.loads((release.folder / "scalers" / f"{strategy}.json").read_text(encoding="utf-8"))
    if saved["columns"] != release.columns(strategy):
        raise ValueError(f"Saved scaler column order differs for {strategy}.")

    return saved["columns"], np.array(saved["mean"]), np.array(saved["scale"])


def _merge_forecast(market: pd.DataFrame, forecast: pd.DataFrame, cadence: pd.Timedelta) -> pd.DataFrame:

    return pd.merge_asof(market.sort_values("decision_time_utc"), forecast.dropna().sort_values("available_at_utc"), left_on="decision_time_utc",
                         right_on="available_at_utc", direction="backward", tolerance=cadence - pd.Timedelta(nanoseconds=1)).drop(columns="available_at_utc")


# Hourly PPO inputs from live data, for candles opened at or after `since`: the three coins' market observations and
# the strategies' forecasts, each the latest one available when the hourly candle closed (as in the research notebooks).
def policy_frame(release: Release, since: pd.Timestamp, now: pd.Timestamp | None = None) -> pd.DataFrame:

    market = None
    for coin in COINS:
        frame = live_frame(coin, "1h", now)[["open_time_utc", *OHLCV]].rename(columns={k: f"{coin}_{k}" for k in OHLCV})
        market = frame if market is None else market.merge(frame, on="open_time_utc", how="inner")
    market = market.loc[market.open_time_utc.ge(since)].sort_values("open_time_utc").reset_index(drop=True)
    market["decision_time_utc"] = market.open_time_utc + HOUR
    for coin in COINS:
        for k in OHLCV:
            market[f"obs_{coin}_{k}"] = np.log1p(market[f"{coin}_{k}"]) if k == "volume" else np.log(market[f"{coin}_{k}"])
    inputs = input_models(release)
    live_models = None if inputs else models(release)
    for row in release.selection.itertuples():
        model = inputs[row.key] if inputs else live_models[f"{row.coin}_{row.target}_{row.horizon}"]
        frequency = model.spec["frequency"]
        cadence = STEP[frequency]
        source = live_frame(row.coin, frequency, now)
        available = source.open_time_utc + cadence
        positions = np.flatnonzero(available.gt(since + HOUR - cadence).to_numpy())
        names = [f"{row.key}_{c}" for c in model.columns]
        forecast = pd.DataFrame(model.predict(source, positions), columns=names)
        forecast.insert(0, "available_at_utc", available.iloc[positions].to_numpy())
        market = _merge_forecast(market, forecast, cadence)
    used = {key for keys in release.manifest.get("strategy_inputs", {}).values() for key in keys}
    for key, spec in release.manifest.get("kronos", {}).items():
        if key not in used:
            continue
        from services.crypto.kronos import forecast as kronos_forecast  # Loads PyTorch only for Kronos strategies.

        cadence = STEP[spec["frequency"]]
        candles = live_frame(spec["coin"], spec["frequency"], now)
        positions = np.flatnonzero((candles.open_time_utc + cadence).gt(since + HOUR - cadence).to_numpy())
        market = _merge_forecast(market, kronos_forecast(release, key, candles, positions), cadence)
    required = sorted({c for s in release.strategies for c in release.columns(s)})
    missing = sorted(set(required) - set(market.columns))
    if missing:
        raise ValueError(f"Live inputs lack policy columns: {missing[:5]}")

    return market.dropna(subset=required).sort_values("open_time_utc").reset_index(drop=True)


def _row_state(row) -> tuple[float, np.ndarray]:

    return float(row["cash"]), np.array([row["qty_btc"], row["qty_eth"], row["qty_ada"]], dtype=float)


def _empty_lots(release: Release) -> str | None:

    return json.dumps([[None] * release.agent["slots_per_coin"] for _ in COINS]) if release.is_lots else None


# Start the environment from a portfolio's saved state.
def _restore(env: SpotEnvironment, row) -> None:

    if isinstance(env, LotEnvironment):
        env.restore(row["cash"], json.loads(row["lots_json"]) if row["lots_json"] else [[None] * env.slots_per_coin for _ in COINS], row["next_lot_id"] or 1)
    else:
        env.cash, env.qty = _row_state(row)
        env.history = [env.record()]


# The decision for the next open, as buy (share of cash) or sell (share of the coin held) per coin.
def _next_action(env: SpotEnvironment, action: np.ndarray, dead_zone: float) -> dict:

    action = np.where(np.abs(action) <= dead_zone, 0.0, action)
    if not isinstance(env, LotEnvironment):
        return {c: float(a) for c, a in zip(COINS, action)}
    sells = action[len(COINS):].reshape(len(COINS), env.slots_per_coin)
    next_open = env.times[env.cursor] + HOUR
    result = {}
    for i, coin in enumerate(COINS):
        held = sum(lot.quantity for lot in env.lots[i] if lot is not None)
        sold = sum(lot.quantity * sells[i, slot] for slot, lot in enumerate(env.lots[i])
                   if lot is not None and next_open - lot.opened_at >= env.min_hold_hours * HOUR)
        result[coin] = -float(sold / held) if held > 0 and sold > 0 else float(action[i])
    return result


def _mark(env: SpotEnvironment, record: dict, gap: bool) -> tuple:

    return (_iso(record["timestamp"]), record["equity"], record["cash"], record["BTC_weight"], record["ETH_weight"], record["ADA_weight"], int(gap))


# One policy from its saved state through every later candle in the frame. Returns rows to store and the new state.
def advance(release: Release, frame: pd.DataFrame, row, trading) -> dict:

    strategy, seed = row["strategy"], row["seed"]
    last = pd.Timestamp(row["last_candle"])
    rows = frame.loc[frame.open_time_utc.ge(last)].reset_index(drop=True)
    result = {"fills": [], "marks": [], "state": None, "next_action": None}
    if rows.empty:
        return result
    if strategy == "B1":
        columns, policy, config_ = [], None, replace(trading, max_coin_weight=1.0)
        data = rows
    else:
        columns, mean, scale = scaler(release, strategy)
        data = rows.copy()
        data[columns] = ((data[columns].to_numpy(dtype=float) - mean) / scale).astype(np.float32)
        policy, config_ = release.policy(strategy, int(seed)), trading
    if len(data) < 2:  # Nothing has closed since the saved candle: only refresh the decision for the next open.
        data = pd.concat([data, data.assign(open_time_utc=data.open_time_utc + HOUR)], ignore_index=True)
        env = release.environment(data, columns, config_)
        env.reset()
        _restore(env, row)
        entered = bool(row["entered"])
        action = hold_action(env.action_size, entered) if policy is None else policy.act(env.observation())
        result["next_action"] = _next_action(env, action, trading.dead_zone)
        return result
    env = release.environment(data, columns, config_)
    env.reset()
    _restore(env, row)
    if rows.open_time_utc.iloc[0] != last:
        result["marks"].append(_mark(env, env.history[0], True))  # The saved candle is gone from the live window: resume after a gap, no trade across it.
    entered = bool(row["entered"])
    while env.cursor < env.end:
        observation = env.observation()
        action = hold_action(env.action_size, entered) if policy is None else policy.act(observation)
        _, info = env.step(action)
        entered = entered or not info["gap_transition"]
        result["marks"].append(_mark(env, env.history[-1], info["gap_transition"]))
    result["fills"] = [(_iso(o["timestamp"]), o["coin"], o["side"], o["quantity"], o["price"], o["reference_notional"], o["fee"], o["friction_cost"]) for o in env.orders]
    action = hold_action(env.action_size, entered) if policy is None else policy.act(env.observation())
    result["next_action"] = _next_action(env, action, trading.dead_zone)
    result["state"] = dict(last_candle=_iso(rows.open_time_utc.iloc[-1]), cash=env.cash, qty=env.qty.tolist(), entered=int(entered),
                           lots_json=json.dumps(env.saved_lots()) if isinstance(env, LotEnvironment) else None,
                           next_lot_id=env.next_lot_id if isinstance(env, LotEnvironment) else 1)

    return result


def account_id(connection) -> int:

    return connection.execute("SELECT account_id FROM accounts WHERE asset_type='crypto' AND trading_mode='paper'").fetchone()[0]


# Bring every portfolio up to the latest closed candle. Creates the portfolios on the first run.
def update(now: pd.Timestamp | None = None) -> dict:

    release = load_release()
    trading = release.trading_config(initial_capital=config.INITIAL_BALANCE)
    policies = [BENCHMARK, *[(s, int(seed)) for s in release.strategies for seed in release.seeds]]
    with transaction() as connection:
        account = account_id(connection)
        saved = connection.execute("SELECT * FROM crypto_policies WHERE account_id=? AND release_id=?", (account, release.release_id)).fetchall()
    latest_closed = (now or pd.Timestamp.now(tz="UTC")).floor("h") - HOUR
    missing = [p for p in policies if p not in {(row["strategy"], row["seed"]) for row in saved}]
    if missing:
        if saved:  # A strategy added to the release later starts with the others and catches up below.
            start = pd.Timestamp(min(row["started_at"] for row in saved)) - HOUR
        else:
            frame = policy_frame(release, latest_closed - 6 * HOUR, now)
            if frame.empty:
                raise ValueError("No hour with all policy inputs available yet.")
            start = frame.open_time_utc.iloc[-1]
        with transaction(write=True) as connection:
            connection.execute("UPDATE accounts SET strategy='PPO',strategy_config_json=? WHERE account_id=?", (json.dumps({**release.manifest["trading"], "initial_capital": config.INITIAL_BALANCE, "release_id": release.release_id}), account))
            for strategy, seed in missing:
                cursor = connection.execute("""INSERT OR IGNORE INTO crypto_policies(account_id,release_id,strategy,seed,initial_cash,started_at,last_candle,cash,qty_btc,qty_eth,qty_ada,entered,lots_json,next_lot_id)
                                               VALUES (?,?,?,?,?,?,?,?,0,0,0,0,?,1)""", (account, release.release_id, strategy, seed, config.INITIAL_BALANCE, _iso(start + HOUR), _iso(start), config.INITIAL_BALANCE, _empty_lots(release)))
                if cursor.rowcount:
                    connection.execute("INSERT INTO crypto_equity VALUES (?,?,?,?,0,0,0,0)", (cursor.lastrowid, _iso(start + HOUR), config.INITIAL_BALANCE, config.INITIAL_BALANCE))
        with transaction() as connection:
            saved = connection.execute("SELECT * FROM crypto_policies WHERE account_id=? AND release_id=?", (account, release.release_id)).fetchall()
    since = min(pd.Timestamp(row["last_candle"]) for row in saved)
    frame = policy_frame(release, since, now)
    processed = 0
    with transaction(write=True) as connection:
        for row in saved:
            step = advance(release, frame, row, trading)
            if step["state"] is None:
                if step["next_action"] is not None:
                    connection.execute("UPDATE crypto_policies SET next_action_json=? WHERE policy_id=?", (json.dumps(step["next_action"]), row["policy_id"]))
                continue
            connection.executemany("INSERT OR REPLACE INTO crypto_equity VALUES (?,?,?,?,?,?,?,?)", [(row["policy_id"], *mark) for mark in step["marks"]])
            connection.executemany("INSERT INTO crypto_policy_fills(policy_id,filled_at,coin,side,quantity,price,notional,fee,friction) VALUES (?,?,?,?,?,?,?,?,?)", [(row["policy_id"], *fill) for fill in step["fills"]])
            s = step["state"]
            connection.execute("UPDATE crypto_policies SET last_candle=?,cash=?,qty_btc=?,qty_eth=?,qty_ada=?,entered=?,next_action_json=?,lots_json=?,next_lot_id=? WHERE policy_id=?",
                               (s["last_candle"], max(s["cash"], 0.0), *[max(q, 0.0) for q in s["qty"]], s["entered"], json.dumps(step["next_action"]),
                                s["lots_json"], s["next_lot_id"], row["policy_id"]))
            processed = max(processed, len(step["marks"]))

    return {"release_id": release.release_id, "hours": processed, "last_candle": frame.open_time_utc.iloc[-1] if len(frame) else None}


def _drawdown(equity: pd.Series) -> float:

    return float((equity / equity.cummax() - 1).min() * 100) if len(equity) else 0.0


# Everything the portfolio page shows, read from the database only.
# Hourly prices of each coin over the paper period (the open, where fills happen, plus the last close) and one policy's
# fills, for the order chart. Prices come from the saved Binance candles (services.crypto.market_prices).
def _orders(bars: pd.DataFrame, fills: pd.DataFrame, start: pd.Timestamp, last_candle: pd.Timestamp) -> dict:

    bars = bars.assign(open_at=pd.to_datetime(bars.open_at, utc=True))
    prices = {}
    for coin in COINS:
        rows = bars.loc[bars.symbol.eq(f"{coin}USDT") & bars.open_at.between(start, last_candle)].sort_values("open_at")
        times = [*rows.open_at, *rows.open_at.tail(1) + HOUR]
        prices[coin] = {"times": [_iso(t) for t in times], "price": [*rows.open.astype(float), *rows.close.tail(1).astype(float)]}
    fills = fills.sort_values(["filled_at", "fill_id"])
    columns = ["filled_at", "coin", "side", "quantity", "price", "notional", "fee"]

    return {"prices": prices, "fills": [{**row, "filled_at": _iso(pd.Timestamp(row["filled_at"]))} for row in records(fills[columns])]}


def overview(strategy: str | None = None, seed: int | None = None) -> dict:

    release = load_release()
    LABELS = release.labels
    with transaction() as connection:
        account = account_id(connection)
        rows = connection.execute("SELECT * FROM crypto_policies WHERE account_id=? AND release_id=? ORDER BY strategy='B1' DESC,strategy,seed", (account, release.release_id)).fetchall()
        if not rows:
            return {"release": release.manifest, "labels": LABELS, "started": False}
        ids = [r["policy_id"] for r in rows]
        marks = pd.read_sql_query(f"SELECT * FROM crypto_equity WHERE policy_id IN ({','.join('?' * len(ids))}) ORDER BY marked_at", connection, params=ids)
        fills = pd.read_sql_query(f"SELECT * FROM crypto_policy_fills WHERE policy_id IN ({','.join('?' * len(ids))}) ORDER BY filled_at DESC, fill_id DESC", connection, params=ids)
        bars = pd.read_sql_query("SELECT symbol, open_at, open, close FROM crypto_bars WHERE interval='1h'", connection)
    policies = pd.DataFrame([dict(r) for r in rows])
    marks["marked_at"] = pd.to_datetime(marks.marked_at, utc=True)
    last_prices, by_policy = {}, []
    for r in policies.itertuples():
        history = marks.loc[marks.policy_id.eq(r.policy_id)]
        f = fills.loc[fills.policy_id.eq(r.policy_id)]
        latest = history.iloc[-1]
        by_policy.append({"policy_id": r.policy_id, "strategy": r.strategy, "label": LABELS.get(r.strategy, r.strategy), "seed": r.seed, "equity": float(latest.equity), "cash": float(latest.cash),
                          "return_pct": 100 * (latest.equity / r.initial_cash - 1), "drawdown_pct": _drawdown(history.equity), "fills": len(f), "fees": float(f.fee.sum()),
                          "weights": {c: float(latest[f"{c.lower()}_weight"]) for c in COINS}, "qty": {c: getattr(r, f"qty_{c.lower()}") for c in COINS},
                          "next_action": json.loads(r.next_action_json) if r.next_action_json else None})
    by_policy = pd.DataFrame(by_policy)
    summary = []
    for name, group in by_policy.groupby("strategy", sort=False):
        curves = marks.loc[marks.policy_id.isin(group.policy_id)].pivot(index="marked_at", columns="policy_id", values="equity").ffill()
        mean_curve = curves.mean(axis=1)
        summary.append({"strategy": name, "label": LABELS.get(name, name), "seeds": len(group), "equity": float(group.equity.mean()), "return_pct": float(group.return_pct.mean()),
                        "return_std": float(group.return_pct.std()) if len(group) > 1 else None, "drawdown_pct": _drawdown(mean_curve), "fills": float(group.fills.mean()), "fees": float(group.fees.mean()),
                        "invested_pct": float(100 * group.weights.map(lambda w: sum(w.values())).mean())})
    summary = pd.DataFrame(summary)
    ppo = summary.loc[~summary.strategy.isin(["B1", "B2"])]  # Candidates for the default view; B2 is the no-forecast baseline.
    trades_so_far = ppo.fills.sum() > 0 or (ppo.return_pct != 0).any()
    if trades_so_far:
        best = ppo.sort_values("return_pct", ascending=False).strategy.iloc[0]
    else:  # Nothing traded yet: rank by the research holdout.
        holdout = release.reference.loc[~release.reference.strategy.isin(["B1", "B2"])].groupby("strategy").net_return_pct.mean() if release.reference is not None else pd.Series(dtype=float)
        best = holdout.idxmax() if len(holdout) else release.strategies[0]
    strategy = strategy if strategy in set(summary.strategy) else best
    members = by_policy.loc[by_policy.strategy.eq(strategy)]
    seed = seed if seed in set(members.seed) else int(members.seed.iloc[0])

    times = sorted(marks.marked_at.unique())
    chart = {"times": [_iso(pd.Timestamp(t)) for t in times], "series": []}
    for name in summary.strategy:
        ids = by_policy.loc[by_policy.strategy.eq(name), "policy_id"]
        curves = marks.loc[marks.policy_id.isin(ids)].pivot(index="marked_at", columns="policy_id", values="equity").reindex(times).ffill()
        drawdown = (curves / curves.cummax() - 1).mean(axis=1) * 100
        chart["series"].append({"strategy": name, "label": LABELS.get(name, name), "equity": curves.mean(axis=1).round(4).tolist(), "drawdown": drawdown.round(4).tolist()})
    chosen = by_policy.loc[by_policy.strategy.eq(strategy) & by_policy.seed.eq(seed)].iloc[0]
    history = marks.loc[marks.policy_id.eq(chosen.policy_id)]
    detail = {"times": [_iso(t) for t in history.marked_at], "net": history.equity.round(4).tolist(),
              "weights": {"cash": (100 * history.cash / history.equity).round(3).tolist(), **{c: (100 * history[f"{c.lower()}_weight"]).round(3).tolist() for c in COINS}}}
    own = fills.loc[fills.policy_id.eq(chosen.policy_id)]
    detail["orders"] = _orders(bars, own, pd.Timestamp(policies.started_at.min()), pd.Timestamp(policies.last_candle.max()))
    recent = own.merge(by_policy[["policy_id", "seed"]], on="policy_id").head(50)

    valued_at = _iso(pd.Timestamp(policies.last_candle.max()) + HOUR)

    return {"release": release.manifest, "labels": LABELS, "started": True, "started_at": policies.started_at.min(), "valued_at": valued_at, "summary": records(summary),
            "best": best, "ranked_by": "live" if trades_so_far else "holdout", "strategy": strategy, "seed": seed, "seeds": records(members), "chart": chart, "detail": detail,
            "fills": records(recent), "initial_cash": float(policies.initial_cash.iloc[0])}
