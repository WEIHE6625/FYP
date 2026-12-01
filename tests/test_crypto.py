import json
import math

import numpy as np
import pandas as pd
import pytest

import config
from services.crypto import backtest, bundle, forecasts
from services.crypto.bundle import sha256_file
from services.crypto.environment import COINS, SpotEnvironment, TradingConfig
from services.crypto.policy import NumpyPolicy

OHLCV = ("open", "high", "low", "close", "volume")
NO_RULES = TradingConfig(fee_rate=0, half_spread_rate=0, slippage_rate=0, min_trade=0, dead_zone=0)


def market(hours: int = 80, moves: dict | None = None) -> pd.DataFrame:

    frame = pd.DataFrame({"open_time_utc": pd.date_range("2026-09-01", periods=hours, freq="h", tz="UTC"), "feature": np.arange(hours, dtype=float)})
    for coin, price in zip(COINS, (100.0, 20.0, 1.0)):
        for k in OHLCV:
            frame[f"{coin}_{k}"] = price
    for (coin, row), factor in (moves or {}).items():
        frame.loc[row:, [f"{coin}_open", f"{coin}_high", f"{coin}_low", f"{coin}_close"]] *= factor

    return frame


def test_cap_stop_loss_and_take_profit():

    env = SpotEnvironment(market(moves={("BTC", 2): 2.0}), ["feature"], TradingConfig(**{**NO_RULES.__dict__, "max_coin_weight": 0.5}))
    env.reset(); env.step(np.array([1.0, 0, 0]))
    assert math.isclose(env.qty[0] * 100, 500) and math.isclose(env.cash, 500)
    env.step(np.array([1.0, 0, 0]))
    assert math.isclose(env.qty[0] * 200 / env.equity(env.closes[env.cursor]), 0.5) and env.orders[-1]["reason"] == "cap"

    env = SpotEnvironment(market(moves={("BTC", 2): 0.8}), ["feature"], TradingConfig(**{**NO_RULES.__dict__, "stop_loss": 0.05, "stop_cooldown_hours": 24}))
    env.reset(); env.step(np.ones(3)); env.step(np.zeros(3)); env.step(np.zeros(3))
    assert env.qty[0] == 0 and env.orders[-1]["reason"] == "stop_loss"
    env.step(np.array([1.0, 0, 0]))
    assert env.qty[0] == 0  # Re-buy blocked during the cooldown.

    env = SpotEnvironment(market(moves={("BTC", 2): 1.2}), ["feature"], TradingConfig(**{**NO_RULES.__dict__, "take_profit": 0.1, "risk_observation": True}))
    env.reset(); env.step(np.ones(3)); observation, _ = env.step(np.zeros(3))
    held = env.qty[0]
    assert np.allclose(observation[-4:], [0.2, 0, 0, 0], atol=1e-6) and env.observation_size == 1 + 9
    env.step(np.zeros(3)); env.step(np.zeros(3))
    assert math.isclose(env.qty[0], held / 2) and sum(o["reason"] == "take_profit" for o in env.orders) == 1


def test_costs_and_gaps():

    env = SpotEnvironment(market(), ["feature"], TradingConfig())
    env.reset(); env.step(np.ones(3))
    assert math.isclose(env.equity(env.closes[1]), 1000 / (1.0002 * 1.001)) and len(env.orders) == 3
    gap = SpotEnvironment(market().drop(index=1), ["feature"], NO_RULES)
    gap.reset(); gap.step(np.ones(3))
    assert not gap.orders and gap.cash == 1000


def test_numpy_policy_round_trip(tmp_path):

    rng = np.random.default_rng(0)
    policy = NumpyPolicy([(rng.normal(size=(4, 6)), rng.normal(size=4)), (rng.normal(size=(4, 4)), rng.normal(size=4))], (rng.normal(size=(3, 4)) * 5, rng.normal(size=3)))
    policy.save(tmp_path / "p.npz")
    loaded = NumpyPolicy.load(tmp_path / "p.npz")
    x = rng.normal(size=6)
    expected = np.clip(np.tanh(np.tanh(x @ policy.layers[0][0].T + policy.layers[0][1]) @ policy.layers[1][0].T + policy.layers[1][1]) @ policy.action[0].T + policy.action[1], -1, 1)
    assert np.allclose(loaded.act(x), expected, atol=1e-5) and np.all(np.abs(loaded.act(x)) <= 1)
    with pytest.raises(ValueError):
        loaded.act(np.zeros(5))


def test_realized_targets():

    frame = market(30)[["open_time_utc", "BTC_open", "BTC_high", "BTC_low", "BTC_close"]].rename(columns=lambda c: c.replace("BTC_", ""))
    frame.loc[3, ["high", "close"]] = [130.0, 110.0]
    frame.loc[4, "low"] = 90.0
    origin = frame.open_time_utc.iloc[1] + pd.Timedelta(hours=1)  # Candle 1 closed; outcomes use candles 2-4.
    origins = pd.Series([origin, frame.open_time_utc.iloc[-1]])
    assert np.isclose(forecasts.realized(frame, origins, "log_return", 2)[0], math.log(110 / 100))
    assert np.isclose(forecasts.realized(frame, origins, "mfe", 3)[0], 30.0)
    assert np.isclose(forecasts.realized(frame, origins, "mae", 3)[0], 10.0)
    assert np.isnan(forecasts.realized(frame, origins, "log_return", 2)[1])  # Not matured.


@pytest.fixture
def release(tmp_path, monkeypatch):

    folder = tmp_path / "releases" / "test-release"
    (folder / "policies").mkdir(parents=True)
    (folder / "scalers").mkdir()
    rng = np.random.default_rng(1)
    hours = 24 * 6
    frame = market(hours + 1)
    for coin in COINS:
        path = np.exp(np.cumsum(rng.normal(0, 0.01, hours + 1)))
        for k in ("open", "high", "low", "close"):
            frame[f"{coin}_{k}"] *= path
    frame["open_time_utc"] = pd.date_range("2026-08-31 23:00", periods=hours + 1, freq="h", tz="UTC")
    frame["feature"] = rng.normal(size=len(frame))
    trading = {**TradingConfig(max_coin_weight=0.5, stop_loss=0.05, take_profit=0.1, risk_observation=True).__dict__}
    frame.to_csv(folder / "frame.csv.gz", index=False)
    frame.drop(columns="feature").to_csv(folder / "market.csv.gz", index=False)
    pd.DataFrame({"available_at_utc": frame.open_time_utc + pd.Timedelta(hours=1), "key": "BTC_log_return_short", "prediction": rng.normal(0, 0.01, len(frame))}).to_csv(folder / "forecasts.csv.gz", index=False)
    pd.DataFrame([dict(strategy="M1", coin="BTC", target="log_return", group="Short", key="BTC_log_return_short", model="XGBoost", horizon="3h", training_window="Full", feature_set="F1", threshold="", metric="RMSE skill", score=0.1)]).to_csv(folder / "forecast_selection.csv", index=False)
    for strategy in ("B2", "M1"):
        (folder / "scalers" / f"{strategy}.json").write_text(json.dumps({"columns": ["feature"], "mean": [0.0], "scale": [1.0]}))
        for seed in (1, 2):
            NumpyPolicy([(rng.normal(size=(8, 10)), rng.normal(size=8))], (rng.normal(size=(3, 8)), rng.normal(size=3))).save(folder / "policies" / f"{strategy}_seed{seed}.npz")
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    manifest = {"format": 1, "release_id": "test-release", "created_at": "2026-12-01T00:00:00+00:00", "coins": list(COINS), "strategies": ["B2", "M1"], "seeds": [1, 2],
                "columns": {"B2": ["feature"], "M1": ["feature"]}, "trading": trading, "period": {"start": "2026-09-01 00:00:00+00:00", "end_exclusive": "2026-09-07 00:00:00+00:00"},
                "train_start": "2024-09-01", "train_end": "2026-09-01", "files": {name: sha256_file(folder / name) for name in files}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(config, "CRYPTO_RELEASES", folder.parent)
    monkeypatch.setattr(config, "CRYPTO_RELEASE", None)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    bundle._load.cache_clear(); bundle._scaled.cache_clear(); backtest._run.cache_clear()

    return folder


def test_backtest_and_forecast_view(release):

    result = backtest.run_backtest()
    by_seed = pd.DataFrame(result["by_seed"])
    assert set(by_seed.strategy) == {"B1", "B2", "M1"} and len(by_seed) == 5 and result["hours"] == 24 * 6
    frame = pd.read_csv(release / "frame.csv.gz")
    hold = frame[[f"{c}_close" for c in COINS]].iloc[-1].to_numpy() / frame[[f"{c}_open" for c in COINS]].iloc[1].to_numpy()
    b1 = by_seed.loc[by_seed.strategy.eq("B1"), "gross_return_pct"].iloc[0]
    assert math.isclose(b1, 100 * (hold.mean() - 1), rel_tol=1e-9)  # Equal thirds at the first open, then held.
    detail = backtest.policy_detail(result, "M1", 2)
    assert detail["seed"] == 2 and len(detail["chart"]["times"]) == result["hours"] + 1
    short = backtest.run_backtest("2026-09-02", "2026-09-04", "5000")
    assert short["hours"] == 24 * 3 and short["capital"] == 5000
    with pytest.raises(ValueError):
        backtest.run_backtest("2026-08-01", "2026-09-04")

    view = forecasts.forecast_view("BTC", "log_return", "3h")
    assert view["metrics"]["matured"] > 100 and 0 <= view["metrics"]["direction_accuracy"] <= 1 and view["ppo_group"] == "Short"


def test_options_list_only_exported_forecasters(release):

    pd.DataFrame([dict(coin="BTC", target="log_return", horizon=h, key=f"BTC_lr_{h}", model="XGBoost", feature_set="F1", training_window="Full", threshold="", metric="RMSE skill", score=0.1) for h in ("1d", "1h", "6h")]
                 + [dict(coin="ETH", target="mfe", horizon="12h", key="ETH_mfe_12h", model="PatchTST", feature_set="F1", training_window="Full", threshold="", metric="RMSE skill", score=0.1)]).to_csv(release / "dashboard_selection.csv", index=False)
    extra = pd.read_csv(release / "forecasts.csv.gz").assign(prediction=0.0)
    pd.concat([pd.read_csv(release / "forecasts.csv.gz"), *[extra.assign(key=k) for k in ("BTC_lr_1h", "BTC_lr_6h", "ETH_mfe_12h")]]).to_csv(release / "forecasts.csv.gz", index=False)
    manifest = json.loads((release / "manifest.json").read_text())
    manifest["files"] = {name: sha256_file(release / name) for name in [*manifest["files"], "dashboard_selection.csv"]}
    (release / "manifest.json").write_text(json.dumps(manifest))
    bundle._load.cache_clear()
    options = forecasts.forecast_options(bundle.load_release())
    # BTC 1d has no exported predictions, so it is not offered; horizons are ordered by length; the PPO input is tagged.
    assert [(item["horizon"], item["ppo_group"]) for item in options["BTC"]["log_return"]] == [("1h", ""), ("3h", "Short"), ("6h", "")]
    assert options["ETH"] == {"mfe": [{"horizon": "12h", "ppo_group": ""}]} and "ADA" not in options


def test_release_checksum_is_enforced(release):

    with (release / "market.csv.gz").open("ab") as stream:
        stream.write(b"\0")
    bundle._load.cache_clear()
    (release / "manifest.json").touch()
    with pytest.raises(ValueError, match="changed after export"):
        bundle.load_release()


def test_crypto_pages_render(release):

    from app import create_app

    client = create_app().test_client()
    page = client.get("/crypto/backtesting?run=1&strategy=M1&seed=1")
    assert page.status_code == 200 and b"Strategy comparison" in page.data and b"crypto-detail-data" in page.data
    page = client.get("/crypto/prediction?coin=ADA&target=mfe&horizon=30d")  # Unavailable choices fall back to what exists.
    assert page.status_code == 200 and b"Accuracy on matured holdout forecasts" in page.data
