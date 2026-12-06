import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import config
from services.crypto import backtest, bundle, forecasts, live_data
from services.crypto.bundle import sha256_file
from services.crypto.environment import COINS, SpotEnvironment, TradingConfig
from services.crypto.features import EXTERNAL_FEATURES, MARKET_FEATURES, engineer
from services.crypto.live_models import save_patch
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


def test_coin_cap_applies_to_buys_only():

    capital = NO_RULES.initial_capital
    env = SpotEnvironment(market(moves={("BTC", 2): 2.0}), ["feature"], TradingConfig(**{**NO_RULES.__dict__, "max_coin_weight": 0.5}))
    observation = env.reset()
    assert env.observation_size == 1 + 5 and np.allclose(observation[1:], [1, 0, 0, 0, 1])
    env.step(np.array([1.0, 0, 0]))
    assert math.isclose(env.qty[0] * 100, capital / 2) and math.isclose(env.cash, capital / 2)
    held = env.qty[0]
    observation, _ = env.step(np.array([1.0, 0, 0]))  # The price doubled: BTC is above the cap, so nothing is bought and nothing is sold.
    assert env.qty[0] == held and len(env.orders) == 1 and observation[2] > 0.5
    env.step(np.array([-0.5, 0, 0]))  # Sales are always the policy's own decision.
    assert math.isclose(env.qty[0], held / 2) and env.orders[-1]["side"] == "sell"


def test_retired_rules_are_rejected():

    with pytest.raises(ValueError, match="older stop-loss"):
        TradingConfig.from_saved({**NO_RULES.__dict__, "stop_loss": 0.05})
    assert TradingConfig.from_saved({**NO_RULES.__dict__, "stop_loss": 0.0, "cap_tolerance": 0.05}).max_coin_weight == 1.0


def test_costs_and_gaps():

    env = SpotEnvironment(market(), ["feature"], TradingConfig())
    env.reset(); env.step(np.ones(3))
    assert math.isclose(env.equity(env.closes[1]), 10_000 / (1.0002 * 1.001)) and len(env.orders) == 3
    gap = SpotEnvironment(market().drop(index=1), ["feature"], NO_RULES)
    gap.reset(); gap.step(np.ones(3))
    assert not gap.orders and gap.cash == 10_000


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
    frame["segment_id"] = 1
    frame.loc[3, ["high", "close"]] = [130.0, 110.0]
    frame.loc[4, "low"] = 90.0
    positions = np.array([1, len(frame) - 1])  # Candle 1 closed; outcomes use candles 2-4. The last candle has no future yet.
    assert np.isclose(forecasts.realized(frame, positions, "log_return", 2)[0], math.log(110 / 100))
    assert np.isclose(forecasts.realized(frame, positions, "mfe", 3)[0], 30.0)
    assert np.isclose(forecasts.realized(frame, positions, "mae", 3)[0], 10.0)
    assert np.isnan(forecasts.realized(frame, positions, "log_return", 2)[1])


# Hourly F1 features of a synthetic BTC market, as live_data.live_frame returns them.
def live_features(hours: int = 400, seed: int = 3) -> pd.DataFrame:

    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, hours)))
    raw = pd.DataFrame({"open_time_utc": pd.date_range("2026-11-15", periods=hours, freq="h", tz="UTC"), "segment_id": 1, "open": close * (1 + rng.normal(0, 0.002, hours)), "close": close})
    raw["high"] = raw[["open", "close"]].max(axis=1) * 1.004
    raw["low"] = raw[["open", "close"]].min(axis=1) * 0.996
    raw["volume"] = rng.uniform(10, 20, hours)
    raw["quote_asset_volume"] = raw.volume * close
    raw["number_of_trades"] = rng.integers(100, 200, hours).astype(float)
    raw["taker_buy_base_asset_volume"] = raw.volume / 2
    raw["taker_buy_quote_asset_volume"] = raw.quote_asset_volume / 2
    for column in EXTERNAL_FEATURES:
        raw[column] = np.nan
    raw["deriv_funding_rate"] = 0.0001
    features = engineer(raw, "1h")
    features["open_time"] = (raw.open_time_utc.astype("int64") // 10**6).to_numpy()

    return features


@pytest.fixture
def release(tmp_path, monkeypatch):

    import xgboost

    folder = tmp_path / "releases" / "test-release"
    (folder / "policies").mkdir(parents=True)
    (folder / "scalers").mkdir()
    (folder / "live").mkdir()
    rng = np.random.default_rng(1)
    hours = 24 * 6
    frame = market(hours + 1)
    for coin in COINS:
        path = np.exp(np.cumsum(rng.normal(0, 0.01, hours + 1)))
        for k in ("open", "high", "low", "close"):
            frame[f"{coin}_{k}"] *= path
    frame["open_time_utc"] = pd.date_range("2026-08-31 23:00", periods=hours + 1, freq="h", tz="UTC")
    frame["feature"] = rng.normal(size=len(frame))
    trading = {**TradingConfig(max_coin_weight=0.5).__dict__}
    frame.to_csv(folder / "frame.csv.gz", index=False)
    frame.drop(columns="feature").to_csv(folder / "market.csv.gz", index=False)
    pd.DataFrame({"available_at_utc": frame.open_time_utc + pd.Timedelta(hours=1), "key": "BTC_log_return_short", "prediction": rng.normal(0, 0.01, len(frame))}).to_csv(folder / "forecasts.csv.gz", index=False)
    pd.DataFrame([dict(strategy="M1", coin="BTC", target="log_return", group="Short", key="BTC_log_return_short", model="XGBoost", horizon="3h", training_window="Full", feature_set="F1", threshold="", metric="RMSE skill", score=0.1)]).to_csv(folder / "forecast_selection.csv", index=False)
    for strategy in ("B2", "M1"):
        (folder / "scalers" / f"{strategy}.json").write_text(json.dumps({"columns": ["feature"], "mean": [0.0], "scale": [1.0]}))
        for seed in (1, 2):
            NumpyPolicy([(rng.normal(size=(8, 6)), rng.normal(size=8))], (rng.normal(size=(3, 8)), rng.normal(size=3))).save(folder / "policies" / f"{strategy}_seed{seed}.npz")

    # Live models: an XGBoost regressor and classifier and a small PatchTST encoder on two hourly predictors.
    predictors = ["log_return_1h", "rsi_14h"]
    x = rng.normal(size=(200, 2))
    regressor = xgboost.train({"objective": "reg:squarederror", "max_depth": 2}, xgboost.DMatrix(x, label=x[:, 0] * 0.01, feature_names=predictors), num_boost_round=5)
    regressor.save_model(str(folder / "live" / "BTC_log_return_3h.json"))
    classifier = xgboost.train({"objective": "multi:softprob", "num_class": 3, "max_depth": 2}, xgboost.DMatrix(x, label=rng.integers(0, 3, 200), feature_names=predictors), num_boost_round=5)
    classifier.save_model(str(folder / "live" / "BTC_triple_barrier_1h.json"))
    width, length = 8, 24
    weights = {"positional_embedding": rng.normal(size=(1, 5, width)), "patch_embedding.weight": rng.normal(size=(width, 8)), "patch_embedding.bias": rng.normal(size=width),
               "encoder.layers.0.self_attn.in_proj_weight": rng.normal(size=(3 * width, width)) * 0.3, "encoder.layers.0.self_attn.in_proj_bias": rng.normal(size=3 * width),
               "encoder.layers.0.self_attn.out_proj.weight": rng.normal(size=(width, width)) * 0.3, "encoder.layers.0.self_attn.out_proj.bias": rng.normal(size=width),
               "encoder.layers.0.linear1.weight": rng.normal(size=(16, width)), "encoder.layers.0.linear1.bias": rng.normal(size=16), "encoder.layers.0.linear2.weight": rng.normal(size=(width, 16)),
               "encoder.layers.0.linear2.bias": rng.normal(size=width), **{f"{n}.{k}": (np.ones if k == "weight" else np.zeros)(width) for n in ("encoder.layers.0.norm1", "encoder.layers.0.norm2", "channel_norm") for k in ("weight", "bias")},
               "head.1.weight": np.ones(2 * width), "head.1.bias": np.zeros(2 * width), "head.3.weight": rng.normal(size=(width, 2 * width)), "head.3.bias": np.zeros(width), "head.6.weight": rng.normal(size=(1, width)), "head.6.bias": np.zeros(1)}
    save_patch(folder / "live" / "BTC_log_return_6h.npz", weights, {"context_length": length, "patch_length": 8, "patch_stride": 4, "n_heads": 2, "n_layers": 1}, [0.0, 50.0], [0.01, 10.0], [0.0], [0.001])
    base = dict(coin="BTC", model="XGBoost", feature_set="F1", frequency="1h", training_window="Full", threshold="", metric="RMSE Reduction vs Baseline (%)", score=0.1, predictors=predictors)
    specs = [{**base, "key": "BTC_log_return_3h", "target": "log_return", "horizon": "3h", "hours": 3, "file": "BTC_log_return_3h.json"},
             {**base, "key": "BTC_triple_barrier_1h", "target": "triple_barrier", "horizon": "1h", "hours": 1, "file": "BTC_triple_barrier_1h.json", "class_labels": [-1, 0, 1], "threshold": "TP 1% / SL 1%", "metric": "Macro F1"},
             {**base, "key": "BTC_log_return_6h", "target": "log_return", "horizon": "6h", "hours": 6, "model": "PatchTST", "file": "BTC_log_return_6h.npz", "context_length": length, "clip": 10.0, "normalization": "zero_fill"}]
    (folder / "live" / "models.json").write_text(json.dumps(specs))

    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    manifest = {"format": 1, "release_id": "test-release", "created_at": "2026-12-01T00:00:00+00:00", "coins": list(COINS), "strategies": ["B2", "M1"], "seeds": [1, 2],
                "columns": {"B2": ["feature"], "M1": ["feature"]}, "trading": trading, "period": {"start": "2026-09-01 00:00:00+00:00", "end_exclusive": "2026-09-07 00:00:00+00:00"},
                "train_start": "2024-09-01", "train_end": "2026-09-01", "files": {name: sha256_file(folder / name) for name in files}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(config, "CRYPTO_RELEASES", folder.parent)
    monkeypatch.setattr(config, "CRYPTO_RELEASE", None)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    features = live_features()
    monkeypatch.setattr(forecasts, "live_frame", lambda coin, frequency, now=None: features)  # No network in tests.
    bundle._load.cache_clear(); bundle._scaled.cache_clear(); backtest._run.cache_clear(); forecasts._models.cache_clear()

    return folder


def test_backtest(release):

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


def test_live_forecast_view(release):

    features = live_features()
    last = features.iloc[-1]
    view = forecasts.forecast_view("BTC", "log_return", "3h")
    assert view["made_at"] == last.open_time_utc + pd.Timedelta(hours=1) and view["target_time"] == view["made_at"] + pd.Timedelta(hours=3)
    assert math.isclose(view["implied_price"], last.close * math.exp(view["prediction"])) and view["ppo_group"] == "Short"
    assert view["price"]["currency"] == "USDT"
    assert view["price"]["interval_ms"] == 3600000
    assert view["price"]["dates"][-1] == view["price"]["origin"]
    assert view["price"]["open"][-1] == pytest.approx(last.open)
    assert view["price"]["predicted_price"] == pytest.approx(view["implied_price"])
    assert view["track"]["matured"] == forecasts.TRACK["1h"] - 3 and 0 <= view["track"]["direction_accuracy"] <= 1
    assert "deriv_funding_rate" not in view["missing_inputs"] and view["input_count"] == 2

    classes = forecasts.forecast_view("BTC", "triple_barrier", "1h")
    assert math.isclose(sum(c["probability"] for c in classes["classes"]), 1, rel_tol=1e-6) and [c["label"] for c in classes["classes"]] == ["Take profit", "Hold", "Stop loss"]
    assert classes["price"]["predicted_price"] is None

    patch = forecasts.forecast_view("BTC", "log_return", "6h")
    assert np.isfinite(patch["prediction"]) and len(patch["chart"]["predicted"]) == forecasts.TRACK["1h"]
    with pytest.raises(ValueError):
        forecasts.forecast_view("ETH", "mfe", "3h")


def test_options_list_only_models(release):

    options = forecasts.forecast_options(bundle.load_release())
    assert [(item["horizon"], item["ppo_group"]) for item in options["BTC"]["log_return"]] == [("3h", "Short"), ("6h", "")]
    assert list(options["BTC"]) == ["log_return", "triple_barrier"] and list(options) == ["BTC"]


# Availability rules of the research data: on-chain after 48 hours, metrics 10 minutes after their label, perp by candle.
def test_live_external_alignment(monkeypatch):

    end = pd.Timestamp("2026-11-20", tz="UTC")
    times = pd.date_range(end - pd.Timedelta(hours=300), end - pd.Timedelta(hours=1), freq="h", tz="UTC")
    spot = pd.DataFrame({"open_time_utc": times, "open_time": times.astype("int64") // 10**6, "segment_id": 1, **{c: 1.0 for c in MARKET_FEATURES}})
    perp = pd.DataFrame({"open_time": spot.open_time, "close": 2.0, "quote_asset_volume": 5.0})
    days = pd.date_range("2026-11-01", "2026-11-19", freq="D", tz="UTC")
    onchain = pd.DataFrame({"available_time_utc": days + pd.Timedelta(hours=48), **{c: np.arange(len(days), dtype=float) for c in live_data.ONCHAIN.values()}})
    onchain["available_time_utc"] = onchain["available_time_utc"].astype("datetime64[ms, UTC]")
    labels = pd.date_range(end - pd.Timedelta(hours=3), end, freq="5min", tz="UTC")
    metrics = pd.DataFrame({"available_time_utc": labels + pd.Timedelta(minutes=10), **{c: np.arange(len(labels), dtype=float) for c in live_data.METRICS.values()}})
    monkeypatch.setattr(live_data, "spot_market", lambda *a: spot.copy())
    monkeypatch.setattr(live_data, "klines", lambda *a: perp.copy())
    monkeypatch.setattr(live_data, "funding", lambda *a: pd.DataFrame({"available_time_utc": [pd.Timestamp("2026-11-18 00:00", tz="UTC")], "deriv_funding_rate": [0.5]}))
    monkeypatch.setattr(live_data, "onchain", lambda *a: onchain)
    monkeypatch.setattr(live_data, "metrics", lambda *a: metrics)
    frame = live_data.combined("BTC", "1h", end).set_index("open_time_utc")
    row = frame.loc[pd.Timestamp("2026-11-19 23:00", tz="UTC")]  # Usable at 20 Nov 00:00.
    assert row.onchain_active_addresses == 17  # 18 Nov is the latest day available 48 hours later.
    assert row.deriv_open_interest_usdt == list(labels).index(pd.Timestamp("2026-11-19 23:50", tz="UTC"))
    assert row.deriv_perp_close == 2.0 and np.isnan(row.deriv_funding_rate)  # Funding older than 36 hours is not carried.
    assert np.isnan(frame.loc[pd.Timestamp("2026-11-19 19:00", tz="UTC"), "deriv_open_interest_usdt"])  # Older than the 90-minute tolerance.
    assert frame.loc[pd.Timestamp("2026-11-18 12:00", tz="UTC"), "deriv_funding_rate"] == 0.5
    assert np.isnan(frame.loc[pd.Timestamp("2026-11-17 22:00", tz="UTC"), "deriv_funding_rate"])  # Not yet available at 23:00.


# Catching up in several runs gives exactly the same portfolios as one continuous replay of the same hours.
def test_paper_trading_catch_up_matches_one_replay(release, monkeypatch):

    from dataclasses import replace

    from database.connection import initialize
    from services.crypto import paper

    initialize()
    frame = pd.read_csv(release / "frame.csv.gz")
    frame["open_time_utc"] = pd.to_datetime(frame.open_time_utc, utc=True)
    monkeypatch.setattr(paper, "policy_frame", lambda rel, since, now=None: frame.loc[frame.open_time_utc.ge(since) & frame.open_time_utc.lt(now.floor("h"))].reset_index(drop=True))
    start = frame.open_time_utc.iloc[10]
    paper.update(start + pd.Timedelta(hours=1))  # Portfolios start at the candle opened at `start`, the last closed one.
    paper.update(start + pd.Timedelta(hours=1, minutes=30))  # Nothing new: no change.
    paper.update(start + pd.Timedelta(hours=40))
    paper.update(frame.open_time_utc.iloc[-1] + pd.Timedelta(hours=1, minutes=5))
    view = paper.overview()
    assert view["started_at"] == f"{start + pd.Timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}"

    rel = bundle.load_release()
    window = lambda f: f.loc[f.open_time_utc.ge(start)].reset_index(drop=True)
    config_ = rel.trading_config(initial_capital=config.INITIAL_BALANCE)
    expected = {("B1", -1): backtest.simulate(window(rel.frame), [], config_, None)[0].equity.iloc[-1]}
    for strategy in rel.strategies:
        for seed in rel.seeds:
            expected[strategy, seed] = backtest.simulate(window(rel.scale(strategy)), rel.columns(strategy), config_, rel.policy(strategy, seed))[0].equity.iloc[-1]
    from database.connection import transaction
    with transaction() as connection:
        saved = {(r["strategy"], r["seed"]): r for r in connection.execute("SELECT * FROM crypto_policies")}
        for key, row in saved.items():
            last = connection.execute("SELECT equity,marked_at FROM crypto_equity WHERE policy_id=? ORDER BY marked_at DESC LIMIT 1", (row["policy_id"],)).fetchone()
            assert math.isclose(last["equity"], expected[key], rel_tol=1e-9), key
            assert last["marked_at"] == f"{frame.open_time_utc.iloc[-1] + pd.Timedelta(hours=1):%Y-%m-%dT%H:%M:%SZ}"
        fills = connection.execute("SELECT COUNT(*) FROM crypto_policy_fills").fetchone()[0]
    assert fills > 0 and view["strategy"] in rel.strategies and {row["strategy"] for row in view["summary"]} == {"B1", *rel.strategies}


def test_release_checksum_is_enforced(release):

    with (release / "market.csv.gz").open("ab") as stream:
        stream.write(b"\0")
    bundle._load.cache_clear()
    (release / "manifest.json").touch()
    with pytest.raises(ValueError, match="changed after export"):
        bundle.load_release()


def test_crypto_pages_render(release, monkeypatch):

    from app import create_app
    from database.connection import transaction
    from services.crypto import prediction_grid

    frame = live_features()
    calls = []

    def live(coin, interval, now):
        calls.append((coin, interval))
        return frame

    monkeypatch.setattr(prediction_grid, "live_frame", live)
    monkeypatch.setattr(prediction_grid, "historical_frame", lambda coin, interval: frame)

    client = create_app().test_client()
    page = client.get("/crypto/backtesting?run=1&strategy=M1&seed=1")
    assert page.status_code == 200 and b"Strategy comparison" in page.data and b"crypto-detail-data" in page.data
    assert b'data-reset-chart="crypto-performance"' in page.data
    page = client.get("/crypto/portfolio?source=release")
    assert page.status_code == 200 and b"Crypto portfolio" in page.data and b"scripts.update_crypto" in page.data
    page = client.get("/crypto/prediction?coin=BTC&interval=1h")
    assert page.status_code == 200 and b"Latest forecasts" in page.data and b"Historical forecasts" in page.data
    assert b'name="target"' not in page.data
    assert b'<table>' not in page.data
    assert b'forecast-log_return' not in page.data and b"Log return" not in page.data
    mfe = page.data.split(b'aria-labelledby="forecast-mfe"', 1)[1].split(b"</ol>", 1)[0]
    assert mfe.index(b"Next 3h") < mfe.index(b"Next 6h") < mfe.index(b"Next 12h")
    assert b"Next 1h" not in mfe and b"Unavailable" in mfe
    assert b"XGBoost" not in page.data and b"PatchTST" not in page.data
    assert b"RMSE" not in page.data and b"Macro F1" not in page.data
    assert b'"time_zone": "MYT"' in page.data
    assert b'id="candle-chart-button"' in page.data and b'id="market-price-data"' in page.data
    assert b'href="/crypto/portfolio?source=release"' in page.data
    assert calls == [("BTC", "1h")]
    replay_url = "/crypto/prediction?coin=BTC&interval=1h&mode=historical&origin_myt=2026-11-20"
    page = client.get(f"{replay_url}&origin_hour=08")
    assert page.status_code == 200 and b"Historical replay" in page.data and b"Actual:" in page.data
    assert b"Candle close 2026-11-20 08:00 MYT" in page.data
    assert b'name="origin_myt" type="date" value="2026-11-20"' in page.data
    assert b'type="datetime-local"' not in page.data
    assert b'<option value="08" selected>08:00</option>' in page.data
    assert all(f'>{hour:02d}:00</option>'.encode() in page.data for hour in range(24))
    assert b'"2026-11-20T08:00:00"' in page.data
    replay_chart = json.loads(page.data.split(b'id="market-price-data">', 1)[1].split(b"</script>", 1)[0])
    assert replay_chart["dates"][-1] == "2026-11-20T08:00:00"
    assert all(point["horizon"] == "1h" for point in replay_chart.get("forecast", {}).get("scenario", []))
    assert b'<table>' not in page.data and b'class="forecast-timelines"' in page.data
    assert all(f'<li data-horizon="{horizon}">'.encode() in page.data for horizon in ("1h", "3h", "6h", "12h"))
    assert b"Log return" not in page.data and b"RMSE reduction vs baseline" not in page.data
    assert b"Choose an hour between 00:00 and 23:00 MYT." in client.get(f"{replay_url}&origin_hour=24").data
    assert b"Candle close 2026-11-20 08:00 MYT" in client.get(f"{replay_url}T08:00").data
    assert calls == [("BTC", "1h")]
    page = client.get("/crypto/prediction?coin=ADA&interval=1d")
    assert page.status_code == 200 and b"Forecasts are unavailable for this horizon group." in page.data
    daily = client.get("/crypto/prediction?coin=ADA&interval=1d&mode=historical&origin_myt=2026-11-20")
    assert daily.status_code == 200 and b"Candle close 2026-11-20 08:00 MYT" in daily.data
    assert b'name="origin_hour"' not in daily.data
    page = client.get("/crypto/prediction?source=records")
    assert page.status_code == 200 and b'name="source" value="records"' in page.data
    assert client.get("/crypto/prediction?source=invalid").status_code == 400
    with transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM crypto_policies").fetchone()[0] == 0
        assert connection.execute("SELECT COUNT(*) FROM job_runs WHERE asset_type='crypto'").fetchone()[0] == 0


@pytest.mark.parametrize(("interval", "near", "excursion", "far", "hours"), [
    ("1h", "1h", "6h", "12h", [1, 6, 12]),
    ("1d", "1d", "7d", "30d", [24, 168, 720]),
])
def test_latest_and_historical_prediction_chart(interval, near, excursion, far, hours, monkeypatch, tmp_path):
    from app import create_app
    from routes import crypto
    from services.crypto import prediction_grid

    start = "2026-11-26 22:00" if interval == "1h" else "2026-11-26 00:00"
    frame = pd.DataFrame({"open_time_utc": pd.date_range(start, periods=2, freq=interval, tz="UTC"),
                          "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})
    near_hours, excursion_hours, far_hours = hours

    def model(horizon_hours, prediction, columns=(), threshold=""):
        target = {"p_up": "trend_direction", "p_tp": "triple_barrier"}.get(columns[0] if columns else None, "mfe")

        def predict(inputs, position):
            assert inputs["close"].tolist() == [100] and position.tolist() == [0]
            return np.array([prediction])

        return SimpleNamespace(context=1, spec={"hours": horizon_hours, "threshold": threshold,
                                               "target": target, "frequency": interval},
                               columns=columns, predict=predict)

    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(crypto, "load_release", lambda: SimpleNamespace(
        release_id="test-release", manifest={"train_start": "2024-09-01"}))
    monkeypatch.setattr(prediction_grid, "live_frame", lambda *args: frame)
    monkeypatch.setattr(prediction_grid, "selected_models", lambda *args: {
        ("log_return", near): model(near_hours, [math.log(1.1)]),
        ("mfe", excursion): model(excursion_hours, [5.0]),
        ("mae", excursion): model(excursion_hours, [2.0]),
        ("trend_direction", excursion): model(excursion_hours, [0.32, 0.33, 0.35], ("p_up", "p_neutral", "p_down")),
        ("triple_barrier", near): model(near_hours, [0.1, 0.8, 0.1], ("p_tp", "p_hold", "p_sl"), "TP 1% / SL 1%"),
        ("triple_barrier", excursion): model(excursion_hours, [0.7, 0.2, 0.1], ("p_tp", "p_hold", "p_sl"), "TP 1% / SL 1%"),
        ("log_return", far): model(far_hours, [math.log(0.9)]),
        ("mae", far): model(far_hours, [float("nan")]),
    })

    client = create_app().test_client()
    url = f"/crypto/prediction?coin=BTC&interval={interval}"
    page = client.get(url)
    assert page.status_code == 200
    assert b"Log return" not in page.data
    assert b'<strong class="positive">5.000%</strong>' in page.data
    assert b'<strong class="negative">2.000%</strong>' in page.data
    assert b'<strong class="negative">Down</strong>' in page.data
    assert b'<strong>Hold</strong>' in page.data and b'<strong class="positive">Take profit</strong>' in page.data

    chart = json.loads(page.data.split(b'id="market-price-data">', 1)[1].split(b"</script>", 1)[0])
    origin = (frame.open_time_utc.iat[-1] + pd.Timedelta(interval)).tz_convert("Asia/Kuala_Lumpur").tz_localize(None)
    assert chart["dates"][-1] == origin.isoformat()
    assert chart["time_zone"] == "MYT"
    overlay = chart["forecast"]
    assert "log_return" not in overlay
    assert overlay["mfe"][0]["price"] == pytest.approx(105)
    assert [point["price"] for point in overlay["mae"]] == pytest.approx([98])
    assert overlay["mfe"][0]["date"] == overlay["trend_direction"][0]["date"]
    assert overlay["trend_direction"][0]["probabilities"] == [["Up", 0.32], ["Sideways", 0.33], ["Down", 0.35]]
    assert [point["confidence"] for point in overlay["triple_barrier"]] == pytest.approx([0.8, 0.7])
    scenario = overlay["scenario"]
    if interval == "1h":
        first, *scenario = scenario
        assert first["phase"] == "Hold" and first["price"] == pytest.approx(100)
        assert first["date"] == (origin + pd.Timedelta(hours=1)).isoformat()
    assert [point["phase"] for point in scenario] == ["Take profit", f"Down by {excursion}"]
    assert scenario[0]["price"] == pytest.approx(101)
    assert scenario[1]["price"] == pytest.approx(99.5)  # 35% vs 70% halves the downward move.
    assert scenario[1]["event_confidence"] == pytest.approx(0.7)
    assert scenario[1]["trend_confidence"] == pytest.approx(0.35)
    assert all(point["lower"] <= point["price"] <= point["upper"] for point in scenario)
    assert "scenario_warnings" not in chart
    assert "actual" not in chart

    step = prediction_grid.STEP[interval]
    last_open = frame.open_time_utc.iat[-1]
    later = pd.DataFrame({"open_time_utc": [last_open + step, last_open + 3 * step],
                          "open": [100.0, 150.0], "high": [104.0, 160.0],
                          "low": [99.5, 149.0], "close": [103.0, 155.0], "segment_id": [1, 2]})
    history = pd.concat([frame.assign(segment_id=1), later], ignore_index=True)
    monkeypatch.setattr(prediction_grid, "historical_frame", lambda *args: history)
    replay_url = f"{url}&mode=historical&origin_myt={origin:%Y-%m-%d}"
    if interval == "1h":
        replay_url += f"&origin_hour={origin:%H}"
    replay = client.get(replay_url)
    assert replay.status_code == 200 and b"Historical replay" in replay.data
    assert b"Actual: <strong>Take profit</strong>" in replay.data
    assert b"The dashed line shows the actual closes" in replay.data
    replay_chart = json.loads(replay.data.split(b'id="market-price-data">', 1)[1].split(b"</script>", 1)[0])
    assert replay_chart["dates"] == chart["dates"]
    assert replay_chart["forecast"] == overlay
    assert replay_chart["actual"] == [
        {"date": origin.isoformat(), "price": 100},
        {"date": (origin + step).isoformat(), "price": 103},
    ]

    def missing_history(*args):
        if interval == "1d":
            raise FileNotFoundError("No local snapshot")
        return history.iloc[:1]

    requested_close = last_open + step

    def download_features(coin, frequency, end):
        assert (coin, frequency, end) == ("BTC", interval, requested_close)
        return frame.assign(segment_id=1)

    def download_outcomes(source, symbol, frequency, start, end):
        assert symbol == "BTCUSDT" and end > requested_close
        if frequency == interval:
            assert start == requested_close
            return later
        assert interval == "1d" and frequency == "1h"
        return later.iloc[:0]

    monkeypatch.setattr(prediction_grid, "historical_frame", missing_history)
    monkeypatch.setattr(prediction_grid, "live_frame", download_features)
    monkeypatch.setattr(prediction_grid, "klines", download_outcomes)
    reconstructed = client.get(replay_url)
    assert reconstructed.status_code == 200
    assert b"Forecast reconstructed on request" in reconstructed.data
    downloaded_chart = json.loads(reconstructed.data.split(b'id="market-price-data">', 1)[1].split(b"</script>", 1)[0])
    assert downloaded_chart == replay_chart

    def unavailable_outcomes(*args):
        raise RuntimeError("Price feed unavailable")

    monkeypatch.setattr(prediction_grid, "klines", unavailable_outcomes)
    reconstructed = client.get(replay_url)
    assert b"Some later candles could not be fetched" in reconstructed.data
    downloaded_chart = json.loads(reconstructed.data.split(b'id="market-price-data">', 1)[1].split(b"</script>", 1)[0])
    assert downloaded_chart["forecast"] == overlay and "actual" not in downloaded_chart


def test_scenario_path_keeps_hold_flat_and_rejects_barrier_conflicts():
    from services.crypto.prediction_grid import _scenario_path

    origin = pd.Timestamp("2026-12-01T00:00:00Z")
    base = {
        "mae": {"value": 2.0, "hours": 7 * 24},
        "trend_direction": {"label": "Up", "confidence": 0.8},
        "triple_barrier": {"label": "Hold", "confidence": 0.5, "threshold": "TP 1% / SL 1%"},
    }
    points, warnings = _scenario_path(100, origin, "1d", {"7d": {**base, "mfe": {"value": 5.0, "hours": 7 * 24}}})
    assert not warnings
    assert points[0]["phase"] == "Hold" and points[0]["price"] == pytest.approx(100)
    assert points[1]["phase"] == "Up by 7d" and 100 < points[1]["price"] <= 105

    conflict = {**base, "triple_barrier": {**base["triple_barrier"], "label": "Take profit"}}
    points, warnings = _scenario_path(100, origin, "1d", {"7d": {**conflict, "mfe": {"value": 0.5, "hours": 7 * 24}}})
    assert not points
    assert warnings == ["7d: take-profit prediction exceeds the MFE bound."]


@pytest.mark.parametrize(("label", "price"), [("Take profit", 101), ("Hold", 100), ("Stop loss", 99)])
def test_scenario_path_uses_independent_1h_barrier_and_3h_trend(label, price):
    from services.crypto.prediction_grid import _scenario_path

    origin = pd.Timestamp("2026-12-06T00:00:00Z")
    hold = {"label": "Hold", "confidence": 0.393, "threshold": "TP 1% / SL 1%"}
    forecasts = {
        "1h": {"triple_barrier": {**hold, "label": label}},
        "3h": {"mfe": {"value": 2, "hours": 3}, "mae": {"value": 1, "hours": 3},
               "trend_direction": {"label": "Up", "confidence": 0.355}},
        "6h": {"mfe": {"value": 3, "hours": 6}, "mae": {"value": 2, "hours": 6},
               "trend_direction": {"label": "Down", "confidence": 0.339}, "triple_barrier": hold},
    }
    points, warnings = _scenario_path(100, origin, "1h", forecasts)
    assert not warnings
    at_one, at_three, hold_point, at_six = points
    assert at_one["date"] == (origin + pd.Timedelta(hours=1)).isoformat()
    assert at_one["phase"] == label and at_one["price"] == pytest.approx(price)
    assert "trend" not in at_one and "lower" not in at_one
    assert at_three["date"] == (origin + pd.Timedelta(hours=3)).isoformat()
    assert at_three["phase"] == "Up by 3h" and at_three["price"] == pytest.approx(100.44375)
    assert at_three["trend_confidence"] == pytest.approx(0.355) and "event" not in at_three
    assert hold_point["phase"] == "Hold" and hold_point["price"] == at_three["price"]
    assert at_six["phase"] == "Down by 6h" and at_six["lower"] <= at_six["price"] < 100

    if label == "Take profit":
        forecasts["3h"]["mfe"]["value"] = 0.5
        points, warnings = _scenario_path(100, origin, "1h", forecasts)
        assert points[0]["price"] == pytest.approx(101)
        assert points[1]["break_before"] and 100 < points[1]["price"] <= 100.5
        assert "1h barrier point lies outside" in warnings[0]
