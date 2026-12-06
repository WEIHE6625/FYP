"""Live BTC, ETH and ADA inputs, fetched on demand and kept in memory only (nothing is written to disk).

Sources and alignment follow the research collection notebook:
- spot candles: Binance spot API (completed candles only);
- perpetual close and quote volume: Binance USD-M futures candles of the same hour or day;
- funding rate: Binance futures, usable 1 minute after each funding event, carried forward up to 36 hours;
- open interest and long/short ratios: Binance daily metrics archives (5-minute rows), and the futures API for days not
  archived yet; a value is usable 10 minutes after its label and carried forward up to 90 minutes;
- on-chain metrics: Coin Metrics community API, usable 48 hours after the observation day, carried forward up to 72 hours.
An hourly row labelled T uses what was available at T + 1 hour; a daily row uses what was available at the day's end.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd

from services.crypto.features import EXTERNAL_FEATURES, MARKET_FEATURES, engineer

SPOT = "https://data-api.binance.vision/api/v3/klines"
FUTURES = "https://fapi.binance.com"
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/metrics/{symbol}/{symbol}-metrics-{day}.zip"
COINMETRICS = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
ONCHAIN = {"AdrActCnt": "onchain_active_addresses", "AdrBalCnt": "onchain_balance_addresses", "TxCnt": "onchain_transaction_count", "TxTfrCnt": "onchain_transfer_count",
           "CapMVRVCur": "onchain_mvrv", "FlowInExUSD": "onchain_exchange_inflow_usd", "FlowOutExUSD": "onchain_exchange_outflow_usd", "FeeTotNtv": "onchain_total_fees_native", "HashRate": "onchain_hash_rate"}
ONCHAIN_AVAILABLE = {"BTC": list(ONCHAIN), "ETH": list(ONCHAIN), "ADA": ["AdrActCnt", "AdrBalCnt", "TxCnt", "TxTfrCnt", "CapMVRVCur", "FeeTotNtv"]}
METRICS = {"sum_open_interest": "deriv_open_interest_base", "sum_open_interest_value": "deriv_open_interest_usdt", "count_toptrader_long_short_ratio": "deriv_top_trader_account_ratio",
           "sum_toptrader_long_short_ratio": "deriv_top_trader_position_ratio", "count_long_short_ratio": "deriv_account_long_short_ratio", "sum_taker_long_short_vol_ratio": "deriv_taker_long_short_volume_ratio"}
# Futures API endpoint -> (archive column, value field, minutes to add to the API timestamp to match the archive label).
METRIC_ENDPOINTS = {"openInterestHist": [("sum_open_interest", "sumOpenInterest", 0), ("sum_open_interest_value", "sumOpenInterestValue", 0)],
                    "topLongShortAccountRatio": [("count_toptrader_long_short_ratio", "longShortRatio", 0)],
                    "topLongShortPositionRatio": [("sum_toptrader_long_short_ratio", "longShortRatio", 0)],
                    "globalLongShortAccountRatio": [("count_long_short_ratio", "longShortRatio", 0)],
                    "takerlongshortRatio": [("sum_taker_long_short_vol_ratio", "buySellRatio", 5)]}
KLINE = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_asset_volume", "number_of_trades", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"]
STEP = {"1h": pd.Timedelta(hours=1), "1d": pd.Timedelta(days=1)}
HISTORY = {"1h": 1000, "1d": 500}  # Candles fetched: enough for 168-step / 90-step windows, indicator warm-up and the recent forecast track.
METRIC_DAYS = {"1h": 12, "1d": 130}  # Days of open-interest and ratio data; older rows are not used by any model input window.


class LiveDataError(RuntimeError):
    pass


_cache: dict = {}
_archives: dict = {}  # (symbol, day) -> 5-minute metrics of a completed day; archives never change.
_locks: dict = {}
_guard = Lock()


def _get(url: str, params: dict | None = None, *, allow_missing: bool = False) -> bytes | None:

    if params:
        url = f"{url}?{urlencode(params)}"
    error = None
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "investment-lab-dashboard"}), timeout=30) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404 and allow_missing:
                return None
            error = exc
            if exc.code not in (418, 429, 500, 502, 503, 504):
                break
        except (URLError, TimeoutError) as exc:
            error = exc
        time.sleep(1 + attempt)
    raise LiveDataError(f"Could not reach {url.split('?')[0]}: {error}")


def _ms(t: pd.Timestamp) -> int:

    return int(t.timestamp() * 1000)


def klines(base: str, symbol: str, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    rows, cursor = [], _ms(start)
    while cursor < _ms(end):
        batch = json.loads(_get(base, {"symbol": symbol, "interval": interval, "startTime": cursor, "endTime": _ms(end) - 1, "limit": 1000}))
        if not batch:
            break
        rows += batch
        cursor = int(batch[-1][0]) + 1
        if len(batch) < 1000:
            break
    frame = pd.DataFrame(rows, columns=KLINE).drop(columns="ignore")
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame["open_time_utc"] = pd.to_datetime(frame.open_time, unit="ms", utc=True)

    return frame.loc[frame.open_time_utc.lt(end)].drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)


def spot_market(symbol: str, frequency: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    frame = klines(SPOT, symbol, frequency, start, end)
    valid = np.isfinite(frame[MARKET_FEATURES].to_numpy(dtype=float)).all(axis=1) & (frame[["open", "high", "low", "close"]] > 0).all(axis=1)
    frame = frame.loc[valid].reset_index(drop=True)
    if len(frame) < 200:
        raise LiveDataError(f"Binance returned too few {frequency} candles for {symbol}.")
    frame["segment_id"] = frame.open_time_utc.diff().ne(STEP[frequency]).cumsum()

    return frame


def funding(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    rows, cursor = [], _ms(start)
    while cursor < _ms(end):
        batch = json.loads(_get(f"{FUTURES}/fapi/v1/fundingRate", {"symbol": symbol, "startTime": cursor, "endTime": _ms(end) - 1, "limit": 1000}))
        if not batch:
            break
        rows += batch
        cursor = int(batch[-1]["fundingTime"]) + 1
        if len(batch) < 1000:
            break
    frame = pd.DataFrame(rows, columns=["fundingTime", "fundingRate"])
    event = pd.to_datetime(pd.to_numeric(frame.fundingTime), unit="ms", utc=True)

    return pd.DataFrame({"available_time_utc": event + pd.Timedelta(minutes=1), "deriv_funding_rate": pd.to_numeric(frame.fundingRate, errors="coerce")})


def onchain(coin: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    metrics = ONCHAIN_AVAILABLE[coin]
    data = json.loads(_get(COINMETRICS, {"assets": coin.lower(), "metrics": ",".join(metrics), "frequency": "1d", "start_time": f"{start:%Y-%m-%d}", "end_time": f"{end:%Y-%m-%d}", "page_size": 10000}))["data"]
    frame = pd.DataFrame(data)
    if frame.empty:
        raise LiveDataError(f"Coin Metrics returned no on-chain data for {coin}.")
    observed = pd.to_datetime(frame.time, utc=True)
    out = pd.DataFrame({"available_time_utc": observed + pd.Timedelta(hours=48)})
    for metric, column in ONCHAIN.items():
        out[column] = pd.to_numeric(frame[metric], errors="coerce") if metric in frame else np.nan

    return out.loc[observed.lt(end)]


def _archive(symbol: str, day: pd.Timestamp) -> pd.DataFrame | None:

    key = (symbol, day)
    if key not in _archives:
        blob = _get(ARCHIVE.format(symbol=symbol, day=f"{day:%Y-%m-%d}"), allow_missing=True)
        if blob is None:
            return None
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            frame = pd.read_csv(archive.open(archive.namelist()[0]))
        frame["label"] = pd.to_datetime(frame.create_time, utc=True)
        _archives[key] = frame[["label", *METRICS]].sort_values("label").reset_index(drop=True)

    return _archives[key]


def _api_metrics(symbol: str, day: pd.Timestamp) -> pd.DataFrame:

    columns = []
    for endpoint, fields in METRIC_ENDPOINTS.items():
        rows = json.loads(_get(f"{FUTURES}/futures/data/{endpoint}", {"symbol": symbol, "period": "5m", "limit": 500, "startTime": _ms(day - pd.Timedelta(minutes=5)), "endTime": _ms(day + pd.Timedelta(days=1)) - 1}))
        for column, field, shift in fields:
            series = pd.Series({pd.Timestamp(r["timestamp"], unit="ms", tz="UTC") + pd.Timedelta(minutes=shift): float(r[field]) for r in rows}, name=column, dtype=float)
            columns.append(series)
    frame = pd.concat(columns, axis=1).rename_axis("label").reset_index()

    return frame.loc[frame.label.ge(day) & frame.label.lt(day + pd.Timedelta(days=1))]


def metrics(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:

    days = pd.date_range(start.floor("D"), end.ceil("D") - pd.Timedelta(days=1), freq="D")
    with ThreadPoolExecutor(max_workers=8) as pool:
        archived = list(pool.map(lambda d: _archive(symbol, d), days))
    frames = [a if a is not None else _api_metrics(symbol, d) for d, a in zip(days, archived)]
    frame = pd.concat(frames, ignore_index=True).sort_values("label").drop_duplicates("label", keep="last")
    # Labels mark the start of the 5-minute period since 2026-06-25; one more 5-minute release delay, as in the research data.
    frame["available_time_utc"] = frame.pop("label") + pd.Timedelta(minutes=10)

    return frame.rename(columns=METRICS)


def _asof(base: pd.DataFrame, events: pd.DataFrame, tolerance: str) -> pd.DataFrame:

    # API timestamps can have different datetime resolutions across pandas versions.
    events = events.assign(available_time_utc=events["available_time_utc"].astype(base["feature_time"].dtype))
    events = events.dropna(subset=["available_time_utc"]).sort_values("available_time_utc").drop_duplicates("available_time_utc", keep="last")

    return pd.merge_asof(base.sort_values("feature_time"), events, left_on="feature_time", right_on="available_time_utc", direction="backward", tolerance=pd.Timedelta(tolerance)).drop(columns="available_time_utc")


def combined(coin: str, frequency: str, end: pd.Timestamp) -> pd.DataFrame:

    symbol = f"{coin}USDT"
    step = STEP[frequency]
    start = end - HISTORY[frequency] * step
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {"market": pool.submit(spot_market, symbol, frequency, start, end), "perp": pool.submit(klines, f"{FUTURES}/fapi/v1/klines", symbol, frequency, start, end),
                "funding": pool.submit(funding, symbol, start - pd.Timedelta(days=3), end), "onchain": pool.submit(onchain, coin, start - pd.Timedelta(days=5), end),
                "metrics": pool.submit(metrics, symbol, end - pd.Timedelta(days=METRIC_DAYS[frequency]), end)}
        parts = {name: job.result() for name, job in jobs.items()}
    frame = parts["market"]
    frame["feature_time"] = frame.open_time_utc + step  # Inputs available when the candle closes.
    frame = _asof(frame, parts["onchain"], "72h")
    frame = _asof(frame, parts["funding"], "36h")
    frame = _asof(frame, parts["metrics"], "90min")
    perp = parts["perp"].rename(columns={"close": "deriv_perp_close", "quote_asset_volume": "deriv_perp_quote_volume"})[["open_time", "deriv_perp_close", "deriv_perp_quote_volume"]]
    frame = frame.merge(perp, on="open_time", how="left").sort_values("open_time").reset_index(drop=True)
    frame["deriv_perp_close"] = frame.deriv_perp_close.mask(frame.deriv_perp_close.le(0))
    for column in ("deriv_perp_quote_volume", "deriv_open_interest_base", "deriv_open_interest_usdt"):
        frame[column] = frame[column].mask(frame[column].lt(0))
    for column in EXTERNAL_FEATURES:
        if column not in frame:
            frame[column] = np.nan

    return frame


# Market rows plus F1 (hourly) or F3 (daily) features for every completed candle, cached in memory until the next candle closes.
def live_frame(coin: str, frequency: str, now: pd.Timestamp | None = None) -> pd.DataFrame:

    end = (now or pd.Timestamp.now(tz="UTC")).floor("h" if frequency == "1h" else "D")
    key = (coin, frequency)
    with _guard:
        lock = _locks.setdefault(key, Lock())
    with lock:
        cached = _cache.get(key)
        if cached is None or cached[0] != end:
            raw = combined(coin, frequency, end)
            features = engineer(raw, frequency)
            features["open_time"] = raw.open_time.to_numpy()
            _cache[key] = (end, features, pd.Timestamp.now(tz="UTC"))
        return _cache[key][1]


def fetched_at(coin: str, frequency: str) -> pd.Timestamp | None:

    cached = _cache.get((coin, frequency))

    return cached[2] if cached else None
