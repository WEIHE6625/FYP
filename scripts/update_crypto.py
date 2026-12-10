"""Bring the crypto paper portfolios up to the latest closed hourly candle.

Every PPO policy of the active release (and buy and hold) trades its own virtual 10,000 USDT portfolio. Missed hours are
caught up: each decision uses only candles closed at that hour and fills at the next open. It also saves the policy
inputs of every hour after the research holdout, so the backtest page can run "until now". Run any time, e.g. hourly:

    python -m scripts.update_crypto
"""
import time

import pandas as pd

from scripts.jobs import run_job
from services.crypto.paper import update


def main() -> None:

    period = (pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = {}
    print("Updating the crypto paper portfolios...", flush=True)
    ran = run_job("update_crypto", period, lambda: result.update(update()), asset_type="crypto")
    print(f"Crypto paper portfolios: {'processed ' + str(result.get('hours', 0)) + ' hour(s), last candle ' + str(result.get('last_candle')) if ran else 'already up to date for ' + period}.")

    # Inputs after the research holdout, for backtests "until now" (needs no job lock: it only appends to its own file).
    from services.crypto.bundle import load_release
    from services.crypto.extension import extend, last_hour

    release = load_release()
    since = last_hour(release)
    missing = int((pd.Timestamp.now(tz="UTC").floor("h") - since) / pd.Timedelta(hours=1))
    if missing > 0:
        note = " This runs every forecasting model (including Kronos) on each hour, so a long gap such as the first run can take several minutes." if missing > 24 else ""
        print(f"Building backtest inputs for {missing} hour(s) after {since:%Y-%m-%d %H:%M} UTC...{note}", flush=True)
    started = time.monotonic()
    added = extend(release)
    print(f"Backtest inputs after the holdout: added {added} hour(s) in {time.monotonic() - started:.0f} s, saved up to {last_hour(release):%Y-%m-%d %H:%M} UTC.")


if __name__ == "__main__":
    main()
