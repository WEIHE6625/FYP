# Investment Lab

A local web application for stock return forecasting, historical portfolio backtesting and paper trading, plus a historical replay of the crypto forecasting models and PPO trading policies. All trades are simulated using virtual money.

## Contents

- [Installation](#1-installation)
- [Start the application](#2-start-the-application)
- [Stock prediction](#3-stock-prediction)
- [Stock backtesting](#4-stock-backtesting)
- [Crypto prediction and backtesting](#5-crypto-prediction-and-backtesting)
- [Current paper trading](#6-current-paper-trading)
- [Commands](#7-command-reference)
- [Troubleshooting](#8-troubleshooting)

## 1. Installation

### Requirements

| Requirement | Purpose |
| --- | --- |
| Python 3.12 (recommended) | Run the application and models |
| VS Code or a terminal | Execute commands |
| Web browser | Open the application |
| Internet connection | Install packages, load Plotly charts and retrieve current market data |

SQLite is included with Python. No separate database server, GPU, Kaggle account or Node.js installation is required.

### Prepare the application folder

Open the folder containing `app.py` and `requirements.txt` in VS Code. All commands below should be executed from that folder in a PowerShell terminal.

The following files must be available for historical stock forecasting and backtesting:

```text
FYP/
├── app.py
├── config.py
├── requirements.txt
├── data/
│   └── stock/
│       ├── raw/
│       │   ├── stock_prices.csv
│       │   ├── model_tickers.json
│       │   └── stock_manifest.json
│       └── processed/
│           ├── panel_features.npz
│           └── feature_list.csv
└── models/
    └── stock/
        └── releases/
            └── original/
                ├── manifest.json
                ├── return_1d/
                ├── return_5d/
                ├── return_21d/
                ├── return_63d/
                ├── return_126d/
                └── return_252d/
```

Each `return_*` folder contains its trained `model.json` and corresponding `settings.json`. Keep the supplied files and their folder names unchanged. If the historical CSV is named `stock_price.csv`, rename it to `stock_prices.csv`.

The crypto pages need one exported crypto release (about 85 MB, mostly the XGBoost models):

```text
FYP/
└── models/
    └── crypto/
        └── releases/
            └── 20261201T134615_847369Z__20261201T150241_884321Z/
                ├── manifest.json            (settings and a checksum for every file)
                ├── frame.csv.gz             (scaled policy inputs, hourly)
                ├── market.csv.gz            (BTC, ETH and ADA hourly OHLCV)
                ├── forecasts.csv.gz         (holdout forecasts that fed the PPO policies)
                ├── forecast_selection.csv   (the 30 models whose forecasts feed the PPO policies)
                ├── dashboard_selection.csv  (the best model for every coin, target and horizon)
                ├── live/                    (those 90 models for live forecasts: XGBoost files and PatchTST as NumPy arrays)
                ├── reference_metrics.csv    (notebook 02 results, for the replay check)
                ├── policies/                (15 PPO actors as NumPy arrays)
                └── scalers/                 (input scaling per strategy)
```

To use a release from the shared drive, extract its ZIP into `models\crypto\releases` so that `models\crypto\releases\<release_id>\manifest.json` exists. Do not edit or rename files inside it: every file's checksum is verified when the app loads it. Without a crypto release, the crypto pages explain what to add and the stock pages still work.

### Create and activate the virtual environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If `.venv` already exists, only run the activation command. The terminal should display `(.venv)` before the current directory.

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Check the installation

```powershell
python -m pytest -q
```

Resolve any failing tests before proceeding. The test suite checks core application logic and historical simulation behavior.

## 2. Start the application

```powershell
python app.py
```

Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser. The application creates `data/investment.db` automatically on first launch unless a different database path has been configured.

Keep the terminal open while using the website. Press `Ctrl+C` to stop the server. To run another command while the website is open, create a second terminal in the same folder and activate `.venv` again.

### Navigation

| Page | What to do |
| --- | --- |
| [Dashboard](http://127.0.0.1:5000/) | View paper account balances, valuation dates and recent jobs |
| [Stock prediction](http://127.0.0.1:5000/stock/prediction) | View historical or current stock forecasts |
| [Stock portfolio](http://127.0.0.1:5000/stock/portfolio) | Inspect current simulated holdings, allocations and trades |
| [Stock backtesting](http://127.0.0.1:5000/stock/backtesting) | Run historical portfolio simulations |
| [Crypto prediction](http://127.0.0.1:5000/crypto/prediction) | Forecast BTC, ETH and ADA for the next hours or days from the latest market data |
| [Crypto portfolio](http://127.0.0.1:5000/crypto/portfolio) | Follow every PPO strategy paper trading BTC, ETH and ADA hourly from live data |
| [Crypto backtesting](http://127.0.0.1:5000/crypto/backtesting) | Replay the trained PPO trading policies on the holdout |
| [Data & model status](http://127.0.0.1:5000/status) | Check market data coverage, active model releases and job history |

Use the theme button in the sidebar to switch between light and dark mode. Crypto prediction and Crypto portfolio run the trained models on live market data; Crypto backtesting replays the research holdout.

> **First demonstration:** Start with historical stock prediction and backtesting. Both use the supplied local data and trained models directly. You do not need to activate a model release, retrieve new data or wait for future trading sessions to obtain historical results.

## 3. Stock prediction

### Historical prediction

1. Open **Stock prediction** from the sidebar.
2. Select a stock and forecast horizon.
3. Set **Prediction mode** to `Historical`.
4. Choose a completed trading date in **Forecast origin**.
5. Click **View forecast**.

Example settings for a forecast whose outcome is already available in the supplied historical dataset:

| Setting | Value |
| --- | --- |
| Stock | AAPL |
| Forecast horizon | 126 trading days |
| Forecast origin | 2024-01-02 |
| Prediction mode | Historical |

[Open this example in the running application](http://127.0.0.1:5000/stock/prediction?symbol=AAPL&horizon=126&origin=2024-01-02&mode=historical).

Historical predictions use the fixed original XGBoost release. The earliest eligible origin in the supplied dataset is `2024-01-02`, after the model's training cutoff. Do not select an earlier date, weekend or market holiday. If the target date is beyond the available data, the actual return remains pending.

### Forecast horizons

| Trading days | Approximate period |
| ---: | --- |
| 1 | Next trading day |
| 5 | 1 week |
| 21 | 1 month |
| 63 | 3 months |
| 126 | 6 months |
| 252 | 1 year |

The horizon counts exchange trading sessions, not calendar days.

### Read the results

| Field | Meaning |
| --- | --- |
| Predicted return | Estimated cumulative return from origin to target |
| Actual return | Observed cumulative return, when the target date has passed and data are available |
| Absolute error | Absolute difference between predicted and actual returns, in percentage points |
| Direction | Predicted up/down/neutral movement, or correctness when the outcome is available |
| MAE / RMSE | Average absolute error / root mean squared error |
| Directional accuracy | Percentage of matured forecasts with matching predicted and actual signs |

Historical forecast history contains up to 12 recent origins ending at the selected date. Its metrics summarize only matured forecasts in that displayed history, not the entire research dataset.

### Switch chart type

Select **Line** for observed adjusted closing prices or **Candlestick** for observed adjusted open, high, low and close prices. Hover over the chart to inspect values and use Plotly's zoom controls to examine a smaller period.

The shaded area identifies the forecast window. The dashed connector joins the origin price to the implied target price. It is a visual guide, **not a daily price forecast**. Each XGBoost model predicts one cumulative return for its horizon, not a sequence of future prices or candles. Actual prices after the origin are displayed only where observed; they are not used as forecast inputs. If the predicted return implies a nonpositive target price, the chart omits that endpoint.

## 4. Stock backtesting

Use this page to simulate previous trades and obtain historical portfolio results without waiting for real time to pass.

### Run a backtest

Open **Stock backtesting**, enter the settings below and click **Run backtest**.

| Setting | Example / default |
| --- | --- |
| Start date | 2024-01-02 |
| End date | 2025-12-31 |
| Initial capital (USD) | 10,000 |
| Forecast horizon | 126 trading days |
| Rebalancing | Monthly |
| Fee (%) | 0.10 |

[Run the default backtest in the application](http://127.0.0.1:5000/stock/backtesting?start=2024-01-02&end=2025-12-31&capital=10000&horizon=126&frequency=monthly&fee=0.10&run=1).

Dates must fall within the available out-of-sample history, and the selected range must contain at least two completed trading sessions. All six forecast horizons and daily or monthly rebalancing are supported. The fee field accepts values from `0` to `2` percent; enter `0.10` for a 0.10% fee, not `0.001`.

### How the simulation operates

The portfolio begins in cash. The first allocation is calculated at the first selected session's close and executed at the next session's open. Later allocation decisions follow the selected rebalancing frequency. Each decision uses the fixed trained model and historical information available by the signal date.

The portfolio optimizer uses Maximum Sharpe, a 20% maximum target weight per stock, a 252-trading-day covariance lookback and a zero risk-free rate. Positions are long-only fractional virtual units, with a cash reserve for fees. Costs apply to opening trades and later rebalances. Remaining holdings are valued at the final close, not forcibly liquidated.

### Compare results

| Output | What it shows |
| --- | --- |
| Final portfolio value | Cash plus the value of holdings at the end |
| Cumulative return | Overall gain or loss relative to initial capital |
| Annualized return and volatility | Annualized performance and variability |
| Sharpe ratio | Annualized risk-adjusted return |
| Maximum drawdown | Largest decline from a previous portfolio peak |
| Portfolio chart | Strategy performance compared with SPY and equal weight |
| Historical allocations | Signal dates, execution dates, target weights, turnover and fees |
| Simulated trades | Latest 100 simulated fills; all fills contribute to performance |

SPY buy-and-hold and equal weight begin at the same first execution open as the optimized portfolio. Equal weight follows the chosen rebalancing frequency.

Try another horizon or rebalancing frequency and run the backtest again to compare outcomes. A 126-day forecast horizon does not require holding each allocation for six months; monthly rebalancing still makes decisions every month.

> [!NOTE]
> Backtests use the stored adjusted historical data and the fixed original model release. They do not retrain models, save trades to the current paper account or change its $10,000 starting balance. Results are calculated on demand, not a reconstruction of historical data-provider snapshots.

## 5. Crypto prediction and backtesting

**Crypto prediction** runs the trained forecasting models on the latest completed candles, fetched live. **Crypto portfolio** paper trades every PPO strategy hour by hour from the same live data. **Crypto backtesting** replays the PPO trading policies on the research holdout, hourly BTC, ETH and ADA from **1 September to 30 November 2026**. Every forecast and every trade comes from the trained models; nothing is generated at random. The models are not retrained, and backtests never change the paper portfolios.

The current release is `20261201T134615_847369Z__20261201T150241_884321Z`: PPO training run `20261201T134615_847369Z` evaluated by notebook 02 simulation `20261201T150241_884321Z`. When the app loads it, the replay is checked against notebook 02 and the backtest page reports the largest difference (below 0.001 USDT).

### Crypto prediction

1. Open **Crypto prediction** from the sidebar.
2. Select a coin, a forecast target and a horizon. The page shows the forecast for the next horizon, made from the latest completed candle.

The page needs an internet connection. It fetches, for the selected coin:

| Data | Source |
| --- | --- |
| Hourly and daily candles | Binance spot API |
| Perpetual futures close and volume, funding rate | Binance USD-M futures API |
| Open interest and long/short ratios | Binance daily metrics archives; the futures API for today, which is not archived yet |
| On-chain metrics | Coin Metrics community API |

The data is kept in memory only; nothing is saved to disk. It is fetched again once a new candle has closed: every hour for hourly models (F1/F2 features), after each UTC day for daily models (F3/F4). The first forecast for a coin takes a few seconds; a daily model can take about 10 seconds because it reads 130 days of futures archives.

The features are computed with the same formulas and availability rules as the research data. For example, an on-chain value is used 48 hours after its day, and open interest 10 minutes after its 5-minute period. They were checked against the collected September–November data and match it. Today's long/short account ratios come from the API, which rounds them to 4 decimals.

The forecast panel shows:

- **Log return**: the predicted log return over the horizon, the percentage change and the implied price.
- **MFE / MAE**: the expected largest rise or fall within the horizon, in %, and the price level it implies.
- **TP / Hold / SL and trend direction**: the class probabilities and the most likely class.
- The model, its features and training window, its validation score, and which of its inputs are missing at this candle (for example, Coin Metrics has no exchange-flow or hash-rate data for ADA; the models were trained with these missing too).

Below, the same model is re-run on the last 72 hours (hourly models) or 60 days (daily models) of closed candles. Once a forecast's horizon has passed, it is compared with what happened (RMSE, MAE and, for log return, the share of correct directions).

Each of the 90 coin, target and horizon combinations uses its best validation model: the highest RMSE reduction against the baseline for regression targets, the highest macro-F1 for classification targets, over every model, feature set and training window in the validation results (`FYP_Final_Results.xlsx`). 78 are XGBoost and 12 are PatchTST.

| Target | Meaning | Horizons |
| --- | --- | --- |
| Log return | `ln(close[t+h] / close[t])` | 1h, 6h, 12h, 1d, 7d, 30d |
| MFE | Largest rise above the origin close within the horizon, in % | 3h, 6h, 12h, 1d, 7d, 30d |
| MAE | Largest fall below the origin close within the horizon, in % | 3h, 6h, 12h, 1d, 7d, 30d |
| TP / Hold / SL | Which of the take-profit or stop-loss barrier is touched first, or neither | 1h, 6h, 12h, 1d, 7d, 30d |
| Trend direction | Up, sideways or down over the horizon | 3h, 6h, 12h, 1d, 7d, 30d |

These are the horizons the models were trained on; MFE, MAE and trend direction have no 1h model. Thirty of these models also feed the PPO policies: for each coin and target, the best model in the Short (1h–12h) and in the Long (1d–30d) horizon group. The page marks them with their group.

Three combinations use the next-best model because the top model's saved weights are not available locally:

| Combination | Best validation model | Used instead |
| --- | --- | --- |
| BTC MAE 7d | Chronos-2 (fine-tuned), Full F3, 0.0617 | XGBoost, Partial F3, 0.0066 |
| ADA TP / Hold / SL 30d | PatchTST, Full F3, 0.3313 | XGBoost, Full F3, 0.3228 |
| ADA log return 1d | PatchTST, Full F4, 0.0012 | XGBoost, Full F3, −0.0011 |

Some models give almost the same value at every candle, for example BTC log return 1h, 6h and 12h (PatchTST) and ETH log return 7d (XGBoost). These are the models' real outputs.

The app runs PatchTST in NumPy, so it does not need PyTorch. When the release is exported, every model is checked against the research notebooks' forecasts on the holdout. XGBoost and the log-return PatchTST models match within 1e-6. The other PatchTST models are within 1e-3, the float32 rounding of the original PyTorch run.

### Crypto portfolio (paper trading)

Open **Crypto portfolio**. Every PPO policy of the release trades its own virtual 10,000 USDT portfolio: the five strategies (B2, M1, M2, M4, M5), each with its three trained seeds, plus equal-weight buy and hold (B1) as the benchmark. That makes 16 portfolios, all started at the same hour.

Every hour, each policy:

1. sees the candle that has just closed, the forecasts of its candidate models (as on Crypto prediction) and its own cash and coins;
2. decides, for each coin, what share of the coin to sell or of the cash to buy with;
3. fills at the next hourly open.

Costs and rules are the same as in the backtest: 0.10% fee, 0.02% spread and slippage, no order below 10 USDT, and no buy that lifts one coin above 50% of the portfolio.

**When it runs.** Nothing needs to run every hour. Opening the page, or running the command below, catches every portfolio up to the latest closed hour. Missed hours are processed in order, each using only the candles that had closed by then, so the result is the same as running on time. The first run starts the portfolios at the latest closed hour. Catching up is limited to the live data window, about four weeks; hours older than that are skipped with no trades, and the portfolios continue from there.

```powershell
python -m scripts.update_crypto
```

**What the page shows.**

| Section | Contents |
| --- | --- |
| Selected strategy | Mean value, return and drawdown over its seeds, against buy and hold. The default is the best strategy by mean return so far; before anything has traded, it is the best on the research holdout (M1) |
| All strategies | Value, return, spread across seeds, maximum drawdown, share invested, fills and fees, with the mean equity and drawdown charts |
| Seeds | Each seed's value, cash and coin weights and quantities, and its next action, which fills at the next hourly open |
| Seed detail | Equity and allocation over time, and the latest 50 fills of the strategy |

Market data is fetched live and kept in memory. Only the portfolios are saved, in the SQLite database: each policy's cash and coins, hourly equity and fills, in the `crypto_policies`, `crypto_equity` and `crypto_fills` tables. A new release starts a new set of portfolios; the old ones stay in the database.

### Crypto backtesting

Open **Crypto backtesting**, keep or change the settings and click **Run backtest**.

| Setting | Default |
| --- | --- |
| Start date (UTC) | 2026-09-01 |
| End date (UTC) | 2026-11-30 |
| Initial capital (USDT) | 10,000 |

[Run the default crypto backtest in the application](http://127.0.0.1:5000/crypto/backtesting?run=1).

Every saved policy is replayed: five strategies, each trained with three seeds (42, 123, 2026), against equal-weight buy and hold.

| Strategy | Inputs of the PPO policy |
| --- | --- |
| B1 Buy and hold | No policy: one third in each coin at the first open, then held |
| B2 PPO market only | Hourly OHLCV of the three coins |
| M1 PPO + log return | B2 inputs + log-return forecasts |
| M2 PPO + MFE/MAE | B2 inputs + MFE and MAE forecasts |
| M4 PPO + triple barrier | B2 inputs + TP / Hold / SL probabilities |
| M5 PPO + trend direction | B2 inputs + trend direction probabilities |

Every policy also sees its cash weight, its three coin weights and its equity relative to the starting capital.

How the replay works, the same as notebook 02:

- Each hour the policy observes the completed candle and outputs one action per coin, from −1 (sell all of it) to +1 (buy with all the cash). The order fills at the next hour's open, and equity is marked at that hour's close.
- Costs per trade are a 0.10% fee and 0.02% spread and slippage. Actions within ±0.02 are ignored, and so are orders below 10 USDT.
- The only rule is a 50% coin cap, applied to buys only: a buy never lifts one coin above half of equity. Price rises can carry a coin above the cap, and nothing is sold for that. Every sale is the policy's own decision; there is no stop-loss or take-profit.
- Buy and hold has no cap.

| Output | What it shows |
| --- | --- |
| Summary | Buy and hold return, and the best PPO strategy by mean return with its mean maximum drawdown |
| Mean equity by strategy | Equity averaged over seeds, the average drawdown and coin prices indexed to 100 |
| Strategy comparison | Net and before-cost return, spread across seeds, maximum drawdown, Sharpe ratio, share invested, fills, fees and the difference from buy and hold |
| Each policy | One row per strategy and seed. Select a row to see its equity with and without costs, its cash and coin weights over time, and its latest 100 trades |

A shorter date range reruns the same policies from cash on those hours. A different capital starts every portfolio at that amount; policies see equity relative to the starting capital, but the 10 USDT minimum order weighs more on small accounts. Results then differ from notebook 02, which uses the full holdout and 10,000 USDT.

### Export a new crypto release

You only need this after retraining. The export needs the research environment (with `stable-baselines3`, `torch` and `joblib`); the app itself only needs NumPy and pandas to replay a release.

1. Run notebook 01 (training), then notebook 02 (holdout simulation). Releases support only runs trained with the simplified rules; runs that used stop-loss or take-profit are rejected.
2. At the end of notebook 02, save the replay inputs:

```python
# Save the replay inputs so scripts.export_crypto_bundle can package this evaluation for the dashboard.
period, frame = next(iter(frames.items()))
frame.to_csv(EVAL_DIR / "holdout_frame.csv.gz", index=False)
start, end = PERIODS[period]
forecasts = [read_forecast(row, start - HOUR, end)[0].rename(columns=lambda c: c.removeprefix(f"{row.key}_")).assign(key=row.key) for _, row in manifest.iterrows()]
pd.concat(forecasts, ignore_index=True).to_csv(EVAL_DIR / "holdout_forecasts.csv.gz", index=False)
```

3. Select the best model for every coin, target and horizon and export it for live forecasts. Put notebooks 01 and 02 and the two result workbooks in one folder, then run from the folder containing `app.py`:

```powershell
python -m scripts.crypto_dashboard_forecasts <folder with the notebooks and workbooks> rf-learning\results\multi_asset_ppo_frozen_2024_2026\training_runs\<training run>\simulations\<simulation>
```

4. Export from the folder containing `app.py`:

```powershell
python -m scripts.export_crypto_bundle rf-learning\results\multi_asset_ppo_frozen_2024_2026\training_runs\<training run>\simulations\<simulation>
```

The exporter:

- checks the training files against their saved checksums;
- converts each PPO actor to NumPy arrays and checks it against `PPO.predict(deterministic=True)`;
- replays the full holdout and compares every policy's final equity with notebook 02.

The newest release is used unless `CRYPTO_RELEASE` in `.env` names a release folder. To share a release, zip its folder and upload the ZIP to the shared drive:

```powershell
Compress-Archive -Path models\crypto\releases\<release_id> -DestinationPath crypto_release.zip
```

## 6. Current paper trading

Current paper trading is separate from historical backtesting. Use it to generate forecasts and simulate portfolio management as new trading sessions complete.

### Step 1 — Activate the stock models (first time only)

Open **Data & model status**. If all six stock horizons already have an active release, skip this step.

Before the first data refresh, back up the original historical CSV and NPZ files. Initial activation requires a verified original snapshot. Run the following commands while that snapshot is intact:

```powershell
python -m scripts.check_stock_integration
python -m scripts.import_models models/stock/releases/original
```

The first command requires `scripts/stock_reference.json` and checks the historical data, regenerated features and sampled predictions for all six models. It creates `models/stock/releases/original/parity_check.json`. The second command registers the verified release in SQLite.

Expected messages include:

```text
All six models verified. You may now import the original release.
Verified stock release activated.
```

If you previously archived the verification script and reference JSON, restore them if verification is required. Keep `parity_check.json` and the model manifest. Do not fabricate the verification marker. If the historical data were refreshed before the first activation, restore the matching original CSV and NPZ snapshot from backup before verifying and importing.

### Step 2 — Update market data and forecasts

```powershell
python -m scripts.update_data
```

The update job downloads completed NYSE daily bars for 20 stocks and SPY, rebuilds the 196-feature panel, generates up to 120 forecasts (20 stocks × 6 horizons), records matured outcomes and updates the current paper portfolio valuation. It replaces the working CSV and NPZ, so retain the original snapshot separately.

Refresh the website, open **Stock prediction**, select `Current paper trading` and click **View forecast**. Check the latest stored session and job status on **Data & model status**.

This is a daily-data application, not a real-time quote feed. The latest completed US session is used; intraday data are not treated as completed bars. Actual returns for newly issued forecasts appear only after their target dates have passed and another successful data update has run.

### Step 3 — Schedule the monthly portfolio allocation

After the final NYSE trading session of the month has completed, run the data update first, then run:

```powershell
python -m scripts.update_data
python -m scripts.rebalance_portfolios
```

The stock paper account uses the 126-day forecast, monthly rebalancing, a 20% target weight cap and a 0.10% simulated fee per traded dollar. The command does nothing on non-month-end sessions; this is expected behavior.

On an eligible month-end, open **Stock portfolio** to inspect the new target allocations and planned execution. The next eligible open is simulated when its completed daily bar becomes available. Run `python -m scripts.update_data` again after that session has closed to reconcile the simulated fills and update holdings. Missed executions are skipped rather than backdated.

### Regular operation

| When | Command |
| --- | --- |
| After each completed US trading session | `python -m scripts.update_data` |
| After the final completed session of each month, following the data update | `python -m scripts.rebalance_portfolios` |
| Any time; hourly keeps the crypto portfolios current, but missed hours are caught up | `python -m scripts.update_crypto` |
| Whenever you want to view results | `python app.py` |

The commands can run while the website is closed. Successful jobs are not repeated for the same session or monthly period; failed jobs can be retried. No background scheduler is installed by starting Flask. Run these commands manually unless you have separately configured a scheduler.

Monthly candidate retraining is not part of normal use yet. `python -m scripts.retrain_models` is a month-end-only development command requiring an explicitly approved `MAX_VALIDATION_RMSE_RATIO`. It saves candidates for manual review and does not activate them automatically. Leave it unscheduled until the validation and activation procedure is approved.

## 7. Command reference

| Command | Purpose |
| --- | --- |
| `python -m venv .venv` | Create the local Python environment |
| `.\.venv\Scripts\Activate.ps1` | Activate the environment |
| `python -m pip install -r requirements.txt` | Install application dependencies |
| `python -m pytest -q` | Run automated tests |
| `python app.py` | Start the local web server |
| `python -m scripts.check_stock_integration` | Verify the original model/data snapshot |
| `python -m scripts.import_models models/stock/releases/original` | Activate the verified original models |
| `python -m scripts.update_data` | Refresh data, forecasts and valuations |
| `python -m scripts.rebalance_portfolios` | Plan the month-end paper allocation |
| `python -m scripts.update_crypto` | Catch the crypto paper portfolios up to the latest closed hour |
| `python -m scripts.retrain_models` | Restricted candidate-training command; not for routine use |
| `python -m scripts.crypto_dashboard_forecasts <notebook folder> <simulation folder>` | Export the best model for every coin, target and horizon for live forecasts, checked against the notebooks (research environment) |
| `python -m scripts.export_crypto_bundle <simulation folder>` | Package a crypto training run and its notebook 02 simulation as a release (research environment) |
| `Ctrl+C` | Stop the running web server |

## 8. Troubleshooting

| Issue | What to check |
| --- | --- |
| `ModuleNotFoundError` | Activate `.venv` and reinstall requirements |
| PowerShell blocks `Activate.ps1` | Use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate again |
| Website does not open | Check the terminal for errors and confirm Flask is running at `127.0.0.1:5000` |
| Historical forecast fails | Check the model files, raw CSV and NPZ, and choose a valid date after the training cutoff |
| Original data checksum or parity check fails | Restore the untouched matching snapshot and reference files; check dependency versions before retrying |
| Current forecast not available | Confirm all six horizons are active and the data update completed successfully |
| Actual return shows `Pending` | The target session is not yet present in the stored data |
| Chart is blank | Check internet access to the Plotly CDN; try refreshing the page |
| Missing or invalid market sessions | Retry after the provider has published complete daily bars; do not fill with future prices |
| `DateOutOfBounds` for `2016-01-01` | Use the corrected downloader from the latest source update; the first actual session was `2016-01-04` |
| Historical adjusted prices were revised | Stop the update and reconcile the virtual-unit price basis before continuing; do not bypass the guard |
| Rebalance command returns without changes | Confirm the latest completed session is the final trading session of the month |
| Portfolio has no holdings | Check the allocation status and run a successful update after the planned execution session closes |
| Job fails | Read the terminal traceback, the status page and `logs/jobs.log`; fix the error before retrying |
| Crypto prediction says it could not reach Binance or Coin Metrics | Check the internet connection and try again; Binance futures may be blocked in some regions |
| Crypto portfolio says it could not update to the latest hour | The live data could not be fetched; the page shows the portfolios as last saved. Retry later; missed hours are caught up |
| Crypto pages say no release was found | Extract the crypto release into `models\crypto\releases\<release_id>\`, with `manifest.json` directly inside it |
| `Crypto release file changed after export` | A file inside the release was edited or damaged; extract the release ZIP again |
| `older stop-loss / take-profit rules` | The release comes from a run trained before the rules were simplified; export a newer run |
| Crypto backtest differs from notebook 02 | Expected when the dates or the capital differ from the defaults; with the defaults the page reports the replay check |

To inspect recent job messages in PowerShell:

```powershell
Get-Content logs/jobs.log -Tail 30
```

Keep backups of `data/`, `models/` and the SQLite database. Stop the application and any running update jobs before copying the database. Do not delete the database to clear an error: it contains the paper account ledger, forecasts, active model registrations and job history.
