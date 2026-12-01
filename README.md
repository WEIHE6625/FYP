# Investment Lab

A local web application for stock return forecasting, historical portfolio backtesting and paper trading. All trades are simulated using virtual money.

## Contents

- [Installation](#1-installation)
- [Start the application](#2-start-the-application)
- [Stock prediction](#3-stock-prediction)
- [Stock backtesting](#4-stock-backtesting)
- [Current paper trading](#5-current-paper-trading)
- [Commands](#6-command-reference)
- [Troubleshooting](#7-troubleshooting)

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
| [Data & model status](http://127.0.0.1:5000/status) | Check market data coverage, active model releases and job history |

Use the theme button in the sidebar to switch between light and dark mode. Crypto prediction and portfolio pages are reserved for integration; their forecasting and allocation functions are not yet available.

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

## 5. Current paper trading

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
| Whenever you want to view results | `python app.py` |

The commands can run while the website is closed. Successful jobs are not repeated for the same session or monthly period; failed jobs can be retried. No background scheduler is installed by starting Flask. Run these commands manually unless you have separately configured a scheduler.

Monthly candidate retraining is not part of normal use yet. `python -m scripts.retrain_models` is a month-end-only development command requiring an explicitly approved `MAX_VALIDATION_RMSE_RATIO`. It saves candidates for manual review and does not activate them automatically. Leave it unscheduled until the validation and activation procedure is approved.

## 6. Command reference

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
| `python -m scripts.retrain_models` | Restricted candidate-training command; not for routine use |
| `Ctrl+C` | Stop the running web server |

## 7. Troubleshooting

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

To inspect recent job messages in PowerShell:

```powershell
Get-Content logs/jobs.log -Tail 30
```

Keep backups of `data/`, `models/` and the SQLite database. Stop the application and any running update jobs before copying the database. Do not delete the database to clear an error: it contains the paper account ledger, forecasts, active model registrations and job history.
