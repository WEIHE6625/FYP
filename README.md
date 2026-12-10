# Investment Lab

Investment Lab is a local web application for stock and cryptocurrency forecasting, paper trading and backtesting, built for our final year project. It runs on your own computer as a Flask website with a SQLite database. All money and orders are simulated: nothing is sent to a real exchange or broker.

It has two modules that share one sidebar, database and chart style:

- **Stocks** (20 US stocks and SPY, in USD): XGBoost cumulative return forecasts for 1, 5, 21, 63, 126 and 252 trading days, a paper portfolio rebalanced with Maximum Sharpe optimisation, automatic backtests and an interactive historical simulator.
- **Cryptocurrency** (BTC, ETH and ADA against USDT): forecasting models for each coin, target and horizon, PPO trading agents that use those forecasts (strategies B2, M3, M4 and M6, each with three seeds), hourly paper portfolios and a backtest over the research holdout.

**Contents**

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Running the application](#3-running-the-application)
4. [Using the website](#4-using-the-website)
5. [Files in this project](#5-files-in-this-project)
6. [Scheduled updates (optional)](#6-scheduled-updates-optional)
7. [Detailed notes](#7-detailed-notes)
8. [Troubleshooting](#8-troubleshooting)

## 1. Requirements

| Item | Requirement |
| --- | --- |
| Operating system | Windows 11, used for development and testing (the commands below use Windows PowerShell) |
| Python | 3.12 or 3.13, from [python.org](https://www.python.org/downloads/) |
| Hardware | A normal laptop; no GPU is needed. About 2 GB of free disk space for the packages and models |
| Internet | Needed for installing packages, downloading market data and loading the Plotly.js charts |
| Browser | Any modern browser (Chrome, Edge or Firefox) |

SQLite comes with Python, and no Node.js or separate database server is needed.

## 2. Installation

Run every command in Windows PowerShell, from the project folder (the folder that contains `app.py`).

**Step 1. Get the project folder.** Unzip the submitted folder, or clone the repository (it is private, so your GitHub account must be added as a collaborator first):

```powershell
git clone https://github.com/WEIHE6625/FYP.git
cd FYP
```

**Step 2. Create a virtual environment and install the packages.**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

This installs every package the website, the stock module and the crypto module need, including a CPU build of PyTorch (about 250 MB) for the crypto Kronos models. If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` and activate again.

**Step 3. Check the installation.** All tests should pass:

```powershell
python -m pytest -q tests
```

**Fresh-installation note.** If the submitted ZIP already contains `data/investment.db`, it may contain the developer's paper trading records and absolute stock model paths from another computer. For a new installation, stop the website and background jobs, then move the supplied database (and any `investment.db-wal` or `investment.db-shm` sidecars, if present) to a separate backup location before running the initialisation commands. Do not discard an existing database that contains records you wish to retain: it is shared by both modules. The application creates a new database automatically when needed. Do not overwrite or reset an existing working installation merely to update the README or application code.

**Step 4. Install the crypto models.** Skip this step if `models\crypto\manifest.json` already exists (for example, when the models were included in the submitted folder). Otherwise, open the repository's [**Releases**](https://github.com/WEIHE6625/FYP/releases/tag/crypto-models-v1) page on GitHub, download `crypto_models.zip` (592 MB) from the release **crypto-models-v1**, and extract it into `models\crypto`:

```powershell
Expand-Archive -Path $HOME\Downloads\crypto_models.zip -DestinationPath models\crypto
```

With the GitHub CLI, `gh release download crypto-models-v1 -p crypto_models.zip -R WEIHE6625/FYP` downloads the same file. Afterwards `models\crypto\manifest.json` must exist, next to the `live`, `inputs`, `kronos`, `policies` and `scalers` folders. The ZIP holds the forecasting models, the PPO agents and a checksum manifest. The app checks every file against the manifest, so do not edit the files.

**Step 5. Verify the stock data and register the stock models (first installation only).** The six pretrained XGBoost models are already in `models\stock\releases\original`. No model training or GPU is required to install the stock module.

For a fresh installation, the stock data must be the exact original 2016–2025 research snapshot, not a later download or an updated live cache. Check the following files:

| Required file | Purpose |
| --- | --- |
| `data/stock/raw/stock_prices.csv` | Original daily OHLCV data for the 20 stocks and SPY, ending 31 December 2025 |
| `data/stock/processed/panel_features.npz` | Original processed panel of 196 candidate features |
| `data/stock/raw/model_tickers.json`, `stock_manifest.json` | Original ticker order and source checksums |
| `models/stock/releases/original/` | Six trained models, their settings and manifest |

If the two data files are missing (for example, after cloning the repository) or have already been refreshed beyond the original research period, obtain the exact original files from the stock developer's research package, `project.zip`. Extract that archive separately. Copy `data/raw/ohlcv_2016_2025.csv` from the research folder to `data/stock/raw/stock_prices.csv` in this application, and copy `data/processed/panel_features.npz` to `data/stock/processed/panel_features.npz`. Keep the original manifests and ticker order unchanged. Back up any updated data before replacing it. The Git ignore rules exclude these two data files by default.

**Important:** The current submitted application ZIP contains an updated stock cache through 9 December 2026, rather than the original snapshot. It therefore needs the original two files restored before a fresh installation can pass the check below. The research package is separate from the application ZIP.

Once the original files are in place, run:

```powershell
python -m scripts.check_stock_integration
python -m scripts.import_models models/stock/releases/original
```

The first command checks the original data hashes, regenerates features in a temporary directory and compares the six models' inputs and predictions against the research references. It writes `models/stock/releases/original/parity_check.json` when successful. The second command registers and activates all six models in the local database. Run them in this order and only proceed to step 6 after both succeed. Do not edit the marker or checksums to make the check pass.

Keep a separate backup of the verified original data: later market updates extend the raw data and regenerate the panel. The original parity check is not intended for an already-updated cache. If the six models are already registered and working in your own installation, skip this step. The crypto pages work without this step.

**Step 6. Load the market data.** Download the latest crypto prices and start the crypto paper portfolios, then refresh the stock data:

```powershell
python -m scripts.update_crypto_prices
python -m scripts.update_crypto
python -m scripts.update_data
```

The first `update_crypto` starts every crypto strategy's paper portfolio at the latest completed hour and can take several minutes. Later runs only catch up the missed hours. `update_data` needs the stock data of step 5; skip it if you only use the crypto pages.

For the stock module, `update_data` downloads completed NYSE daily bars through Yahoo Finance (`yfinance`), extends the stored price history, regenerates the feature panel, updates the paper account valuation and saves the latest forecasts for the 20 stocks across all six horizons. No separate daily data download or feature engineering command is required. Opening the website alone does not schedule these updates.

## 3. Running the application

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open http://127.0.0.1:5000 in a browser. Press `Ctrl+C` in PowerShell to stop the server. The database `data/investment.db` and its tables are created on the first start; no manual SQL is needed.

To bring prices and paper portfolios up to date, run the commands of step 6 again, or configure Windows Task Scheduler (section 6). Stock data is refreshed daily after the US market closes; historical stock forecasts and backtests can be calculated on demand from the saved data and original models. The stock **Update market data** button on Data & model status also starts the daily stock workflow.

No `.env` file is required for normal operation. Optional settings, such as a different database location, go in a `.env` file; `.env.example` lists them. Leave the defaults unchanged for a standard installation.

## 4. Using the website

The sidebar opens each page, and the theme toggle at the top right switches between light and dark. Price charts share the same controls: **Line** or **Candlestick**, mouse-wheel zoom, drag (or Shift+wheel) to pan while zoomed, and **Reset view**.

| Page | What it shows |
| --- | --- |
| Dashboard | The stock paper account, the crypto paper portfolios and the latest update jobs |
| Stock prices | Daily prices of the 20 stocks and SPY |
| Stock prediction | Historical or latest return forecasts for each horizon, with the input window |
| Stock portfolio | Virtual funds, holdings, allocation preview, and manual and month-end rebalancing |
| Stock backtesting | Automatic backtests against SPY and equal weight, and the interactive historical simulation |
| Crypto prices | Completed hourly and daily Binance candles for BTCUSDT, ETHUSDT and ADAUSDT |
| Crypto prediction | Latest forecasts and historical replays, grouped by hourly or daily horizon |
| Crypto portfolio | The paper portfolio of each strategy and seed beside buy-and-hold, with fills and orders on the price chart |
| Crypto backtesting | A replay of every agent over a chosen date range, compared with B2 (the agent without forecasts) and buy-and-hold |
| Data & model status | Market data coverage, model status and the history of update jobs |

Stock dates follow NYSE sessions in USD. Crypto prices are in USDT; the crypto prices and prediction pages show Malaysia time (MYT), while candles and the database use UTC.

Some quick examples:

- **Stock forecast:** Stock prediction, select AAPL, Historical, 126 trading days and origin `2024-01-02`.
- **Latest stock forecast:** Stock prediction, select a stock and horizon, choose Current paper trading, then click **View forecast**. Run **Update market data** on Data & model status first if no current forecast is available.
- **Stock automatic backtest:** Stock backtesting, Automatic backtesting, select 2024-01-02 to 2025-12-31, 10,000 USD, 126 trading days, Monthly rebalancing and fee 0.10%, then click **Run backtest**. Review the portfolio, SPY and equal-weight performance, and export the performance or trades CSV if needed.
- **Stock simulation:** Stock backtesting, Interactive simulation, 2024-01-02 to 2025-12-31, 10,000 USD, 126 trading days, fee 0.10%, then **Start simulation**, **Initialize portfolio** and **Advance simulation**.
- **Crypto backtest:** Crypto backtesting, keep the default dates and click **Run backtest**. Choose a strategy and seed to see its orders, equity and holdings.

Stock prices come from saved completed daily bars, not an intraday live feed. The prices page displays market prices when raw close is available; the forecasting and portfolio calculations use consistently adjusted prices. SPY is the market reference and benchmark, not a stock forecast target or a portfolio allocation asset.

## 5. Files in this project

Generated files such as `.venv/`, `data/investment.db`, `logs/` and `__pycache__/` are normally kept out of Git. A ZIP of an existing local installation may still include databases, caches or logs. For a clean installation, follow the fresh-installation note in section 2.

### Top level

| File | Purpose |
| --- | --- |
| `app.py` | Starts the Flask website (`python app.py`) |
| `config.py` | Paths, coin and stock lists, fees and other settings, read optionally from `.env` |
| `.env.example` | Optional settings that can be copied into a `.env` file |
| `requirements.txt` | All Python packages for the website, the stock and crypto modules (including PyTorch) and the tests |
| `run_daily_jobs.bat` | Runs the daily stock jobs; used by the stock scheduled task |
| `run_crypto_jobs.bat` | Runs the optional crypto adapter jobs |
| `README.md` | This guide |
| `.gitignore` | Keeps databases, logs, data caches and large model files out of Git |

### Folders

| Folder | Contents |
| --- | --- |
| `routes/` | Flask pages and form actions: `dashboard.py` (dashboard and status), `stock.py`, `crypto.py`, `actions.py` (buttons that change data) |
| `templates/` | HTML pages: `base.html` (shared layout and sidebar), `stock_*.html`, `crypto_*.html`, `dashboard.html`, `status.html`, plus the shared parts `chart_controls.html` and `job_table.html`. `style.css` here is an unused copy; the pages load `static/css/style.css` |
| `static/` | `css/style.css` (page style), `js/app.js` (charts and controls) and `js/simulation.js` (interactive stock simulation) |
| `database/` | `connection.py` (SQLite access), `schema.sql` (tables) and `migrations/` (changes applied automatically on start) |
| `services/stock/` | Stock data, features (`features/`), forecasts, portfolio optimisation, backtest, interactive simulation and retraining |
| `services/trading/` | Paper order execution, fees and daily valuation for the stock account |
| `services/crypto/` | Crypto model loading, features, live forecasts, PPO agents, paper trading and backtest (see below) |
| `scripts/` | Command-line jobs and setup scripts (see below) |
| `tests/` | Automated tests, run with `python -m pytest -q tests` |
| `models/manifest.example.json` | Example of the stock model manifest format |
| `models/stock/releases/original/` | The six trained stock XGBoost models (`return_1d` to `return_252d`) with their settings and checksum manifest |
| `models/crypto/` | The crypto models from `crypto_models.zip` (step 4): `live/` (prediction page models), `inputs/` (forecasts the agents read), `kronos/` (fine-tuned Kronos), `policies/` (PPO agents), `scalers/`, holdout data and `manifest.json` |
| `data/stock/` | Stock price history (`raw/`) and model features (`processed/`) |
| `data/crypto_live/` | Crypto agent inputs after the research holdout, written by `update_crypto` |

### Stock services (`services/stock/`)

| File | Purpose |
| --- | --- |
| `data.py` | Downloads daily stock and SPY prices, checks completed NYSE sessions and extends the stored adjusted-price history |
| `market_prices.py` | Reads saved daily bars for the stock prices page |
| `features/` | Calculates and regenerates the 196-feature panel; `preprocess.py` prepares the aligned data, `technical.py` and `additional.py` compute features, and `pipeline.py` rebuilds the panel |
| `panel.py` | Loads the processed panel and constructs XGBoost inputs using the saved model window and feature order |
| `prediction.py` | Verifies and registers model releases, generates current forecasts and records actual returns when targets mature |
| `history.py` | Generates historical forecasts with the original release and prepares forecast charts and metrics |
| `portfolio.py` | Calculates constrained Maximum Sharpe portfolio weights |
| `account.py` | Manages the stock paper account, virtual funding, eligibility and account resets |
| `workflow.py` | Coordinates allocation previews, rebalancing, simulated fills and account valuation |
| `backtest.py` | Runs automatic historical portfolio backtests and benchmark comparisons |
| `simulation.py` | Manages the independent interactive historical simulation, state, advances and undo |
| `training.py` | Retrains candidate XGBoost models on CPU, compares validation results with active models and handles manual review |
| `automation.py` | Launches background stock jobs and reads actual Windows scheduled-task status |

The supporting `services/trading/` package handles simulated order execution, fees, the paper broker and portfolio valuation. `routes/stock.py` serves the stock pages, while `routes/actions.py` handles their state-changing actions and CSV exports.

### Crypto services (`services/crypto/`)

| File | Purpose |
| --- | --- |
| `bundle.py` | Loads the release in `models/crypto` and checks every file's checksum |
| `features.py` | Computes the model input features from hourly and daily candles |
| `live_data.py` | Fetches the live Binance spot, futures and Coin Metrics inputs for the forecasts (kept in memory) |
| `market_prices.py` | Downloads and saves completed Binance candles for the prices page |
| `live_models.py`, `forecasts.py`, `prediction_grid.py` | Run the forecasting models for the prediction page |
| `kronos.py` | Runs the fine-tuned Kronos models for M6 |
| `policy.py`, `environment.py` | The PPO agents (as NumPy arrays) and the trading rules |
| `paper.py` | Hourly paper trading for every strategy and seed |
| `backtest.py`, `extension.py` | Replays the agents over a date range, including hours after the holdout |
| `integration.py`, `records.py` | The optional adapter, and reading its imported models, forecasts and runs |
| `trend_replay_calibration.json` | Calibration for the trend model's historical replay |

### Scripts (`scripts/`)

| Script | Purpose |
| --- | --- |
| `update_crypto_prices.py` | Downloads the latest completed Binance candles |
| `update_crypto.py` | Moves the crypto paper portfolios to the latest completed hour |
| `update_data.py` | Refreshes stock prices, forecasts and the portfolio valuation |
| `rebalance_portfolios.py` | Creates the stock account's target allocation |
| `retrain_models.py` | Trains candidate stock models (approval stays manual) |
| `daily_jobs.py`, `jobs.py` | Run the daily stock jobs in order and record each job |
| `check_stock_integration.py`, `stock_reference.json` | Verify the stock data against the original research results |
| `import_models.py` | Registers the verified stock models |
| `register_stock_daily_task.ps1` | Creates the daily Windows task for stock updates |
| `register_crypto_price_task.ps1`, `register_crypto_paper_task.ps1` | Create the hourly Windows tasks for the two crypto updates |
| `crypto_jobs.py` | Runs the optional crypto adapter |
| `export_lot_release.py`, `export_crypto_bundle.py`, `crypto_dashboard_forecasts.py` | Package trained crypto models into `models/crypto` (developers only, see section 7) |

### Tests (`tests/`)

`test_core.py`, `test_hybrid.py`, `test_job_isolation.py` and `test_stock_simulation.py` cover the stock module and jobs; `test_crypto.py`, `test_crypto_price_refresh.py` and `test_crypto_integration.py` cover the crypto module; `test_database_migrations.py` and `test_web_controls.py` cover the database and the pages.

## 6. Scheduled updates (optional)

Windows Task Scheduler can run the updates while you are signed in, even with the website closed. Run these once from the project folder:

```powershell
.\scripts\register_crypto_price_task.ps1
.\scripts\register_crypto_paper_task.ps1
```

| Task | When | What it runs |
| --- | --- | --- |
| Investment Lab Crypto Prices | 2 minutes past every hour, and at sign-in | `scripts.update_crypto_prices` |
| Investment Lab Crypto Paper | 5 minutes past every hour, and at sign-in | `scripts.update_crypto` (needs PyTorch, installed by `requirements.txt`) |
| Investment Lab Daily Jobs | 7 AM Malaysia time, and at sign-in | `run_daily_jobs.bat` (stock data, rebalancing, candidate retraining) |

Both crypto scripts use the project `.venv`; pass `-PythonPath` to use another environment. Hours missed while the computer was off are caught up on the next run. Check a task with `Get-ScheduledTaskInfo -TaskName "Investment Lab Crypto Paper"`. For stock updates, complete the stock setup and run the registration command under [Stock scheduled task](#stock-scheduled-task).

## 7. Detailed notes

### Stock paper trading

1. Confirm six active models on Data & model status.
2. Run **Update market data** to refresh the completed daily data, predictions and portfolio valuation.
3. On Stock portfolio, configure initial capital with the simulation control if desired, or use virtual funds when eligible.
4. Preview allocations, then **Initialize portfolio** on an eligible completed session. Later, use manual rebalance when eligible. Automatic month-end decisions remain enabled regardless of manual decisions.
5. Fills use the next eligible opening price once its completed bar is available. Missed execution opportunities are skipped rather than inventing past trades.

The account uses the 126-session signal, monthly and manual Maximum Sharpe decisions, a 20% cap per stock and a 0.10% trading fee. Deposits and withdrawals need a current valuation, no pending allocation and a time before the next open; withdrawals are limited to cash, and funding is excluded from investment returns. A new simulation archives the previous account history. Preview does not execute trades.

Historical prediction and backtesting use the original release (training cutoff 2023-12-31). Horizons are trading sessions, not calendar days; pending outcomes are shown until the target session exists, and the dashed price connector is an endpoint guide, not a predicted daily path. The automatic backtest uses a 20% maximum weight, a 252-session covariance lookback, long-only fractional positions and a zero risk-free rate, with daily or monthly rebalancing. It does not write trades to the current account.

### Interactive stock simulation

**Stock backtesting → Interactive simulation** is a controllable demonstration that does not wait for market sessions. It is independent of the automatic backtest and the paper account, and it does not run jobs or download data.

1. Select two completed trading dates after the original cutoff, initial capital, forecast horizon and fee, then click **Start simulation**.
2. Preview allocations if desired, or deposit or withdraw virtual cash, then click **Initialize portfolio**. No holdings exist until the first advance.
3. Choose a duration and press **Advance simulation**: 1, 5 or 21 trading days, a custom number of days, until a date, or until the next NYSE month-end. Weekends and holidays are skipped, and each session is processed in order (next-open fills, close valuations and month-end decisions).
4. Pause at any processed close to **Rebalance now** (one decision per close, next-open execution) or **Preview allocations**. Deposits and withdrawals are allowed with no pending allocation; withdrawals are limited to cash, and all comparison portfolios must stay positive and at most $1 billion.
5. Inspect holdings for any processed session, and review allocations, fills, funding, equity and drawdown charts, benchmark metrics and CSV exports. Prices and forecasts are limited to processed dates, but other research pages remain open, so this is not a blinded experiment.
6. **Undo last advance** restores the state before that advance (one checkpoint only) and marks the run as exploratory. **Reset simulation** requires typing RESET and replaces the saved run; export records first.

The run is saved in the `stock_simulation` table, so it survives a restart. It freezes adjusted prices, forecasts from the original models and covariance inputs when it starts, and uses only past data for decisions. SPY buys at the first execution and holds; equal weight rebalances on the same dates. Deposits and withdrawals scale the benchmarks proportionally without fees. Equity charts include funding, while time-weighted returns, risk statistics and drawdown exclude it, annualised over 252 sessions. Exports record the release and whether undo was used.

### Stock model updates and review

The original release is retained for historical predictions and backtests. Current paper trading uses the active release registered in the database. A candidate release can be trained locally on CPU at NYSE month-end or requested with **Train candidate** on Data & model status. The existing model settings and selected features are reused; this is not a rerun of the four-model research comparison or its hyperparameter search.

Candidates are compared against the incumbent on the same final 21 mature forecast origins for each horizon, with overlapping fitting targets excluded. A new release can only be approved if independent mature observations are available and all six horizons meet the recorded validation RMSE gate (by default, candidate RMSE must not exceed incumbent RMSE). Approval or rejection is manual; an unsuccessful or rejected candidate does not replace the current models. If insufficient independent labels have matured, retain the active release and try again later, particularly for the longer horizons.

### Stock scheduled task

The stock task `Investment Lab Daily Jobs` runs `update_data`, `rebalance_portfolios` and due candidate retraining daily at 7 AM Malaysia time, after the regular US close (4 or 5 AM MYT), and at Windows sign-in. Complete stock installation (step 5) and the first market refresh (step 6) before registering it. The commands below use the computer's local time; set the Windows time zone to Malaysia if using the stated schedule.

If the task already exists and points to the correct project folder, leave it unchanged. Otherwise open Windows PowerShell as administrator under the intended Windows user, change to the project folder and run once:

```powershell
.\scripts\register_stock_daily_task.ps1
```

If PowerShell blocks the registration script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` in the same PowerShell window and try again. The script does not overwrite an existing task.

To inspect the task and test it manually:

```powershell
Get-ScheduledTask -TaskName "Investment Lab Daily Jobs"
Get-ScheduledTaskInfo -TaskName "Investment Lab Daily Jobs"
Start-ScheduledTask -TaskName "Investment Lab Daily Jobs"
```

The task uses the project's `.venv` through `run_daily_jobs.bat`. The Flask website does not need to be open. The computer must be powered on, have internet access and have the configured Windows user signed in for the interactive task to run. The task attempts to run when available or at the next sign-in after a missed run; it cannot execute while the computer is shut down. If the project folder moves, review the registered task's action and working directory before using it again.

The jobs can also be run by hand from the project folder:

```powershell
.\run_daily_jobs.bat
# Or run an individual stock operation:
python -m scripts.update_data
python -m scripts.rebalance_portfolios
python -m scripts.retrain_models --manual
```

Use the batch file for the complete daily workflow. The default rebalancing and retraining commands only act when NYSE month-end is due; the manual retraining command requests a candidate outside that schedule. A successful market-data job is not repeated for the same completed session, and weekends or market holidays may bring no new data. A failed update stops the remaining daily workflow. Missed market data can be caught up on a later run, but missed paper trading execution opportunities are not reconstructed as fictitious trades.

`LastTaskResult = 0` only confirms that the process ended; check the latest successful stock data date, automation history and any error messages on Data & model status. Stock job logs are in `logs/jobs.log`, and website-launched worker output is in `logs/worker.log`. Candidate retraining never activates a model by itself; review and approve it on Data & model status (`MAX_VALIDATION_RMSE_RATIO` in `.env` sets the allowed RMSE change, if customised).

### Crypto models and paper trading

The installed release `lots_loss1.5_M3_M4_M6` holds the three best per-lot agents of the report (section 5.7, Table 5.21): M3 (TP/Hold/SL), M4 (trend direction) and M6 (Kronos), plus the forecast-free baseline B2 (market data only), each with seeds 42, 123 and 2026, trained with loss weight 1.5 in notebook 01_7b. A per-lot agent opens a separate lot with each buy (up to four per coin), sells each lot once it is two hours old, and has no automatic stop-loss.

- **Prediction** runs the release's selected model for each coin, target and horizon on the latest completed candle. **Historical forecasts** picks an hourly close, or a daily date that uses the 8:00 AM MYT close, and shows the actual outcome once the horizon has passed.
- **Portfolio** shows the saved paper portfolios. Each strategy and seed, and buy-and-hold, trades its own virtual 10,000 USDT. Only `python -m scripts.update_crypto` moves them forward; opening the page changes nothing.
- **Backtesting** replays every agent over the research holdout (September to November 2026) and compares it with B2 ("vs B2") and buy-and-hold (B1). The replay reproduces the notebook's final equity for every seed: mean net return M3 −1.02%, M4 −1.27%, M6 −1.72%, B2 −6.22% and buy-and-hold −27.48%.
- **Until yesterday** continues the replay after the holdout to the end of yesterday (UTC). `update_crypto` rebuilds those hours from live data with the release's own forecasters and saves them in `data/crypto_live/<release_id>.csv.gz`. These hours use complete live on-chain and perpetual-futures data, unlike the research holdout files, so they are not part of the report's holdout results.

M6 reads the fine-tuned Kronos models in `models/crypto/kronos/`, so updating its paper portfolios needs PyTorch; the pages and the backtest do not. Kronos samples one price path per forecast with a fixed seed per candle, so a rerun gives the same forecast, but live M6 inputs are draws rather than the notebook's exact numbers.

The optional crypto adapter (`CRYPTO_ADAPTER_MODULE`, `scripts.crypto_jobs`) imports models and runs from another pipeline into separate tables; leave it unset. Its records are shown with `?source=records`.

### Exporting a new crypto release (developers only)

This is only needed after retraining, and it needs the research environment (`stable-baselines3`, `torch`, `joblib`, `xgboost`) and the research results folder `rf-learning/`, which is not part of this project. After a loss-weight run of notebook 01_7b:

```powershell
python -m scripts.export_lot_release --loss-weight 1.5 --strategies B2 M3 M4 M6 --release-id lots_loss1.5_M3_M4_M6 --force
```

It rebuilds the notebook's holdout data, checks every converted agent against `PPO.predict` and every forecaster against the notebook 01_7a forecasts, and replays the holdout to compare each seed's final equity with `evaluation/metrics_by_seed.csv`. Choose strategies by their mean over seeds, not by the best seed. For the older portfolio agents of notebooks 01 and 02, `scripts.crypto_dashboard_forecasts` exports the prediction-page models and `scripts.export_crypto_bundle <simulation folder>` packages the agents.

Both exporters write straight into `models/crypto/`; `--force` replaces the installed release. To share it, zip the folder's contents and attach the ZIP to a new GitHub release:

```powershell
Compress-Archive -Path models\crypto\* -DestinationPath crypto_models.zip
```

### Working with Git

Develop on a branch, run the tests and merge through a pull request. Keep databases, credentials, logs, data caches and large model files out of Git (`.gitignore` covers them), and share large files through a GitHub release with checksums. Each developer uses their own local database.

## 8. Troubleshooting

| Problem | What to do |
| --- | --- |
| `ModuleNotFoundError` | Activate `.venv` and install `requirements.txt` (step 2) |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate |
| Crypto pages say no models are installed | Check that `models\crypto\manifest.json` exists (step 4) |
| Crypto release checksum error | A model file was changed; extract `crypto_models.zip` again |
| Stock pages are empty | Install the stock data and models (step 5), then run `python -m scripts.update_data` |
| Stock checksum mismatch | For a fresh installation, restore the original 2016–2025 files from the research package as described in step 5. The refreshed live cache is not valid input to the original parity check. Do not bypass the check. |
| Stock parity check fails after restoring the original files | Confirm the original files and check dependency versions; the rebuilt features and reference predictions must agree before activation. |
| Stock model path points to another computer | For a new installation, preserve the supplied database separately and register the original release using a fresh database and the original snapshot (step 5). Do not delete an existing shared ledger. |
| No current stock forecast | Confirm six active models and a successful `python -m scripts.update_data` run; inspect Data & model status. |
| Stock candidate cannot be trained or approved | Review the displayed error and validation results; keep the active release when mature independent observations are insufficient or the RMSE gate is not met. |
| Stock portfolio stays in cash | Check for a pending allocation and the next completed trading session |
| Prices or portfolios are not updating | Run the step 6 commands, or check the scheduled tasks (section 6) and Data & model status |
| No new data at the weekend | The last trading period may already be processed |
| Scheduled task returns 0 but nothing changed | Check the data date and job history on the website, not only the exit code |
| Charts are missing | Check the internet connection (Plotly.js loads from a CDN) and the browser console |
| Database migration fails | Stop the jobs, keep a backup of `data/investment.db` and read the error; never delete the ledger to fix it |
