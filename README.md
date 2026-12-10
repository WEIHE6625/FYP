# Investment Lab

Investment Lab is a local web application for stock and cryptocurrency forecasting, paper trading and backtesting, built for our final year project. It runs on your own computer as a Flask website with a SQLite database. All money and orders are simulated: nothing is sent to a real exchange or broker.

It has two modules that share one sidebar, database and chart style:

- **Stocks** (20 US stocks and SPY, in USD): XGBoost return forecasts for six horizons, a paper portfolio rebalanced with Maximum Sharpe optimisation, automatic backtests and an interactive historical simulator.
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
python -m pip install -r requirements.txt -r requirements-crypto.txt
```

`requirements-crypto.txt` adds a CPU build of PyTorch (about 250 MB) for the crypto Kronos models. If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` and activate again.

**Step 3. Check the installation.** All tests should pass:

```powershell
python -m pytest -q tests
```

**Step 4. Install the crypto models.** Skip this step if `models\crypto\manifest.json` already exists (for example, when the models were included in the submitted folder). Otherwise, open the repository's [**Releases**](https://github.com/WEIHE6625/FYP/releases/tag/crypto-models-v1) page on GitHub, download `crypto_models.zip` (592 MB) from the release **crypto-models-v1**, and extract it into `models\crypto`:

```powershell
Expand-Archive -Path $HOME\Downloads\crypto_models.zip -DestinationPath models\crypto
```

With the GitHub CLI, `gh release download crypto-models-v1 -p crypto_models.zip -R WEIHE6625/FYP` downloads the same file. Afterwards `models\crypto\manifest.json` must exist, next to the `live`, `inputs`, `kronos`, `policies` and `scalers` folders. The ZIP holds the forecasting models, the PPO agents and a checksum manifest. The app checks every file against the manifest, so do not edit the files.

**Step 5. Install the stock data.** The stock models are already in `models\stock\releases\original`. The stock price history is too large for Git and comes from the stock developer: copy `stock_prices.csv` into `data\stock\raw\` and `panel_features.npz` into `data\stock\processed\`. Then verify the data and register the six stock models (first installation only):

```powershell
python -m scripts.check_stock_integration
python -m scripts.import_models models/stock/releases/original
```

The check writes `parity_check.json`. Do not edit it or the checksums to make the check pass. The crypto pages work without this step.

**Step 6. Load the market data.** Download the latest crypto prices and start the crypto paper portfolios, then refresh the stock data:

```powershell
python -m scripts.update_crypto_prices
python -m scripts.update_crypto
python -m scripts.update_data
```

The first `update_crypto` starts every crypto strategy's paper portfolio at the latest completed hour and can take several minutes. Later runs only catch up the missed hours. `update_data` needs the stock data of step 5; skip it if you only use the crypto pages.

## 3. Running the application

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open http://127.0.0.1:5000 in a browser. Press `Ctrl+C` in PowerShell to stop the server. The database `data/investment.db` and its tables are created on the first start; no manual SQL is needed.

The website only reads saved data. To bring prices and paper portfolios up to date, run the commands of step 6 again, or let Windows run them every hour (section 6).

Optional settings, such as a different database location, go in a `.env` file; `.env.example` lists them.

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
- **Stock simulation:** Stock backtesting, Interactive simulation, 2024-01-02 to 2025-12-31, 10,000 USD, 126 trading days, fee 0.10%, then **Start simulation**, **Initialize portfolio** and **Advance simulation**.
- **Crypto backtest:** Crypto backtesting, keep the default dates and click **Run backtest**. Choose a strategy and seed to see its orders, equity and holdings.

## 5. Files in this project

Generated files are not part of the project: `.venv/`, `data/investment.db`, `logs/` and `__pycache__/` folders are created when the app runs.

### Top level

| File | Purpose |
| --- | --- |
| `app.py` | Starts the Flask website (`python app.py`) |
| `config.py` | Paths, coin and stock lists, fees and other settings, read optionally from `.env` |
| `.env.example` | Optional settings that can be copied into a `.env` file |
| `requirements.txt` | Python packages for the website and the stock module |
| `requirements-crypto.txt` | Extra packages for the crypto Kronos models (PyTorch) |
| `run_daily_jobs.bat` | Runs the daily stock jobs; used by the stock scheduled task |
| `run_crypto_jobs.bat` | Runs the optional crypto adapter jobs |
| `README.md` | This guide |
| `CRYPTO_INTEGRATION.md` | Interface for the optional crypto adapter and its imported-record tables |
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
| Investment Lab Crypto Paper | 5 minutes past every hour, and at sign-in | `scripts.update_crypto` (needs PyTorch from `requirements-crypto.txt`) |
| Investment Lab Daily Jobs | 7 AM Malaysia time, and at sign-in | `run_daily_jobs.bat` (stock data, rebalancing, candidate retraining) |

Both crypto scripts use the project `.venv`; pass `-PythonPath` to use another environment. Hours missed while the computer was off are caught up on the next run. Check a task with `Get-ScheduledTaskInfo -TaskName "Investment Lab Crypto Paper"`. The stock task is registered by hand; see [Stock scheduled task](#stock-scheduled-task).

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

### Stock scheduled task

The stock task `Investment Lab Daily Jobs` runs `update_data`, `rebalance_portfolios` and due candidate retraining at 7 AM Malaysia time, after the US close (4 or 5 AM MYT). If it already exists, leave it unchanged. Otherwise open Windows PowerShell as administrator under the intended Windows user, change to the project folder and run once:

```powershell
$name = "Investment Lab Daily Jobs"
if (Get-ScheduledTask -TaskName $name -ErrorAction SilentlyContinue) { throw "Task already exists; inspect it instead." }
$root = (Get-Location).Path
if (!(Test-Path "$root\run_daily_jobs.bat") -or !(Test-Path "$root\.venv\Scripts\python.exe")) { throw "Open the project root and install dependencies first." }
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\cmd.exe" -Argument ('/c "' + $root + '\run_daily_jobs.bat"') -WorkingDirectory $root
$daily = New-ScheduledTaskTrigger -Daily -At 7am
$logon = New-ScheduledTaskTrigger -AtLogOn -User (whoami)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId (whoami) -LogonType Interactive
Register-ScheduledTask -TaskName $name -Action $action -Trigger @($daily,$logon) -Settings $settings -Principal $principal
```

The jobs can also be run by hand: `.\run_daily_jobs.bat`, `python -m scripts.update_data`, `python -m scripts.rebalance_portfolios` or `python -m scripts.retrain_models --manual`. Completed periods are not repeated, and weekends may bring no new data. `LastTaskResult = 0` only confirms that the process ended; check the latest job on the website. Candidate retraining never activates a model by itself; review and approve it on Data & model status (`MAX_VALIDATION_RMSE_RATIO` in `.env` sets the allowed RMSE change).

### Crypto models and paper trading

The installed release `lots_loss1.5_M3_M4_M6` holds the three best per-lot agents of the report (section 5.7, Table 5.21): M3 (TP/Hold/SL), M4 (trend direction) and M6 (Kronos), plus the forecast-free baseline B2 (market data only), each with seeds 42, 123 and 2026, trained with loss weight 1.5 in notebook 01_7b. A per-lot agent opens a separate lot with each buy (up to four per coin), sells each lot once it is two hours old, and has no automatic stop-loss.

- **Prediction** runs the release's selected model for each coin, target and horizon on the latest completed candle. **Historical forecasts** picks an hourly close, or a daily date that uses the 8:00 AM MYT close, and shows the actual outcome once the horizon has passed.
- **Portfolio** shows the saved paper portfolios. Each strategy and seed, and buy-and-hold, trades its own virtual 10,000 USDT. Only `python -m scripts.update_crypto` moves them forward; opening the page changes nothing.
- **Backtesting** replays every agent over the research holdout (September to November 2026) and compares it with B2 ("vs B2") and buy-and-hold (B1). The replay reproduces the notebook's final equity for every seed: mean net return M3 −1.02%, M4 −1.27%, M6 −1.72%, B2 −6.22% and buy-and-hold −27.48%.
- **Until yesterday** continues the replay after the holdout to the end of yesterday (UTC). `update_crypto` rebuilds those hours from live data with the release's own forecasters and saves them in `data/crypto_live/<release_id>.csv.gz`. These hours use complete live on-chain and perpetual-futures data, unlike the research holdout files, so they are not part of the report's holdout results.

M6 reads the fine-tuned Kronos models in `models/crypto/kronos/`, so updating its paper portfolios needs PyTorch; the pages and the backtest do not. Kronos samples one price path per forecast with a fixed seed per candle, so a rerun gives the same forecast, but live M6 inputs are draws rather than the notebook's exact numbers.

The optional crypto adapter (`CRYPTO_ADAPTER_MODULE`, `scripts.crypto_jobs`) imports models and runs from another pipeline into separate tables; leave it unset. Its records are shown with `?source=records`; see [CRYPTO_INTEGRATION.md](CRYPTO_INTEGRATION.md).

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
| `ModuleNotFoundError` | Activate `.venv` and install both requirement files (step 2) |
| PowerShell blocks `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`, then activate |
| Crypto pages say no models are installed | Check that `models\crypto\manifest.json` exists (step 4) |
| Crypto release checksum error | A model file was changed; extract `crypto_models.zip` again |
| Stock pages are empty | Install the stock data and models (step 5), then run `python -m scripts.update_data` |
| Stock checksum mismatch | Restore the exact original stock data snapshot; do not bypass the check |
| Stock portfolio stays in cash | Check for a pending allocation and the next completed trading session |
| Prices or portfolios are not updating | Run the step 6 commands, or check the scheduled tasks (section 6) and Data & model status |
| No new data at the weekend | The last trading period may already be processed |
| Scheduled task returns 0 but nothing changed | Check the data date and job history on the website, not only the exit code |
| Charts are missing | Check the internet connection (Plotly.js loads from a CDN) and the browser console |
| Database migration fails | Stop the jobs, keep a backup of `data/investment.db` and read the error; never delete the ledger to fix it |
