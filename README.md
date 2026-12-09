# Investment Lab

A local research and educational application for stock and cryptocurrency forecasting, paper trading and historical backtesting. All money and orders are simulated. The stock backtesting page provides automatic research backtests and a separate interactive historical simulator. The crypto pages support an exported local PPO release and records imported via the optional crypto adapter.

## 1. Architecture and folders

One Flask server, one SQLite database (`data/investment.db`), shared templates/CSS/Plotly.js and independent asset workflows. Stocks use USD and NYSE sessions; crypto uses USDT and UTC hourly/daily candles. Crypto runs use dedicated tables in the same schema so the stock account and its forecasts cannot be mixed with PPO strategy/seed records.

```text
FYP/
  app.py, config.py, .env.example
  README.md, CRYPTO_INTEGRATION.md
  requirements.txt, requirements-crypto.txt
  database/
    connection.py, schema.sql, migrations/
  data/
    stock/raw/, stock/processed/
    crypto/raw/, crypto/processed/
  models/
    stock/releases/original/
    crypto/         # Crypto models from the crypto-models-v1 GitHub release (not in Git)
  services/
    stock/          # Existing data, features, prediction, optimization, backtest, simulation
    crypto/         # Local release runtime, adapter and imported records
    trading/        # Existing stock execution and valuation services
  routes/           # Flask blueprints for dashboard, stocks, crypto, stock actions
  templates/        # Shared base and asset pages
  static/css/, static/js/
  scripts/          # Independent job entry points; shared job logging
  tests/
  run_daily_jobs.bat, run_crypto_jobs.bat
```

The original stock algorithms, model artifacts and scheduled entry points remain unchanged. The crypto adapter is not configured by default. See [CRYPTO_INTEGRATION.md](CRYPTO_INTEGRATION.md) for the exact interface, data contract and pending decisions.

## 2. Install or apply the update

Work in the repository root (the folder containing `app.py`). Git holds the code only: databases, market data caches and trained crypto models are not committed, so a fresh copy needs the crypto model release from the repository's GitHub Releases page (step 2).

Use Python 3.12 or 3.13 on Windows. Python includes SQLite, and the UI does not need Node.js. Internet is needed for Binance and market downloads and for the Plotly CDN.

1. Create the environment and run the tests:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-crypto.txt
python -m pytest -q tests
```

`requirements-crypto.txt` adds a CPU build of PyTorch (about 250 MB), which only the crypto paper-trading update needs for the M6 Kronos strategy. Leave it out if you only browse the pages and run backtests.

2. Install the crypto model release. It is too large for Git (687 MB, mostly the fine-tuned Kronos weights), so it is attached to the GitHub release **crypto-models-v1** as `crypto_models.zip` (592 MB). While signed in to GitHub with access to the repository, open the repository's **Releases** page, download `crypto_models.zip` from **crypto-models-v1**, and extract it into `models\crypto\`:

```powershell
Expand-Archive -Path $HOME\Downloads\crypto_models.zip -DestinationPath models\crypto
```

Afterwards `models\crypto\manifest.json` must exist, next to the `live`, `inputs`, `kronos`, `policies` and `scalers` folders. The ZIP holds both the forecasting models (prediction page and agent inputs) and the PPO agents. With the GitHub CLI, `gh release download crypto-models-v1 -p crypto_models.zip -R WEIHE6625/FYP` downloads the same file. The app checks every release file against the manifest's checksums, so do not edit or re-save files inside the folder.

3. Load the crypto prices and start the paper portfolios, then start the website:

```powershell
python -m scripts.update_crypto_prices
python -m scripts.update_crypto
python app.py
```

The first `update_crypto` starts every strategy's paper portfolio at the latest completed hour; later runs catch up the missed hours (section 5 sets this up to run every hour). The backtesting page works straight away, without either command.

For an existing installation, stop Flask and wait for the background jobs to finish before updating. Back up the database with SQLite's backup facility, or close all connections before copying it with its WAL files.

Skip creation of `.venv` if it already works. Open http://127.0.0.1:5000. `Ctrl+C` stops Flask. `initialize()` runs `schema.sql` and the additive SQL migrations automatically; no manual SQL or database reset is needed. The local PPO portfolios and adapter-imported runs have separate ledgers. Opening an older PPO database preserves its fills in the renamed policy ledger.

Optional `.env` settings are documented in `.env.example`. Leave `CRYPTO_ADAPTER_MODULE` unset until the real adapter is verified. Both processes must use the same `DATABASE_PATH`. If setting a custom path, prefer an absolute path. Never commit credentials.

## 3. Stock model and data setup

The repository or a separate verified artifact bundle must supply:

- `data/stock/raw/stock_prices.csv`, `model_tickers.json`, `stock_manifest.json`.
- `data/stock/processed/panel_features.npz`, `feature_list.csv`.
- `models/stock/releases/original/manifest.json` and the six `return_*d/model.json` and `settings.json` pairs (1, 5, 21, 63, 126, 252).
- `scripts/stock_reference.json` and the original parity verification script.

The working data cache in an existing installation may already be refreshed. Do not replace it or re-import models when all six active horizons are registered. For a fresh database, the original untouched CSV/NPZ snapshot must match the original manifest and reference. If needed, obtain the original research snapshot from the stock developer before refreshing data. The refreshed cache alone cannot establish initial parity.

First activation only, with the original snapshot intact:

```powershell
python -m scripts.check_stock_integration
python -m scripts.import_models models/stock/releases/original
```

The verification writes `parity_check.json`. Do not fabricate this file or change checksums to bypass verification. Historical prediction and backtesting can use the original model artifacts without active registration. Current paper trading requires all six active models.

## 4. Using the website

The theme toggle is at the top right. Tables scroll horizontally when necessary. Price charts support line/candlestick switching, wheel zoom, drag or Shift+wheel panning while zoomed, and Reset view.

| Page | Purpose |
| --- | --- |
| Dashboard | Stock paper account, crypto readiness, recent jobs |
| Stock prices | Observed cached daily prices for 20 stocks and SPY |
| Stock prediction | Historical or latest saved return forecasts and input-window details |
| Stock portfolio | Virtual funds, holdings, allocation preview, manual and monthly decisions |
| Stock backtesting | Automatic backtesting and interactive historical portfolio simulation vs SPY and equal weight |
| Crypto prices | Completed hourly/daily Binance spot candles in the local database |
| Crypto prediction | Latest forecasts and historical replay, grouped by hourly or daily horizons |
| Crypto portfolio | Local PPO paper portfolios or imported strategy/seed runs |
| Crypto backtesting | Local holdout replay or imported historical replay runs |
| Data & model status | Market coverage, model status, stock scheduler and asset-specific job history |

The crypto prediction, portfolio and backtesting pages show the installed local PPO release. Crypto prices reads the saved Binance spot candle cache.

Stock and crypto use the same sidebar, theme, price-chart controls and linked performance charts. Crypto Prices and grouped Crypto Prediction display Malaysia time (MYT). Binance candle boundaries and database timestamps use UTC. Prices and balances are in USDT. Imported crypto records and local PPO portfolios use their own tables in the same SQLite file as the stock account. Portfolio pages read saved values. The crypto CLI handles updates.

### Stock historical forecast

Select AAPL, Historical, 126 trading days, origin `2024-01-02`. This uses the original fixed release (training cutoff 2023-12-31). Horizons are trading sessions, not calendar days. Pending outcomes are shown until the target session exists. The dashed price connector is an endpoint guide, not a predicted daily path.

### Stock backtest, simulation

Example: start `2024-01-02`, end `2025-12-31`, capital 10,000 USD, horizon 126 trading days, monthly rebalancing, fee 0.10%. The historical simulation uses the original release, 20% maximum target weight, 252-session covariance lookback, long-only fractional positions and zero risk-free rate. Daily or monthly rebalancing can be selected. No trades are written to the current account.

### Interactive historical simulation (Stock backtesting)

Use **Stock backtesting → Interactive simulation** for a controllable demonstration without waiting for market sessions. This is independent of Automatic backtesting and of the current paper account. It does not run scheduled jobs or download market data.

1. Select two completed trading dates after the original cutoff, initial capital, forecast horizon and fee. Click **Start simulation**. Example: 2024-01-02 to 2025-12-31, 10,000 USD, 126 trading days and 0.10% fee.
2. Preview allocations if desired, or deposit/withdraw virtual cash before initialization. Click **Initialize portfolio** to schedule the initial allocation. No holdings exist until the first advance.
3. Choose a duration from the dropdown and press **Advance simulation**. Choices are 1, 5 or 21 trading days, a custom number of trading days, until a selected date, or until the next actual NYSE month-end. Weekends/holidays are skipped; a non-trading target date advances to the next available session. Count-based advances stop at the selected end date. Each intervening session is processed in order, including next-open fills, close valuations and month-end decisions. The final session cannot schedule a trade outside the selected period.
4. Pause at any processed close. Use **Rebalance now** (one decision per close, next-open execution) or **Preview allocations** (read-only). Month-end decisions stay enabled after initialization. Deposits and withdrawals are allowed with no pending allocation and before the next simulated session; withdrawals are limited to cash. All comparison portfolios must remain positive and at most $1 billion after funding. Cash changes take effect for the next recorded valuation, not the previous close.
5. Inspect recorded holdings for any already processed session without changing the simulated clock. Review target allocations, fills, funding and rebalancing history, equity and drawdown charts, benchmark metrics and CSV exports. All displayed market prices and forecasts are limited to processed dates (except planned execution dates and calendar controls). Other historical research pages remain accessible and may reveal future information; this is not a blinded experiment.
6. **Undo last advance** restores the saved state immediately before that advance, including positions, cash, decisions, fees, valuations, benchmarks and funding. It also discards any later actions. One undo checkpoint is retained, not an arbitrary rollback stack. After undo the run is marked as exploratory due to hindsight. **Reset simulation** requires typing RESET and replaces the saved run; export records first.

The simulator saves one local run automatically in the additive `stock_simulation` table (migration `002_stock_simulation.sql`). Closing and reopening Flask preserves it. The server freezes adjusted open/close data, historical forecasts from the verified original model artifacts, and the trailing covariance inputs when the run starts. Later market-data refreshes and candidate approvals do not change the saved snapshot. It uses only the original release, historical signal-date inputs and past 252-session returns in optimization; no future returns are used for decisions. Adjusted historical data are not a point-in-time corporate-action archive. Reset to use a different snapshot. Do not inspect the server-side snapshot to inform decisions if demonstrating chronological simulation.

The engine reuses the existing optimizer and fee-aware automatic-backtest fractional-unit execution. SPY invests at the first strategy execution and then holds; equal weight rebalances at the same execution dates (including manual decisions). To match external deposits and withdrawals, benchmark cash and units are proportionally scaled at the current close as synthetic subscriptions/redemptions without trading fees; these are not discretionary fills. Equity charts include funding; time-weighted returns, risk statistics and drawdown exclude funding. Annualization uses 252 sessions, as in the automatic stock backtest. The comparison is for interactive exploration, not a replacement for the original fixed research evaluation. Exports identify the original release and whether undo was used.

No changes to the current stock account, crypto accounts, model release files or Task Scheduler are required. Run `python -m pytest -q tests` after applying the update. This command runs the application tests.

### Stock paper trading

1. Confirm six active models on Data & model status.
2. Run **Update market data** to refresh the completed daily data, predictions and portfolio valuation.
3. On Stock portfolio, configure initial capital with the new simulation control if desired, or use virtual funds when eligible.
4. Preview allocations, then Initialize portfolio on an eligible completed session. Later, use manual rebalance when eligible. Automatic month-end decisions remain enabled regardless of manual decisions.
5. Fills are confirmed using the next eligible opening price once its completed bar is available. Missed execution opportunities are skipped rather than inventing past trades.

The current account uses the 126-session signal, monthly + manual Maximum Sharpe decisions, 20% cap and 0.10% trading fee. Deposits/withdrawals require a current valuation, no pending allocation and a time before the next open. Withdrawals are limited to cash. Funding is excluded from investment returns. A new simulation archives the previous account history. Preview does not execute trades.

### Local PPO release

The app loads the crypto release installed directly in `models/crypto/` (its `manifest.json` and model files). Keep the files and the checksum manifest together. The release id inside `manifest.json` (`lots_loss1.5_M3_M4_M6`) labels the paper-trading records.

- **Prediction** uses the latest completed candle to run the release's selected model for each supported target and horizon. The crypto pages show the local release; the imported-records view of the adapter is reachable only with `?source=records`. Select the cryptocurrency and **Hourly** or **Daily**. Each target has a timeline of its configured horizons. Classification timelines show the most likely class. The historical replay table includes model names and validation scores alongside predictions and actuals. Live inputs are fetched on demand.
- **Historical forecasts** expands to a Malaysia-time candle-close picker. Choose an hourly close at the top of an hour or pick a daily date to use that day's 8:00 AM MYT close. The app runs the frozen models on local features through that candle and displays actual outcomes from subsequent candles. Actuals are pending until the horizon ends and unavailable when the required local candles or class calibration are missing. The installed trend calibration was recovered from archived experiment reports and checked against the exported model hashes.
- **Portfolio** displays the latest saved local PPO paper portfolios. The benchmark and each strategy/seed have separate virtual holdings in `crypto_policies`, `crypto_equity` and `crypto_policy_fills`. Run `python -m scripts.update_crypto` to process completed hours. Opening the portfolio page is read-only.
- **Backtesting** replays the policies over the date range supplied by the release. The backtest uses a separate simulation.
- **Until yesterday** (backtesting checkbox) continues the replay after the research holdout through the end of yesterday (UTC days, so the day ends at 08:00 MYT). `python -m scripts.update_crypto` rebuilds those later hours from Binance with the release's own forecasters and saves them in `data/crypto_live/<release_id>.csv.gz`. Those hours use complete live on-chain and perpetual-futures data, whereas the research holdout files have no on-chain values from mid-2026 and no perpetual close for much of November. These days count fully in the backtest, but they are not part of the report's holdout results.

The installed release `lots_loss1.5_M3_M4_M6` holds the three best per-lot agents of the report (section 5.7, Table 5.21): M3 (TP/Hold/SL), M4 (trend direction) and M6 (Kronos), plus the forecast-free baseline B2 (market data only), each with seeds 42, 123 and 2026, trained with loss weight 1.5 in notebook 01_7b. The backtest compares every strategy with B2 ("vs B2", "Improvement vs B2"); buy and hold (B1) remains the market benchmark. A per-lot agent opens a separate lot with each buy (up to four per coin), sells each lot on its own once it is two hours old, and has no automatic stop-loss. Over the September–November 2026 holdout the dashboard replay reproduces the notebook's final equity for every seed (mean net return M3 −1.02%, M4 −1.27%, M6 −1.72%, B2 −6.22%; buy and hold −27.48%). M6 reads forecasts from the fine-tuned Kronos models in the release's `kronos/` folder. Updating its paper portfolios therefore needs PyTorch (see `requirements-crypto.txt`); the pages and the backtest do not. Kronos samples one price path per forecast, so live M6 inputs are draws from the same model rather than the notebook's exact numbers. Each candle has its own fixed seed, so rerunning an update gives the same forecast. A strategy added to an installed release later (as B2 was) starts its paper portfolios at the same hour as the others and catches up on the next update.

### Imported crypto records

This view reads the adapter's registered models, forecasts and saved runs from SQLite. See [the adapter contract](CRYPTO_INTEGRATION.md) for the import interface. The optional `python -m scripts.crypto_jobs` CLI runs that adapter when `CRYPTO_ADAPTER_MODULE` is configured.

### Export a per-lot release (notebook 01_7b)

After a loss-weight run of notebook 01_7b, package chosen strategies at one loss weight from the folder containing `app.py`, with the research environment (`stable-baselines3`, `torch`, `joblib`, `xgboost`):

```powershell
python -m scripts.export_lot_release --loss-weight 1.5 --strategies B2 M3 M4 M6 --release-id lots_loss1.5_M3_M4_M6 --force
```

By default it reads the run from `rf-learning/results/ppo_loss_weights`, the market data and Kronos weights from the Kaggle input folder `rf-learning/_work/kaggle_upload/fyp-ppo-lots-inputs`, and the holdout forecasts from `rf-learning/_work/kaggle_lots/local_forecasts`. It rebuilds the notebook's holdout frame and checks that the row count matches. It converts each policy and checks it against `PPO.predict`, and checks each XGBoost/PatchTST forecaster against the notebook 01_7a forecasts. It copies the prediction-page models of the newest release, then replays the holdout and compares every seed's final equity with `evaluation/metrics_by_seed.csv`. Choose strategies by their mean over seeds, not by the best seed.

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

Both export scripts write the new release straight into `models/crypto/`; `--force` replaces the one installed there. To share it, zip the contents of `models\crypto` and attach the ZIP to a new GitHub release (keep it out of Git; `models/*` is ignored apart from the stock release):

```powershell
Compress-Archive -Path models\crypto\* -DestinationPath crypto_models.zip
```

## 5. Automation

Stock automation runs the existing daily workflow (`update_data`, `rebalance_portfolios`, due candidate retraining). Flask and VS Code can be closed. The stock scheduler should continue using its existing name, `Investment Lab Daily Jobs`, 7 AM Malaysia time daily and a logon trigger. US regular market close occurs at 4 AM or 5 AM MYT depending on US daylight saving time. The job uses completed bars, not intraday quotes. Weekends may produce no new data. Candidate retraining is not activation; approval remains manual. The current setting `MAX_VALIDATION_RMSE_RATIO` is optional (default no RMSE deterioration). Check the candidate review page.

Manual commands from the project root:

```powershell
.\run_daily_jobs.bat
python -m scripts.update_data
python -m scripts.rebalance_portfolios
python -m scripts.retrain_models --manual
```

### Windows Task Scheduler (stock)

If the named task is already registered and working, leave it unchanged. For a new local installation, open Windows PowerShell as administrator **under the intended Windows user**, change to the repository root and run the following once. It creates a new task only if one does not already exist.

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

The task requires a signed-in session. A logon trigger can run before 7 AM too; completed periods are deduplicated. A powered-off computer cannot run jobs. Wake timers depend on hardware and power settings. On later sign-in, the logon trigger attempts the job; missed-start recovery may also run after a delay. Network availability is not guaranteed.

```powershell
Get-ScheduledTaskInfo -TaskName "Investment Lab Daily Jobs"
(Get-ScheduledTask -TaskName "Investment Lab Daily Jobs").Settings.StartWhenAvailable
(Get-ScheduledTask -TaskName "Investment Lab Daily Jobs").Triggers
Get-Content .\logs\jobs.log -Tail 20
```

`LastTaskResult = 0` confirms process exit, not a fresh data update. Verify the latest job and session on the website. To test manually, use `Start-ScheduledTask -TaskName "Investment Lab Daily Jobs"`.

### Crypto automation

**Binance price refresh.** Run `python -m scripts.update_crypto_prices` to populate the price chart for BTCUSDT, ETHUSDT and ADAUSDT. The first run loads up to 2,000 completed candles per symbol and interval. Later runs fetch newer candles, including missed candles within that window. Hourly and daily periods are recorded independently in `job_runs`. A successful period is skipped on subsequent calls. A failed refresh preserves saved prices and can retry.

On Windows, register the separate price-only task from the project folder:

```powershell
.\scripts\register_crypto_price_task.ps1
```

The task runs at two minutes past every hour and at sign-in. Daily candles are fetched once per UTC day, normally at 08:02 Malaysia time. The task runs while the Windows user is signed in and can run with Flask closed. Use `-PythonPath` if the app uses a virtual environment outside the project. The job writes completed candles to the same `DATABASE_PATH` used by Flask. The prices page reads that cache whenever it is opened or reloaded.

**PPO paper trading.** `python -m scripts.update_crypto` catches the paper portfolios up to the latest completed hour. To run it every hour, register its task from the project folder:

```powershell
.\scripts\register_crypto_paper_task.ps1
```

The task runs at five minutes past every hour (after the price task) and at sign-in, with the project `.venv`; pass `-PythonPath` for another environment. That environment needs `requirements-crypto.txt`, as M6 runs the Kronos models, and the script refuses one without PyTorch. Like the price task, it runs only while the Windows user is signed in. Hours missed while the computer was off are caught up on the next run. Check it with `Get-ScheduledTaskInfo -TaskName "Investment Lab Crypto Paper"`.

**Adapter.** `run_crypto_jobs.bat` and `python -m scripts.crypto_jobs` run the separate, optional adapter when `CRYPTO_ADAPTER_MODULE` is configured. Adapter scheduling, decision timing and recovery rules are pending. The price task uses public data and has no adapter, PPO or credential dependency.

## 6. GitHub collaboration

Apply this update on a branch, run tests, review the diff and merge through a pull request. The partner can clone/pull the same repository; no separate full prototype archive is needed. Review `.gitignore` against existing tracked files. Git ignore does not untrack files already committed. Keep databases, credentials, logs, caches and large generated model/data artifacts out of source commits. Share required releases and dataset snapshots through an agreed artifact channel with hashes; do not remove any local required stock data. Do not push the personal paper account database. Both developers should use their own local database copy with the same schema.

## 7. Troubleshooting

| Issue | Action |
| --- | --- |
| Missing module | Activate the intended `.venv`; install requirements |
| PowerShell activation blocked | Use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` then activate |
| Original stock checksum mismatch | Restore exact original snapshot; do not bypass checks |
| Forecast date beyond calendar | Check installed calendar range and latest code; do not substitute calendar days for sessions |
| Missing market sessions | Retry after source data are complete; never fill with future data |
| Stock portfolio remains in cash | Check pending allocation and next completed execution session |
| No new jobs on weekend | The last successful period may already be processed |
| Scheduler returns 0 but no new results | Check data date and job history, not only exit code |
| Crypto empty | Check for an intact local release or imported records in the selected view |
| Charts missing | Check Plotly CDN and browser console |
| Database migration fails | Stop jobs, preserve backup, inspect error; never delete ledger to fix it |

Keep [CRYPTO_INTEGRATION.md](CRYPTO_INTEGRATION.md) until integration acceptance. It may be archived or deleted afterward; move any ongoing setup/runtime instructions into this README first.
