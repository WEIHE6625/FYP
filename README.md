# Investment Lab

A standalone Flask application for stock return forecasting, historical portfolio simulations and independent stock/crypto paper accounts. No separate research workspace is required.

Frontend design approach: adapted from [Unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0). The interface uses restrained typography, aligned financial tables, one muted accent and meaningful chart colors. No new frontend framework or runtime dependency is required.

## Data and model files

The repository contains source code only. Market data, trained models, the local database and Python environments are excluded by `.gitignore`, because they are large binary files that GitHub handles poorly. Download them separately from the project's shared drive and place them as shown below.

| Download | Extract into the folder containing `app.py` so that these paths exist | Used by |
| - | - | - |
| Stock data ZIP | `data/stock/raw/stock_prices.csv` (with its raw metadata), `data/stock/processed/panel_features.npz`, `data/stock/processed/feature_list.csv` | Stock prediction, backtesting and paper trading |
| Stock models ZIP | `models/stock/releases/original/` (six model/settings pairs, `parity_check.json`) | Stock prediction, backtesting and paper trading |
| Crypto release ZIP | `models/crypto/releases/<release_id>/` (`manifest.json`, `frame.csv.gz`, `market.csv.gz`, `forecasts.csv.gz`, `forecast_selection.csv`, `policies/`, `scalers/`) | Crypto prediction and backtesting |

Expected layout after extraction:

```text
FYP/
├─ app.py
├─ data/
│  ├─ stock/raw/stock_prices.csv
│  └─ stock/processed/panel_features.npz, feature_list.csv
└─ models/
   ├─ manifest.example.json          (in the repository)
   ├─ stock/releases/original/        (stock models)
   └─ crypto/releases/<release_id>/   (crypto release)
```

From the folder containing `app.py`, extract each ZIP into its destination. For the crypto release, whose ZIP holds one `<release_id>` folder:

```powershell
New-Item -ItemType Directory -Force models\crypto\releases
Expand-Archive -Path "$HOME\Downloads\crypto_release.zip" -DestinationPath models\crypto\releases
Test-Path models\crypto\releases\*\manifest.json
```

The last command should print `True`. Place the stock files the same way, so that the paths in the table exist. If Windows adds an extra folder level (for example `models\crypto\releases\crypto_release\<release_id>`), move the inner folder up one level. The crypto release verifies every file's checksum when it loads, so do not edit or rename files inside it. Without a crypto release, the crypto pages show a message explaining what to add, and the stock pages still work.

The SQLite database `data/investment.db` and the `logs/` folder are created automatically on first start. Create the Python environment yourself (see the next section); it is never shared. Do not commit anything under `data/` or `models/` (except `models/manifest.example.json`), `.venv/` or `.env`.

To share a new crypto release, zip its folder from the repository root, for example `Compress-Archive -Path models\crypto\releases\<release_id> -DestinationPath crypto_release.zip`, and upload the ZIP to the shared drive.

## Apply the source update

1. Back up the entire existing application folder, especially `data/` and `models/`.
2. Extract the source update ZIP into that folder (the folder containing `app.py`) and replace matching files. Do not extract into a new empty folder. The ZIP contains source changes, not trained model binaries or market data.
3. Check that `data/stock/raw/stock_prices.csv` exists. If the file is named `stock_price.csv` instead, rename it to `stock_prices.csv`. Retain the original snapshot in your backup.
4. Keep `data/stock/processed/panel_features.npz`, `feature_list.csv`, the raw metadata, the SQLite database, and the six model/settings pairs under `models/stock/releases/original/`.
5. Activate your existing virtual environment and install dependencies if necessary:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python app.py
```

Open http://127.0.0.1:5000. If there is no virtual environment, create it first using `python -m venv .venv` (Python 3.12 recommended). Plotly is loaded from its CDN; charts need internet access. The rest of the UI and historical calculations work with stored local data.

## Historical stock prediction and backtesting

Select **Stock prediction**, then **Historical**. The six fixed XGBoost models generate direct cumulative adjusted-close return forecasts using the saved input windows and feature order. Historical origins must be trading sessions after the saved training cutoff (first eligible session: 2024-01-02). The latest mature origin is selected by default for the chosen horizon. The forecast history contains up to 12 recent origins ending at the selected date; the displayed MAE, RMSE and directional accuracy refer to those matured observations only.

Switch between Line and Candlestick to display the same observed adjusted market data. The dashed segment connects the origin price to the implied target price; it is a visual guide, not a predicted daily trajectory. Actual prices beyond the origin are retrospective outcomes, not model inputs. A direct return below -100% is not a valid positive price, so no endpoint is drawn.

Select **Stock backtesting** and run the default 2024-01-02 to 2025-12-31 simulation. Initial capital is $10,000, forecast horizon 126 trading days, monthly rebalance, fee 0.10%. You can select the other model horizons and daily rebalancing. The simulation begins in cash, generates its first decision at the first selected session close, and executes at the next observed open. Subsequent decisions use month-end closes or daily closes. Long-only target weights sum to one, with a 20% cap and covariance estimated from the preceding 252 daily returns. A conservative fee reserve avoids borrowing. SPY buy-and-hold and equal weight start at the same first execution open; equal weight follows the selected rebalancing frequency. Costs are charged on opening and subsequent trades, with no forced liquidation at the end.

Historical mode loads the frozen original model files directly; it does not require an active live release, network download, or new training. The export's file checksums and model dimensions are verified before prediction. Results use the currently stored adjusted historical snapshot and are calculated on demand (not point-in-time provider snapshots); they are not a guarantee of future returns. Historical backtests are deliberately not inserted into the current paper account or saved forecast ledger. The interface labels historical calculations separately from live paper records. No historical monthly model refit is performed in this version.

## Current paper trading

If the original model release is already active, leave it active. Check **Data & model status**. Otherwise, while the original historical CSV and NPZ snapshot are intact, run the previously supplied compatibility verification and import commands:

```powershell
python -m scripts.check_stock_integration
python -m scripts.import_models models/stock/releases/original
```

The optional verification script uses the existing `scripts/stock_reference.json` reference file. If you archived those files, restore them from your earlier source backup only if re-verification is needed. Keep `models/stock/releases/original/parity_check.json` after activation. If the original data has already been refreshed but the model was never activated, restore the frozen snapshot from backup before running verification and import; do not fabricate a marker.

After activation:

```powershell
python -m scripts.update_data
```

The job retrieves completed NYSE sessions, rebuilds the original feature panel, updates portfolio valuation, matures saved forecasts and generates the latest 120 predictions. The NYSE calendar start-date correction is included. Select **Current paper trading** on the prediction page to view these forecasts.

At the final completed stock session of the month, run:

```powershell
python -m scripts.rebalance_portfolios
```

This schedules the next eligible open. A subsequent data refresh reconciles the simulated fill using the completed daily bar. A missed execution is skipped, not backdated. Daily valuations and realized returns accrue over time. If a provider revises historical adjusted prices after positions are held, the existing price-basis guard blocks the refresh rather than silently corrupting holdings.

The existing monthly candidate training command is retained but automatic validation/activation has not been approved. Do not schedule it yet. Crypto paper trading remains disabled; historical crypto replay is described below. The current source update is focused on the stock interface and historical simulation.

## Historical crypto prediction and backtesting

The crypto pages replay a frozen research release: hourly BTC, ETH and ADA spot trading by PPO policies (B2 market only; M1, M2, M4, M5 with forecast signals) against equal-weight buy and hold (B1) on the September–November 2026 holdout. They never change the crypto paper account. Live crypto paper trading is not connected yet.

- **Crypto backtesting** replays every saved policy for a chosen date range and capital, with the release's fees, spread, slippage, 50% coin cap, stop-loss and take-profit. It shows mean equity, drawdown and coin prices per strategy, a seed-by-seed table, and the allocation and trades of one selected policy.
- **Crypto prediction** shows frozen forecasters by coin, target and horizon (1h to 30d). The filters list only combinations with an exported model. Regression targets (log return, MFE, MAE) are compared with realized hourly outcomes once their horizon has matured. Classification targets show predicted class shares and probabilities.

The app needs only NumPy and pandas for this. The research run is converted once into a release under `models/crypto/releases/<release_id>/` (ignored by git; share it as a zip like the stock models):

1. In the research notebook `02_trading_simulation.ipynb`, after the simulation cell, save the replay inputs:

```python
# Save the replay inputs so scripts.export_crypto_bundle can package this evaluation for the dashboard.
period, frame = next(iter(frames.items()))
frame.to_csv(EVAL_DIR / "holdout_frame.csv.gz", index=False)
start, end = PERIODS[period]
forecasts = [read_forecast(row, start - HOUR, end)[0].rename(columns=lambda c: c.removeprefix(f"{row.key}_")).assign(key=row.key) for _, row in manifest.iterrows()]
pd.concat(forecasts, ignore_index=True).to_csv(EVAL_DIR / "holdout_forecasts.csv.gz", index=False)
```

   Optionally, to show more horizons than the PPO inputs, also write `dashboard_selection.csv` (columns `coin, target, horizon, key, model, feature_set, training_window, threshold, metric, score`) and `dashboard_forecasts.csv.gz` (columns `available_at_utc, key` and the prediction or class-probability columns) to the same folder. Without them, only the PPO input horizons are shown.

2. With the research environment (it needs `stable-baselines3` and `joblib` to read the saved files), from this folder:

```powershell
python -m scripts.export_crypto_bundle <path to training_run>\simulations\<evaluation>
```

The exporter verifies the training checksums, converts each PPO actor to NumPy arrays and checks it against `PPO.predict(deterministic=True)`, then replays the full holdout and compares the final equity of every policy with notebook 02. The newest release is used unless `CRYPTO_RELEASE` names a folder in `.env`. Each file's checksum is verified when the app loads the release.

## Verification and limitations

The existing six core tests and added historical simulation tests are included. The historical model outputs and all six horizons were exercised with the supplied stored data for both daily and monthly rebalancing. No actual live market download was performed in the development environment. Flask was not available in that environment, so the running Flask server and its routes still require verification on the local machine. All seven page templates were rendered with representative data using Jinja, and the stock prediction, backtest and dashboard HTML were checked in Chromium with a locally supplied Plotly library. The line/candlestick and theme controls passed these browser checks. These checks are not a substitute for running the actual Flask server. The original trained model binaries and historical source files are not modified by this update.
