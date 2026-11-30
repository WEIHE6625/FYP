# Investment Lab

A standalone Flask application for stock return forecasting, historical portfolio simulations and independent stock/crypto paper accounts. No separate research workspace is required.

Frontend design approach: adapted from [Unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (CC BY 4.0). The interface uses restrained typography, aligned financial tables, one muted accent and meaningful chart colors. No new frontend framework or runtime dependency is required.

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

The existing monthly candidate training command is retained but automatic validation/activation has not been approved. Do not schedule it yet. Crypto integration remains disabled until the compatible forecasting models and allocation policy are supplied. The current source update is focused on the stock interface and historical simulation.

## Verification and limitations

The existing six core tests and added historical simulation tests are included. The historical model outputs and all six horizons were exercised with the supplied stored data for both daily and monthly rebalancing. No actual live market download was performed in the development environment. Flask was not available in that environment, so the running Flask server and its routes still require verification on the local machine. All seven page templates were rendered with representative data using Jinja, and the stock prediction, backtest and dashboard HTML were checked in Chromium with a locally supplied Plotly library. The line/candlestick and theme controls passed these browser checks. These checks are not a substitute for running the actual Flask server. The original trained model binaries and historical source files are not modified by this update.
