# Investment Lab — Project B

Local Flask / SQLite investment application for educational paper trading. This is an initial implementation, not a production trading system. No real orders, no login, no payment gateway, no fake market results.

## 1. Setup (Windows PowerShell)

Recommended: Python 3.11 or 3.12, 64-bit. Extract the ZIP, open PowerShell in the `investment_app` folder, and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000. SQLite creates `data/investment.db` automatically with separate USD 10,000 stock and crypto paper accounts. Stop with Ctrl+C. No separate SQLite installation is required. Bootstrap and Plotly are loaded from CDNs; internet access is required for those assets. The dashboard displays empty states until real artifacts/data are connected.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 2. Directory layout

- `app.py`, `config.py`: app initialization and centralized settings.
- `routes/`: read-only Flask pages for overview, prediction and portfolio.
- `services/stock/`: download, feature integration, panel, model import/prediction, training and optimizer.
- `services/crypto/`: explicit teammate adapter contract; not yet connected.
- `services/trading/`: broker interface, simulated fills, fees, execution, valuation.
- `database/`: SQLite connection and nine-table schema.
- `scripts/`: import and scheduled job entrypoints.
- `templates/`, `static/`: Jinja, Bootstrap, Plotly, light/dark mode.
- `models/`, `data/`, `logs/`: runtime files; don't commit credentials or model binaries.
- `tests/`: synthetic tests isolated from real portfolios.

Coding follows the agreed style: snake_case, descriptive names, type annotations, short comments above functions, single-line function calls and conditions, blank lines between logical sections, small functions, stateful broker class, no ORM.

## 3. Connect Project A (required before forecasting)

The actual V9 source, 196 feature formulas, original NPZ structure, six model files, saved settings and frozen reference predictions were not supplied. Do not recreate these by guessing. Copy the original feature logic and write a small adapter in `services/stock/features/` exposing `build_panel(raw_path: Path, output_path: Path) -> None`, then set `STOCK_FEATURE_BUILDER` in `.env` (see `.env.example`). The raw CSV columns are `date,symbol,open,high,low,close,raw_close,volume`; open/high/low/close are adjusted. Original feature definitions, feature order, warm-up, precision and source data must be preserved. Use SPY as reference only.

The following **proposed integration format** is not a claim about the original NPZ format. Adapt the original data into these keys without changing values:

| Key | Shape / type |
|---|---|
| dates | (T,), YYYY-MM-DD strings, complete ordered trading sessions |
| tickers | (20,), exact `config.TICKERS` order |
| feature_names | (196,), strings, unique |
| features | (T,20,196), numeric array, causal features, early warm-up NaNs allowed |
| adjusted_close | (T,20), finite positive prices |

Set `data/stock/processed/panel_features.npz` as output. The example matrix concatenates last, index `window//2`, first, mean, population standard deviation and 20 one-hot columns; exact midpoint/std/dtype must be checked against original `panel.xgb_matrix`. Do not enable forecasting until frozen sample parity is verified. The six input dimensions are 1000 (All196), 100 (MI16), 140 (MI24).

Expected release directory `models/stock/releases/<release_id>/` contains `manifest.json` and `return_1d/`, `return_5d/`, `return_21d/`, `return_63d/`, `return_126d/`, `return_252d/` each containing `model.json` and `settings.json`. The proposed manifest contract is shown in `models/manifest.example.json`. For each model, include the actual relative paths and SHA256 hashes; settings require `window`, `refit_selected_features`, `selected_step`, and original `params`. The Project A export's real format may differ; map it explicitly, don't change original model bytes. Set `parity_verified` true only after reproducing saved predictions on a frozen sample, not just after inspecting dimensions. Release IDs must be unique and artifacts immutable.

```powershell
.\.venv\Scripts\python.exe -m scripts.import_models models/stock/releases/original
```

The loader verifies checksums, six horizons, feature counts and model dimensions; SQLite activation is atomic. Preserve previous release files. `parity_verified` is a manual attestation, not an automated parity comparison. Model import requires the source artifacts and an agreed parity tolerance.

## 4. Workflows and scheduling

After connecting the feature pipeline and verified model bundle:

```powershell
.\.venv\Scripts\python.exe -m scripts.update_data
.\.venv\Scripts\python.exe -m scripts.retrain_models
.\.venv\Scripts\python.exe -m scripts.rebalance_portfolios
```

`update_data`: download through latest completed NYSE session, regenerate panel, reject stale/incomplete panel, reconcile prior planned allocations at observed session open, record valuation, mature labels and generate 120 forecasts (20 x 6). Market opens are reconciled using completed daily bars, so this is delayed simulation, not an actual intraday fill. No retrospective fills when the original execution session was missed. Historical adjusted-price revisions after fills block refresh pending manual reconciliation. The full historical download and strict missing-session checks may require adjustment to match Project A's actual data coverage.

`retrain_models`: month-end only; fixed feature order, window, parameters and boosting rounds, expanding mature labels. Candidate holdout is a proposed 21 mature origins with purged overlap. Incumbent comparison refuses a holdout overlapping its training cutoff; this can prevent monthly retraining for long horizons. Decide an alternative independent validation baseline / acceptance criteria before unattended training. No automatic activation: candidate saved for review; previous release stays active. The candidate manifest remains unverified until reviewed and imported. No monthly Optuna or neural training.

`rebalance_portfolios`: month-end only, uses current active 126-day predictions, 252 daily returns, covariance shrinkage, zero risk-free rate, long-only, 20% cap, weights sum to one. Persists a monthly target decision; the next completed session's observed open is used for simulated execution only if the decision preceded that open. Sell first, fee reserve, fractional units, confirmed fills are the source of holdings. The 0.10% fee is applied to each buy and sell. Reserve of 2x fee rate is a conservative implementation choice, leaving a small cash residual. Target weights are not executed weights. No payment or real broker.

**Scheduling is not installed.** Configure Windows Task Scheduler with `.venv\Scripts\python.exe` as the program, `-m scripts.update_data` as arguments, and project root as Start in. Schedule after the US market close, accounting for daylight saving and holidays; an hourly trigger around close is acceptable because successful session jobs are idempotent. Month-end training and rebalancing should run in sequence, not concurrently. Until candidate acceptance is agreed, use manual review/import before rebalancing; if review fails, explicitly decide whether to use the previous model or skip that month's rebalance. Do not enable autonomous execution before integration testing. The computer must be running. Jobs use a file lock, database period keys, and failure logs. Recovery of missing valuation days requires a deliberate backfill procedure; not implemented. Scheduled scripts do not run inside Flask.

## 5. Crypto integration

Your teammate needs to provide supported symbols, trained model artifacts, preprocessing/scaler, horizon/unit, valuation calendar, RL policy, state/action mapping (weights or trade actions), supported order rules, fee assumptions and retraining cadence. `services/crypto/integration.py` defines a starting adapter contract. Crypto pages and separate paper account exist, but crypto prediction, RL execution, valuation and scheduling are intentionally disabled. No fabricated crypto data. Fee-free assumption is provisional and labelled.

## 6. Validation status

- Passed core tests using synthetic inputs: database/account isolation, fees/ledger/duplicate protection, optimizer constraints, matrix ordering and dimensions, atomic rebalance/valuation and rollback. See `tests/`.
- Python compilation checked. No actual Project A artifact or frozen parity data was available.
- Flask/yfinance are unavailable in the build environment, and network installation was unsuccessful. Browser routes, real downloads and full daily/monthly workflow are unverified. Install dependencies locally and run the app before proceeding.
- Actual weight display, schedule recovery, pending-order detail, prediction-history visualization, corporate-action reconciliation and end-to-end acceptance tests need further verification/completion. Rebalance decisions are stored pending; individual order rows are created when simulated fills are confirmed, not separately queued in advance.
- Real-money execution is deliberately out of scope. Do not present the simulation as a real-money brokerage platform or claim returns are guaranteed.

## 7. Next required inputs

1. Original Project A source ZIP (V9 / updated notebooks if relevant), six exported model/settings pairs, existing feature data and frozen sample predictions.
2. Teammate crypto source and model/policy artifacts.
3. Approved stock candidate validation rule, schedule and desired corporate-action treatment.

Back up database and model files together; do not edit historical fills manually. This release is a foundation for satisfying the plan, not a claim that every planned requirement is already verified.
