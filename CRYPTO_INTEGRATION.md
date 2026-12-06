# Crypto integration guide

This guide covers the adapter and imported-record tables. For the local PPO release workflow and its separate paper ledger, see [Local PPO release](README.md#local-ppo-release).

For the developer integrating the cryptocurrency research into Investment Lab. This is a handover contract, not a second application or an implementation of the research models. The source reviewed was the supplied stock `fyp_prototype.zip` and cryptocurrency Chapters 1, 3, 4 and 5; the partner's GitHub branch was intentionally not consulted. Chapter 5 describes an existing dashboard but the source, model releases and schema were not supplied. Reuse the verified research code; do not retrain or replace it to fit the stock pipeline.

## 1. Confirmed research specifications

| Item | Documented setting |
| --- | --- |
| Assets | BTCUSDT, ETHUSDT, ADAUSDT; one USDT balance per strategy run |
| Data | Binance completed spot 1h/1d candles; Coin Metrics Community; Binance perpetual-futures predictors only |
| Forecast models compared | XGBoost, PatchTST, Chronos-2, Kronos |
| Target selection | Best validation configuration per coin, target/output and short/long group; 30 selected configurations, frozen before PPO |
| Regression primary score | RMSE reduction relative to target-specific baseline |
| Classification primary score | Macro-F1 |
| PPO | Stable-Baselines3, deterministic evaluation, seeds 42, 123, 2026 |
| Research capital | 10,000 USDT; prototype default/user-adjustability TBD |
| Research time | Training labels finish before 2024-09-01; validation 2024-09-01 to 2025-08-31; PPO development 2024-09-01 to 2026-08-31; holdout 2026-09-01 to 2026-11-30 (UTC) |
| Trading | Hourly, long-only spot; no margin, leverage, shorting, real orders |

Source: Chapter 3 §§3.3–3.6, Chapter 4 §§4.2–4.7, Chapter 5 §§5.2–5.5. Actual results/selected release IDs not available in the supplied incomplete Chapter 5.

### Forecast targets and eligible research horizons

| Target key | Meaning | Hourly | Daily |
| --- | --- | --- | --- |
| `log_return` | Natural-log forward close return | 1, 6, 12 h | 1, 7, 30 d |
| `mfe` | Maximum favourable excursion, % | 3, 6, 12 h | 1, 7, 30 d |
| `mae` | Maximum adverse excursion, positive magnitude % | 3, 6, 12 h | 1, 7, 30 d |
| `triple_barrier` | TP / Hold / SL first-touch classes | 1, 6, 12 h | 1, 7, 30 d |
| `trend_direction` | Up / sideways / down | 3, 6, 12 h | 1, 7, 30 d |

Chapter 4 Table 4.5 and Chapter 5 §5.5.1 specify target-specific horizons. These are research candidates, not a promise that all horizons were exported. The UI lists only active imported model metadata. MFE and MAE may have different winning horizons; they are therefore independently selectable rather than forced into a pair. Do not confuse maximum adverse excursion with mean absolute error. Classification labels are not trading instructions. Use the original class map; no guessed class index ordering.

Chapter 5 reports 168 hourly/90 daily sequence steps for PatchTST, Chronos-2 and Kronos; XGBoost consumes one engineered row. Chapter 4 originally proposed up to 512 Kronos K-lines. Use actual release metadata, not a universal hardcoded window. Feature sets F1/F3 have 113 predictors; F2 hourly uses 15/15/40 and F4 daily 40/25/40 for BTC/ETH/ADA. Actual per-model feature order, scaler, imputation, checkpoint and model identity must come from the release. Preserve frozen train-only transforms. Research results are validation results, not an independent forecast test set; the untouched RL holdout assesses trading performance.

### Data and time conventions

- Normalize Binance milliseconds/microseconds explicitly. Preserve original source timestamps and checksums in raw files. Persist only validated closed candles. Use `YYYY-MM-DDTHH:MM:SS+00:00` (fixed-width UTC) in database keys. `open_at` is interval start; `close_at` is the exclusive interval end/availability boundary, not the exchange's last millisecond. `origin_at` is when the completed candle is known, not its opening timestamp. `available_at` is actual publication/availability time; never use forecasts before it. Verify this mapping against notebook timestamps before importing.
- Do not interpolate missing hours or cross gaps in features/targets/episodes. Keep official daily candles. External inputs must be aligned as of candle close with the original delays and freshness limits. Chapter 5 reports on-chain values absent after 2026-05-25 and throughout the holdout; preserve missing treatment. Do not silently fill from future data. Hourly forecasts expire after 1h, daily after 1d (Chapter 5 §5.5.4).
- Keep raw/processed features separate from the SQLite display cache. Research notebooks remain separate from Flask runtime. Supply explicit release and preprocessing fingerprints.

## 2. Paper trading research contract

B1 = equal-weight buy-and-hold; B2 = forecast-free PPO; M1 = log return; M2 = excursion; M4 = triple barrier; M5 = trend direction. B1 has no seed; each of the five PPO strategies has three seeds, giving 15 PPO policies and one benchmark run. Chapter 5 says the partner dashboard paper trades all strategies/seeds. **The integrated application's active/default strategies remain TBD**. No accounts/runs are created automatically by this update.

Chapter 4 §4.4.6: three continuous actions in [-1,1]. Negative sells that fraction of existing holdings; absolute action <=0.02 holds; positive requests that fraction of post-sale cash, normalized proportionally if total exceeds one. Sales precede buys; no negative cash or holdings; buys may not lift a coin above 50% of equity (B1 is exempt); no automatic forced sale due to price appreciation. Research fees: 0.10% exchange fee, 0.01% half-spread, 0.01% slippage, skip orders below 10 USDT. Observation after completed hour, execution at next hour open, valuation at next close; no execution across a gap. Use original notebook execution semantics and cost accounting; do not apply stock weight optimizer or fee-only broker. Training reward/penalties are not additional cash deductions. Backtest gross replay uses same actions without costs. Risk ratios use daily returns and sqrt(365), zero risk-free rate. Report all seeds/mean and dispersion; never choose the best holdout seed. Exact current deployment funding, cap configurability, policy selection and timing TBD.

## 3. File responsibilities and integration order

| Location | Responsibility |
| --- | --- |
| `services/crypto/integration.py` | Prepared adapter protocol and opt-in loader |
| `services/crypto/records.py` | Prepared read-side queries and forecast display conversion |
| `services/crypto/adapter.py` | Partner creates this module (name configurable); maps validated existing pipeline to adapter |
| `services/crypto/` | Partner places reusable data collection, feature builders, prediction, policy, backtest and training modules here as needed; do not create redundant empty files |
| `data/crypto/raw/`, `processed/` | Partner data cache; create folders when needed |
| `models/crypto/releases/<release_id>/` | Partner exported verified checkpoint/scaler/class map/etc. |
| `models/crypto/manifest.example.json` | Placeholder metadata; never activate it |
| `requirements-crypto.txt` | Partner fills verified runtime dependencies; stock requirements unchanged |
| `database/schema.sql`, `database/migrations/001_crypto_integration.sql`, `database/connection.py` | Shared schema and additive crypto tables |
| `routes/crypto.py`, `templates/crypto_*.html` | Prepared read-only pages, metadata selectors, CSV exports; partner wires actual import/inference/replay/action controls after agreement |
| `routes/dashboard.py`, `templates/dashboard.html`, `status.html`, `job_table.html`, `base.html` | Shared readiness/navigation/job history |
| `static/js/app.js`, `static/css/style.css` | Shared chart/theme/layout behavior |
| `scripts/jobs.py` | Asset-specific job keys, lock files and status |
| `scripts/crypto_jobs.py`, `run_crypto_jobs.bat` | Independent opt-in crypto entry point |
| `tests/test_crypto_integration.py`, `test_job_isolation.py`, `test_database_migrations.py` | Prepared contract and migration tests |

No changes are needed to the stock-specific data, portfolio, training or automation scripts, `routes/actions.py` or stock templates. `app.py` already registers the crypto blueprint, so no modification is needed. There is no new `crypto_actions.py` yet because funding/manual actions and activation rules remain unapproved. Do not import heavy crypto libraries in shared Flask modules. The stock app must launch without crypto dependencies.

Integration order: (1) inventory artifacts and dependency versions; (2) implement and test a release loader with checksums; (3) import completed bars and real model metadata; (4) validate matching forecasts against original notebook outputs; (5) port verified PPO and replay outputs; (6) test atomic persistence, timestamps, costs and isolation; (7) agree remaining decisions; (8) configure adapter/scheduler and add any approved UI actions. Do not activate releases before parity checks.

## 4. Artifact manifest and runtime

Populate a real release manifest from the existing exported artifacts. Include release ID; SHA-256 for every artifact; each forecaster's unique ID, symbol, target, horizon value/unit, input interval, window, feature set and ordered feature names, training cutoff, fitted transform paths, output unit/class map, model family and training condition, validation period, baseline, sample count, evaluation metrics and checkpoint path. Include every PPO policy's strategy/seed, observation schema/order, scaler/class-map fingerprints, checkpoint and cost/execution settings. Record exact runtime Python/package versions and original research config. Confirm all paths remain inside the release directory, verify hashes before loading and load trusted artifacts only (pickle/Torch checkpoints can execute code). `manifest.example.json` is a placeholder, not a loader or activation command. The partner must implement the loader and registration transaction.

The research chapter lists Python 3.13.3, pandas 3.0.6, XGBoost 3.4.1, PyTorch, Chronos-2, Transformers, PEFT, Gymnasium and Stable-Baselines3. These are reported research versions, not verified runtime pins. The stock requirements specify pandas <3. Determine an inference-compatible common environment or explicitly approve a separate crypto worker environment pointing to the same DB. No dependency upgrade has been imposed. GPU training is separate from the runtime; Chapter 5 reports a CPU-capable dashboard but actual runtime artifacts have not been tested here.

## 5. Shared database contract

Use `database.connection.transaction()`; `initialize()` applies base schema plus migration automatically. One database file, not two. Stock tables retain their original names and keys, including `accounts`, `model_versions`, `predictions`, `daily_equity`, `orders` and `fills`. Existing one-account-per-asset, required return percentage and daily-equity constraints do not fit crypto. The additive crypto tables below avoid destructive table rebuilds. The old provisional USD crypto account remains unused for backward compatibility; do not use it for USDT accounting. Do not edit stock tables from the crypto adapter.

The schema is the authoritative field/type/constraint definition. The following describes the integration mapping (all numeric prices, equity, quantities and costs finite; JSON objects valid and free of NaN/Infinity; timestamps normalized UTC). Use parameterized SQL; stable IDs; no `INSERT OR REPLACE` on referenced rows. Check duplicate consistency rather than silently overwriting distinct historical records.

| Table | Key and required meaning |
| --- | --- |
| `crypto_bars` | `(symbol, interval, open_at)`; close_at, OHLC and base volume, completed validated candles only |
| `crypto_models` | `model_id`; release, symbol, target, horizon/unit, interval, model name, input window text, training cutoff, artifact path, settings and metrics JSON, status; one active model per symbol/target/horizon/unit; old releases retained |
| `crypto_forecasts` | `(model_id, origin_at)`; target/available timestamps, positive origin price, prediction/actual JSON and evaluation timestamp |
| `crypto_runs` | `run_id`; paper/backtest kind, strategy, seed (NULL only B1), release ID, policy reference, initial cash, created_at, settings/metrics JSON and status |
| `crypto_valuations` | `(run_id, valued_at)`; cash, holdings value, equity, drawdown in percentage points (negative or zero), holdings JSON symbol → quantity |
| `crypto_decisions` | `(run_id, signal_at)`; planned execution time, actions JSON, status/message |
| `crypto_fills` | `(run_id, fill_id)`; references decision, fill timestamp, symbol, buy/sell, quantity, executed price, fee/spread/slippage costs in USDT |
| `job_runs` | Shared table, `asset_type='crypto'` for crypto job keys |

Register only verified actual models as active; candidate/retired rows retain provenance. If changing active release, retire prior conflicting model and activate in one transaction. No automatic activation is implemented. For multiple outputs from one checkpoint (e.g. MFE/MAE), use distinct model IDs referencing the same artifact where appropriate. `settings_json` must record class mapping, input representation and units. `metrics_json` is an object mapping human-readable metric labels (include units and evaluation period where relevant) to finite scalar/text values; do not make up unavailable metrics. Regression metrics: RMSE, mean absolute error, both baseline reductions, R²; classification: macro-F1, balanced accuracy, accuracy, MCC, largest predicted class share and majority-class accuracy. Trading: gross/net/excess return, annualised volatility, Sharpe, Sortino, Calmar, drawdown, turnover, trades, exposure, capture, fees and reversals as appropriate. Keep actual notebook formulas and seed aggregation.

Forecast UI payload mapping (proposed storage format, not assumed artifact format):

```json
{"value": 0.012, "unit": "log_return"}
```

This illustrative log-return payload is a natural logarithm, not percentage; the UI derives endpoint `origin_price * exp(value)`. Excursions use `{"value": 2.0, "unit": "percent"}` (positive magnitude; separate model target). The UI shows an excursion level, not a confidence band or a predicted path. Triple-barrier probabilities use `{"probabilities":{"take_profit":0.2,"hold":0.5,"stop_loss":0.3}}`; trend uses `up`, `sideways`, `down`. Example values are synthetic documentation only. Probabilities must sum to one. Preserve full original model output in separate artifact files; convert only explicitly known units and labels. `actual_json` stays NULL until the target is mature; never backfill an unknown actual. `available_at` is used by the adapter for freshness, not automatically enforced by the read-only page. Historical UI selects saved records at or before a supplied UTC origin, not on-demand inference. Each run has its own ledger; separate paper and backtest kinds, and never write backtest fills into a paper run. The partner is responsible for verifying balances and no double counting of spread/slippage costs when execution price already incorporates them.

## 6. Adapter protocol and automation

Implement a trusted local module with `create_adapter()` returning an object implementing:

```python
class Adapter:
    def due_period(self, connection):
        # Read-only connection; return an approved stable UTC period key or None.
        raise NotImplementedError

    def prepare_period(self, period):
        # Fetch/validate data, rebuild features, load verified checkpoints, infer.
        # Do slow work outside the SQLite write transaction.
        raise NotImplementedError

    def persist_period(self, connection, period, prepared):
        # Revalidate state; apply approved execution and save all outputs atomically.
        # Do not commit, rollback or close the connection yourself.
        raise NotImplementedError


def create_adapter():
    return Adapter()
```

This example is a contract, not working crypto code. Create the adapter only after mapping real modules. Do not schedule the example. `due_period` must be read-only and must not choose an unapproved recovery policy. `scripts.crypto_jobs` calls `due_period`, then the shared `run_job` locks by asset and deduplicates successful keys, calls `prepare_period`, and persists using `BEGIN IMMEDIATE`. Recheck stale state inside persistence; keep transaction short. External file/network effects are not rolled back by SQLite; make preparation idempotent and use atomic file replacement. If persistence fails, database writes roll back and job history records failure. A crash between data commit and job-success logging may cause a retry: stable keys and adapter idempotency are mandatory. Do not hold the SQLite writer lock during model inference or downloads. Never execute new decisions retrospectively at already-known opens. If an offline replay policy is approved, explicitly label it historical and keep it separate from timely paper decisions. No specific recovery policy is selected by this update.

Once approved, set `CRYPTO_ADAPTER_MODULE=services.crypto.adapter` in local `.env`, and run manually using the verified runtime:

```powershell
python -m scripts.crypto_jobs
```

Check `logs/crypto_jobs.log`, job history and recorded UTC period. A skipped/no-due run need not add a success record. Preflight failures (e.g. no adapter) appear on the CLI before a job key exists. Do not register the hourly scheduled task until actual timing/retry/offline rules and network/runtime requirements are agreed. Existing stock scheduler remains unchanged. If a separate runtime is approved, adjust only the crypto batch interpreter and use the shared database path. Add browser POST actions only after approval, using CSRF/session token validation and the crypto lock; stock actions must never trigger a crypto job.

## 7. Acceptance tests

Run `python -m pytest -q` and `python app.py`. Existing tests check stock accounting and backtest behavior. New tests check additive migration, same-numeric horizon in different units, paper/backtest separation, independent jobs and rollback. Synthetic fixtures are only tests. Verify real integration separately:

1. Backup existing DB; compare all preexisting stock rows and model hashes before/after migration; confirm foreign-key check and existing stock pages/CSV exports.
2. Verify actual release checksums, features/scalers, class maps and prediction values for sampled origins against notebook outputs; check timestamp/label alignment, gaps, stale features, both frequencies and all exported targets.
3. Replay exact 2026-09–11 holdout using frozen policies and compare per-seed orders, fills, fees, equity, gross and net metrics against notebooks. Validate B1/B2/M1/M2/M4/M5, no negative holdings/cash, action threshold, cap, minimum order, gap skips and no leakage. Do not optimize based on holdout.
4. Verify independent job failure/lock isolation, duplicate/retry behavior, crash recovery, concurrent stock/crypto use of SQLite, and actual Windows scheduling after decisions are approved.
5. Inspect four crypto pages with real imported data; test symbol/target/horizon filters, chart zoom/pan/reset, theme, CSV, UTC/USDT labels and empty states. Compare both historical and paper results; browser must not modify ledger during GET requests. Add comparison/aggregate charts and on-demand replay only after the actual strategy API is supplied.

## 8. Unresolved decisions (TBD — do not assume)

| Item | Required confirmation |
| --- | --- |
| Exact export files/checkpoint formats, release ID, actual selected models/horizons, model settings and final results | Partner's verified artifacts/results |
| Existing crypto source/schema and mapping to prepared database | Partner implementation; not examined in this update |
| Final compatible runtime dependencies, Python version and whether separate worker environment is needed | Tested partner inference dependencies |
| Default strategy/seed, which of 16 runs are activated, aggregate comparison UI | User and partner |
| Initial capital flexibility, funding/deposits/withdrawals/reset, manual decisions | User and partner; research 10,000 USDT is not a deployment default |
| Exact schedule after hour close, missed-hours recovery, retry and failure policy | User and partner |
| Retraining frequency, candidate evaluation and activation | Partner; research freezes models for evaluation |
| User-selectable backtest periods and whether run is imported or computed on demand | User and partner |
| Final cost configurability, model refresh and execution policy in prototype | User and partner |

No default strategy, checkpoint, seed, schedule, offline replay, crypto retraining or trading parameters have been selected beyond documenting the research. The prepared schema is an additive integration contract, not a claim that the partner's existing database already matches. Adapt it with reviewed migrations if necessary. Keep this guide in GitHub during integration; after acceptance it can be deleted or archived, provided the permanent README documents the final setup and runtime behavior.
