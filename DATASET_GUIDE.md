# FYP dataset and feature guide for AI agents

> **Purpose:** Canonical working reference for the cryptocurrency data pipeline, file locations, feature-set definitions, timestamp rules, and model-input constraints. Read this before modifying collection, preprocessing, feature engineering, feature selection, or model notebooks.
>
> **Current project scope:** **BTCUSDT, ETHUSDT, ADAUSDT only**; **hourly (`1h`) and daily (`1d`)** data; UTC timestamps. The requested end is **2026-09-01 00:00 UTC, exclusive**.
>
> **Version warning:** This guide reflects the *latest local replacement notebooks*, particularly the unified collector, updated `preprocess.ipynb`, and combined `feature_engineering.ipynb` with F1–F4 selection. Older repository notebook cells and earlier guidance may describe a **different meaning of F1/F2/F3** or reference XRP/DOGE. Do **not** reuse those definitions. Execution status and true available columns must be checked in the generated CSVs/manifests; a notebook specifying an output does not prove it has been generated locally.

## Current feature-set definitions — use these exactly

| Feature set | Frequency | Definition | Created by | Source feature set |
|---|---|---|---|---|
| **F1** | **1h** | **All available features:** spot market, technical/historical, on-chain, derivatives and derived external features | `feature_engineering.ipynb` | Clean hourly market + external |
| **F2** | **1h** | **Reduced** predictor subset selected from F1 | Same notebook, appended selection stage | **F1** |
| **F3** | **1d** | **All available features:** daily spot market, daily technical/historical, aligned on-chain and derivatives | Same notebook | Clean daily market + external |
| **F4** | **1d** | **Reduced** predictor subset selected from F3 | Same notebook, appended selection stage | **F3** |

**Do not use the old mappings** `F1 = basic hourly`, `F2 = full hourly`, `F3 = reduced hourly`. Those are obsolete. There is currently **one selected reduced subset per asset per frequency**, aggregated across multiple horizons, not one F2/F4 file for every horizon. The reduced feature counts can differ by asset and must be read from the manifests.

### Naming convention

Saved feature datasets use **only the feature-set suffix**, not `_all_features` or `_reduced_features`:

```text
<SYMBOL>_<FREQ>_<START>_2026-09-01_<FEATURE_SET>.csv
```

Examples:

```text
BTCUSDT_1h_2017-09-01_2026-09-01_F1.csv
BTCUSDT_1h_2017-09-01_2026-09-01_F2.csv
ETHUSDT_1d_2017-09-01_2026-09-01_F3.csv
ADAUSDT_1d_2018-09-01_2026-09-01_F3.csv
ADAUSDT_1d_2018-09-01_2026-09-01_F4.csv
```

F1/F2 **must** use `1h`; F3/F4 **must** use `1d`. A complete run creates **12 feature CSVs**: 3 assets × 4 sets.

## Notebook order and responsibilities

| Stage | Notebook | Reads | Produces / does |
|---|---|---|---|
| Collect | `collect_data.ipynb` (use the validated, unified BTC/ETH/ADA replacement) | Binance spot and futures archives/APIs; Coin Metrics Community CSVs | Hourly spot, aggregated complete daily spot, raw external sources, availability-aligned external features, raw combined market/external files and collection manifest |
| Explore | `understand_data.ipynb` | `data/datasets/` and unified collection manifest | Descriptive plots/tables; source and coverage diagnostics only; **does not modify source data** |
| Preprocess | `preprocess.ipynb` (latest three-asset, two-frequency replacement) | Collector outputs from `data/datasets/` | Clean hourly spot; **rebuild** clean daily spot from clean hourly candles; validate hourly/daily external features; clean combined datasets; gap/feature-availability/window reports |
| Engineer + select | **`feature_engineering.ipynb`** (latest combined version) | `data/processed/combined/*_market_external_clean.csv` | Generate **F1/F3** full-history features; select and export **F2/F4**; feature manifests and selection reports |
| Model | XGBoost / PatchTST / Chronos-2 / Kronos notebooks | Appropriate F1–F4 CSVs or native K-lines | Define targets, window construction, model-specific preprocessing, training/inference and evaluation |

**There is no separate active `feature_selection.ipynb` stage in this workflow.** The old `feature_selection.ipynb` used the obsolete F3 naming; its logic has been superseded by the F2/F4 selection section appended to `feature_engineering.ipynb`. Do not run the older selector against these files.

## Research assets and requested windows

| Symbol | Start, inclusive (UTC) | End, exclusive (UTC) | Expected hourly slots | Expected UTC days |
|---|---|---|---:|---:|
| BTCUSDT | 2017-09-01 | 2026-09-01 | 78,888 | 3,287 |
| ETHUSDT | 2017-09-01 | 2026-09-01 | 78,888 | 3,287 |
| ADAUSDT | 2018-09-01 | 2026-09-01 | 70,128 | 2,922 |

These are *calendar expectations*, not guaranteed clean row counts. The most recently user-reported preprocessing run (before any subsequent recollection) showed BTC/ETH each with **78,747 retained hourly candles and 141 missing hours**, and ADA with **70,050 hourly candles and 78 missing hours**. Their daily cleaned counts were **3,255 / 3,255 / 2,898** respectively. These numbers are a **historical diagnostic snapshot**, not a hard-coded requirement; consult `data/reports/preprocessing/market_coverage.csv` for the current run.

### Frequency semantics

- **Hourly:** A `1h` candle has UTC open timestamp `T` and closes at `T + 1 hour − 1 millisecond`.
- **Daily:** A `1d` candle has UTC open timestamp `T` at midnight and closes at `T + 1 day − 1 millisecond`. It exists only if **all 24** valid hourly spot candles were present for that UTC day.
- Daily OHLCV is derived from cleaned hourly spot data: `open=first`, `high=max`, `low=min`, `close=last`, trading volumes and number of trades `=sum`. **Do not** fill missing hourly candles in order to manufacture daily candles.
- `open_time_utc` denotes the **beginning** of a candle, **not** when its completed OHLCV values become known. For predictions using a completed candle, the information cutoff is at its **end**. An as-of aligned external value must be available by that cutoff.
- Source `open_time` and `close_time` are Unix **milliseconds**, not seconds or nanoseconds. For Pandas, use `.dt.as_unit("ms").astype("int64")` if converting normalized UTC timestamps to integer milliseconds.

## Actual folder structure

`START = 2017-09-01` for BTC and ETH; `START = 2018-09-01` for ADA. Every `<SYMBOL>` template is repeated separately for BTCUSDT, ETHUSDT and ADAUSDT.

```text
data/
├── datasets/                                      # Raw collected inputs: NEVER rewrite here
│   ├── BTCUSDT_1h_2017-09-01_2026-09-01.csv
│   ├── ETHUSDT_1h_2017-09-01_2026-09-01.csv
│   ├── ADAUSDT_1h_2018-09-01_2026-09-01.csv
│   ├── daily/
│   │   └── <SYMBOL>_1d_<START>_2026-09-01.csv
│   ├── combined/
│   │   ├── <SYMBOL>_1h_<START>_2026-09-01_market_external.csv
│   │   └── <SYMBOL>_1d_<START>_2026-09-01_market_external.csv
│   └── external/
│       ├── onchain/
│       │   └── <SYMBOL>_daily.csv
│       ├── derivatives/
│       │   ├── <SYMBOL>_funding.csv
│       │   ├── <SYMBOL>_perp_1h.csv
│       │   └── <SYMBOL>_metrics_hourly.csv
│       └── features/
│           ├── <SYMBOL>_1h_external.csv
│           └── <SYMBOL>_1d_external.csv
├── processed/                                     # Cleaned, validated data
│   ├── <SYMBOL>_1h_<START>_2026-09-01_clean.csv
│   ├── daily/
│   │   └── <SYMBOL>_1d_<START>_2026-09-01_clean.csv
│   ├── external/features/
│   │   ├── <SYMBOL>_1h_external_clean.csv
│   │   └── <SYMBOL>_1d_external_clean.csv
│   ├── combined/
│   │   ├── <SYMBOL>_1h_<START>_2026-09-01_market_external_clean.csv
│   │   └── <SYMBOL>_1d_<START>_2026-09-01_market_external_clean.csv
│   └── features/                                  # Modelling feature tables (target-free)
│       ├── F1/
│       │   └── <SYMBOL>_1h_<START>_2026-09-01_F1.csv
│       ├── F2/
│       │   └── <SYMBOL>_1h_<START>_2026-09-01_F2.csv
│       ├── F3/
│       │   └── <SYMBOL>_1d_<START>_2026-09-01_F3.csv
│       └── F4/
│           └── <SYMBOL>_1d_<START>_2026-09-01_F4.csv
├── reports/
│   ├── unified_collection_manifest.json
│   ├── data_understanding/                        # Exploratory tables and manifest
│   ├── preprocessing/                             # Cleaned-data and gap audits
│   └── feature_engineering/                       # Feature inventory and selection audits
│       ├── feature_manifest.json
│       ├── feature_set_summary.csv
│       ├── feature_inventory.csv
│       ├── feature_coverage_by_period.csv
│       └── selection/
│           ├── selection_summary.csv
│           ├── <SYMBOL>_1h_F1_to_F2_screening.csv
│           ├── <SYMBOL>_1h_F1_to_F2_rankings.csv
│           ├── <SYMBOL>_1h_F1_to_F2_validation_details.csv
│           ├── <SYMBOL>_1h_F1_to_F2_candidate_sizes.csv
│           ├── <SYMBOL>_1h_F1_to_F2_selected_features.json
│           └── <SYMBOL>_1d_F3_to_F4_*             # Analogous daily files
└── plots/data_understanding/                      # Data-understanding figures
```

**Do not confuse these layers:** `datasets/combined` is *raw* spot + aligned external, `processed/combined` is *cleaned* spot + aligned external, and `processed/features/F1..F4` is the engineered/selected feature layer. Source external files live at `data/datasets/external/`, **not** the old `data/external/` location.

## Input dataset families

| Dataset | Main content | Intended use |
|---|---|---|
| Raw market (`datasets/`, `datasets/daily/`) | Binance OHLCV and trading fields | Immutable source/quality verification |
| Raw on-chain (`datasets/external/onchain/`) | Asset-specific Coin Metrics daily history; coverage varies | Inspect origin, metric history and assumed availability |
| Raw funding (`datasets/external/derivatives/*_funding.csv`) | Perpetual futures funding observations | Source for funding metrics |
| Raw perpetual K-lines (`*_perp_1h.csv`) | Perpetual close and quote volume | Source for futures premium and activity |
| Raw positioning (`*_metrics_hourly.csv`) | Open interest / long-short ratios where archives exist | Inspect derivatives history/coverage |
| Aligned external (`datasets/external/features/`) | `1h`/`1d` as-of aligned `onchain_*` and `deriv_*` columns | Join to the matching spot timeline |
| Clean market (`processed/*_clean.csv`) | Checked OHLCV, UTC fields, `symbol`, `segment_id` | Native K-line modelling or diagnostic input |
| Clean combined (`processed/combined/`) | Clean market + matching cleaned external observations | **Direct input** to current `feature_engineering.ipynb` |
| Full features (`processed/features/F1`, `/F3`) | Metadata + all engineered market, technical and external predictors | Full-feature model experiments |
| Reduced features (`processed/features/F2`, `/F4`) | Same metadata/timestamps, **selected** subset of predictors | Matched reduced-feature model experiments |

### Market and feature-table schema

Required spot numeric columns (also retained as model predictors in full sets):

```text
open, high, low, close, volume, quote_asset_volume, number_of_trades,
taker_buy_base_asset_volume, taker_buy_quote_asset_volume
```

Clean market, combined and feature CSV metadata (not model predictor columns):

```text
symbol, segment_id, open_time, open_time_utc, close_time, close_time_utc
```

- `segment_id` groups contiguous observed market candles. Reset historical rolling/shift calculations and sequence-window construction at every segment boundary.
- Both `open_time`/`close_time` (milliseconds) and UTC string timestamps are intentionally retained. Verify equality before aligning or slicing.
- **No future labels** (`target_*`, future returns, forecast target times) should appear in F1–F4 CSVs.
- Source-specific fields such as Binance `ignore` are not model predictors.

### External feature names and provenance

The preprocessing and feature engineering notebooks expect the following 18 standard aligned external columns; missing source metrics are represented by `NaN`, not by deleting a column:

```text
onchain_active_addresses
onchain_balance_addresses
onchain_transaction_count
onchain_transfer_count
onchain_mvrv
onchain_exchange_inflow_usd
onchain_exchange_outflow_usd
onchain_total_fees_native
onchain_hash_rate

deriv_funding_rate
deriv_open_interest_base
deriv_open_interest_usdt
deriv_top_trader_account_ratio
deriv_top_trader_position_ratio
deriv_account_long_short_ratio
deriv_taker_long_short_volume_ratio
deriv_perp_close
deriv_perp_quote_volume
```

All three assets have separate Coin Metrics source files (`btc.csv`, `eth.csv`, `ada.csv`) and separate Binance derivative collections. Coin Metrics Community metric availability is **asset-dependent**; ADA does not necessarily support every BTC metric. A file filled with nulls is **not** evidence that the feature exists historically.

- As-of alignment uses information judged available by the **end of the observed market candle**, not future data.
- The collector assumes a **48-hour release lag** for daily on-chain observations; this is a research assumption, not proof of actual historical publication timing.
- The current collector's freshness limits include approximately **72h** for on-chain, **36h** for funding, and **90min** for positioning metrics. Consult the actual notebook configuration before relying on precise values.
- Perpetual futures close/volume align to corresponding hour where available. Daily external features are aligned to daily candle close; do not equate a daily value with information known at that day's **open**.
- Do not forward-fill indefinitely or backward-fill an external feature into dates before it existed. `NaN` is expected at historical feature starts, missing collection intervals and technical warm-up periods.

### Engineered full-feature groups (F1 and F3)

The notebook calculates full features **separately within each asset's observed segments**. It includes:

| Group | Examples / notes |
|---|---|
| Spot market | Nine raw numeric market predictors listed above |
| Historical returns | `log_return_1h`, `log_return_168h` or `log_return_1d`, `log_return_90d`; always backward-looking |
| Candlestick | `candle_range`, `candle_body`, `upper_wick`, `lower_wick` |
| Rolling returns | `return_mean_*`, `return_std_*` |
| Moving averages | `sma_ratio_*`, `ema_ratio_12h/24h` or `ema_ratio_12d/24d` |
| Oscillators | `rsi_14h` / `rsi_14d`, `macd_line`, `macd_signal`, `macd_histogram` |
| Volatility | `bollinger_width_20*`, `bollinger_position_20*`, `atr_ratio_14*`, `garman_klass_volatility_*` |
| Volume/activity | `log_volume`, `log_quote_volume`, log changes, rolling base/quote volume statistics, `taker_buy_ratio`, average trade size |
| Calendar | Hour and weekday cyclical terms for F1; weekday and month cyclical terms for F3 |
| Raw external | All aligned `onchain_*` and `deriv_*` features with whatever historic coverage exists |
| Derived external | `deriv_futures_spot_basis`, `deriv_open_interest_change_1h/1d`, `deriv_futures_spot_volume_ratio` |

Current lookback configurations in `feature_engineering.ipynb`:

| Parameter | Hourly full set F1 | Daily full set F3 |
|---|---|---|
| Historical return windows | 1, 2, 3, 6, 12, 24, 72, 168 **hours** | 1, 2, 3, 7, 14, 30, 60, 90 **days** |
| Rolling return / SMA windows | 3, 6, 12, 24, 72, 168 **hours** | 3, 7, 14, 30, 60, 90 **days** |
| Rolling volume windows | 3, 6, 24, 72, 168 **hours** | 3, 7, 14, 30, 90 **days** |
| Garman–Klass window | 24 hours | 30 days |

**Feature availability:** Technical warm-up rows and missing historical external values are **retained as rows** and represented by `NaN`. The actual predictor lists and counts belong to `data/reports/feature_engineering/feature_manifest.json` and `feature_inventory.csv`; do not hard-code a claimed feature count when constructing model input.

## F2/F4 feature selection: current implemented workflow

The same `feature_engineering.ipynb` performs feature reduction *after* generating all six F1/F3 files.

- **Scope:** Independently for each of BTC/ETH/ADA and for each frequency. **F2 derives from F1; F4 derives from F3**.
- **Training-only screening:** Minimum observed coverage **5%**, near-constant share threshold **99.5%**, highly correlated pairs at **absolute Spearman 0.95**; correlation is estimated on a deterministic sample of training rows. These are current notebook settings, not universal methodological requirements.
- **Supervised ranking:** XGBoost gain-based feature rankings using historical future-log-return targets **created in memory**, not saved to CSV. Rank across **hourly horizons (1, 6, 12, 24, 168, 720 steps)** or **daily horizons (1, 7, 30 steps)** as appropriate.
- **Subset-size evaluation:** Candidate sizes **15, 25, 40**; comparison across four chronological validation quarters. The hourly size-check horizons are **1h, 24h, 720h**; daily horizons are **1d, 7d, 30d**. Current selection rule chooses the smallest subset within **0.005 mean MAE skill** of the highest-scoring subset.
- **Protection:** Screening and ranking are based on training observations ending **before 2024-09-01**; validation through **2025-08-31** chooses the subset size. **The final September 2025–August 2026 holdout is not used to select features**.
- **Output integrity:** Each F2/F4 table retains the *same row count, timestamps and segment IDs* as its F1/F3 parent. Only predictor **columns** are removed. At least `close` must remain. Early-period missing feature values remain missing.
- **Limitations:** One multi-horizon reduced subset may not be optimal for every horizon. Selected-feature rankings are screening diagnostics, **not final test accuracy**. The XGBoost selector does not make all downstream models XGBoost models.

Look up exact selected columns via the manifest or `data/reports/feature_engineering/selection/<SYMBOL>_<FREQ>_<SOURCE>_to_<REDUCED>_selected_features.json`. Do **not** determine features by blindly selecting every numeric column: timestamp integers, `segment_id`, `symbol`, and future target columns must be excluded.

## Preprocessing audits and how to use them

`preprocess.ipynb` writes reports to `data/reports/preprocessing/` without adding audit information as model features:

| Report | Contents and downstream decision |
|---|---|
| `market_coverage.csv` | Expected vs retained hourly/daily intervals, source rejections, coverage and contiguous segments; decide whether a source recovery rerun is needed |
| `missing_interval_runs.csv` | Start/end/length of every unresolved market gap; do not construct windows across these |
| `missing_interval_summary.csv` | Largest consecutive gap for each asset/frequency; assess usable sequence lengths |
| `btc_eth_missing_timestamp_comparison.csv` | Per-timestamp BTC/ETH overlap; investigate shared gaps and collector issues |
| `btc_eth_missing_gap_summary.csv` | Shared-only vs asset-specific missing counts |
| `forecast_window_eligibility.csv` | Eligible sample counts by asset, frequency, lookback, horizon and chronological partition; use for **planning**, verify actual model rules independently |
| `external_feature_start_dates.csv` | First non-null, first market-usable, last available and coverage for each external feature; **metadata only** |
| `external_feature_coverage.csv`, `external_coverage_by_period.csv` | Whole-history and period-specific external availability; decide whether matched-history comparisons are required |
| `daily_source_comparison.csv` | Collector daily data vs daily rebuilt from validated hourly observations |
| `cleaning_log.csv`, `preprocessing_report.json`, `input_sha256.csv` | Rejections, source provenance, configuration and audit details |

**Feature-start metadata must not be inserted into feature CSVs as training input.** Example: the first market-usable date of `deriv_funding_rate` helps select a fair evaluation period for an external-feature comparison; it is not itself a predictor. A single first-valid date also does **not** guarantee continuous coverage thereafter—check non-null fractions and gaps.

The eligibility audit uses a **strict** definition: `lookback` consecutive market candles plus **every** candle through the requested future endpoint must exist within one segment. Hourly planned lookback is **168h**, with horizons **1, 6, 12, 24, 168, 720h**; daily lookbacks are **90d and 180d**, with horizons **1, 7, 30d**. These numbers are **not** a directive that every model must use that lookback: a direct-horizon estimator may need only the target endpoint, while a sequence-to-sequence model needs the full path. The model notebook must calculate and disclose its true usable samples.

## Chronological splits and forecast horizons

| Partition | Start (inclusive) | End (exclusive) | Role |
|---|---|---|---|
| Training | Asset start | 2024-09-01 | Model fitting, training-only scaling/imputation and feature screening/ranking |
| Validation | 2024-09-01 | 2025-09-01 | Four expanding-training, three-month validation quarters for model/feature decisions |
| Final holdout | 2025-09-01 | 2026-09-01 | Final evaluation only after decisions are frozen |

Validation quarters: **2024-09-01–2024-12-01**, **2024-12-01–2025-03-01**, **2025-03-01–2025-06-01**, **2025-06-01–2025-09-01**. Dates are UTC with exclusive end boundaries.

| Forecast duration | Hourly horizon | Daily horizon | Usable frequency |
|---|---:|---:|---|
| 1 hour | 1 step | — | Hourly |
| 6 hours | 6 steps | — | Hourly |
| 12 hours | 12 steps | — | Hourly |
| 1 day | 24 steps | 1 step | Both |
| 7 days | 168 steps | 7 steps | Both |
| **30 days (fixed one month)** | **720 steps** | **30 steps** | Both |

There is **no separate monthly dataset**. The study defines one month as a **fixed 30-day horizon**, not variable-length calendar-month shifts. For hourly-vs-daily comparisons, match **the same forecast origins and target timestamps**, ideally at completed UTC daily boundaries.

Default direct-return target, generated **only in a modelling/selection context**, is `log(C[t+h] / C[t])`. The latest feature-selection notebook calculates targets in memory per contiguous segment with exact target-time checks. A forecast sample must not use a label whose future endpoint crosses the relevant fitting/evaluation boundary. Compare horizon-specific baselines, not just raw directional accuracy. Overlapping long-horizon returns are strongly dependent; account for this when estimating confidence intervals.
