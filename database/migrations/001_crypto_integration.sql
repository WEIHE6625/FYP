-- Additive crypto storage; legacy stock tables and account IDs remain untouched.
-- All timestamps supplied by the adapter use YYYY-MM-DDTHH:MM:SS+00:00 (UTC).
CREATE TABLE IF NOT EXISTS crypto_bars (
    symbol TEXT NOT NULL CHECK(symbol IN ('BTCUSDT','ETHUSDT','ADAUSDT')),
    interval TEXT NOT NULL CHECK(interval IN ('1h','1d')),
    open_at TEXT NOT NULL,
    close_at TEXT NOT NULL CHECK(close_at > open_at),
    open REAL NOT NULL CHECK(open > 0),
    high REAL NOT NULL CHECK(high >= open AND high >= close AND high >= low),
    low REAL NOT NULL CHECK(low > 0 AND low <= open AND low <= close),
    close REAL NOT NULL CHECK(close > 0),
    volume REAL NOT NULL CHECK(volume >= 0),
    PRIMARY KEY(symbol,interval,open_at)
);
CREATE TABLE IF NOT EXISTS crypto_models (
    model_id TEXT PRIMARY KEY,
    release_id TEXT NOT NULL,
    symbol TEXT NOT NULL CHECK(symbol IN ('BTCUSDT','ETHUSDT','ADAUSDT')),
    target TEXT NOT NULL CHECK(target IN ('log_return','mfe','mae','triple_barrier','trend_direction')),
    horizon INTEGER NOT NULL CHECK(horizon > 0),
    horizon_unit TEXT NOT NULL CHECK(horizon_unit IN ('hour','day')),
    input_interval TEXT NOT NULL CHECK(input_interval IN ('1h','1d')),
    model_name TEXT NOT NULL,
    input_window TEXT NOT NULL,
    training_cutoff TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    settings_json TEXT NOT NULL CHECK(json_valid(settings_json)),
    metrics_json TEXT NOT NULL CHECK(json_valid(metrics_json)),
    status TEXT NOT NULL CHECK(status IN ('candidate','active','retired','failed'))
);
CREATE UNIQUE INDEX IF NOT EXISTS crypto_active_model ON crypto_models(symbol,target,horizon,horizon_unit) WHERE status='active';
CREATE TABLE IF NOT EXISTS crypto_forecasts (
    model_id TEXT NOT NULL REFERENCES crypto_models(model_id),
    origin_at TEXT NOT NULL,
    target_at TEXT NOT NULL CHECK(target_at > origin_at),
    available_at TEXT NOT NULL CHECK(available_at >= origin_at),
    origin_price REAL NOT NULL CHECK(origin_price > 0),
    prediction_json TEXT NOT NULL CHECK(json_valid(prediction_json)),
    actual_json TEXT CHECK(actual_json IS NULL OR json_valid(actual_json)),
    evaluated_at TEXT,
    PRIMARY KEY(model_id,origin_at),
    CHECK(actual_json IS NULL OR (evaluated_at IS NOT NULL AND evaluated_at >= target_at))
);
-- Each run has its own paper ledger or immutable historical replay; no default policy is chosen.
CREATE TABLE IF NOT EXISTS crypto_runs (
    run_id TEXT PRIMARY KEY,
    run_kind TEXT NOT NULL CHECK(run_kind IN ('paper','backtest')),
    strategy TEXT NOT NULL CHECK(strategy IN ('B1','B2','M1','M2','M4','M5')),
    seed INTEGER,
    release_id TEXT NOT NULL,
    policy_ref TEXT,
    initial_cash REAL NOT NULL CHECK(initial_cash > 0),
    created_at TEXT NOT NULL,
    settings_json TEXT NOT NULL CHECK(json_valid(settings_json)),
    metrics_json TEXT NOT NULL CHECK(json_valid(metrics_json)),
    status TEXT NOT NULL CHECK(status IN ('active','paused','complete','failed','archived')),
    CHECK((strategy='B1' AND seed IS NULL) OR (strategy!='B1' AND seed IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS crypto_valuations (
    run_id TEXT NOT NULL REFERENCES crypto_runs(run_id),
    valued_at TEXT NOT NULL,
    cash REAL NOT NULL CHECK(cash >= 0),
    holdings_value REAL NOT NULL CHECK(holdings_value >= 0),
    equity REAL NOT NULL CHECK(equity >= 0),
    drawdown_pct REAL NOT NULL,
    holdings_json TEXT NOT NULL CHECK(json_valid(holdings_json)),
    PRIMARY KEY(run_id,valued_at)
);
CREATE TABLE IF NOT EXISTS crypto_decisions (
    run_id TEXT NOT NULL REFERENCES crypto_runs(run_id),
    signal_at TEXT NOT NULL,
    planned_execution_at TEXT NOT NULL CHECK(planned_execution_at >= signal_at),
    actions_json TEXT NOT NULL CHECK(json_valid(actions_json)),
    status TEXT NOT NULL CHECK(status IN ('pending','filled','skipped','failed')),
    message TEXT,
    PRIMARY KEY(run_id,signal_at)
);
CREATE TABLE IF NOT EXISTS crypto_fills (
    run_id TEXT NOT NULL REFERENCES crypto_runs(run_id),
    fill_id TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    filled_at TEXT NOT NULL CHECK(filled_at >= signal_at),
    symbol TEXT NOT NULL CHECK(symbol IN ('BTCUSDT','ETHUSDT','ADAUSDT')),
    side TEXT NOT NULL CHECK(side IN ('buy','sell')),
    quantity REAL NOT NULL CHECK(quantity > 0),
    price REAL NOT NULL CHECK(price > 0),
    fee REAL NOT NULL CHECK(fee >= 0),
    spread_cost REAL NOT NULL CHECK(spread_cost >= 0),
    slippage_cost REAL NOT NULL CHECK(slippage_cost >= 0),
    PRIMARY KEY(run_id,fill_id),
    FOREIGN KEY(run_id,signal_at) REFERENCES crypto_decisions(run_id,signal_at)
);
