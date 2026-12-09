CREATE TABLE IF NOT EXISTS accounts (
    account_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('stock','crypto')),
    trading_mode TEXT NOT NULL CHECK(trading_mode IN ('paper','live')),
    broker_name TEXT NOT NULL,
    base_currency TEXT NOT NULL,
    initial_cash REAL NOT NULL CHECK(initial_cash >= 0),
    strategy TEXT NOT NULL,
    strategy_config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('active','paused')),
    UNIQUE(asset_type, trading_mode)
);
CREATE TABLE IF NOT EXISTS model_versions (
    model_version_id INTEGER PRIMARY KEY,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('stock','crypto')),
    model_name TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('forecaster','policy')),
    horizon INTEGER,
    horizon_unit TEXT,
    release_id TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    settings_path TEXT,
    training_cutoff TEXT NOT NULL,
    trained_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('candidate','active','retired','failed')),
    metrics_json TEXT,
    message TEXT,
    UNIQUE(asset_type, release_id, role, horizon)
);
CREATE UNIQUE INDEX IF NOT EXISTS active_stock_horizon ON model_versions(horizon) WHERE asset_type='stock' AND status='active';
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY,
    model_version_id INTEGER NOT NULL REFERENCES model_versions(model_version_id),
    asset_type TEXT NOT NULL CHECK(asset_type IN ('stock','crypto')),
    symbol TEXT NOT NULL,
    origin_at TEXT NOT NULL,
    target_at TEXT NOT NULL CHECK(target_at > origin_at),
    horizon INTEGER NOT NULL CHECK(horizon > 0),
    horizon_unit TEXT NOT NULL,
    predicted_return_pct REAL NOT NULL,
    origin_price REAL NOT NULL CHECK(origin_price > 0),
    quote_currency TEXT NOT NULL,
    actual_return_pct REAL,
    evaluated_at TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(model_version_id,symbol,origin_at,horizon,horizon_unit)
);
CREATE INDEX IF NOT EXISTS predictions_lookup ON predictions(asset_type,symbol,horizon,origin_at);
CREATE TABLE IF NOT EXISTS rebalances (
    rebalance_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    model_version_id INTEGER REFERENCES model_versions(model_version_id),
    period_key TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    planned_execution_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('planned','pending','partial','filled','skipped','failed')),
    reason TEXT,
    strategy_details_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(account_id,period_key)
);
CREATE TABLE IF NOT EXISTS allocations (
    allocation_id INTEGER PRIMARY KEY,
    rebalance_id INTEGER NOT NULL REFERENCES rebalances(rebalance_id),
    symbol TEXT NOT NULL,
    pre_weight REAL NOT NULL CHECK(pre_weight >= 0),
    target_weight REAL CHECK(target_weight >= 0 AND target_weight <= 1),
    predicted_return_pct REAL,
    action_json TEXT,
    UNIQUE(rebalance_id,symbol)
);
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    rebalance_id INTEGER REFERENCES rebalances(rebalance_id),
    client_order_id TEXT NOT NULL UNIQUE,
    broker_order_id TEXT,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('buy','sell')),
    order_type TEXT NOT NULL CHECK(order_type='market'),
    requested_quantity REAL CHECK(requested_quantity > 0),
    requested_notional REAL CHECK(requested_notional > 0),
    quote_currency TEXT NOT NULL,
    estimated_fee REAL CHECK(estimated_fee >= 0),
    submitted_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','submitted','partial','filled','cancelled','rejected')),
    updated_at TEXT NOT NULL,
    message TEXT,
    CHECK(requested_quantity IS NOT NULL OR requested_notional IS NOT NULL)
);
CREATE TABLE IF NOT EXISTS fills (
    fill_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    execution_id TEXT NOT NULL UNIQUE,
    filled_at TEXT NOT NULL,
    quantity REAL NOT NULL CHECK(quantity > 0),
    price REAL NOT NULL CHECK(price > 0),
    gross_notional REAL NOT NULL CHECK(gross_notional > 0),
    fee_amount REAL NOT NULL CHECK(fee_amount >= 0),
    fee_currency TEXT NOT NULL,
    fx_to_base REAL NOT NULL CHECK(fx_to_base > 0),
    fee_base REAL NOT NULL CHECK(fee_base >= 0),
    notional_base REAL NOT NULL CHECK(notional_base > 0)
);
CREATE TABLE IF NOT EXISTS daily_equity (
    equity_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    valuation_date TEXT NOT NULL,
    valued_at TEXT NOT NULL,
    cash REAL NOT NULL CHECK(cash >= 0),
    holdings_value REAL NOT NULL CHECK(holdings_value >= 0),
    equity REAL NOT NULL CHECK(equity >= 0),
    daily_return REAL,
    cumulative_return_pct REAL NOT NULL,
    drawdown_pct REAL NOT NULL,
    fees_today REAL NOT NULL CHECK(fees_today >= 0),
    turnover REAL,
    status TEXT NOT NULL CHECK(status IN ('complete','stale')),
    UNIQUE(account_id,valuation_date)
);
CREATE INDEX IF NOT EXISTS equity_lookup ON daily_equity(account_id,valuation_date);
CREATE TABLE IF NOT EXISTS job_runs (
    job_run_id INTEGER PRIMARY KEY,
    asset_type TEXT NOT NULL CHECK(asset_type IN ('stock','crypto')),
    job_name TEXT NOT NULL,
    period_key TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL CHECK(status IN ('running','success','failed')),
    message TEXT,
    attempt INTEGER NOT NULL CHECK(attempt > 0),
    UNIQUE(asset_type,job_name,period_key,attempt)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON job_runs(asset_type,job_name,period_key) WHERE status IN ('running','success');

-- External virtual funding and archived simulation records.
CREATE TABLE IF NOT EXISTS cash_flows (
    flow_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    amount REAL NOT NULL CHECK(amount != 0),
    created_at TEXT NOT NULL,
    effective_session TEXT NOT NULL,
    CHECK(length(effective_session) = 10)
);
CREATE INDEX IF NOT EXISTS cash_flow_lookup ON cash_flows(account_id, effective_session);
CREATE TABLE IF NOT EXISTS portfolio_archives (
    archive_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    archived_at TEXT NOT NULL,
    snapshot_json TEXT NOT NULL
);

-- Crypto integration tables are defined in migrations/001_crypto_integration.sql.
-- initialize() applies both this schema and the additive migrations.

-- Crypto paper trading: one virtual portfolio per PPO policy (strategy and seed) plus buy and hold (seed -1).
CREATE TABLE IF NOT EXISTS crypto_policies (
    policy_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL REFERENCES accounts(account_id),
    release_id TEXT NOT NULL,
    strategy TEXT NOT NULL,
    seed INTEGER NOT NULL,
    initial_cash REAL NOT NULL CHECK(initial_cash > 0),
    started_at TEXT NOT NULL,
    last_candle TEXT NOT NULL,
    cash REAL NOT NULL CHECK(cash >= 0),
    qty_btc REAL NOT NULL CHECK(qty_btc >= 0),
    qty_eth REAL NOT NULL CHECK(qty_eth >= 0),
    qty_ada REAL NOT NULL CHECK(qty_ada >= 0),
    entered INTEGER NOT NULL DEFAULT 0,
    next_action_json TEXT,
    lots_json TEXT,  -- Per-lot releases only: open lots per coin and slot.
    next_lot_id INTEGER NOT NULL DEFAULT 1,
    UNIQUE(account_id, release_id, strategy, seed)
);
CREATE TABLE IF NOT EXISTS crypto_equity (
    policy_id INTEGER NOT NULL REFERENCES crypto_policies(policy_id),
    marked_at TEXT NOT NULL,
    equity REAL NOT NULL CHECK(equity >= 0),
    cash REAL NOT NULL CHECK(cash >= 0),
    btc_weight REAL NOT NULL,
    eth_weight REAL NOT NULL,
    ada_weight REAL NOT NULL,
    gap INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(policy_id, marked_at)
);
CREATE TABLE IF NOT EXISTS crypto_policy_fills (
    fill_id INTEGER PRIMARY KEY,
    policy_id INTEGER NOT NULL REFERENCES crypto_policies(policy_id),
    filled_at TEXT NOT NULL,
    coin TEXT NOT NULL CHECK(coin IN ('BTC','ETH','ADA')),
    side TEXT NOT NULL CHECK(side IN ('buy','sell')),
    quantity REAL NOT NULL CHECK(quantity > 0),
    price REAL NOT NULL CHECK(price > 0),
    notional REAL NOT NULL CHECK(notional > 0),
    fee REAL NOT NULL CHECK(fee >= 0),
    friction REAL NOT NULL CHECK(friction >= 0)
);
CREATE INDEX IF NOT EXISTS crypto_fills_lookup ON crypto_policy_fills(policy_id, filled_at);
