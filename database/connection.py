from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
import sqlite3
from collections.abc import Iterator

import config


# Return the current UTC timestamp.
def utc_now() -> str:

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# Open a connection with foreign keys and a busy timeout.
def connect(path: Path | None = None) -> sqlite3.Connection:

    database_path = path or config.DATABASE_PATH
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=30000")

    return connection


# Commit all changes together or roll back on failure.
@contextmanager
def transaction(path: Path | None = None, write: bool = False) -> Iterator[sqlite3.Connection]:

    connection = connect(path)

    try:
        if write:
            connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


# Create the schema and the two independent paper accounts.
def initialize(path: Path | None = None) -> None:

    with transaction(path, write=True) as connection:
        # Older PPO databases use crypto_fills for policy IDs. Move that table
        # before the imported-record migration creates its run-ID table.
        fill_columns = {column["name"] for column in connection.execute("PRAGMA table_info(crypto_fills)")}
        if "policy_id" in fill_columns:
            connection.execute("ALTER TABLE crypto_fills RENAME TO crypto_policy_fills")

        connection.executescript((Path(__file__).parent / "schema.sql").read_text())

        for migration in sorted((Path(__file__).parent / "migrations").glob("*.sql")):
            connection.executescript(migration.read_text(encoding="utf-8"))

        # Columns added to crypto_policies for per-lot releases; older databases get them here.
        policy_columns = {column["name"] for column in connection.execute("PRAGMA table_info(crypto_policies)")}
        if "lots_json" not in policy_columns:
            connection.execute("ALTER TABLE crypto_policies ADD COLUMN lots_json TEXT")
        if "next_lot_id" not in policy_columns:
            connection.execute("ALTER TABLE crypto_policies ADD COLUMN next_lot_id INTEGER NOT NULL DEFAULT 1")

        for asset_type, strategy, fee_rate in [("stock", "max_sharpe", config.STOCK_FEE_RATE), ("crypto", "RL", config.CRYPTO_FEE_RATE)]:
            connection.execute("""
                INSERT OR IGNORE INTO accounts (name,asset_type,trading_mode,broker_name,base_currency,initial_cash,strategy,strategy_config_json,created_at,status)
                VALUES (?,?,'paper','paper','USD',?,?,?,?,'active')
            """, (f"{asset_type.title()} paper", asset_type, config.INITIAL_BALANCE, strategy, json.dumps({"fee_rate": fee_rate}), utc_now()))
