from pathlib import Path

from database.connection import initialize, transaction


# Initialize an old-style database, preserve all legacy values and apply migrations twice.
def test_additive_migration(tmp_path):
    path = tmp_path / "old.db"
    with transaction(path) as connection:
        connection.executescript((Path(__file__).resolve().parents[1] / "database/schema.sql").read_text())
        connection.execute("INSERT INTO accounts VALUES (1,'Stock paper','stock','paper','paper','USD',49000,'max_sharpe','{}','2026-12-01','active')")
        connection.execute("INSERT INTO model_versions(asset_type,model_name,role,horizon,horizon_unit,release_id,artifact_path,training_cutoff,trained_at,status) VALUES ('stock','XGBoost','forecaster',1,'trading_days','original','model.json','2023-12-31','2024-01-01','active')")
        connection.execute("INSERT INTO predictions(model_version_id,asset_type,symbol,origin_at,target_at,horizon,horizon_unit,predicted_return_pct,origin_price,quote_currency,created_at) VALUES (1,'stock','AAPL','2026-12-01','2026-12-02',1,'trading_days',1,100,'USD','2026-12-01')")
        before = {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in ("accounts", "model_versions", "predictions")}
    initialize(path)
    initialize(path)
    with transaction(path) as connection:
        for table in before:
            rows = connection.execute(f"SELECT * FROM {table}" + (" WHERE asset_type='stock'" if table == "accounts" else "")).fetchall()
            assert [tuple(row) for row in rows] == before[table]
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("SELECT COUNT(*) FROM crypto_runs").fetchone()[0] == 0


def test_legacy_ppo_fills_survive_adapter_migration(tmp_path):
    path = tmp_path / "legacy-ppo.db"
    schema_path = Path(__file__).resolve().parents[1] / "database/schema.sql"
    legacy_schema = schema_path.read_text(encoding="utf-8").replace("crypto_policy_fills", "crypto_fills")
    for column in ("    lots_json TEXT,  -- Per-lot releases only: open lots per coin and slot.\n", "    next_lot_id INTEGER NOT NULL DEFAULT 1,\n"):
        legacy_schema = legacy_schema.replace(column, "")  # A database created before per-lot releases.
    with transaction(path) as connection:
        connection.executescript(legacy_schema)
        connection.execute("INSERT INTO accounts VALUES (2,'Crypto paper','crypto','paper','paper','USD',10000,'PPO','{}','2026-12-01','active')")
        connection.execute(
            "INSERT INTO crypto_policies VALUES (1,2,'release','M1',42,10000,'2026-12-01','2026-12-01',9000,1,0,0,1,NULL)"
        )
        fill = (1, 1, "2026-12-01T01:00:00Z", "BTC", "buy", 1, 1000, 1000, 1, 0)
        connection.execute("INSERT INTO crypto_fills VALUES (?,?,?,?,?,?,?,?,?,?)", fill)

    initialize(path)
    initialize(path)

    with transaction(path) as connection:
        assert tuple(connection.execute("SELECT * FROM crypto_policy_fills").fetchone()) == fill
        assert "run_id" in {row["name"] for row in connection.execute("PRAGMA table_info(crypto_fills)")}
        assert connection.execute("SELECT COUNT(*) FROM crypto_fills").fetchone()[0] == 0
        assert {"lots_json", "next_lot_id"} <= {row["name"] for row in connection.execute("PRAGMA table_info(crypto_policies)")}
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
