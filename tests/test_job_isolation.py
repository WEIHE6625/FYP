import pytest

import config
from database.connection import transaction
from scripts.jobs import run_job
from scripts import crypto_jobs


# A crypto failure must not invalidate or deduplicate a stock job.
def test_independent_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "jobs.db")
    calls = []
    run_job("update", "period", lambda: calls.append("stock"))

    def fail():
        raise ValueError("fixture failure")

    with pytest.raises(ValueError):
        run_job("update", "period", fail, asset_type="crypto")
    run_job("update", "period", lambda: calls.append("crypto"), asset_type="crypto")
    run_job("update", "period", lambda: calls.append("duplicate"), asset_type="crypto")
    assert calls == ["stock", "crypto"]
    with transaction() as connection:
        assert [tuple(row) for row in connection.execute("SELECT asset_type,status FROM job_runs ORDER BY job_run_id")] == [("stock", "success"), ("crypto", "failed"), ("crypto", "success")]


# The adapter persists atomically; a failure leaves no partially recorded candles.
def test_crypto_job_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "jobs.db")

    class Adapter:
        def due_period(self, connection):
            return "fixture-period"

        def prepare_period(self, period):
            return period

        def persist_period(self, connection, period, prepared):
            connection.execute("INSERT INTO crypto_bars VALUES (?,?,?,?,?,?,?,?,?)", ("BTCUSDT", "1h", "2026-09-01T00:00:00+00:00", "2026-09-01T01:00:00+00:00", 100, 101, 99, 100, 1))
            raise RuntimeError("fixture failure")

    monkeypatch.setattr(crypto_jobs, "load_adapter", Adapter)
    with pytest.raises(RuntimeError):
        crypto_jobs.main()
    with transaction() as connection:
        assert connection.execute("SELECT COUNT(*) FROM crypto_bars").fetchone()[0] == 0
        assert connection.execute("SELECT status FROM job_runs").fetchone()[0] == "failed"
