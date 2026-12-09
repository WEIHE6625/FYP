from collections.abc import Callable
import logging
import uuid

from filelock import FileLock

import config
from database.connection import initialize, transaction, utc_now


# Run each scheduled operation once, recording failures and allowing safe retries.
def run_job(name: str, period: str, operation: Callable[[], None], asset_type: str = "stock", lock_timeout: float = 0, *, repeat: bool = False) -> bool:

    if asset_type not in ("stock", "crypto"):
        raise ValueError("Unsupported job asset type.")

    if repeat:
        period = f"{period}:{uuid.uuid4().hex[:12]}"

    log_directory = config.ROOT / "logs"
    log_directory.mkdir(exist_ok=True)
    logging.basicConfig(filename=log_directory / ("jobs.log" if asset_type == "stock" else "crypto_jobs.log"), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    initialize()

    with FileLock(str(log_directory / f"{asset_type}_jobs.lock"), timeout=lock_timeout):
        with transaction(write=True) as connection:
            success = connection.execute("SELECT 1 FROM job_runs WHERE asset_type=? AND job_name=? AND period_key=? AND status='success'", (asset_type, name, period)).fetchone()
            if success:
                return False
            connection.execute("UPDATE job_runs SET status='failed',finished_at=?,message='Interrupted previous run' WHERE asset_type=? AND status='running'", (utc_now(), asset_type))
            attempt = connection.execute("SELECT COALESCE(MAX(attempt),0)+1 FROM job_runs WHERE asset_type=? AND job_name=? AND period_key=?", (asset_type, name, period)).fetchone()[0]
            run_id = connection.execute("INSERT INTO job_runs(asset_type,job_name,period_key,started_at,status,attempt) VALUES (?,?,?,?,'running',?)", (asset_type, name, period, utc_now(), attempt)).lastrowid

        try:
            operation()
        except Exception as error:
            logging.exception("%s failed", name)
            with transaction(write=True) as connection:
                connection.execute("UPDATE job_runs SET status='failed',finished_at=?,message=? WHERE job_run_id=?", (utc_now(), str(error), run_id))
            raise
        else:
            with transaction(write=True) as connection:
                connection.execute("UPDATE job_runs SET status='success',finished_at=? WHERE job_run_id=?", (utc_now(), run_id))
            logging.info("%s completed for %s", name, period)

    return True
