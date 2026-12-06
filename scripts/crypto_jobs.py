from database.connection import initialize, transaction
from scripts.jobs import run_job
from services.crypto.integration import load_adapter


# Run only a period explicitly selected by the partner's approved timing policy.
def main() -> None:

    adapter = load_adapter()
    initialize()
    with transaction() as connection:
        connection.execute("PRAGMA query_only=ON")
        period = adapter.due_period(connection)

    if period is None:
        print("No crypto period due.")
        return
    if not isinstance(period, str) or not period.strip():
        raise ValueError("Crypto adapter returned an invalid period key.")

    def operation() -> None:
        prepared = adapter.prepare_period(period)
        with transaction(write=True) as connection:
            adapter.persist_period(connection, period, prepared)

    run_job("crypto_workflow", period, operation, asset_type="crypto")


if __name__ == "__main__":
    main()
