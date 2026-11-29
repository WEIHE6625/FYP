import exchange_calendars as xcals
import pandas as pd

from database.connection import transaction
from scripts.jobs import run_job
from services.stock.data import completed_session
from services.stock.panel import load_panel
from services.stock.prediction import predict_latest
from services.stock.workflow import plan_rebalance, verify_latest_panel


# Create the month-end stock allocation; fills are reconciled separately.
def main() -> None:

    cutoff = completed_session()
    calendar = xcals.get_calendar("XNYS")
    if calendar.next_session(pd.Timestamp(cutoff)).strftime("%Y-%m") == cutoff[:7]:
        return

    def rebalance() -> None:

        panel = load_panel()
        verify_latest_panel(panel, cutoff)
        with transaction(write=True) as connection:
            account_id = connection.execute("SELECT account_id FROM accounts WHERE asset_type='stock' AND trading_mode='paper'").fetchone()[0]
            predict_latest(connection, panel)
            plan_rebalance(connection, panel, account_id)

    run_job("rebalance_portfolios", cutoff[:7], rebalance)


if __name__ == "__main__":
    main()
