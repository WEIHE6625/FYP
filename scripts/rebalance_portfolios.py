import argparse

import exchange_calendars as xcals
import pandas as pd

from database.connection import transaction
from scripts.jobs import run_job
from services.stock.account import stock_account
from services.stock.data import completed_session
from services.stock.panel import load_panel
from services.stock.prediction import predict_latest
from services.stock.workflow import plan_rebalance, verify_latest_panel


# Generate a current allocation for the shared stock account.
def main(manual: bool = False) -> None:

    cutoff = completed_session()
    if not manual and xcals.get_calendar("XNYS").next_session(pd.Timestamp(cutoff)).strftime("%Y-%m") == cutoff[:7]:
        return

    trigger = "manual" if manual else "automatic"

    def rebalance() -> None:

        panel = load_panel()
        verify_latest_panel(panel, cutoff)
        with transaction(write=True) as connection:
            account = stock_account(connection)
            latest = connection.execute("SELECT MAX(valuation_date) FROM daily_equity WHERE account_id=?", (account["account_id"],)).fetchone()[0]
            if latest != cutoff:
                raise ValueError("Update market data and valuation before rebalancing.")

            predict_latest(connection, panel)
            decision = plan_rebalance(connection, panel, account["account_id"], trigger)
            print(f"Allocation {decision} scheduled or already recorded." if decision else "No automatic allocation due.")

    # Repeatable job keys are needed after account resets; the decision itself is idempotent.
    run_job("rebalance_portfolios", cutoff, rebalance, repeat=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manual", action="store_true", help="Request an allocation before month-end.")
    main(parser.parse_args().manual)
