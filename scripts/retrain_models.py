from database.connection import transaction
from scripts.jobs import run_job
from services.stock.data import completed_session
from services.stock.panel import load_panel
from services.stock.training import train_candidate
from services.stock.workflow import verify_latest_panel
import exchange_calendars as xcals
import pandas as pd


# Create a checked candidate on the final stock session of the month.
def main() -> None:

    cutoff = completed_session()
    calendar = xcals.get_calendar("XNYS")
    if calendar.next_session(pd.Timestamp(cutoff)).strftime("%Y-%m") == cutoff[:7]:
        return

    def train() -> None:

        panel = load_panel()
        verify_latest_panel(panel, cutoff)
        with transaction() as connection:
            folder = train_candidate(connection, panel)
        print(f"Candidate saved for manual review: {folder}")

    run_job("retrain_models", cutoff[:7], train)


if __name__ == "__main__":
    main()
