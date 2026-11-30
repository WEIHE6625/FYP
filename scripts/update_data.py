import config
from database.connection import transaction
from scripts.jobs import run_job
from services.stock.data import completed_session, download_prices
from services.stock.panel import load_panel
from services.stock.features.pipeline import regenerate_panel
from services.stock.prediction import predict_latest, mature_predictions
from services.stock.workflow import verify_latest_panel, reconcile_and_value


# Refresh raw data, forecasts and valuations using an independently regenerated panel.
def main() -> None:

    cutoff = completed_session()

    def update() -> None:

        # Check activation before replacing the frozen historical snapshot.
        with transaction() as connection:
            horizons = [row[0] for row in connection.execute("SELECT horizon FROM model_versions WHERE asset_type='stock' AND status='active' ORDER BY horizon")]
            if horizons != config.HORIZONS:
                raise RuntimeError("Activate the six verified stock models before updating market data.")

        bars = download_prices()
        regenerate_panel()
        panel = load_panel()
        verify_latest_panel(panel, cutoff)
        with transaction(write=True) as connection:
            account_id = connection.execute("SELECT account_id FROM accounts WHERE asset_type='stock' AND trading_mode='paper'").fetchone()[0]
            reconcile_and_value(connection, bars, account_id, cutoff)
            mature_predictions(connection, panel)
            predict_latest(connection, panel)

    run_job("update_data", cutoff, update)


if __name__ == "__main__":
    main()
