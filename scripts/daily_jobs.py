from scripts.retrain_models import main as retrain_models
from scripts.update_data import main as update_data
from scripts.rebalance_portfolios import main as rebalance_portfolios


# Run the daily workflow in order. A failed update blocks the allocation.
def main() -> None:

    update_data()
    rebalance_portfolios()
    retrain_models()


if __name__ == "__main__":
    main()
