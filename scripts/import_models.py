from pathlib import Path
import argparse

from database.connection import initialize, transaction
from services.stock.prediction import activate_release


# Import a complete verified deployment bundle.
def main() -> None:

    parser = argparse.ArgumentParser(description="Activate a verified stock model release.")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    initialize()
    with transaction(write=True) as connection:
        activate_release(connection, args.folder)

    print("Verified stock release activated.")


if __name__ == "__main__":
    main()
