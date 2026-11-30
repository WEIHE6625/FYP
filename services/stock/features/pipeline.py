from pathlib import Path

import config
from services.stock.features.preprocess import build_panel


# Rebuild the stock feature panel using the bundled preprocessing code.
def regenerate_panel(raw_path: Path = config.STOCK_RAW, output_path: Path = config.STOCK_PANEL) -> None:

    build_panel(raw_path, output_path)
