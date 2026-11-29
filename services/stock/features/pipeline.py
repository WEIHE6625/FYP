from importlib import import_module
from pathlib import Path
import os

import config


# Run the original Project A feature builder through an explicit integration hook.
def regenerate_panel(raw_path: Path = config.STOCK_RAW, output_path: Path = config.STOCK_PANEL) -> None:

    builder_path = os.getenv("STOCK_FEATURE_BUILDER")
    if not builder_path:
        raise RuntimeError("STOCK_FEATURE_BUILDER is not configured. Connect the original 196-feature pipeline first.")

    module_name, function_name = builder_path.split(":", 1)
    builder = getattr(import_module(module_name), function_name)
    builder(raw_path, output_path)

    if not output_path.is_file():
        raise RuntimeError("The feature builder did not produce the required panel.")
