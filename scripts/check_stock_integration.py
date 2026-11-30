from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np
import xgboost as xgb

import config
from services.stock.features.pipeline import regenerate_panel
from services.stock.panel import load_panel, build_rows
from services.stock.prediction import inspect_release, load_settings


# Calculate a file checksum without reading the entire file into memory.
def sha256(path: Path) -> str:

    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


# Verify the migrated historical snapshot and six model predictions before activation.
def main() -> None:

    folder = config.STOCK_MODELS / "releases/original"
    reference = json.loads(Path(__file__).with_name("stock_reference.json").read_text())
    raw_manifest = json.loads((config.STOCK_RAW.parent / "stock_manifest.json").read_text())
    raw_hashes = raw_manifest["hashes"]

    # Resolve the original manifest paths to their new local names, without editing hashes.
    raw_files = {"ohlcv_2016_2025.csv": config.STOCK_RAW, "model_tickers.json": config.STOCK_RAW.parent / "model_tickers.json"}
    if {Path(name).name for name in raw_hashes} != set(raw_files):
        raise ValueError("Unexpected historical raw manifest entries.")

    for name, digest in raw_hashes.items():
        if sha256(raw_files[Path(name).name]) != digest:
            raise ValueError(f"Historical data checksum mismatch: {name}")

    if sha256(config.STOCK_PANEL) != reference["panel_sha256"] or sha256(folder / "manifest.json") != reference["manifest_sha256"]:
        raise ValueError("Original panel or model manifest differs from the verified snapshot.")

    # Rebuild into a temporary directory; never overwrite the historical reference panel.
    with TemporaryDirectory() as temporary:
        rebuilt = Path(temporary) / "panel_features.npz"
        regenerate_panel(config.STOCK_RAW, rebuilt)
        with np.load(rebuilt, allow_pickle=False) as candidate, np.load(config.STOCK_PANEL, allow_pickle=False) as original:
            if set(candidate.files) != set(original.files) or not all(np.array_equal(candidate[key], original[key]) for key in original.files):
                raise ValueError("Regenerated panel differs from the original. Check dependency versions.")

    print("Original historical feature panel: exact match.")

    panel = load_panel()
    _, entries = inspect_release(folder)
    dates = np.asarray(reference["sample_origin_indices"])
    rows = (dates[:, None] * len(config.TICKERS) + np.arange(len(config.TICKERS))[None, :]).reshape(-1)
    results = {}

    for entry in entries:
        horizon = entry["horizon"]
        settings = load_settings(folder / entry["settings"])
        matrix = build_rows(panel, rows, settings["window"], settings["refit_selected_features"])
        expected = reference["models"][str(horizon)]
        if hashlib.sha256(matrix.astype("<f4").tobytes()).hexdigest() != expected["matrix_sha256"]:
            raise ValueError(f"Input matrix differs for {horizon}d.")

        model = xgb.Booster()
        model.load_model(str(folder / entry["artifact"]))
        predictions = model.predict(xgb.DMatrix(matrix))
        difference = float(np.max(np.abs(predictions - np.asarray(expected["predictions"]))))
        if not np.isfinite(difference) or difference > 1e-6:
            raise ValueError(f"Prediction parity failed for {horizon}d: {difference}")

        results[str(horizon)] = {"matrix_exact": True, "max_prediction_difference": difference}
        print(f"{horizon}d: exact matrix; maximum prediction difference {difference:.8g}")

    marker = {"passed": True, "manifest_sha256": reference["manifest_sha256"], "panel_sha256": reference["panel_sha256"], "sample_origin_indices": dates.tolist(), "results": results, "method": "Compared with reference outputs generated using the original Panel.xgb_matrix and XGBRegressor.", "xgboost_version": xgb.__version__}
    (folder / "parity_check.json").write_text(json.dumps(marker, indent=2), encoding="utf-8")
    print("All six models verified. You may now import the original release.")


if __name__ == "__main__":
    main()
