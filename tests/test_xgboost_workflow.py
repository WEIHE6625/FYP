"""Non-training checks: synthetic data and model doubles only."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from research import xgboost_workflow as w


def synthetic(symbol="BTCUSDT"):
    rng = np.random.default_rng(7)
    windows = [
        ("2024-07-01", 800),
        ("2024-08-20", 600),
        ("2024-11-20", 600),
        ("2025-02-18", 600),
        ("2025-05-20", 600),
        ("2025-08-20", 600),
        ("2025-11-20", 600),
        ("2026-02-18", 600),
        ("2026-05-20", 600),
        ("2026-08-20", 600),
    ]
    pieces = []
    for segment, (start, count) in enumerate(windows):
        times = pd.date_range(start, periods=count, freq="h", tz="UTC")
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, count)))
        pieces.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "segment_id": segment,
                    "open_time_utc": times,
                    "close": close,
                }
            )
        )
    clean = pd.concat(pieces, ignore_index=True)
    features = clean.copy()
    features["open_time"] = features.open_time_utc.astype("int64")
    for column in w.F1:
        if column != "close":
            features[column] = rng.normal(size=len(features))
    for i in range(12):
        features[f"sma_ratio_{i+1}h"] = rng.normal(size=len(features))
    features["constant"] = 1.0
    features["duplicate"] = features["sma_ratio_1h"]
    features["target_time_utc"] = features.open_time_utc + pd.Timedelta(hours=1)
    features["target_log_return_h1"] = 0.0
    return clean, features


class ModelDouble:
    """Records orchestration; does not fit or calculate model parameters."""

    records = []

    def __init__(self, params, rounds=2000, early_stopping=True, **kwargs):
        self.record = {
            "params": params,
            "rounds": rounds,
            "early_stopping": early_stopping,
        }
        self.best_iteration = 2
        type(self).records.append(self.record)

    def fit(self, X, y, **kwargs):
        self.record.update(train_rows=len(X), columns=list(X), fit_kwargs=kwargs)
        return self

    def predict(self, X):
        return np.full(len(X), 1.0)

    def evals_result(self):
        return {
            "validation_0": {"mae": [2.0, 1.0]},
            "validation_1": {"mae": [2.0, 1.5]},
        }

    def save_model(self, path):
        Path(path).write_text('{"synthetic":true}')


class TestWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # An accidental call to a real estimator fails immediately, rather than training.
        cls.no_training = patch(
            "xgboost.XGBRegressor.fit",
            side_effect=AssertionError("Real training is forbidden in this suite"),
        )
        cls.no_training.start()
        cls.clean, cls.features = synthetic()
        cls.frame, cls.f2 = w.prepare_task(cls.clean, cls.features, w.Task())
        cls.folds = w.prepare_folds(cls.frame, cls.f2)

    @classmethod
    def tearDownClass(cls):
        cls.no_training.stop()

    def test_notebook_default_is_inspection_and_all_cells_compile(self):
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "xgboost.ipynb", as_version=4)
        nbformat.validate(notebook)
        sources = []
        for i, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                compile(cell.source, f"cell{i}", "exec")
                sources.append(cell.source)
                self.assertIsNone(cell.execution_count)
                self.assertEqual(cell.outputs, [])
        self.assertIn('MODE = "inspect"', "\n".join(sources))
        self.assertNotIn("RUN_TUNING = True", "\n".join(sources))

    def test_all_tasks_and_asset_dates(self):
        self.assertEqual(len(w.TASKS), 6)
        self.assertEqual(len(w.ASSETS), 5)
        self.assertEqual(w.ASSETS["DOGEUSDT"], "2019-09-01")
        with self.assertRaises(ValueError):
            w.Task("closing_price", 12)

    def test_clean_price_targets_all_horizons(self):
        for task in w.TASKS:
            frame, _ = w.prepare_task(self.clean, self.features, task)
            raw = self.clean.set_index(["segment_id", "open_time_utc"])
            row = frame.iloc[250]
            future = raw.loc[(row.segment_id, row.target_time_utc), "close"]
            expected = (
                np.log(future / row.close) if task.kind == "log_return" else future
            )
            self.assertAlmostEqual(row.actual, expected, 12)
            self.assertTrue(
                frame.target_time_utc.sub(frame.open_time_utc)
                .eq(pd.Timedelta(hours=task.horizon))
                .all()
            )
            self.assertTrue(frame.target_time_utc.lt(w.HOLDOUT_START).all())

    def test_no_targets_cross_gaps(self):
        frame, _ = w.prepare_task(self.clean, self.features, w.Task("log_return", 24))
        lookup = self.clean.set_index(["segment_id", "open_time_utc"])
        self.assertTrue(
            all(
                (row.segment_id, row.target_time_utc) in lookup.index
                for row in frame.itertuples()
            )
        )
        broken = self.clean.copy()
        broken.loc[broken.index[20], "open_time_utc"] += pd.Timedelta(minutes=30)
        with self.assertRaises(ValueError):
            w.prepare_task(broken, self.features, w.Task())

    def test_targets_join_clean_prices_not_filtered_feature_positions(self):
        filtered = self.features.drop(index=[250, 251, 252]).copy()
        frame, _ = w.prepare_task(self.clean, filtered, w.Task("log_return", 6))
        before = frame.loc[
            frame.open_time_utc.eq(self.clean.iloc[249].open_time_utc)
        ].iloc[0]
        self.assertAlmostEqual(
            before.actual,
            np.log(self.clean.iloc[255].close / self.clean.iloc[249].close),
        )

    def test_duplicate_price_mismatch_and_feature_leak_rejected(self):
        with self.assertRaises(ValueError):
            w.prepare_task(
                pd.concat([self.clean, self.clean.iloc[:1]]), self.features, w.Task()
            )
        wrong = self.features.copy()
        wrong.loc[250, "close"] *= 2
        with self.assertRaises(ValueError):
            w.prepare_task(self.clean, wrong, w.Task())
        wrong = self.features.copy()
        wrong["prediction_from_future"] = 1.0
        with self.assertRaises(ValueError):
            w.prepare_task(self.clean, wrong, w.Task())

    def test_holdout_changes_cannot_change_development(self):
        raw, features = self.clean.copy(), self.features.copy()
        raw.loc[raw.open_time_utc.ge(w.HOLDOUT_START), "close"] *= 10
        features.loc[features.open_time_utc.ge(w.HOLDOUT_START), "close"] *= 10
        frame, cols = w.prepare_task(raw, features, w.Task())
        pd.testing.assert_frame_equal(frame, self.frame)
        self.assertEqual(cols, self.f2)

    def test_folds_purge_by_target_completion(self):
        for task in w.TASKS:
            frame, _ = w.prepare_task(self.clean, self.features, task)
            for start, end in w.FOLDS:
                train, valid = w.split_frame(frame, start, end)
                self.assertLess(train.target_time_utc.max(), start)
                self.assertLess(
                    train.open_time_utc.max(), start - pd.Timedelta(hours=task.horizon)
                )
                self.assertTrue(
                    valid.target_time_utc.between(start, end, inclusive="left").all()
                )

    def test_f3_filtering_and_ranking_uses_training_only(self):
        train, valid, ranking, _ = self.folds[0]
        self.assertNotIn("constant", ranking)
        self.assertFalse({"duplicate", "sma_ratio_1h"}.issubset(ranking))
        changed = self.frame.copy()
        changed.loc[changed.target_time_utc.ge(w.FOLDS[0][0]), "actual"] *= 1000
        future_train, _ = w.split_frame(changed, *w.FOLDS[0])
        self.assertEqual(ranking, w.rank_features(future_train, self.f2))
        spec = {"feature_configuration": "F3", "feature_count": 2}
        self.assertEqual(w.selected_features(spec, self.f2, ranking), ranking[:2])
        with self.assertRaises(ValueError):
            w.selected_features({**spec, "feature_count": 10000}, self.f2, ranking)

    def test_market_regimes_training_thresholds_only(self):
        train, valid, _, thresholds = self.folds[0]
        self.assertEqual(thresholds, w.fit_regimes(train))
        labels = w.label_regimes(valid, thresholds)
        self.assertTrue(
            set(labels.trend_condition)
            <= {"bullish", "bearish", "range_bound", "unavailable"}
        )
        self.assertAlmostEqual(
            thresholds["vol_low"],
            train[["trend_score", "vol_24"]].dropna().vol_24.quantile(0.33),
        )

    def test_random_walk_price_and_return_benchmarks(self):
        for task in [w.Task(), w.Task("closing_price", 1)]:
            frame, _ = w.prepare_task(self.clean, self.features, task)
            train, valid = w.split_frame(frame, *w.FOLDS[0])
            predictions = valid.actual.to_numpy()
            out = w.prediction_frame(valid, predictions, task, w.fit_regimes(train), 1)
            self.assertAlmostEqual(w.metrics(out)["mae"], 0.0)
            self.assertAlmostEqual(w.metrics(out)["mae_skill"], 1.0)
            np.testing.assert_allclose(out.predicted_return, out.actual_return)
            np.testing.assert_allclose(
                out.random_walk_prediction,
                0.0 if task.kind == "log_return" else out.close,
            )
        with self.assertRaises(ValueError):
            w.prediction_frame(
                valid, np.zeros(len(valid)), task, w.fit_regimes(train), 1
            )

    def test_pooled_rmse_is_calculated_from_observations(self):
        frame = self.frame.iloc[:2].copy()
        frame["actual"], frame["prediction"], frame["random_walk_prediction"] = (
            [1.0, 3.0],
            [0.0, 0.0],
            [0.0, 0.0],
        )
        frame["predicted_return"] = 0.0
        self.assertAlmostEqual(w.metrics(frame)["rmse"], np.sqrt(5))
        self.assertNotAlmostEqual(w.metrics(frame)["rmse"], 2.0)

    def test_walkforward_orchestration_with_double(self):
        ModelDouble.records = []
        spec = {
            "feature_configuration": "F3",
            "feature_count": 2,
            "hyperparameters": {"max_depth": 3},
        }
        output, summaries, curves = w.evaluate(
            self.folds, self.f2, w.Task(), spec, factory=ModelDouble
        )
        self.assertEqual(len(ModelDouble.records), 4)
        self.assertEqual(len(output), sum(len(f[1]) for f in self.folds))
        self.assertTrue(all(r["early_stopping"] for r in ModelDouble.records))
        self.assertEqual(
            [r["columns"] for r in ModelDouble.records], [f[2][:2] for f in self.folds]
        )
        self.assertEqual([s["best_boosting_rounds"] for s in summaries], [3] * 4)

    def test_direction_boundaries_and_historical_persistence(self):
        np.testing.assert_array_equal(
            w.three_state([-0.2, -0.1, 0, 0.1, 0.2], 0.1), [-1, 0, 0, 0, 1]
        )
        preds = []
        for i, (train, valid, _, regime) in enumerate(self.folds, 1):
            out = w.prediction_frame(
                valid, valid.actual.to_numpy(), w.Task(), regime, i
            )
            preds.append(out)
        pred = pd.concat(preds)
        table = w.directional_table(
            pred, self.folds, w.Task(), window=24, k=0.5, cost_return=0.002
        )
        self.assertTrue(table.loc[table.forecast.eq("model"), "macro_f1"].eq(1).all())
        frame, _ = w.prepare_task(self.clean, self.features, w.Task("log_return", 6))
        row = frame.loc[frame.past_return.notna()].iloc[200]
        raw = self.clean.set_index(["segment_id", "open_time_utc"])
        old = raw.loc[
            (row.segment_id, row.open_time_utc - pd.Timedelta(hours=6)), "close"
        ]
        self.assertAlmostEqual(row.past_return, np.log(row.close / old))
        self.assertEqual(set(table.forecast), {"model", "majority", "persistence"})

    def test_pt_and_adjustments(self):
        actual = np.tile([0, 1], 100)
        self.assertLess(w.pt_test(actual, actual), 0.05)
        self.assertTrue(np.isnan(w.pt_test(actual, np.ones(len(actual)))))
        np.testing.assert_allclose(
            w.adjust_pvalues([0.01, 0.04, 0.03], "holm"), [0.03, 0.06, 0.06]
        )
        np.testing.assert_allclose(
            w.adjust_pvalues([0.01, 0.04, 0.03], "bh"), [0.03, 0.04, 0.04]
        )

    def test_primary_family_not_falsely_complete(self):
        partial = pd.DataFrame(
            [{"approach": "XGBoost", "symbol": s, "p_value": 0.01} for s in w.ASSETS]
        )
        result = w.primary_family(partial)
        self.assertFalse(result.primary_family_complete.any())
        self.assertTrue(result.primary_holm_p_value.isna().all())
        complete = pd.DataFrame(
            [
                {
                    "approach": a,
                    "symbol": s,
                    "p_value": 0.001,
                    "task": "log_return_h1",
                    "split": "holdout",
                    "sample_sha256": s,
                }
                for a in w.APPROACHES
                for s in w.ASSETS
            ]
        )
        result = w.primary_family(complete)
        self.assertTrue(result.primary_family_complete.all())
        np.testing.assert_allclose(result.primary_holm_p_value, 0.03)
        with self.assertRaises(ValueError):
            w.primary_family(pd.concat([partial, partial]))

    def test_bootstrap_and_hac(self):
        frame = self.frame.iloc[200:700].copy()
        frame = w.prediction_frame(
            frame,
            frame.actual.to_numpy() * 0.5,
            w.Task(),
            w.fit_regimes(self.frame.iloc[:1000]),
            1,
        )
        # Insert a fold boundary: blocks/HAC pairs must not cross it.
        frame.loc[frame.index[250:], "fold"] = 2
        intervals = w.block_bootstrap(frame, samples=20, block=168)
        self.assertTrue(np.isfinite(intervals.lower_95).all())
        self.assertTrue(intervals.lower_95.le(intervals.upper_95).all())
        self.assertGreaterEqual(w.dm_test(frame, 24)["hac_lag"], 23)

    def test_dm_does_not_claim_evidence_for_an_undersized_group(self):
        frame = self.frame.iloc[:10].copy()
        frame = w.prediction_frame(
            frame,
            frame.actual.to_numpy() * 0.5,
            w.Task(),
            w.fit_regimes(self.frame.iloc[:1000]),
            1,
        )
        result = w.dm_test(frame, 24)
        self.assertEqual(result["test_status"], "insufficient_observations_for_horizon")
        self.assertTrue(np.isnan(result["p_value"]))

    def test_equal_weight_summary_requires_all_assets(self):
        rows = pd.DataFrame(
            [
                {
                    "scope": "pooled",
                    "symbol": s,
                    "mae_skill": i,
                    "directional_accuracy": 0.5,
                }
                for i, s in enumerate(w.ASSETS)
            ]
        )
        self.assertEqual(
            w.cross_asset_summary(rows)["equal_weight_mean_mae_skill"], 2.0
        )
        with self.assertRaises(ValueError):
            w.cross_asset_summary(rows.iloc[:-1])

    def test_preflight_missing_inputs_and_incomplete_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            status = w.preflight(td)
            self.assertFalse(status.clean_exists.any())
            with self.assertRaises(FileNotFoundError):
                w.read_asset(td, "BTCUSDT")
            with self.assertRaises(ValueError):
                w.freeze(td, {})
            with self.assertRaises(ValueError):
                w.holdout(td, {})

    def test_saved_learning_curves_and_legacy_prediction_schema(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "xgboost/reports/planned"
            histories = [
                {
                    "validation_0": {"mae": [0.3, 0.2]},
                    "validation_1": {"mae": [0.4, 0.25]},
                }
            ] * 4
            for name in ["F1", "F2", "F3"]:
                w.write_json(
                    base / f"BTCUSDT_log_return_h1_{name}_learning_curves.json",
                    histories,
                )
                w.write_json(
                    base / f"BTCUSDT_log_return_h1_{name}_folds.json",
                    [{"best_boosting_rounds": 2}] * 4,
                )
            figures = w.plot_learning_curves(root)
            self.assertEqual(len(figures), 3)
            np.testing.assert_allclose(
                figures[0].axes[0].lines[1].get_ydata(), [0.4, 0.25]
            )
            plt.close("all")
            frame = w.prediction_frame(
                self.folds[0][1],
                self.folds[0][1].actual.to_numpy(),
                w.Task(),
                self.folds[0][3],
                1,
            )
            w.export_legacy_btc(root, {name: frame for name in ["F1", "F2", "F3"]})
            legacy = pd.read_csv(root / "xgboost/reports/validation_predictions.csv")
            self.assertTrue(
                {
                    "target_log_return_h1",
                    "prediction_F1",
                    "prediction_F2",
                    "prediction_F3",
                    "random_walk_prediction",
                }.issubset(legacy.columns)
            )
            self.assertEqual(len(legacy), len(frame))

    def test_forecast_sample_fingerprint_detects_alignment_changes(self):
        frame = self.frame.iloc[:100]
        self.assertEqual(w.sample_sha256(frame), w.sample_sha256(frame.iloc[::-1]))
        self.assertNotEqual(w.sample_sha256(frame), w.sample_sha256(frame.iloc[:-1]))

    def test_inspect_notebook_runs_without_training_or_datasets(self):
        root = Path(__file__).resolve().parents[1]
        notebook = nbformat.read(root / "xgboost.ipynb", as_version=4)
        import os

        previous = Path.cwd()
        try:
            os.chdir(root)
            namespace = {}
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    exec(compile(cell.source, "inspect notebook", "exec"), namespace)
            self.assertEqual(namespace["MODE"], "inspect")
        finally:
            os.chdir(previous)


class TestFinalWorkflow(unittest.TestCase):
    """Freeze/refit/report integration, with fake models and temporary synthetic files."""

    def test_freeze_hashes_holdout_once_and_report(self):
        with tempfile.TemporaryDirectory() as td, patch(
            "xgboost.XGBRegressor.fit", side_effect=AssertionError("No real training")
        ):
            root = Path(td)
            hashes = {}
            for symbol in w.ASSETS:
                clean, features = synthetic(symbol)
                for path, table in zip(w.input_paths(root, symbol), [clean, features]):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    table.to_csv(path, index=False)
                    hashes[str(path.relative_to(root))] = w.sha256(path)
            d2 = {"window": 24, "k": 0.5, "cost_return": 0.002}
            development = {
                task.name: {
                    "specification": {
                        "feature_configuration": "F1",
                        "hyperparameters": {"max_depth": 3},
                    },
                    "input_sha256": hashes,
                    "assets": {
                        s: {"best_rounds": [2, 3, 4, 5], "d2": d2} for s in w.ASSETS
                    },
                }
                for task in w.TASKS
            }
            w.write_json(
                root / "xgboost/reports/planned/development_completed.json",
                {"synthetic": True},
            )
            frozen_path = w.freeze(root, development)
            frozen = json.loads(frozen_path.read_text())
            self.assertEqual(
                frozen["tasks"][w.Task().name]["assets"]["BTCUSDT"]["rounds"], 4
            )
            with self.assertRaises(FileExistsError):
                w.freeze(root, development)
            stale = copy.deepcopy(frozen)
            stale["input_sha256"][next(iter(hashes))] = "not-the-input-hash"
            with self.assertRaises(ValueError):
                w.holdout(root, stale, factory=ModelDouble)
            ModelDouble.records = []
            predictions = w.holdout(root, frozen, factory=ModelDouble)
            self.assertEqual(len(ModelDouble.records), 30)
            self.assertTrue(
                all(
                    not r["early_stopping"] and "eval_set" not in r["fit_kwargs"]
                    for r in ModelDouble.records
                )
            )
            with self.assertRaises(FileExistsError):
                w.holdout(root, frozen, factory=ModelDouble)
            loaded = w.load_predictions(root, "holdout")
            for task in w.TASKS:
                self.assertEqual(set(loaded[task.name]), set(w.ASSETS))
                for frame in loaded[task.name].values():
                    self.assertTrue(
                        frame.target_time_utc.between(
                            w.HOLDOUT_START, w.END, inclusive="left"
                        ).all()
                    )
                    self.assertEqual(set(frame.fold), {1, 2, 3, 4})
            summary, tests, family = w.report(
                root, loaded, split="holdout", bootstrap_samples=10
            )
            self.assertEqual(len(tests), 30)
            intervals = pd.read_csv(
                root
                / "xgboost/reports/planned/holdout_analysis/forecast_bootstrap_intervals.csv"
            )
            self.assertEqual(len(intervals), 30 * 4)

            self.assertFalse(family.primary_family_complete.any())
            figures = w.plot_report(loaded, summary, split="holdout")
            self.assertEqual(len(figures), 4)
            for i, fig in enumerate(figures):
                file = root / f"chart{i}.png"
                fig.savefig(file, dpi=40)
                self.assertGreater(file.stat().st_size, 1000)
            plt.close("all")
            saved = pd.read_csv(
                root
                / "xgboost/reports/planned/holdout_analysis/equal_weight_cross_asset.csv"
            )
            self.assertEqual(len(saved), 6)
            self.assertTrue(saved.assets.eq(5).all())


if __name__ == "__main__":
    unittest.main()
