"""Chronological XGBoost research workflow. Importing this module never trains a model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import platform
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import balanced_accuracy_score, f1_score

ASSETS = {
    "BTCUSDT": "2017-09-01",
    "ETHUSDT": "2017-09-01",
    "XRPUSDT": "2018-09-01",
    "ADAUSDT": "2018-09-01",
    "DOGEUSDT": "2019-09-01",
}
VALIDATION_START = pd.Timestamp("2024-09-01", tz="UTC")
HOLDOUT_START = pd.Timestamp("2025-09-01", tz="UTC")
END = pd.Timestamp("2026-09-01", tz="UTC")
FOLDS = [
    (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
    for a, b in [
        ("2024-09-01", "2024-12-01"),
        ("2024-12-01", "2025-03-01"),
        ("2025-03-01", "2025-06-01"),
        ("2025-06-01", "2025-09-01"),
    ]
]
HOLDOUT_FOLDS = [
    (a + pd.DateOffset(years=1), b + pd.DateOffset(years=1)) for a, b in FOLDS
]
RAW_FEATURES = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_asset_volume",
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
]
F1 = RAW_FEATURES + [f"log_return_{h}h" for h in [1, 2, 3, 6, 12, 24, 72, 168]]
META = {
    "symbol",
    "segment_id",
    "open_time",
    "open_time_utc",
    "target_time_utc",
    "target_log_return_h1",
}
APPROACHES = {
    "XGBoost",
    "TFT",
    "Chronos-2-ZS",
    "Chronos-2-FT",
    "Kronos-ZS",
    "Kronos-FT",
}
SCHEMA = 1


@dataclass(frozen=True)
class Task:
    kind: str = "log_return"
    horizon: int = 1

    def __post_init__(self):
        if self.kind not in {"log_return", "closing_price"} or self.horizon not in {
            1,
            6,
            24,
        }:
            raise ValueError("Use log_return/closing_price at 1, 6 or 24 hours.")

    @property
    def name(self):
        return f"{self.kind}_h{self.horizon}"


TASKS = [Task(k, h) for k in ["log_return", "closing_price"] for h in [1, 6, 24]]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def input_paths(root, symbol):
    start = ASSETS[symbol]
    prefix = Path(root) / "data" / "processed" / f"{symbol}_1h_{start}_2026-09-01"
    return Path(str(prefix) + "_clean.csv"), Path(str(prefix) + "_features.csv")


def preflight(root):
    rows = []
    for symbol in ASSETS:
        clean, features = input_paths(root, symbol)
        rows.append(
            {
                "symbol": symbol,
                "clean_exists": clean.exists(),
                "features_exist": features.exists(),
                "clean_path": str(clean),
                "feature_path": str(features),
            }
        )
    return pd.DataFrame(rows)


def read_asset(root, symbol, *, include_holdout=False):
    """Discard holdout rows on ingest during development; no fitted transforms here."""
    clean_path, feature_path = input_paths(root, symbol)
    missing = [str(p) for p in [clean_path, feature_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Prepare clean/engineered data for each asset first: " + ", ".join(missing)
        )
    bound = END if include_holdout else HOLDOUT_START

    def read(path):
        chunks = []
        for chunk in pd.read_csv(path, chunksize=20000):
            chunk["open_time_utc"] = pd.to_datetime(
                chunk["open_time_utc"], utc=True, errors="raise"
            )
            chunks.append(chunk.loc[chunk.open_time_utc.lt(bound)].copy())
        result = (
            pd.concat(chunks, ignore_index=True)
            .sort_values("open_time_utc")
            .reset_index(drop=True)
        )
        if (
            result.empty
            or result.open_time_utc.duplicated().any()
            or set(result.symbol) != {symbol}
        ):
            raise ValueError(
                f"{symbol}: empty data, duplicate origins, or incorrect symbol."
            )
        if result.open_time_utc.lt(pd.Timestamp(ASSETS[symbol], tz="UTC")).any():
            raise ValueError("Data precedes the planned asset-specific start date.")
        return result

    return read(clean_path), read(feature_path)


def prepare_task(clean, features, task, *, include_holdout=False):
    """Join targets from clean prices; never shift through feature warm-up gaps."""
    raw = clean.copy().sort_values("open_time_utc").reset_index(drop=True)
    raw["open_time_utc"] = pd.to_datetime(raw.open_time_utc, utc=True)
    features = features.copy()
    features["open_time_utc"] = pd.to_datetime(features.open_time_utc, utc=True)
    bound = END if include_holdout else HOLDOUT_START
    raw = raw.loc[raw.open_time_utc.lt(bound)].copy()
    features = features.loc[features.open_time_utc.lt(bound)].copy()
    if (
        raw.open_time_utc.duplicated().any()
        or features.open_time_utc.duplicated().any()
    ):
        raise ValueError("Duplicate forecast origins.")
    if raw.close.le(0).any() or not np.isfinite(raw.close).all():
        raise ValueError("Clean prices must be finite and positive.")
    if raw.symbol.nunique() != 1 or set(raw.symbol) != set(features.symbol):
        raise ValueError("One matching asset is required per task.")
    steps = raw.groupby("segment_id").open_time_utc.diff().dropna()
    if not steps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Each segment must contain consecutive hourly observations.")
    f2 = [c for c in features if c not in META]
    if any(
        c.startswith(
            (
                "target",
                "prediction",
                "regime",
                "actual",
                "trend_condition",
                "volatility_condition",
            )
        )
        for c in f2
    ):
        raise ValueError(
            "Targets, predictions and evaluation labels cannot be input features."
        )
    if (
        not set(F1).issubset(f2)
        or not np.isfinite(features[f2].to_numpy(dtype=float)).all()
    ):
        raise ValueError("Missing basic features or non-finite feature values.")
    g = raw.groupby("segment_id", sort=False)
    raw["actual_return"] = np.log(g.close.shift(-task.horizon) / raw.close)
    raw["target_time_utc"] = g.open_time_utc.shift(-task.horizon)
    raw["actual"] = (
        raw.actual_return if task.kind == "log_return" else g.close.shift(-task.horizon)
    )
    raw["past_return"] = np.log(raw.close / g.close.shift(task.horizon))
    hourly_return = g.close.transform(lambda x: np.log(x).diff())
    for window in [24, 72, 168]:
        raw[f"vol_{window}"] = hourly_return.groupby(raw.segment_id).transform(
            lambda x: x.rolling(window, min_periods=window).std()
        )
        raw[f"past_vol_{window}"] = raw.groupby("segment_id")[f"vol_{window}"].shift(
            task.horizon
        )
    ema24 = g.close.transform(
        lambda x: x.ewm(span=24, adjust=False, min_periods=24).mean()
    )
    ema168 = g.close.transform(
        lambda x: x.ewm(span=168, adjust=False, min_periods=168).mean()
    )
    raw["trend_score"] = ema24 / ema168 - 1
    expected = raw.target_time_utc.sub(raw.open_time_utc).eq(
        pd.Timedelta(hours=task.horizon)
    )
    raw = raw.loc[expected & raw.target_time_utc.lt(bound)].copy()
    keys = ["symbol", "segment_id", "open_time_utc"]
    aux = [
        "target_time_utc",
        "actual",
        "actual_return",
        "past_return",
        "trend_score",
    ] + [
        f"{prefix}{window}"
        for prefix in ["vol_", "past_vol_"]
        for window in [24, 72, 168]
    ]
    frame = features[keys + f2].merge(
        raw[keys + aux + ["close"]],
        on=keys,
        validate="one_to_one",
        suffixes=("", "_clean"),
    )
    if not np.allclose(frame.close, frame.close_clean, rtol=1e-10, atol=1e-10):
        raise ValueError("Clean and feature prices do not match.")
    return (
        frame.drop(columns="close_clean")
        .sort_values("target_time_utc")
        .reset_index(drop=True),
        f2,
    )


def split_frame(frame, start, end):
    train = frame.loc[frame.target_time_utc.lt(start)].copy()
    valid = frame.loc[
        frame.target_time_utc.ge(start) & frame.target_time_utc.lt(end)
    ].copy()
    if train.empty or valid.empty:
        raise ValueError(f"Empty chronological partition for {start} to {end}.")
    if train.target_time_utc.max() >= valid.target_time_utc.min():
        raise AssertionError("Training and evaluation labels overlap.")
    return train, valid


def feature_priority(name):
    stationary = any(
        token in name
        for token in [
            "return",
            "ratio",
            "change",
            "candle",
            "wick",
            "rsi",
            "macd",
            "bollinger",
            "atr",
            "volatility",
            "hour_",
            "day_of_week",
            "log_",
        ]
    )
    windows = re.findall(r"(\d+)h", name)
    return (
        0 if stationary else 1 if name == "close" else 2,
        int(windows[-1]) if windows else 0,
        name,
    )


def rank_features(train, f2):
    """F3: training-only constant/Spearman filter, then target-association ranking."""
    active = [
        c
        for c in f2
        if train[c].nunique() > 1
        and train[c].value_counts(normalize=True).iloc[0] < 0.995
    ]
    if not active:
        raise ValueError("No features survive training-only constant filtering.")
    corr = train[active].corr(method="spearman").abs()
    pairs = sorted(
        [
            (corr.loc[a, b], a, b)
            for i, a in enumerate(active)
            for b in active[i + 1 :]
            if corr.loc[a, b] > 0.95
        ],
        reverse=True,
    )
    for _, a, b in pairs:
        if a in active and b in active:
            active.remove(b if feature_priority(a) <= feature_priority(b) else a)
    scores = train[active].corrwith(train.actual, method="spearman").abs().fillna(0)
    return sorted(active, key=lambda c: (-scores[c], feature_priority(c)))


def selected_features(spec, f2, ranking):
    name = spec["feature_configuration"]
    if name == "F1":
        return list(F1)
    if name == "F2":
        return list(f2)
    count = int(spec["feature_count"])
    if name != "F3" or not 1 <= count <= len(ranking):
        raise ValueError("Invalid F3 count for the training-only feature ranking.")
    return ranking[:count]


def fit_regimes(train):
    values = train[["trend_score", "vol_24"]].dropna()
    if values.empty:
        raise ValueError("Insufficient history to fit market-condition thresholds.")
    return {
        "trend": float(values.trend_score.abs().median()),
        "vol_low": float(values.vol_24.quantile(0.33)),
        "vol_high": float(values.vol_24.quantile(0.67)),
    }


def label_regimes(frame, thresholds):
    result = frame.copy()
    result["trend_condition"] = np.select(
        [
            result.trend_score.gt(thresholds["trend"]),
            result.trend_score.lt(-thresholds["trend"]),
        ],
        ["bullish", "bearish"],
        default="range_bound",
    )
    result["volatility_condition"] = np.select(
        [
            result.vol_24.lt(thresholds["vol_low"]),
            result.vol_24.gt(thresholds["vol_high"]),
        ],
        ["low", "high"],
        default="medium",
    )
    result.loc[result.trend_score.isna(), "trend_condition"] = "unavailable"
    result.loc[result.vol_24.isna(), "volatility_condition"] = "unavailable"
    return result


def model_factory(params, rounds=2000, early_stopping=True, seed=42, n_jobs=4):
    from xgboost import XGBRegressor

    options = dict(
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method="hist",
        n_estimators=int(rounds),
        random_state=seed,
        n_jobs=n_jobs,
        **params,
    )
    if early_stopping:
        options["early_stopping_rounds"] = 100
    return XGBRegressor(**options)


def metrics(frame):
    y, pred, rw = [
        frame[c].to_numpy(dtype=float)
        for c in ["actual", "prediction", "random_walk_prediction"]
    ]
    if not len(y) or not np.isfinite(np.concatenate([y, pred, rw])).all():
        raise ValueError("Metrics require nonempty, finite aligned predictions.")
    mae, rw_mae = np.abs(y - pred).mean(), np.abs(y - rw).mean()
    return {
        "observations": len(y),
        "mae": float(mae),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "random_walk_mae": float(rw_mae),
        "random_walk_rmse": float(np.sqrt(np.mean((y - rw) ** 2))),
        "mae_skill": float(1 - mae / rw_mae) if rw_mae > 0 else np.nan,
        "directional_accuracy": float(
            ((frame.actual_return > 0) == (frame.predicted_return > 0)).mean()
        ),
    }


def prediction_frame(valid, predicted, task, thresholds, fold):
    result = label_regimes(valid, thresholds)
    predicted = np.asarray(predicted, dtype=float)
    if predicted.shape != (len(valid),) or not np.isfinite(predicted).all():
        raise ValueError("Prediction shape or values are invalid.")
    if task.kind == "closing_price" and np.any(predicted <= 0):
        raise ValueError(
            "Non-positive predicted prices cannot be converted into log returns."
        )
    result["prediction"] = predicted
    result["random_walk_prediction"] = (
        0.0 if task.kind == "log_return" else result.close
    )
    result["predicted_return"] = (
        predicted if task.kind == "log_return" else np.log(predicted / result.close)
    )
    result["fold"] = fold
    result["target_kind"], result["horizon"] = task.kind, task.horizon
    return result


def prepare_folds(frame, f2, folds=FOLDS):
    return [
        (train, valid, rank_features(train, f2), fit_regimes(train))
        for start, end in folds
        for train, valid in [split_frame(frame, start, end)]
    ]


def evaluate(folds, f2, task, spec, *, factory=model_factory):
    predictions, summaries, histories = [], [], []
    for number, (train, valid, ranking, thresholds) in enumerate(folds, 1):
        columns = selected_features(spec, f2, ranking)
        model = factory(spec["hyperparameters"])
        fit_started = time.perf_counter()
        model.fit(
            train[columns],
            train.actual,
            eval_set=[(train[columns], train.actual), (valid[columns], valid.actual)],
            verbose=False,
        )
        fit_seconds = time.perf_counter() - fit_started
        out = prediction_frame(
            valid, model.predict(valid[columns]), task, thresholds, number
        )
        out["d1_majority"] = int((train.actual_return > 0).mean() > 0.5)
        # Retained train-only state supports D2 selection without any holdout observations.
        summaries.append(
            {
                "fold": number,
                "train_rows": len(train),
                "train_target_end": train.target_time_utc.max().isoformat(),
                "best_boosting_rounds": int(model.best_iteration) + 1,
                "fit_duration_seconds": float(fit_seconds),
                "feature_columns": columns,
                "regime_thresholds": thresholds,
                **metrics(out),
            }
        )
        histories.append(model.evals_result())
        predictions.append(out)
    return pd.concat(predictions, ignore_index=True), summaries, histories


def tune_btc(
    folds,
    f2,
    task,
    *,
    trials=40,
    seed=42,
    candidate_sizes=(10, 15, 20, 30, 40),
    factory=model_factory,
):
    """One BTC-only study per target/horizon; feature configuration is a trial parameter."""
    import optuna

    if not 3 <= trials <= 40:
        raise ValueError(
            "Use 3–40 trials, including one initial trial per feature configuration."
        )
    maximum = min(len(fold[2]) for fold in folds)
    sizes = [n for n in candidate_sizes if n <= maximum] or [maximum]

    def objective(trial):
        name = trial.suggest_categorical("feature_configuration", ["F1", "F2", "F3"])
        count = (
            trial.suggest_categorical("feature_count", sizes) if name == "F3" else None
        )
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", 1, 20, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
        }
        spec = {
            "feature_configuration": name,
            "feature_count": count,
            "hyperparameters": params,
        }
        pred, summaries, _ = evaluate(folds, f2, task, spec, factory=factory)
        score = metrics(pred)[
            "mae"
        ]  # Correct pooled MAE; never average fold RMSE/skill ratios.
        trial.set_user_attr("specification", spec)
        trial.set_user_attr(
            "best_rounds", [s["best_boosting_rounds"] for s in summaries]
        )
        return score

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=f"BTCUSDT_{task.name}",
    )
    for name in ["F1", "F2", "F3"]:
        study.enqueue_trial({"feature_configuration": name})
    study.optimize(objective, n_trials=trials)
    candidates = {}
    for trial in study.trials:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            name = trial.user_attrs["specification"]["feature_configuration"]
            if name not in candidates or trial.value < candidates[name].value:
                candidates[name] = trial
    if set(candidates) != {"F1", "F2", "F3"}:
        raise RuntimeError(
            "All three feature configurations must complete before selection."
        )
    return (
        {name: trial.user_attrs["specification"] for name, trial in candidates.items()},
        study.best_trial.user_attrs["specification"]["feature_configuration"],
        study.trials_dataframe(),
    )


def three_state(returns, threshold):
    values = np.asarray(returns, dtype=float)
    return np.select(
        [values > threshold, values < -threshold], [1, -1], default=0
    ).astype(int)


def directional_table(predictions, folds, task, *, window, k, cost_return):
    rows, pooled = [], {}
    for fold_number, (train, _, _, _) in enumerate(folds, 1):
        valid = predictions.loc[predictions.fold.eq(fold_number)].copy()
        for definition in ["D1", "D2"]:
            if definition == "D1":
                columns = ["actual_return", "predicted_return", "past_return"]
                common = valid.dropna(subset=columns)
                actual, pred, persistence = [
                    (common[c].to_numpy() > 0).astype(int) for c in columns
                ]
                majority = int((train.actual_return > 0).mean() > 0.5)
                labels = [0, 1]
            else:
                common = valid.dropna(
                    subset=[
                        "actual_return",
                        "predicted_return",
                        "past_return",
                        f"vol_{window}",
                        f"past_vol_{window}",
                    ]
                )
                tau = np.maximum(
                    cost_return,
                    k * common[f"vol_{window}"].to_numpy() * np.sqrt(task.horizon),
                )
                past_tau = np.maximum(
                    cost_return,
                    k * common[f"past_vol_{window}"].to_numpy() * np.sqrt(task.horizon),
                )
                actual, pred = [
                    three_state(common[c], tau)
                    for c in ["actual_return", "predicted_return"]
                ]
                persistence = three_state(common.past_return, past_tau)
                training = train.dropna(subset=[f"vol_{window}", "actual_return"])
                train_labels = three_state(
                    training.actual_return,
                    np.maximum(
                        cost_return,
                        k * training[f"vol_{window}"] * np.sqrt(task.horizon),
                    ),
                )
                majority = int(
                    pd.Series(train_labels).value_counts().sort_index().idxmax()
                )
                labels = [-1, 0, 1]
            if common.empty:
                raise ValueError("No common valid directional observations.")
            for forecast, values in [
                ("model", pred),
                ("majority", np.full(len(actual), majority)),
                ("persistence", persistence),
            ]:
                pooled.setdefault((definition, forecast), []).append((actual, values))
                rows.append(
                    {
                        "fold": fold_number,
                        "definition": definition,
                        "forecast": forecast,
                        "observations": len(actual),
                        "macro_f1": float(
                            f1_score(
                                actual,
                                values,
                                labels=labels,
                                average="macro",
                                zero_division=0,
                            )
                        ),
                        "balanced_accuracy": float(
                            balanced_accuracy_score(actual, values)
                        ),
                        "directional_accuracy": float(np.mean(actual == values)),
                        "majority_training_class": majority,
                        "class_counts": {
                            str(c): int(np.sum(actual == c)) for c in labels
                        },
                        "pt_p_value": (
                            pt_test(actual, values) if definition == "D1" else np.nan
                        ),
                    }
                )
    for (definition, forecast), pieces in pooled.items():
        actual = np.concatenate([a for a, _ in pieces])
        values = np.concatenate([v for _, v in pieces])
        labels = [0, 1] if definition == "D1" else [-1, 0, 1]
        rows.append(
            {
                "fold": "pooled",
                "definition": definition,
                "forecast": forecast,
                "observations": len(actual),
                "macro_f1": float(
                    f1_score(
                        actual, values, labels=labels, average="macro", zero_division=0
                    )
                ),
                "balanced_accuracy": float(balanced_accuracy_score(actual, values)),
                "directional_accuracy": float(np.mean(actual == values)),
                "majority_training_class": np.nan,
                "class_counts": {str(c): int(np.sum(actual == c)) for c in labels},
                "pt_p_value": pt_test(actual, values) if definition == "D1" else np.nan,
            }
        )
    return pd.DataFrame(rows)


def select_d2(predictions, folds, task, cost_return):
    results = []
    for window in [24, 72, 168]:
        for k in [0.25, 0.5, 0.75, 1.0]:
            table = directional_table(
                predictions, folds, task, window=window, k=k, cost_return=cost_return
            )
            model = table.loc[
                table.definition.eq("D2")
                & table.forecast.eq("model")
                & table.fold.eq("pooled")
            ]
            results.append(
                {
                    "window": window,
                    "k": k,
                    "pooled_macro_f1": float(model.macro_f1.iloc[0]),
                }
            )
    grid = pd.DataFrame(results).sort_values(
        ["pooled_macro_f1", "window", "k"], ascending=[False, True, True]
    )
    best = grid.iloc[0]
    return {
        "window": int(best.window),
        "k": float(best.k),
        "cost_return": float(cost_return),
    }, grid


def pt_test(actual, forecast):
    actual, forecast = np.asarray(actual) > 0, np.asarray(forecast) > 0
    n = len(actual)
    if n < 2:
        return np.nan
    a, p, hit = actual.mean(), forecast.mean(), (actual == forecast).mean()
    expected = a * p + (1 - a) * (1 - p)
    variance = (
        expected * (1 - expected) / n
        - ((2 * a - 1) ** 2 * p * (1 - p) + (2 * p - 1) ** 2 * a * (1 - a)) / n
        - 4 * a * p * (1 - a) * (1 - p) / n**2
    )
    return (
        float(2 * norm.sf(abs((hit - expected) / np.sqrt(variance))))
        if variance > 0
        else np.nan
    )


def dm_test(frame, horizon):
    frame = frame.sort_values(["fold", "open_time_utc"]).reset_index(drop=True)
    run = (
        (
            frame.open_time_utc.diff().ne(pd.Timedelta(hours=1))
            | frame.segment_id.ne(frame.segment_id.shift())
            | frame.fold.ne(frame.fold.shift())
        )
        .cumsum()
        .to_numpy()
    )
    d = (
        np.abs(frame.actual - frame.random_walk_prediction).to_numpy()
        - np.abs(frame.actual - frame.prediction).to_numpy()
    )
    n = len(d)
    if n <= horizon:
        return {
            "observations": n,
            "hac_lag": np.nan,
            "mean_absolute_error_difference": float(d.mean()) if n else np.nan,
            "dm_statistic": np.nan,
            "p_value": np.nan,
            "test_status": "insufficient_observations_for_horizon",
        }
    lag = min(n - 1, max(horizon - 1, int(np.floor(4 * (n / 100) ** (2 / 9)))))
    centered = d - d.mean()
    variance = float(centered @ centered / n)
    for j in range(1, lag + 1):
        variance += (
            2
            * (1 - j / (lag + 1))
            * float((centered[j:] * centered[:-j])[(run[j:] == run[:-j])].sum() / n)
        )
    statistic = float(d.mean() / np.sqrt(variance / n)) if variance > 0 else np.nan
    return {
        "observations": n,
        "hac_lag": lag,
        "mean_absolute_error_difference": float(d.mean()),
        "dm_statistic": statistic,
        "p_value": (
            float(2 * norm.sf(abs(statistic))) if np.isfinite(statistic) else np.nan
        ),
    }


def adjust_pvalues(values, method):
    values = np.asarray(values, dtype=float)
    output = np.full(values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    order = finite[np.argsort(values[finite])]
    p = values[order]
    if method == "holm":
        adjusted = np.maximum.accumulate((len(values) - np.arange(len(p))) * p)
    elif method == "bh":
        adjusted = np.minimum.accumulate(
            (p * len(values) / np.arange(1, len(p) + 1))[::-1]
        )[::-1]
    else:
        raise ValueError("Use holm or bh.")
    output[order] = np.minimum(adjusted, 1)
    return output


def primary_family(table):
    """Do not label a five-test XGBoost-only correction as the thesis's 30-test family."""
    expected = {(a, s) for a in APPROACHES for s in ASSETS}
    result = table.copy()
    if result.duplicated(["approach", "symbol"]).any():
        raise ValueError("Duplicate primary hypotheses.")
    metadata = {"task", "split", "sample_sha256"}.issubset(result.columns)
    aligned = (
        metadata
        and result.task.eq(Task().name).all()
        and result.split.nunique() == 1
        and result.sample_sha256.notna().all()
        and result.groupby("symbol").sample_sha256.nunique().eq(1).all()
    )
    complete = bool(
        set(zip(result.approach, result.symbol)) == expected
        and result.p_value.notna().all()
        and aligned
    )
    result["primary_holm_p_value"] = (
        adjust_pvalues(result.p_value, "holm") if complete else np.nan
    )
    result["primary_family_complete"] = complete
    return result


def block_bootstrap(frame, *, samples=2000, block=168, seed=42):
    """Paired bootstrap within contiguous runs; do not make blocks across gaps or folds."""
    frame = frame.sort_values(["fold", "open_time_utc"]).reset_index(drop=True)
    starts = (
        frame.open_time_utc.diff().ne(pd.Timedelta(hours=1))
        | frame.segment_id.ne(frame.segment_id.shift())
        | frame.fold.ne(frame.fold.shift())
    )
    runs = [g.index.to_numpy() for _, g in frame.groupby(starts.cumsum())]
    rng = np.random.default_rng(seed)
    actual, pred, rw = [
        frame[c].to_numpy() for c in ["actual", "prediction", "random_walk_prediction"]
    ]
    draws = []
    for _ in range(samples):
        pieces = []
        for run in runs:
            size = min(block, len(run))
            offsets = rng.integers(
                0, len(run) - size + 1, size=int(np.ceil(len(run) / size))
            )
            pieces.append(
                np.concatenate([run[o : o + size] for o in offsets])[: len(run)]
            )
        index = np.concatenate(pieces)
        error, base = np.abs(actual[index] - pred[index]), np.abs(
            actual[index] - rw[index]
        )
        draws.append(
            [
                error.mean(),
                np.sqrt(np.mean((actual[index] - pred[index]) ** 2)),
                1 - error.mean() / base.mean() if base.mean() > 0 else np.nan,
                (base - error).mean(),
            ]
        )
    values = np.asarray(draws)
    return pd.DataFrame(
        {
            "metric": ["mae", "rmse", "mae_skill", "mae_difference_vs_rw"],
            "lower_95": np.nanquantile(values, 0.025, axis=0),
            "upper_95": np.nanquantile(values, 0.975, axis=0),
            "samples": samples,
            "block_hours": block,
        }
    )


def stability_table(predictions):
    rows = []
    for scope in ["pooled", "fold", "trend_condition", "volatility_condition"]:
        groups = (
            [("all", predictions)] if scope == "pooled" else predictions.groupby(scope)
        )
        for label, frame in groups:
            rows.append({"scope": scope, "group": str(label), **metrics(frame)})
    return pd.DataFrame(rows)


def cross_asset_summary(table):
    """Use equal asset weights and scale-free skill, never pooled price-level errors."""
    pooled = table.loc[table.scope.eq("pooled")]
    if set(pooled.symbol) != set(ASSETS) or pooled.symbol.duplicated().any():
        raise ValueError(
            "Exactly one pooled result for each of the five assets is required."
        )
    if not np.isfinite(pooled[["mae_skill", "directional_accuracy"]].to_numpy()).all():
        raise ValueError(
            "An asset has undefined pooled metrics; do not silently drop it from equal weights."
        )
    return {
        "assets": len(ASSETS),
        "equal_weight_mean_mae_skill": float(pooled.mae_skill.mean()),
        "equal_weight_mean_directional_accuracy": float(
            pooled.directional_accuracy.mean()
        ),
    }


def freeze(root, development):
    """Freeze every asset/task before any holdout read. Never overwrite a frozen experiment."""
    if not (Path(root) / "xgboost/reports/planned/development_completed.json").exists():
        raise ValueError("Development is incomplete; no completion marker exists.")
    if set(development) != {t.name for t in TASKS}:
        raise ValueError("Develop all six target/horizon tasks before freezing.")
    records, hashes = {}, {}
    for task in TASKS:
        result = development[task.name]
        if set(result["assets"]) != set(ASSETS):
            raise ValueError("Every task must contain all five assets.")
        records[task.name] = {"specification": result["specification"], "assets": {}}
        for symbol in ASSETS:
            for path in input_paths(root, symbol):
                if result["input_sha256"].get(str(path.relative_to(root))) != sha256(
                    path
                ):
                    raise ValueError(
                        "Dataset changed after development; regenerate validation results before freezing."
                    )
            clean, features = read_asset(root, symbol)
            frame, f2 = prepare_task(clean, features, task)
            dev = frame.loc[frame.target_time_utc.lt(HOLDOUT_START)]
            columns = selected_features(
                result["specification"],
                f2,
                (
                    rank_features(dev, f2)
                    if result["specification"]["feature_configuration"] == "F3"
                    else []
                ),
            )
            saved = result["assets"][symbol]
            records[task.name]["assets"][symbol] = {
                "feature_columns": columns,
                "rounds": int(np.rint(np.median(saved["best_rounds"]))),
                "regime_thresholds": fit_regimes(dev),
                "d2": saved["d2"],
                "d1_majority": int((dev.actual_return > 0).mean() > 0.5),
            }
            # Hash full input files without using their holdout observations for decisions.
            for path in input_paths(root, symbol):
                hashes[str(path.relative_to(root))] = sha256(path)
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "primary": "log_return_h1",
        "selection_asset": "BTCUSDT",
        "holdout_start": HOLDOUT_START.isoformat(),
        "holdout_end": END.isoformat(),
        "tasks": records,
        "input_sha256": hashes,
        "environment": environment_record(),
    }
    path = Path(root) / "xgboost/reports/planned/frozen_configuration.json"
    write_json(path, payload, exclusive=True)
    return path


def holdout(root, frozen, *, factory=model_factory):
    """One fit per asset/task on development; no holdout early stopping or parameter updates."""
    if (
        frozen.get("schema") != SCHEMA
        or frozen.get("selection_asset") != "BTCUSDT"
        or set(frozen.get("tasks", {})) != {t.name for t in TASKS}
    ):
        raise ValueError("Invalid or incomplete frozen configuration.")
    if (
        frozen.get("holdout_start") != HOLDOUT_START.isoformat()
        or frozen.get("holdout_end") != END.isoformat()
    ):
        raise ValueError("Frozen holdout boundaries do not match the plan.")
    expected_paths = {
        str(path) for symbol in ASSETS for path in input_paths(Path("."), symbol)
    }
    if set(frozen.get("input_sha256", {})) != expected_paths:
        raise ValueError(
            "Frozen input hashes must identify every asset's clean and feature dataset."
        )
    for task in TASKS:
        record = frozen["tasks"][task.name]
        if set(record.get("assets", {})) != set(ASSETS) or record.get(
            "specification", {}
        ).get("feature_configuration") not in {"F1", "F2", "F3"}:
            raise ValueError("Missing frozen asset or feature specification.")
        for saved in record["assets"].values():
            if (
                not isinstance(saved.get("rounds"), int)
                or not 1 <= saved["rounds"] <= 2000
                or not saved.get("feature_columns")
            ):
                raise ValueError("Invalid frozen columns or boosting-round count.")
    for relative, expected in frozen["input_sha256"].items():
        if sha256(Path(root) / relative) != expected:
            raise ValueError(f"Dataset changed after freezing: {relative}")
    directory = Path(root) / "xgboost/reports/planned/holdout"
    directory.mkdir(parents=True, exist_ok=True)
    # A failed/partial run remains visible and must be investigated, not silently overwritten.
    write_json(
        directory / "started.json",
        {"started_utc": datetime.now(timezone.utc).isoformat()},
        exclusive=True,
    )
    outputs = {}
    for task in TASKS:
        record = frozen["tasks"][task.name]
        outputs[task.name] = {}
        for symbol in ASSETS:
            saved = record["assets"][symbol]
            clean, features = read_asset(root, symbol, include_holdout=True)
            frame, _ = prepare_task(clean, features, task, include_holdout=True)
            train, test = split_frame(frame, HOLDOUT_START, END)
            model = factory(
                record["specification"]["hyperparameters"],
                rounds=saved["rounds"],
                early_stopping=False,
            )
            fit_started = time.perf_counter()
            model.fit(train[saved["feature_columns"]], train.actual, verbose=False)
            fit_seconds = time.perf_counter() - fit_started
            pred = prediction_frame(
                test,
                model.predict(test[saved["feature_columns"]]),
                task,
                saved["regime_thresholds"],
                0,
            )
            pred["d1_majority"] = saved["d1_majority"]
            for i, (start, end) in enumerate(HOLDOUT_FOLDS, 1):
                pred.loc[
                    pred.target_time_utc.ge(start) & pred.target_time_utc.lt(end),
                    "fold",
                ] = i
            pred.to_csv(
                directory / f"{symbol}_{task.name}_predictions.csv", index=False
            )
            model_path = (
                Path(root) / "data/models/xgboost" / f"{symbol}_{task.name}.json"
            )
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(model_path)
            write_json(
                directory / f"{symbol}_{task.name}_fit_audit.json",
                {
                    "training_rows": len(train),
                    "holdout_rows": len(test),
                    "training_target_end": train.target_time_utc.max().isoformat(),
                    "boosting_rounds": saved["rounds"],
                    "fit_duration_seconds": float(fit_seconds),
                    "early_stopping_on_holdout": False,
                    "environment": environment_record(),
                },
            )
            # Same frozen training statistics for each quarter, not expanding holdout retraining.
            pseudo_folds = [(train, None, None, saved["regime_thresholds"])] * 4
            directions = directional_table(pred, pseudo_folds, task, **saved["d2"])
            directions.to_csv(
                directory / f"{symbol}_{task.name}_directions.csv", index=False
            )
            outputs[task.name][symbol] = pred
    write_json(
        directory / "completed.json",
        {"completed_utc": datetime.now(timezone.utc).isoformat()},
        exclusive=True,
    )
    return outputs


def environment_record():
    import os
    import optuna
    import psutil
    import sklearn
    import xgboost

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "hardware": {
            "operating_system": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "memory_gib": psutil.virtual_memory().total / 1024**3,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "optuna": optuna.__version__,
        },
    }


def export_legacy_btc(root, results):
    """Keep the prediction schema consumed by the existing comparison notebooks."""
    combined = None
    keys = ["symbol", "segment_id", "open_time_utc", "target_time_utc", "fold"]
    for name in ["F1", "F2", "F3"]:
        frame = results[name]
        out = frame[keys + ["actual", "random_walk_prediction", "prediction"]].rename(
            columns={
                "actual": "target_log_return_h1",
                "prediction": f"prediction_{name}",
            }
        )
        if combined is None:
            combined = out
        else:
            combined = combined.merge(
                out[keys + [f"prediction_{name}"]], on=keys, validate="one_to_one"
            )
    if any(len(combined) != len(frame) for frame in results.values()):
        raise ValueError("Feature ablations must use identical forecast origins.")
    path = Path(root) / "xgboost/reports/validation_predictions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)


def develop(root, *, trials=40, cost_return=float(np.log1p(0.002))):
    """Training entry point; call locally, never from non-training verification."""
    root = Path(root)
    status = preflight(root)
    if not (status.clean_exists & status.features_exist).all():
        raise FileNotFoundError(
            "All five clean/feature datasets are required. Run preflight() for missing paths."
        )
    base = root / "xgboost/reports/planned"
    base.mkdir(parents=True, exist_ok=True)
    if (base / "frozen_configuration.json").exists():
        raise FileExistsError(
            "This experiment is frozen. Archive it before intentionally starting another development run."
        )
    write_json(base / "development_started.json", environment_record(), exclusive=True)
    all_results = {}
    for task in TASKS:
        clean, features = read_asset(root, "BTCUSDT")
        btc, f2 = prepare_task(clean, features, task)
        btc_folds = prepare_folds(btc, f2)
        specs, chosen, trials_table = tune_btc(btc_folds, f2, task, trials=trials)
        trials_table.to_csv(base / f"BTCUSDT_{task.name}_trials.csv", index=False)
        result = {
            "specification": specs[chosen],
            "selection_asset": "BTCUSDT",
            "assets": {},
            "input_sha256": {},
            "trials": trials,
            "environment": environment_record(),
        }
        btc_ablations = {}
        for symbol in ASSETS:
            clean, features = read_asset(root, symbol)
            frame, f2 = prepare_task(clean, features, task)
            folds = btc_folds if symbol == "BTCUSDT" else prepare_folds(frame, f2)
            names = list(specs) if task == Task() else [chosen]
            for name in names:
                pred, summaries, histories = evaluate(folds, f2, task, specs[name])
                pred["feature_configuration"] = name
                pred.to_csv(
                    base / f"{symbol}_{task.name}_{name}_validation.csv", index=False
                )
                # Store audit evidence for each fold's training-only ranking and cutoff.
                write_json(base / f"{symbol}_{task.name}_{name}_folds.json", summaries)
                write_json(
                    base / f"{symbol}_{task.name}_{name}_learning_curves.json",
                    histories,
                )
                if symbol == "BTCUSDT" and task == Task():
                    btc_ablations[name] = pred
                if name == chosen:
                    d2, grid = select_d2(pred, folds, task, cost_return)
                    grid.to_csv(
                        base / f"{symbol}_{task.name}_D2_search.csv", index=False
                    )
                    directional_table(pred, folds, task, **d2).to_csv(
                        base / f"{symbol}_{task.name}_directions.csv", index=False
                    )
                    result["assets"][symbol] = {
                        "feature_configuration": name,
                        "best_rounds": [
                            row["best_boosting_rounds"] for row in summaries
                        ],
                        "d2": d2,
                        "coverage": {
                            "clean_rows_retained": len(clean),
                            "feature_rows_retained": len(features),
                            "task_rows_retained": len(frame),
                            "validation_forecasts": len(pred),
                            "first_origin": frame.open_time_utc.min().isoformat(),
                            "last_target": frame.target_time_utc.max().isoformat(),
                        },
                    }
            for path in input_paths(root, symbol):
                result["input_sha256"][str(path.relative_to(root))] = sha256(path)
        if task == Task():
            export_legacy_btc(root, btc_ablations)
        all_results[task.name] = result
        # Preserve partial progress, but freeze() rejects an incomplete set of tasks.
        write_json(base / "development.json", all_results)
    write_json(
        base / "development_completed.json", environment_record(), exclusive=True
    )
    return all_results


def sample_sha256(frame):
    keys = frame[["symbol", "open_time_utc", "target_time_utc"]].sort_values(
        ["symbol", "open_time_utc", "target_time_utc"]
    )
    return hashlib.sha256(keys.to_csv(index=False).encode("utf-8")).hexdigest()


def load_predictions(root, split):
    root = Path(root) / "xgboost/reports/planned"
    if split not in {"validation", "holdout"}:
        raise ValueError("Use validation or holdout.")
    if split == "holdout" and not (root / "holdout/completed.json").exists():
        raise ValueError("Final holdout execution is incomplete or has not run.")
    configuration = json.loads(
        (
            root
            / (
                "development.json"
                if split == "validation"
                else "frozen_configuration.json"
            )
        ).read_text()
    )
    tasks = configuration if split == "validation" else configuration["tasks"]
    result = {}
    for task in TASKS:
        result[task.name] = {}
        for symbol in ASSETS:
            name = tasks[task.name]["specification"]["feature_configuration"]
            path = (
                root / f"{symbol}_{task.name}_{name}_validation.csv"
                if split == "validation"
                else root / "holdout" / f"{symbol}_{task.name}_predictions.csv"
            )
            frame = pd.read_csv(path)
            for column in ["open_time_utc", "target_time_utc"]:
                frame[column] = pd.to_datetime(frame[column], utc=True)
            result[task.name][symbol] = frame
    return result


def report(root, predictions, *, split, bootstrap_samples=2000, primary_results=None):
    """Reports only: accepts saved/synthetic predictions and performs no training."""
    if split not in {"validation", "holdout"}:
        raise ValueError("Use validation or holdout.")
    root = Path(root)
    directory = root / "xgboost/reports/planned" / f"{split}_analysis"
    directory.mkdir(parents=True, exist_ok=True)
    statistics, summaries, asset_summary, intervals = [], [], [], []
    for task in TASKS:
        per_asset = []
        if set(predictions[task.name]) != set(ASSETS):
            raise ValueError("Reports require all five assets for every task.")
        for symbol, pred in predictions[task.name].items():
            if set(pred.symbol) != {symbol}:
                raise ValueError("Prediction asset mismatch.")
            bound_ok = (
                pred.target_time_utc.between(
                    VALIDATION_START, HOLDOUT_START, inclusive="left"
                )
                if split == "validation"
                else pred.target_time_utc.between(HOLDOUT_START, END, inclusive="left")
            )
            if not bound_ok.all():
                raise ValueError(
                    "Predictions are outside their declared evaluation period."
                )
            table = stability_table(pred)
            table["symbol"], table["task"], table["split"] = symbol, task.name, split
            summaries.append(table)
            per_asset.append(table)
            primary = task == Task()
            statistics.append(
                {
                    "approach": "XGBoost",
                    "symbol": symbol,
                    "task": task.name,
                    "split": split,
                    "family": "primary" if primary else "secondary",
                    "sample_sha256": sample_sha256(pred),
                    **dm_test(pred, task.horizon),
                }
            )
            # Paired temporal uncertainty intervals for every asset/target/horizon.
            interval = block_bootstrap(pred, samples=bootstrap_samples)
            interval["symbol"], interval["task"], interval["split"] = (
                symbol,
                task.name,
                split,
            )
            intervals.append(interval)
        asset_summary.append(
            {
                "task": task.name,
                "split": split,
                **cross_asset_summary(pd.concat(per_asset, ignore_index=True)),
            }
        )
    stats = pd.DataFrame(statistics)
    secondary = stats.family.eq("secondary")
    stats.loc[secondary, "secondary_bh_p_value"] = adjust_pvalues(
        stats.loc[secondary, "p_value"], "bh"
    )
    primary = stats.loc[~secondary].copy()
    if primary_results is not None:
        required = {"approach", "symbol", "task", "split", "p_value", "sample_sha256"}
        if (
            not required.issubset(primary_results.columns)
            or not primary_results.task.eq(Task().name).all()
            or not primary_results.split.eq(split).all()
        ):
            raise ValueError(
                "Other-model primary results must match the target and evaluation split."
            )
        expected_samples = primary.set_index("symbol").sample_sha256
        for row in primary_results.itertuples():
            if (
                row.symbol not in expected_samples
                or row.sample_sha256 != expected_samples[row.symbol]
            ):
                raise ValueError(
                    "Other-model tests must be recomputed on the same forecast origins/targets as XGBoost."
                )
        primary = pd.concat([primary, primary_results], ignore_index=True)
    primary = primary_family(primary)
    # Validation comparisons remain exploratory even if every model is supplied.
    primary["confirmatory_holdout_family"] = primary.primary_family_complete & (
        split == "holdout"
    )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(directory / "metrics_and_stability.csv", index=False)
    stats.to_csv(directory / "benchmark_tests.csv", index=False)
    primary.to_csv(directory / "primary_family_status.csv", index=False)
    pd.DataFrame(asset_summary).to_csv(
        directory / "equal_weight_cross_asset.csv", index=False
    )
    pd.concat(intervals, ignore_index=True).to_csv(
        directory / "forecast_bootstrap_intervals.csv", index=False
    )
    directions = []
    for task in TASKS:
        for symbol in ASSETS:
            source = (
                root
                / "xgboost/reports/planned"
                / (
                    f"{symbol}_{task.name}_directions.csv"
                    if split == "validation"
                    else f"holdout/{symbol}_{task.name}_directions.csv"
                )
            )
            table = pd.read_csv(source)
            table["symbol"], table["task"], table["split"] = symbol, task.name, split
            directions.append(table)
    combined_directions = pd.concat(directions, ignore_index=True)
    d1 = combined_directions.definition.eq("D1")
    combined_directions.loc[d1, "directional_bh_p_value"] = adjust_pvalues(
        combined_directions.loc[d1, "pt_p_value"], "bh"
    )
    combined_directions.to_csv(directory / "directional_metrics.csv", index=False)
    # Secondary regime/quarter tests form a separately declared exploratory family.
    groups = []
    for task in TASKS:
        for symbol, pred in predictions[task.name].items():
            for scope in ["fold", "trend_condition", "volatility_condition"]:
                for label, part in pred.groupby(scope):
                    groups.append(
                        {
                            "symbol": symbol,
                            "task": task.name,
                            "scope": scope,
                            "group": str(label),
                            **dm_test(part, task.horizon),
                        }
                    )
    grouped = pd.DataFrame(groups)
    grouped["exploratory_bh_p_value"] = adjust_pvalues(grouped.p_value, "bh")
    grouped.to_csv(directory / "stability_tests.csv", index=False)
    write_json(
        directory / "report_manifest.json",
        {
            "split": split,
            "environment": environment_record(),
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_block_hours": 168,
            "primary_family": "six approaches x five assets; Holm only when all 30 p-values supplied",
            "secondary_family": "25 selected target/horizon/asset vs random walk comparisons; Benjamini-Hochberg",
            "stability_family": "all reported task/asset/quarter-or-regime comparisons; separate Benjamini-Hochberg",
            "directional_family": "all D1 task/asset/fold-or-pooled model/baseline PT comparisons; separate Benjamini-Hochberg",
            "training_executed_by_report": False,
        },
    )
    return summary, stats, primary


def plot_report(predictions, summary, *, split):
    """Comparable scale-free cross-asset plots plus separate target-unit diagnostics."""
    import matplotlib.pyplot as plt

    figures = []
    primary = summary.loc[summary.task.eq(Task().name)]
    pooled = primary.loc[primary.scope.eq("pooled")].set_index("symbol").reindex(ASSETS)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(pooled.index, pooled.mae_skill * 100)
    axes[0].axhline(0, color="black")
    axes[0].set(
        title=f"{split}: primary MAE skill vs random walk", ylabel="MAE skill (%)"
    )
    for symbol in ASSETS:
        rows = primary.loc[primary.symbol.eq(symbol) & primary.scope.eq("fold")].copy()
        rows = rows.sort_values("group")
        axes[1].plot(rows.group, rows.mae_skill * 100, marker="o", label=symbol)
    axes[1].axhline(0, color="black")
    axes[1].set(title="Quarterly stability", xlabel="Quarter", ylabel="MAE skill (%)")
    axes[1].legend()
    fig.tight_layout()
    figures.append(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for axis, scope, title in [
        (axes[0], "trend_condition", "Trend conditions"),
        (axes[1], "volatility_condition", "Volatility conditions"),
    ]:
        table = primary.loc[primary.scope.eq(scope)].pivot(
            index="group", columns="symbol", values="mae_skill"
        )
        table.mul(100).plot.bar(ax=axis)
        axis.axhline(0, color="black")
        axis.set(title=title, ylabel="MAE skill (%)")
    fig.tight_layout()
    figures.append(fig)
    # Price-level plots are never put on the same error scale as returns or other assets.
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    for axis, task in zip(axes.flat, TASKS):
        frame = (
            predictions[task.name]["BTCUSDT"].sort_values("target_time_utc").tail(168)
        )
        axis.plot(frame.target_time_utc, frame.actual, label="Actual", color="black")
        axis.plot(frame.target_time_utc, frame.prediction, label="XGBoost")
        axis.plot(
            frame.target_time_utc,
            frame.random_walk_prediction,
            label="Random walk",
            alpha=0.5,
        )
        axis.set(
            title=f"BTCUSDT {task.name}: final 168 observations",
            ylabel="Log return" if task.kind == "log_return" else "USDT",
        )
        axis.tick_params(axis="x", rotation=25)
        axis.legend()
    fig.tight_layout()
    figures.append(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    frame = predictions[Task().name]["BTCUSDT"]
    residual = frame.actual - frame.prediction
    axes[0].hist(residual, bins=60)
    axes[0].set(title="BTC primary residuals", xlabel="Actual minus predicted")
    axes[1].scatter(frame.actual, frame.prediction, s=5, alpha=0.2)
    low, high = min(frame.actual.min(), frame.prediction.min()), max(
        frame.actual.max(), frame.prediction.max()
    )
    axes[1].plot([low, high], [low, high], color="black", linestyle="--")
    axes[1].set(
        title="BTC primary prediction range",
        xlabel="Actual log return",
        ylabel="Predicted log return",
    )
    fig.tight_layout()
    figures.append(fig)
    return figures


def plot_learning_curves(root):
    """Read validation histories; this does not fit or reevaluate any model."""
    import matplotlib.pyplot as plt

    base = Path(root) / "xgboost/reports/planned"
    figures = []
    for name in ["F1", "F2", "F3"]:
        history = json.loads(
            (base / f"BTCUSDT_log_return_h1_{name}_learning_curves.json").read_text()
        )
        folds = json.loads(
            (base / f"BTCUSDT_log_return_h1_{name}_folds.json").read_text()
        )
        if len(history) != 4 or len(folds) != 4:
            raise ValueError("Learning curves require all four BTC validation folds.")
        fig, axes = plt.subplots(2, 2, figsize=(13, 8))
        for i, (axis, curves, details) in enumerate(zip(axes.flat, history, folds), 1):
            for source, label in [
                ("validation_0", "Training MAE"),
                ("validation_1", "Validation MAE"),
            ]:
                values = curves[source]["mae"]
                axis.plot(np.arange(1, len(values) + 1), values, label=label)
            axis.axvline(
                details["best_boosting_rounds"],
                color="black",
                linestyle="--",
                label="Best validation round",
            )
            axis.set(
                title=f"{name}: validation fold {i}",
                xlabel="Boosting round",
                ylabel="Log-return MAE",
            )
            axis.legend()
            axis.grid(alpha=0.2)
        fig.tight_layout()
        figures.append(fig)
    return figures
