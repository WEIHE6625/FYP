"""Forecasting models of a crypto release, run in memory on freshly computed features.

XGBoost boosters are loaded with xgboost. PatchTST encoders are exported as NumPy arrays and evaluated here without
PyTorch; the research export script checks every exported model against the original checkpoint's forecasts.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import erf

CLASS_COLUMNS = {"triple_barrier": ("p_tp", "p_hold", "p_sl"), "trend_direction": ("p_up", "p_neutral", "p_down")}
REGRESSION = ("log_return", "mfe", "mae")


def order_probs(values: np.ndarray, labels: list[int]) -> np.ndarray:

    labels = [int(x) for x in labels]

    return np.column_stack([values[:, labels.index(i)] if i in labels else np.zeros(len(values)) for i in (1, 0, -1)])


def layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:

    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)

    return (x - mean) / np.sqrt(var + 1e-5) * weight + bias


def gelu(x: np.ndarray) -> np.ndarray:

    return 0.5 * x * (1 + erf(x / np.sqrt(2)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:

    e = np.exp(x - x.max(axis=axis, keepdims=True))

    return e / e.sum(axis=axis, keepdims=True)


# Patch encoder of the research notebooks (RegressionPatch / BarrierPatch): per-window instance normalization,
# patches per channel, pre-norm transformer encoder, channel pooling and an MLP head. Evaluation mode, no dropout.
class NumpyPatch:

    def __init__(self, weights: dict[str, np.ndarray], config: dict) -> None:

        self.w = {k: v.astype(np.float64) for k, v in weights.items()}
        self.config = config

    def encoder_layer(self, x: np.ndarray, i: int) -> np.ndarray:

        w, heads = self.w, int(self.config["n_heads"])
        p = f"encoder.layers.{i}."
        h = layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"])
        n, length, width = h.shape
        q, k, v = np.split(h @ w[p + "self_attn.in_proj_weight"].T + w[p + "self_attn.in_proj_bias"], 3, axis=-1)
        split = lambda t: t.reshape(n, length, heads, width // heads).transpose(0, 2, 1, 3)
        q, k, v = split(q), split(k), split(v)
        attention = softmax(q @ k.transpose(0, 1, 3, 2) / np.sqrt(width // heads)) @ v
        x = x + attention.transpose(0, 2, 1, 3).reshape(n, length, width) @ w[p + "self_attn.out_proj.weight"].T + w[p + "self_attn.out_proj.bias"]
        h = layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"])
        h = gelu(h @ w[p + "linear1.weight"].T + w[p + "linear1.bias"]) @ w[p + "linear2.weight"].T + w[p + "linear2.bias"]

        return x + h

    def forward(self, x: np.ndarray) -> np.ndarray:

        c, w = self.config, self.w
        batch, _, channels = x.shape
        x = x.astype(np.float64).transpose(0, 2, 1)
        mu = x.mean(-1, keepdims=True)
        sigma = np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        x = (x - mu) / sigma
        size, step = int(c["patch_length"]), int(c["patch_stride"])
        starts = np.arange(0, x.shape[-1] - size + 1, step)
        patches = np.stack([x[..., s:s + size] for s in starts], axis=2)
        tokens = patches.reshape(batch * channels, len(starts), size) @ w["patch_embedding.weight"].T + w["patch_embedding.bias"]
        tokens = tokens + w["positional_embedding"]
        for i in range(int(c["n_layers"])):
            tokens = self.encoder_layer(tokens, i)
        pooled = layer_norm(tokens.mean(axis=1), w["channel_norm.weight"], w["channel_norm.bias"]).reshape(batch, -1)
        h = layer_norm(pooled, w["head.1.weight"], w["head.1.bias"])
        h = gelu(h @ w["head.3.weight"].T + w["head.3.bias"])

        return h @ w["head.6.weight"].T + w["head.6.bias"]


@dataclass(frozen=True)
class LiveModel:
    spec: dict
    folder: Path

    @property
    def key(self) -> str:

        return self.spec["key"]

    @property
    def predictors(self) -> list[str]:

        return self.spec["predictors"]

    @property
    def columns(self) -> tuple[str, ...]:

        return ("prediction",) if self.spec["target"] in REGRESSION else CLASS_COLUMNS[self.spec["target"]]

    @property
    def context(self) -> int:

        return int(self.spec.get("context_length", 1))

    # Forecasts at the given row positions of a feature frame; rows without a complete input window stay NaN.
    def predict(self, features: pd.DataFrame, positions: np.ndarray) -> np.ndarray:

        positions = np.asarray(positions, dtype=int)
        result = np.full((len(positions), len(self.columns)), np.nan)
        if not len(positions):
            return result
        missing = sorted(set(self.predictors) - set(features.columns))
        if missing:
            raise ValueError(f"{self.key}: features lack {missing[:5]}")
        values = features[self.predictors].to_numpy(dtype=np.float64)
        if self.spec["model"] == "XGBoost":
            result[:] = self._xgboost(values[positions])
            return result
        length = self.context
        segment = features["segment_id"].to_numpy()
        ok = np.array([p >= length - 1 and segment[p - length + 1] == segment[p] for p in positions])
        if ok.any():
            result[ok] = self._patch(values, positions[ok], length)

        return result

    def _xgboost(self, rows: np.ndarray) -> np.ndarray:

        import xgboost

        booster = _booster(self.folder / self.spec["file"])
        best = booster.attr("best_iteration")
        matrix = xgboost.DMatrix(rows, feature_names=self.predictors, missing=np.nan)
        output = booster.predict(matrix, iteration_range=(0, int(best) + 1) if best is not None else (0, 0))
        if self.spec["target"] in REGRESSION:
            output = output.reshape(-1, 1)
            return np.maximum(0, output) if self.spec["target"] in ("mfe", "mae") else output

        output = output.reshape(len(rows), -1)
        if output.shape[1] == 1:  # Binary objective: P(second encoded class), as XGBClassifier.predict_proba expands it.
            output = np.column_stack([1 - output[:, 0], output[:, 0]])

        return order_probs(output, self.spec["class_labels"])

    def _patch(self, values: np.ndarray, positions: np.ndarray, length: int) -> np.ndarray:

        s = self.spec
        net, arrays = _patch_net(self.folder / s["file"])
        # Same float32 input preparation as the research notebooks, so the encoder sees identical inputs.
        values = values.astype(np.float32)
        center, scale = arrays["center"], arrays["scale"]
        if s["normalization"] == "zero_fill":  # Log-return regression: standardize, then missing -> 0.
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                scaled = (values - center) / scale
            scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        else:  # Missing inputs take the saved center before standardizing.
            scaled = (np.where(np.isfinite(values), values, center) - center) / scale
        scaled = np.clip(scaled, -s["clip"], s["clip"]).astype(np.float32)
        windows = np.stack([scaled[p - length + 1:p + 1] for p in positions])
        output = np.concatenate([net.forward(windows[i:i + 64]) for i in range(0, len(windows), 64)])
        if s["target"] in REGRESSION:
            output = output * arrays["target_scale"] + arrays["target_center"]
            if s["target"] in ("mfe", "mae"):
                output = np.maximum(0, output[:, [("mfe", "mae").index(s["target"])]])
            return output

        return order_probs(softmax(output, axis=1), s["class_labels"])


@lru_cache(maxsize=64)
def _booster(path: Path):

    import xgboost

    booster = xgboost.Booster()
    booster.load_model(str(path))

    return booster


@lru_cache(maxsize=32)
def _patch_net(path: Path) -> tuple[NumpyPatch, dict]:

    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    config = json.loads(str(arrays.pop("config")))
    extra = {k: arrays.pop(k) for k in ("center", "scale", "target_center", "target_scale") if k in arrays}

    return NumpyPatch(arrays, config), extra


def save_patch(path: Path, state_dict: dict, config: dict, center, scale, target_center=None, target_scale=None) -> None:

    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in state_dict.items()}
    # Normalizers keep their saved dtype: the notebooks normalize in float32 when the checkpoint stores float32.
    arrays.update(center=np.asarray(center), scale=np.asarray(scale), config=np.array(json.dumps(config)))
    if target_center is not None:
        arrays.update(target_center=np.asarray(target_center, dtype=np.float64).reshape(-1), target_scale=np.asarray(target_scale, dtype=np.float64).reshape(-1))
    np.savez_compressed(path, **arrays)


def load_models(folder: Path) -> dict[str, LiveModel]:

    specs = json.loads((folder / "models.json").read_text(encoding="utf-8"))

    selected = {}
    for spec in specs:
        key = f"{spec['coin']}_{spec['target']}_{spec['horizon']}"
        if spec["key"] != key or key in selected:
            raise ValueError(f"Invalid or duplicate selection in the model release: {key}.")
        selected[key] = LiveModel(spec, folder)
    return selected
