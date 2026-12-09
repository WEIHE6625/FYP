from pathlib import Path

import numpy as np


# Deterministic PPO actor exported from Stable-Baselines3 as plain arrays.
# Mean action = action_net(tanh MLP(observation)), clipped to the action space ([-1, 1], or [0, 1] for the per-lot agent),
# as PPO.predict(deterministic=True).
class NumpyPolicy:

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], action: tuple[np.ndarray, np.ndarray], low: float = -1.0, high: float = 1.0) -> None:

        self.layers = [(w.astype(np.float32), b.astype(np.float32)) for w, b in layers]
        self.action = tuple(x.astype(np.float32) for x in action)
        self.low, self.high = float(low), float(high)
        self.observation_size = self.layers[0][0].shape[1] if self.layers else self.action[0].shape[1]
        self.action_size = self.action[0].shape[0]

    @classmethod
    def load(cls, path: Path) -> "NumpyPolicy":

        with np.load(path) as data:
            count = int(data["hidden_layers"])
            layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(count)]
            bounds = (float(data["action_low"]), float(data["action_high"])) if "action_low" in data.files else (-1.0, 1.0)
            return cls(layers, (data["action_w"], data["action_b"]), *bounds)

    def save(self, path: Path) -> None:

        arrays = {f"{kind}{i}": value for i, (w, b) in enumerate(self.layers) for kind, value in (("w", w), ("b", b))}
        np.savez(path, hidden_layers=len(self.layers), action_w=self.action[0], action_b=self.action[1], action_low=self.low, action_high=self.high, **arrays)

    def act(self, observation: np.ndarray) -> np.ndarray:

        hidden = np.asarray(observation, dtype=np.float32)
        if hidden.shape != (self.observation_size,):
            raise ValueError("Observation size differs from the saved policy.")
        for w, b in self.layers:
            hidden = np.tanh(hidden @ w.T + b)

        return np.clip(hidden @ self.action[0].T + self.action[1], self.low, self.high)
