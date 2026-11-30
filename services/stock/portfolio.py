import numpy as np
from scipy.optimize import minimize

import config


# Optimize long-only maximum Sharpe weights using the 126-day signal.
def optimize_weights(predicted_returns_pct: np.ndarray, daily_returns: np.ndarray, horizon: int = config.PORTFOLIO_HORIZON) -> np.ndarray:

    if horizon not in config.HORIZONS:
        raise ValueError("Unsupported portfolio horizon.")

    stock_count = len(config.TICKERS)

    if predicted_returns_pct.shape != (stock_count,) or daily_returns.ndim != 2 or daily_returns.shape[1] != stock_count or daily_returns.shape[0] < config.RISK_LOOKBACK:
        raise ValueError("Expected 20 forecasts and at least 252 complete daily return rows.")
    if not np.isfinite(predicted_returns_pct).all() or not np.isfinite(daily_returns).all():
        raise ValueError("Portfolio inputs contain missing or nonfinite values.")

    expected_returns = predicted_returns_pct / 100.0
    sample_covariance = np.cov(daily_returns[-config.RISK_LOOKBACK:], rowvar=False, ddof=1)
    covariance = (0.9 * sample_covariance + 0.1 * np.diag(np.diag(sample_covariance)) + 1e-7 * np.eye(stock_count)) * horizon

    # Minimize negative Sharpe at a zero risk-free rate.
    def objective(weights: np.ndarray) -> float:

        return -float(weights @ expected_returns / np.sqrt(weights @ covariance @ weights))

    result = minimize(objective, np.full(stock_count, 1 / stock_count), method="SLSQP", bounds=[(0, config.MAX_WEIGHT)] * stock_count, constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1}], options={"ftol": 1e-10, "maxiter": 500})

    if not result.success or not np.isfinite(result.x).all() or abs(result.x.sum() - 1) > 1e-7 or np.min(result.x) < -1e-8 or np.max(result.x) > config.MAX_WEIGHT + 1e-8:
        raise RuntimeError(f"Portfolio optimization failed: {result.message}")

    return np.maximum(result.x, 0.0)
