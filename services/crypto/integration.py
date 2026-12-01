from typing import Protocol


# Define the teammate integration without assuming crypto uses stock features.
class CryptoAdapter(Protocol):
    def update_data(self) -> dict: ...
    def predict(self, data: dict) -> list[dict]: ...
    def retrain(self, data: dict) -> dict: ...
    def portfolio_decision(self, account: dict, data: dict) -> dict: ...


# Describe integration readiness without generating fictitious forecasts.
def integration_status() -> str:

    return "Live crypto paper trading is not connected yet. The trained PPO policies and their candidate forecasting models can be replayed on the September–November 2026 holdout in Crypto prediction and Crypto backtesting."
