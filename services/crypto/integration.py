from typing import Protocol


# Define the teammate integration without assuming crypto uses stock features.
class CryptoAdapter(Protocol):
    def update_data(self) -> dict: ...
    def predict(self, data: dict) -> list[dict]: ...
    def retrain(self, data: dict) -> dict: ...
    def portfolio_decision(self, account: dict, data: dict) -> dict: ...


# Describe integration readiness without generating fictitious forecasts.
def integration_status() -> str:

    return "Awaiting teammate's trained models, preprocessing, RL action mapping, calendar and fee settings. Crypto forecasting and execution are disabled."
