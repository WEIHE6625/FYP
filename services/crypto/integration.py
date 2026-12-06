from importlib import import_module
from sqlite3 import Connection
from typing import Protocol

import config

# The partner implements timing, data preparation, inference and PPO execution.
class CryptoAdapter(Protocol):
    def due_period(self, connection: Connection) -> str | None: ...
    def prepare_period(self, period: str) -> object: ...
    def persist_period(self, connection: Connection, period: str, prepared: object) -> None: ...


# Load only an explicitly configured, trusted local adapter. No model is chosen here.
def load_adapter() -> CryptoAdapter:

    if not config.CRYPTO_ADAPTER_MODULE:
        raise ValueError("Crypto adapter is not configured. See CRYPTO_INTEGRATION.md.")

    adapter = import_module(config.CRYPTO_ADAPTER_MODULE).create_adapter()
    if not all(callable(getattr(adapter, name, None)) for name in ("due_period", "prepare_period", "persist_period")):
        raise TypeError("Crypto adapter must implement due_period, prepare_period and persist_period.")

    return adapter


# Report configuration rather than claiming that the model has passed integration tests.
def integration_status() -> str:

    if not config.CRYPTO_ADAPTER_MODULE:
        return "Crypto adapter automation is disabled. Imported records and local PPO releases are managed separately."

    return "Crypto adapter configured. Verify release checksums, job history and model readiness before scheduling."


def local_release_available() -> bool:

    return bool(config.CRYPTO_RELEASE) or any(config.CRYPTO_RELEASES.glob("*/manifest.json"))
