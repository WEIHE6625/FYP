from pathlib import Path
import os

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT / "data/investment.db")))
# Crypto runtime remains opt-in until the partner supplies a verified adapter.
CRYPTO_MODELS = ROOT / "models/crypto"
CRYPTO_RAW = ROOT / "data/crypto/raw"
CRYPTO_PROCESSED = ROOT / "data/crypto/processed"
CRYPTO_ADAPTER_MODULE = os.getenv("CRYPTO_ADAPTER_MODULE", "").strip()
CRYPTO_SYMBOLS = ["BTCUSDT", "ETHUSDT", "ADAUSDT"]
STOCK_MODELS = ROOT / "models/stock"
STOCK_RAW = ROOT / "data/stock/raw/stock_prices.csv"
STOCK_PANEL = ROOT / "data/stock/processed/panel_features.npz"
INITIAL_BALANCE = 10000.0
STOCK_FEE_RATE = 0.001
CRYPTO_FEE_RATE = 0.0
CRYPTO_RELEASES = ROOT / "models/crypto/releases"
CRYPTO_RELEASE = os.getenv("CRYPTO_RELEASE") or None  # Folder name of the frozen crypto release; newest when unset.
STOCK_START_DATE = "2016-01-01"
TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META",
    "NVDA", "JPM", "JNJ", "XOM", "WMT",
    "AAL", "KSS", "OXY", "VFC", "NWL",
    "FMC", "SLB", "HAL", "KHC", "CCL",
]
HORIZONS = [1, 5, 21, 63, 126, 252]
MODEL_CONFIGS = {1: (20, 196, 4), 5: (20, 196, 2), 21: (120, 16, 15), 63: (120, 24, 6), 126: (120, 24, 157), 252: (120, 16, 27)}
PORTFOLIO_HORIZON = 126
MAX_WEIGHT = 0.20
RISK_LOOKBACK = 252
# Candidate approval is manual; the default gate allows no RMSE deterioration.
MAX_VALIDATION_RMSE_RATIO = os.getenv("MAX_VALIDATION_RMSE_RATIO")

MARKET_TICKER = "SPY"
FEATURE_COUNT = 196
WINDOWS = [20, 60, 120]
WARMUP_DAYS = 252
SEED = 42
N_JOBS = 4
