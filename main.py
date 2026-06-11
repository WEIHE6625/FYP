import sys
from src.crypto.crypto_live_simulator import CryptoLiveSimulator
from src.crypto.crypto_train_model_starter import CryptoTrainModelStarter
from utils.file_manager import FileManager

B_CONFIG = FileManager().load_binance_config()
F_CONFIG = FileManager().load_file_config()
M_CONFIG = FileManager().load_model_config()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Missing command: [train_model, simulate]")
        sys.exit(1)

    command = sys.argv[1]

    if command == "train_model":
        CryptoTrainModelStarter().price_model_training()
    elif command == "simulate":
        CryptoLiveSimulator().start_streaming()
    else:
        print(f"Unknown command: {command}")