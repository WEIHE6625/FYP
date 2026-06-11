import os

from binance.client import Client

import joblib
import numpy as np
import torch

from src.crypto.crypto_network import CryptoNetwork
from src.crypto.data_loader import DataLoader
from src.crypto.data_preprocessor import DataProcessor
from src.crypto.feature_engineering import FeatureEngineer
from utils.file_manager import FileManager
from utils.graph_plotter import GraphPlotter

class CryptoLiveSimulator:
    def __init__(self):
        self.client = Client()
        self.file_config = FileManager().load_file_config()
        self.binance_config = FileManager().load_binance_config()
        self.model_config = FileManager().load_model_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Simulator initialized. Using GPU? {torch.cuda.is_available()}")

    def _load_latest_data(self):
        print("\nFetching latest market data for simulation...")
        loader = DataLoader(client=self.client, symbol=self.binance_config['SYMBOL'], interval=self.binance_config['INTERVAL'])
        
        # Build the 60-candle sequence
        raw_df = loader.fetch_history(start_date="2 days ago UTC") 
        return raw_df
    
    def _setup(self):
        print("\nSetup Live Simulator...")
        
        scaler_path = f"{self.file_config['MODEL_FILE_PATH']}/{self.file_config['FEATURE_SCALAR_NAME']}"
        target_scaler_path = f"{self.file_config['MODEL_FILE_PATH']}/{self.file_config['TARGET_SCALAR_NAME']}"
        
        if not os.path.exists(scaler_path) or not os.path.exists(target_scaler_path):
            print("Error: Scalers not found. You must run 'train_model' first!")
            return
            
        scaler = joblib.load(scaler_path)
        target_scaler = joblib.load(target_scaler_path)

        raw_df = self._load_latest_data()
        clean_df = FeatureEngineer().process_data(raw_df)
        features_scaled, _, _, _ = DataProcessor().preprocess_data(clean_df, scaler, target_scaler)
        input_features_count = len(features_scaled[0])
        
        model = CryptoNetwork(
            input_size=input_features_count,
            cnn_filters=self.model_config['cnn_filters'],
            lstm_hidden=self.model_config['lstm_hidden'],
            dropout=self.model_config['dropout']
        ).to(self.device)
        
        model_file_path = f"{self.file_config['MODEL_FILE_PATH']}/best_{self.file_config['CNNLSTM_MODEL_NAME']}.pth"
        model.load_state_dict(torch.load(model_file_path, map_location=self.device))

        return raw_df, features_scaled, model, target_scaler

    def start_streaming(self, seq_length=60):

        raw_df, features, model, target_scaler = self._setup()

        raw_close = raw_df["Close"]

        model.eval()

        print("\nStarting Real-Time Simulation Stream...")

        real_prices_history = []
        actual_prices_history = []
        predicted_prices_history = []
        
        for i in range(len(features) - seq_length):
            current_window = features[i : i + seq_length]

            current_idx = i + seq_length - 1
            current_price = raw_close.iloc[current_idx]
            
            future_idx = current_idx + 3 
            real_future_price = raw_close.iloc[future_idx] if future_idx < len(raw_close) else None

            if current_idx + 3 < len(raw_close):
                future_3_candles = raw_close.iloc[current_idx + 1 : current_idx + 4]
                actual_future_price = np.mean(future_3_candles)
            else:
                actual_future_price = None
            
            tensor_window = torch.tensor(current_window, dtype=torch.float32).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                pred_scaled = model(tensor_window).cpu().numpy()
                
            pred_return = target_scaler.inverse_transform(pred_scaled)[0][0]
            
            predicted_future_price = current_price * np.exp(pred_return)

            predicted_prices_history.append(predicted_future_price)
            if actual_future_price is not None:
                real_prices_history.append(real_future_price)
                actual_prices_history.append(actual_future_price)
            
            print(f"Step {i+1} | Predicts : ${predicted_future_price:.2f}", end="")
            if actual_future_price:
                print(f" | Actual : ${actual_future_price:.2f} | Real Future : ${real_future_price:.2f}")
            else:
                print(" | Actual : Waiting for market...")
                
            # time.sleep(0.1)   
        
        self.plot_price_chart(real_prices_history[::3], actual_prices_history[::3], predicted_prices_history[::3])
        self.plot_price_changes_chart(real_prices_history[::3], actual_prices_history[::3], predicted_prices_history[::3])
        
    
    def plot_price_chart(self, real_prices, actual_prices, predicted_prices, chunk_size=100):
        print(f"\nSimulation complete. Generating price charts in chunks of {chunk_size}...")
        graph_plotter = GraphPlotter(save_folder=self.file_config['GRAPH_PLOT_PATH'])
        
        if len(predicted_prices) > len(actual_prices):
            predicted_prices = predicted_prices[:len(actual_prices)]
            
        total_records = len(actual_prices)
        
        for i in range(0, total_records, chunk_size):
            real_chunk = real_prices[i : i + chunk_size]
            actual_chunk = actual_prices[i : i + chunk_size]
            pred_chunk = predicted_prices[i : i + chunk_size]
            chunk_number = (i // chunk_size) + 1
            
            base_filename = self.file_config["SIMULATE_PREC_FILE_NAME"]
            
            if ".png" in base_filename:
                file_name = base_filename.replace(".png", f"_part_{chunk_number}.png")
            else:
                file_name = f"{base_filename}_part_{chunk_number}.png"
                
            graph_plotter.plot_predictions(
                real_prices=real_chunk, 
                actual_prices=actual_chunk, 
                predicted_prices=pred_chunk, 
                file_name=file_name
            )
            
        print(f"Successfully generated {(total_records // chunk_size) + (1 if total_records % chunk_size != 0 else 0)} chart(s).")

    def plot_price_changes_chart(self, real_prices, actual_prices, predicted_prices, chunk_size=100):
        print(f"Generating price changes charts in chunks of {chunk_size}...")
        graph_plotter = GraphPlotter(save_folder=self.file_config['GRAPH_PLOT_PATH'])
        
        if len(predicted_prices) > len(actual_prices):
            predicted_prices = predicted_prices[:len(actual_prices)]
            
        total_records = len(actual_prices)
        
        for i in range(0, total_records, chunk_size):
            real_chunk = real_prices[i : i + chunk_size]
            actual_chunk = actual_prices[i : i + chunk_size]
            pred_chunk = predicted_prices[i : i + chunk_size]
            chunk_number = (i // chunk_size) + 1
            
            base_filename = self.file_config["SIMULATE_PREC_FILE_NAME"]
            
            if ".png" in base_filename:
                file_name = base_filename.replace(".png", f"_changes_part_{chunk_number}.png")
            else:
                file_name = f"{base_filename}_changes_part_{chunk_number}.png"
                
            graph_plotter.plot_price_changes(
                real_prices=real_chunk,
                actual_prices=actual_chunk, 
                predicted_prices=pred_chunk, 
                file_name=file_name
            )
            
        print(f"Successfully generated {(total_records // chunk_size) + (1 if total_records % chunk_size != 0 else 0)} chart(s).")
        print(f"\nSimulation complete. Generating charts in chunks of {chunk_size}...")
        graph_plotter = GraphPlotter(save_folder=self.file_config['GRAPH_PLOT_PATH'])
        
        if len(predicted_prices) > len(actual_prices):
            predicted_prices = predicted_prices[:len(actual_prices)]
            
        total_records = len(actual_prices)
        
        for i in range(0, total_records, chunk_size):
            real_chunk = real_prices[i : i + chunk_size]
            actual_chunk = actual_prices[i : i + chunk_size]
            pred_chunk = predicted_prices[i : i + chunk_size]
            chunk_number = (i // chunk_size) + 1
            
            base_filename = self.file_config["SIMULATE_PREC_FILE_NAME"]
            
            if ".png" in base_filename:
                # Let's rename the output to specify it's a changes chart
                file_name = base_filename.replace(".png", f"_changes_part_{chunk_number}.png")
            else:
                file_name = f"{base_filename}_changes_part_{chunk_number}.png"
                
            # --- UPDATED: Call the new percentage change plotting function ---
            graph_plotter.plot_price_changes(
                real_prices=real_chunk,
                actual_prices=actual_chunk, 
                predicted_prices=pred_chunk, 
                file_name=file_name
            )
            
        print(f"Successfully generated {(total_records // chunk_size) + (1 if total_records % chunk_size != 0 else 0)} chart(s).")