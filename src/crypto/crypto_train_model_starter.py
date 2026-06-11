import os
from pathlib import Path

from binance.client import Client

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader as TorchDataLoader

from src.crypto.data_loader import DataLoader
from src.crypto.data_preprocessor import DataProcessor
from src.crypto.feature_engineering import FeatureEngineer
from utils.file_manager import FileManager
from utils.graph_plotter import GraphPlotter

from src.crypto.crypto_dataset import CryptoDataset
from src.crypto.crypto_network import CryptoNetwork
from src.crypto.model_trainer import ModelTrainer
from src.crypto.hyperparameter_tuner import HyperparameterTuner

class CryptoTrainModelStarter:
    def __init__(self):
        self.client = Client()
        self.file_config = FileManager().load_file_config()
        self.binance_config = FileManager().load_binance_config()
        self.model_config = FileManager().load_model_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load_data(self, start_date):
        print("\nData Processing...")

        if not os.path.exists(f"{self.file_config['RAW_FILE_PATH']}/{self.file_config['5MINUTE_FILE_NAME']}"):
            print("Raw data not found. Loading raw data from binance...")
            
            loader = DataLoader(self.client, symbol=self.binance_config["SYMBOL"], interval=self.binance_config["INTERVAL"])
            raw_df = loader.fetch_history(start_date=start_date)
            FileManager().save_data(raw_df, self.file_config['RAW_FILE_PATH'], self.file_config['5MINUTE_FILE_NAME'])

        else:
            print("Raw data found. Loading...")
            raw_df = FileManager().load_data(self.file_config['RAW_FILE_PATH'], self.file_config['5MINUTE_FILE_NAME'])

        return raw_df

    def _feature_engineering(self, raw_df):
        print("\nFeature Engineering...")

        if not os.path.exists(f"{self.file_config['PROCESSED_FILE_PATH']}/{self.file_config['5MINUTE_FILE_NAME']}"):
            print("Processed data not found. Loading raw data from binance...")
            
            clean_df = FeatureEngineer().process_data(raw_df)
            FileManager().save_data(clean_df, self.file_config['PROCESSED_FILE_PATH'], self.file_config['5MINUTE_FILE_NAME'])

        else:
            print("Processed data found. Loading...")
            clean_df = FileManager().load_data(self.file_config['PROCESSED_FILE_PATH'], self.file_config['5MINUTE_FILE_NAME'])

        return clean_df

    def _hyperparameter_tuning(self, train_loader, val_loader, input_features_count):
        print("\nHyperparameter Optimization...")
        tuner = HyperparameterTuner(train_loader, val_loader, input_size=input_features_count, epochs_per_trial=3)
        return tuner.run_optimization(n_trials=10)

    def _load_best_hyperparameters(self):
        required_keys = {"cnn_filters", "lstm_hidden", "dropout", "learning_rate"}
        if isinstance(self.model_config, dict) and required_keys.issubset(self.model_config.keys()):
            print("Loaded best hyperparameters from config. Skipping tuning.")
            return self.model_config
        return None

    def _train_model(self, train_loader, val_loader, best_params, input_features_count):
        print("\nModel Training...")
        final_model = CryptoNetwork(
            input_size=input_features_count,
            cnn_filters=best_params['cnn_filters'],
            lstm_hidden=best_params['lstm_hidden'],
            dropout=best_params['dropout']
        )
        
        Path(self.file_config['MODEL_FILE_PATH']).mkdir(parents=True, exist_ok=True)

        trainer = ModelTrainer(self.file_config['CNNLSTM_MODEL_NAME'], self.file_config['MODEL_FILE_PATH'], final_model, learning_rate=best_params['learning_rate'])
        trained_model, history = trainer.train_model(train_loader, val_loader, epochs=50)

        return trained_model, history

    def _test_and_evaluate(self, history):
        print("\nTesting & Evaluate...")
        graph_plotter = GraphPlotter(save_folder=self.file_config['GRAPH_PLOT_PATH'])
        
        # Plot the Learning Curve
        graph_plotter.plot_training_curve(
            train_losses=history['train_loss'], 
            val_losses=history['val_loss'], 
            file_name="learning_curve.png"
        )

    def price_model_training(self):
        print(f"Using GPU? {torch.cuda.is_available()}")

        # Load settings
        if not self.binance_config or not self.file_config: return
        
        raw_df = self._load_data(self.binance_config["START_DATE"])

        clean_df = self._feature_engineering(raw_df)

        features_scaled, targets_scaled, raw_close_prices, target_scaler = DataProcessor().preprocess_data(clean_df)

        X_train, y_train, X_val, y_val, val_close_bases = DataProcessor().split_data(features_scaled, targets_scaled, raw_close_prices)
        
        train_loader, val_loader, X_val, y_val = DataProcessor().setup_dataset(X_train, y_train, X_val, y_val)

        features_count = len(X_train[0])
        
        best_params = self._load_best_hyperparameters()
        if best_params is None:
            best_params = self._hyperparameter_tuning(train_loader, val_loader, features_count)
            FileManager().save_model_config(best_params)
        
        trained_model, history = self._train_model(train_loader, val_loader, best_params, features_count)
        self._test_and_evaluate(trained_model, val_loader, target_scaler, val_close_bases, history)
        
        print("\nFinished all steps successfully!")

