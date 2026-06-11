from pathlib import Path

import joblib
import numpy as np

from sklearn.preprocessing import MaxAbsScaler, RobustScaler

from torch.utils.data import DataLoader as TorchDataLoader
from src.crypto.crypto_dataset import CryptoDataset
from utils.file_manager import FileManager

class DataProcessor:
    def __init__(self):
        self.file_config = FileManager().load_file_config()
        self.binance_config = FileManager().load_binance_config()
        self.model_config = FileManager().load_model_config()


    def setup_dataset(self, X_train, y_train, X_val, y_val, seq_length=60):
        print("\nDataset setup...")
        
        train_dataset = CryptoDataset(X_train, y_train, sequence_length=seq_length)
        val_dataset = CryptoDataset(X_val, y_val, sequence_length=seq_length)
        
        train_loader = TorchDataLoader(train_dataset, batch_size=64, shuffle=False) 
        val_loader = TorchDataLoader(val_dataset, batch_size=64, shuffle=False)
        
        return train_loader, val_loader, X_val, y_val
    
    def split_data(self, features, targets, raw_close_prices, train_split=0.8):
        split_idx = int(len(features) * train_split)

        X_train, X_val = features[:split_idx], features[split_idx:]
        y_train, y_val = targets[:split_idx], targets[split_idx:]

        val_close_bases = raw_close_prices[split_idx:]

        return X_train, y_train, X_val, y_val, val_close_bases

    def preprocess_data(self, df, scaler=None, target_scaler=None):
        df = df.select_dtypes(include=[np.number])

        future_trend_average = df['Close'].shift(-3).rolling(window=3).mean()
        df['Target'] = np.log(future_trend_average / df['Close'])   
        df.dropna(inplace=True)
        
        raw_close_prices = df['Close'].values
        
        features = df.drop(columns=['Target', 'Close', 'Log_Return']).values
        targets = df['Target'].values
        
        if scaler is None:
            scaler = RobustScaler()
            features_scaled = scaler.fit_transform(features)
        else:
            features_scaled = scaler.transform(features)

        if target_scaler is None:
            target_scaler = MaxAbsScaler()
            target_scaler.fit(targets.reshape(-1, 1))
        targets_scaled = target_scaler.transform(targets.reshape(-1, 1))
        
        Path(self.file_config['MODEL_FILE_PATH']).mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, f"{self.file_config['MODEL_FILE_PATH']}/{self.file_config['FEATURE_SCALAR_NAME']}")
        joblib.dump(target_scaler, f"{self.file_config['MODEL_FILE_PATH']}/{self.file_config['TARGET_SCALAR_NAME']}")
        
        return features_scaled, targets_scaled, raw_close_prices, target_scaler