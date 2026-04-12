import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader as TorchDataLoader
from sklearn.preprocessing import MinMaxScaler

from src.crypto.data_loader import DataLoader
from src.crypto.feature_engineering import FeatureEngineer
from utils.file_manager import FileManager
from utils.graph_plotter import GraphPlotter

from src.crypto.crypto_dataset import CryptoDataset
from src.crypto.crypto_network import CryptoNetwork
from src.crypto.model_trainer import ModelTrainer
from src.crypto.hyperparameter_tuner import HyperparameterTuner

F_CONFIG = FileManager().load_file_config()
B_CONFIG = FileManager().load_binance_config()
M_CONFIG = FileManager().load_model_config()


def _load_data():
    print("\nData Processing...")
    if not B_CONFIG or not F_CONFIG: return None

    if not os.path.exists(f"{F_CONFIG['RAW_FILE_PATH']}/{F_CONFIG['5MINUTE_FILE_NAME']}"):
        print("Processed data not found. Loading raw data from binance...")
        
        loader = DataLoader(symbol=B_CONFIG['SYMBOL'], interval=B_CONFIG['INTERVAL'])
        raw_df = loader.fetch_history(start_date=B_CONFIG['START_DATE'])
        FileManager().save_data(raw_df, F_CONFIG['RAW_FILE_PATH'], F_CONFIG['5MINUTE_FILE_NAME'])

    else:
        print("Processed data found. Loading...")
        raw_df = FileManager().load_data(F_CONFIG['RAW_FILE_PATH'], F_CONFIG['5MINUTE_FILE_NAME'])

    return raw_df

def _feature_engineering(raw_df):
    print("\nFeature Engineering...")
    if not B_CONFIG or not F_CONFIG: return None

    if not os.path.exists(f"{F_CONFIG['PROCESSED_FILE_PATH']}/{F_CONFIG['5MINUTE_FILE_NAME']}"):
        print("Processed data not found. Loading raw data from binance...")
        
        clean_df = FeatureEngineer().process_data(raw_df)
        FileManager().save_data(clean_df, F_CONFIG['PROCESSED_FILE_PATH'], F_CONFIG['5MINUTE_FILE_NAME'])

    else:
        print("Processed data found. Loading...")
        clean_df = FileManager().load_data(F_CONFIG['PROCESSED_FILE_PATH'], F_CONFIG['5MINUTE_FILE_NAME'])

    return clean_df

def _preprocess_data(df, train_split=0.8):
    df['Target'] = df['Log_Return'].shift(-1)
    df.dropna(inplace=True)
    
    raw_close_prices = df['Close'].values
    
    features = df.drop(columns=['Target']).values
    targets = df['Target'].values
    
    split_idx = int(len(features) * train_split)
    
    X_train, X_val = features[:split_idx], features[split_idx:]
    y_train, y_val = targets[:split_idx], targets[split_idx:]

    val_close_bases = raw_close_prices[split_idx:]
    
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val) 
    
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(targets.reshape(-1, 1))
    
    y_train_scaled = target_scaler.transform(y_train.reshape(-1, 1))
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1))
    
    return X_train_scaled, y_train_scaled, X_val_scaled, y_val_scaled, scaler, target_scaler, val_close_bases

def _init_dataset(clean_df, seq_length=60):
    print("\nDataset setup...")
    ml_df = clean_df.select_dtypes(include=[np.number])
    input_features_count = len(ml_df.columns)
    
    X_train, y_train, X_val, y_val, _, target_scaler, val_close_bases = _preprocess_data(ml_df)
    
    train_dataset = CryptoDataset(X_train, y_train, sequence_length=seq_length)
    val_dataset = CryptoDataset(X_val, y_val, sequence_length=seq_length)
    
    train_loader = TorchDataLoader(train_dataset, batch_size=64, shuffle=True) 
    val_loader = TorchDataLoader(val_dataset, batch_size=64, shuffle=False)
    
    return train_loader, val_loader, X_val, y_val, input_features_count, target_scaler, val_close_bases

def _hyperparameter_tuning(train_loader, val_loader, input_features_count):
    print("\nHyperparameter Optimization...")
    tuner = HyperparameterTuner(train_loader, val_loader, input_size=input_features_count, epochs_per_trial=3)
    return tuner.run_optimization(n_trials=10)

def _load_best_hyperparameters():
    required_keys = {"cnn_filters", "lstm_hidden", "dropout", "learning_rate"}
    if isinstance(M_CONFIG, dict) and required_keys.issubset(M_CONFIG.keys()):
        print("Loaded best hyperparameters from config. Skipping tuning.")
        return M_CONFIG
    return None

def _train_model(train_loader, val_loader, best_params, input_features_count):
    print("\nModel Training...")
    final_model = CryptoNetwork(
        input_size=input_features_count,
        cnn_filters=best_params['cnn_filters'],
        lstm_hidden=best_params['lstm_hidden'],
        dropout=best_params['dropout']
    )
    
    Path(F_CONFIG['MODEL_FILE_PATH']).mkdir(parents=True, exist_ok=True)

    trainer = ModelTrainer(F_CONFIG['CNNLSTM_MODEL_NAME'], F_CONFIG['MODEL_FILE_PATH'], final_model, learning_rate=best_params['learning_rate'])
    trained_model, history = trainer.train_model(train_loader, val_loader, epochs=50)

    return trained_model, trainer.device, history

def _test_and_evaluate(trained_model, val_loader, target_scaler, device, val_close_bases, history):
    print("\nTesting & Evaluate...")
    graph_plotter = GraphPlotter(save_folder=F_CONFIG['GRAPH_PLOT_PATH'])
    
    # Plot the Learning Curve
    graph_plotter.plot_training_curve(
        train_losses=history['train_loss'], 
        val_losses=history['val_loss'], 
        file_name="learning_curve.png"
    )
    
    trained_model.eval()
    predictions, actuals = [], []

    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_predictions = trained_model(batch_x).cpu().numpy()
            predictions.extend(batch_predictions.reshape(-1).tolist())
            actuals.extend(batch_y.numpy().reshape(-1).tolist())

    # Reverse the math to get log returns
    real_pred_returns = target_scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
    real_actual_returns = target_scaler.inverse_transform(np.array(actuals).reshape(-1, 1)).flatten()

    # Reconstruct Prices
    val_close_bases = val_close_bases[:len(real_pred_returns)]
    predicted_prices = val_close_bases * np.exp(real_pred_returns)
    actual_prices = val_close_bases * np.exp(real_actual_returns)

    # Plot Prices
    graph_plotter.plot_predictions(actual_prices, predicted_prices, file_name=F_CONFIG['PREDICTION_FILE_NAME'])


def main():

    print(f"Using GPU? {torch.cuda.is_available()}")

    # Load settings
    if not B_CONFIG or not F_CONFIG: return
    
    raw_df = _load_data()

    clean_df = _feature_engineering(raw_df)
    
    train_loader, val_loader, X_val, y_val, features_count, target_scaler, val_close_bases = _init_dataset(clean_df)
    
    best_params = _load_best_hyperparameters()
    if best_params is None:
        best_params = _hyperparameter_tuning(train_loader, val_loader, features_count)
        FileManager().save_model_config(best_params)
    
    trained_model, device, history = _train_model(train_loader, val_loader, best_params, features_count)
    _test_and_evaluate(trained_model, val_loader, target_scaler, device, val_close_bases, history)
    
    print("\nFinished all steps successfully!")

if __name__ == "__main__":
    main()