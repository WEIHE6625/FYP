from pathlib import Path
import json
import pandas as pd

FILE_CONFIG = "config/file_config.json"
BINANCE_CONFIG = "config/binance_config.json"
MODEL_CONFIG = "config/model_config.json"

class FileManager:
    def __init__(self):
        pass
    
    @staticmethod
    def load_file_config(filepath=FILE_CONFIG):
        try:
            with open(filepath, 'r') as file:
                config = json.load(file)
                return config
        except FileNotFoundError:
            print(f"Error: {filepath} not found. Please create it.")
            return None
        
    @staticmethod
    def load_binance_config(filepath=BINANCE_CONFIG):
        try:
            import json
            with open(filepath, 'r') as file:
                return json.load(file)
        except FileNotFoundError:
            print(f"Error: {filepath} not found.")
            return None

    
    @staticmethod
    def save_data(df, file_path, file_name):
        filepath = f"{file_path}/{file_name}"
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
        print(f"Total rows saved: {len(df)}")

    @staticmethod
    def load_data(file_path, file_name):
        filepath = f"{file_path}/{file_name}"
        try:
            return pd.read_csv(filepath)
        except FileNotFoundError:
            print(f"Error: {filepath} not found.")
            return None

    @staticmethod
    def load_model_config(filepath=MODEL_CONFIG):
        try:
            with open(filepath, 'r') as file:
                return json.load(file)
        except FileNotFoundError:
            print(f"Warning: {filepath} not found. Hyperparameter tuning will run.")
            return None
        except json.JSONDecodeError:
            print(f"Warning: {filepath} is empty or invalid JSON. Hyperparameter tuning will run.")
            return None

    @staticmethod
    def save_model_config(config, filepath=MODEL_CONFIG):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as file:
            json.dump(config, file, indent=4)
        print(f"Model config saved to {filepath}")
