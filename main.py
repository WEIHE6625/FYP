# main.py
import json
import os

import pandas as pd
from src.crypto.data_loader import DataLoader
from src.crypto.feature_engineering import FeatureEngineer
from utils.file_manager import FileManager

def load_binance_config(filepath="config/binance_config.json"):
    try:
        with open(filepath, 'r') as file:
            keys = json.load(file)
            return keys
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Please create it.")
        return None
    
def main():
    b_config = load_binance_config()
    f_config = FileManager().load_file_config()
    
    if not b_config or not f_config: return
    
    # Initialize
    loader = DataLoader(symbol=b_config['SYMBOL'], interval=b_config['INTERVAL'])
    
    # Download Data
    if (os.path.exists(f"{f_config['RAW_FILE_PATH']}/{f_config['5MINUTE_FILE_NAME']}")):
        print("Raw data file already exists. Skipping download.")
        raw_df = pd.read_csv(f"{f_config['RAW_FILE_PATH']}/{f_config['5MINUTE_FILE_NAME']}")
    else:
        raw_df = loader.fetch_history(start_date=b_config['START_DATE'])
        
    FileManager().save_data(raw_df, f_config['RAW_FILE_PATH'], f_config['5MINUTE_FILE_NAME'])
    
    # Clean Data and Add Indicators
    engineer = FeatureEngineer()
    clean_df = engineer.process_data(raw_df)
    FileManager().save_data(clean_df, f_config['PROCESSED_FILE_PATH'], f_config['5MINUTE_FILE_NAME'])

if __name__ == "__main__":
    main()