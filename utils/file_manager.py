from pathlib import Path
import json


class FileManager:
    def __init__(self):
        pass
    
    @staticmethod
    def load_file_config(filepath="config/file_config.json"):
        try:
            with open(filepath, 'r') as file:
                config = json.load(file)
                return config
        except FileNotFoundError:
            print(f"Error: {filepath} not found. Please create it.")
            return None

    
    @staticmethod
    def save_data(df, file_path, file_name):
        filepath = f"{file_path}/{file_name}"
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
        print(f"Total rows saved: {len(df)}")