import matplotlib.pyplot as plt
from pathlib import Path

class GraphPlotter:
    def __init__(self, save_folder):
        self.save_folder = save_folder
        Path(self.save_folder).mkdir(parents=True, exist_ok=True)

    def plot_training_curve(self, train_losses, val_losses, file_name):
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', color='blue')
        
        if val_losses:
            plt.plot(val_losses, label='Validation Loss', color='orange')
            
        plt.title('Model Training Quality (Loss over Epochs)')
        plt.xlabel('Epochs')
        plt.ylabel('Loss (Error)')
        plt.legend()
        plt.grid(True)
        
        # Save and close
        save_path = f"{self.save_folder}/{file_name}"
        plt.savefig(save_path)
        plt.close()
        print(f"Training chart saved to {save_path}")

    def plot_predictions(self, real_prices, actual_prices, predicted_prices, file_name):
        plt.figure(figsize=(12, 6))
        plt.plot(real_prices, label='Real World Price', color='blue', alpha=0.6)
        plt.plot(actual_prices, label='Actual Price', color='black', alpha=0.7)
        plt.plot(predicted_prices, label='Predicted Price', color='green', alpha=0.8)
        
        plt.title('Actual vs Predicted Crypto Prices')
        plt.xlabel('Time Steps')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True)
        
        # Save and close
        save_path = f"{self.save_folder}/{file_name}"
        plt.savefig(save_path)
        plt.close()
        print(f"Prediction chart saved to {save_path}")

    def plot_price_changes(self, real_prices, actual_prices, predicted_prices, file_name):
        import numpy as np
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 6))

        # Convert to numpy arrays for easy math
        real_arr = np.array(real_prices)
        actual_arr = np.array(actual_prices)
        pred_arr = np.array(predicted_prices)

        # Calculate percentage changes: (Next - Current) / Current * 100
        real_pct_change = (real_arr[1:] - real_arr[:-1]) / real_arr[:-1] * 100
        actual_pct_change = (actual_arr[1:] - actual_arr[:-1]) / actual_arr[:-1] * 100
        predicted_pct_change = (pred_arr[1:] - pred_arr[:-1]) / pred_arr[:-1] * 100

        # Draw a baseline at exactly 0.0% so you can easily see UP vs DOWN trends
        plt.axhline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.5, label='Zero Baseline')
        
        # Plot the changes
        plt.plot(real_pct_change, label='Real World % Change', color='blue', alpha=0.6)
        plt.plot(actual_pct_change, label='Actual % Change', color='black', alpha=0.7)
        plt.plot(predicted_pct_change, label='Predicted % Change', color='green', alpha=0.8)

        plt.title('Actual vs Predicted Price Changes (15-Min Intervals)')
        plt.xlabel('Time Steps')
        plt.ylabel('Percentage Change (%)')
        plt.legend()
        plt.grid(True)

        save_path = f"{self.save_folder}/{file_name}"
        plt.savefig(save_path)
        plt.close()