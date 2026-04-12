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

    def plot_predictions(self, actual_prices, predicted_prices, file_name):
        plt.figure(figsize=(12, 6))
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