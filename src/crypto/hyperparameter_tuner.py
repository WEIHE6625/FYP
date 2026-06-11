import optuna
import torch
from tqdm import tqdm
from src.crypto.crypto_network import CryptoNetwork
from src.crypto.loss_function import DirectionalLoss

class HyperparameterTuner:
    def __init__(self, train_loader, val_loader, input_size, epochs_per_trial=5):
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.input_size = input_size
        self.epochs = epochs_per_trial
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        optuna.logging.set_verbosity(optuna.logging.INFO)

    def objective(self, trial):
        cnn_filters = trial.suggest_categorical("cnn_filters", [32, 64, 128])
        lstm_hidden = trial.suggest_categorical("lstm_hidden", [32, 64, 128])
        dropout = trial.suggest_float("dropout", 0.2, 0.5)
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)

        model = CryptoNetwork(
            input_size=self.input_size,
            cnn_filters=cnn_filters,
            lstm_hidden=lstm_hidden,
            dropout=dropout
        ).to(self.device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = DirectionalLoss()

        # Train for a few epochs
        model.train()
        for epoch in range(self.epochs):
            cumulative_loss = 0.0
            
            # Create the progress bar
            train_bar = tqdm(self.train_loader, desc=f"Trial {trial.number} - Epoch [{epoch+1}/{self.epochs}]", leave=False)

            for batch_idx, (batch_x, batch_y) in enumerate(train_bar):
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)
                loss.backward()

                # Stops the math from exploding and prevents the "flat line" identical guesses
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()

                cumulative_loss += loss.item()
                avg_loss = cumulative_loss / (batch_idx + 1)
                
                train_bar.set_postfix({'loss': f"{avg_loss:.6f}"})

        # Evaluate on the Validation Set
        model.eval()
        val_loss = 0.0

        val_bar = tqdm(self.val_loader, desc=f"Trial {trial.number} - Validating", leave=False)

        with torch.no_grad():
            # FIX: Loop over 'val_bar' directly
            for batch_x, batch_y in val_bar:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                predictions = model(batch_x)
                loss = criterion(predictions, batch_y)
                val_loss += loss.item()

        return val_loss / len(self.val_loader)

    def run_optimization(self, n_trials=20):
        print("Starting Hyperparameter Optimization...")
        
        study = optuna.create_study(direction="minimize")
        study.optimize(self.objective, n_trials=n_trials)

        print("\n--- Optimization Finished ---")
        print("Best Hyperparameters Found:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
            
        return study.best_params