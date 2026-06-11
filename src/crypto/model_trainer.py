import torch    
import copy
from tqdm import tqdm

from src.crypto.loss_function import DirectionalLoss

class ModelTrainer:
    def __init__(self, model_name, model_file_path, model, learning_rate=0.001):
        self.model_name = model_name
        self.model_file_path = model_file_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device set to: {self.device}")
        
        # Move the model to the GPU
        self.model = model.to(self.device)
        self.criterion = DirectionalLoss()
        
        # Setup the optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        # # If the loss doesn't improve for 2 epochs, cut the learning rate in half
        # self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     self.optimizer, mode='min', factor=0.5, patience=2
        # )

    def train_model(self, train_loader, val_loader, epochs=50, patience=5):
        
        best_val_loss = float('inf')
        patience_counter = 0
        best_model = None
        
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            self.model.train() # Make sure model is in training mode
            epoch_loss = 0.0
            cumulative_loss = 0.0
            
            # Use train_bar directly in the loop for a cleaner tqdm integration
            train_bar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False)
            
            for batch_idx, (batch_x, batch_y) in enumerate(train_bar):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                self.optimizer.zero_grad()
                predictions = self.model(batch_x)
                loss = self.criterion(predictions, batch_y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                
                epoch_loss += loss.item()
                cumulative_loss += loss.item()
                avg_loss = cumulative_loss / (batch_idx + 1)
                
                train_bar.set_postfix({'loss': f"{avg_loss:.6f}"})
                
            avg_train_loss = epoch_loss / len(train_loader)
            history['train_loss'].append(avg_train_loss)
            

            # Validation Loop
            self.model.eval()
            val_loss = 0.0
            
            val_bar = tqdm(val_loader, desc=f"Validating Epoch {epoch+1}", leave=False)
            with torch.no_grad():
                for batch_x, batch_y in val_bar:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    predictions = self.model(batch_x)
                    loss = self.criterion(predictions, batch_y)
                    val_loss += loss.item()
                    
            avg_val_loss = val_loss / len(val_loader)
            history['val_loss'].append(avg_val_loss)
            
            print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
            
            # Early Stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                
                best_model = copy.deepcopy(self.model.state_dict())
                torch.save(best_model, f"{self.model_file_path}/{self.model_name}_e{epoch+1}.pth")
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch+1} due to no improvement in Validation Loss for {patience} epochs.")
                break
        
        print("\nTraining complete!")
        
        if best_model is not None:
            self.model.load_state_dict(best_model)
            torch.save(best_model, f"{self.model_file_path}/best_{self.model_name}.pth")
            
        return self.model, history