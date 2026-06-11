import torch
import torch.nn as nn

class DirectionalLoss(nn.Module):
    def __init__(self, direction_penalty=20.0):
        super().__init__()
        self.mse = nn.MSELoss()
        self.direction_penalty = direction_penalty

    def forward(self, predictions, targets):
        base_loss = self.mse(predictions, targets)

        sign_check = predictions * targets
        
        # Apply massive penalty only to the wrong directions
        wrong_direction_penalty = torch.relu(-sign_check) * self.direction_penalty
        
        return base_loss + torch.mean(wrong_direction_penalty)