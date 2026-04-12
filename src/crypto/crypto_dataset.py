import torch
from torch.utils.data import Dataset

class CryptoDataset(Dataset):
    def __init__(self, features, targets, sequence_length=60):
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length

    def __len__(self):
        # We lose some rows at the beginning because we need a full window
        return len(self.features) - self.sequence_length

    def __getitem__(self, index):
        # Grab a chunk of data (e.g., 60 rows of features)
        x = self.features[index : index + self.sequence_length]
        # Grab the target (what happens in the next 5 minutes)
        y = self.targets[index + self.sequence_length]
        
        # Convert to PyTorch tensors
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)