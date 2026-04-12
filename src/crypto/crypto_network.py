import torch.nn as nn

class CryptoNetwork(nn.Module):
    def __init__(self, input_size, cnn_filters=64, lstm_hidden=64, num_layers=2, dropout=0.2):
        super(CryptoNetwork, self).__init__()
        
        # The CNN Layer (Spatial Patterns)
        # kernel_size=3 means it looks at 3 time-steps (15 mins) at a time to find local patterns
        self.conv1d = nn.Conv1d(in_channels=input_size, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        
        self.lstm = nn.LSTM(
            input_size=cnn_filters, 
            hidden_size=lstm_hidden, 
            num_layers=num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 3. The Output Layer
        self.linear = nn.Linear(lstm_hidden, 1)
        
    def forward(self, x):
        # Use .permute() to swap the Sequence and Features columns temporarily.
        x = x.permute(0, 2, 1)
        
        # Pass data through the CNN
        c_out = self.conv1d(x)
        c_out = self.relu(c_out)
        
        # Swap the columns back to (Batch, Sequence, Channels) for the LSTM
        c_out = c_out.permute(0, 2, 1)
        
        # Pass the CNN's extracted features into the LSTM
        lstm_out, _ = self.lstm(c_out)
        
        # We only care about the LSTM's output at the very last time step of the window
        last_time_step_out = lstm_out[:, -1, :]
        
        # Pass through the final linear layer to get our price prediction
        prediction = self.linear(last_time_step_out)
        return prediction