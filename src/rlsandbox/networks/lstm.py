import torch
from torch import nn


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.15, output_size=1, pre_output=32,
                 add_layer_norm=True, add_latest_features=True, add_cell_state=True, **kwargs):
        super().__init__()
        if num_layers < 1:
            raise ValueError('num_layers must be at least 1')
        self.add_layer_norm = add_layer_norm
        self.add_cell_state = add_cell_state
        self.add_latest_features = add_latest_features
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0, # dropout is designed for only between consecutive LSTM layers
        )
        norm_size = hidden_size * 2 if self.add_cell_state else hidden_size
        self.norm = nn.LayerNorm(norm_size) if self.add_layer_norm else None
        input_size = norm_size + input_size if self.add_latest_features else norm_size
        self.head = nn.Sequential(
            nn.Linear(input_size, pre_output),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(pre_output, output_size),
        )

    def forward(self, x):
        if x.dim() != 3:
            raise ValueError(f"LSTMModel expects (batch, sequence, features) input, got {tuple(x.shape)}. ")
        output, (h_n, c_n) = self.lstm(x) # output: (batches, sequences, features), hidden state: (num_layers, batches, features) and cell state: : (num_layers, batches, features)
        if self.add_cell_state:
            output = torch.cat([
                h_n[-1],
                c_n[-1]
            ], dim=-1) # exposes additional recurrent state to the prediction head, but may also increase overfitting
        else:
            output = output[:, -1, :] # equivalent to h_n[-1]
        if self.norm is not None:
            output = self.norm(output) # rebalance the lstm output with learnable feature importance parameters
        if self.add_latest_features:
            output = torch.cat([output, x[:, -1, :]], dim=-1) # ensure the latest features are available after lstm
        else:
            output = output
        return self.head(output)
