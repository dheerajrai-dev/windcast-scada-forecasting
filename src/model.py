import torch
import torch.nn as nn


class Forcaster(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, cell_type="lstm", dropout=0.2):
        super(Forcaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        rnn_dropout = dropout if num_layers > 1 else 0.0

        # Choose LSTM or GRU while keeping identical surrounding layers
        if cell_type.lower() == "lstm":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout)
        elif cell_type.lower() == "gru":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout)
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}. Use 'lstm' or 'gru'.")
        

        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Run recurrent layers (PyTorch initializes hidden states to zeros automatically)
        intermediate_hl, _ = self.rnn(x)
        
        # Take the last timestep, normalize, and predict all 5 horizons
        last_step = self.norm(intermediate_hl[:, -1, :])
        output = self.fc(last_step)
        return output


def count_trainable_params(model):
    """Count how many trainable weights the model has."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_matched_gru_hidden(input_size, num_layers, output_size, target_params, start_h=64):
    """Find integer GRU hidden_size whose trainable param count is closest to target_params."""
    best_h = start_h
    best_diff = float("inf")
    for h in range(start_h, start_h + 40):
        gru = Forcaster(input_size, h, num_layers, output_size, cell_type="gru")
        diff = abs(count_trainable_params(gru) - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h

