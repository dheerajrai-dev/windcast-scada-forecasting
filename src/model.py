import torch
import torch.nn as nn


class Forcaster(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, cell_type="lstm", dropout=0.2):
        super(Forcaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        rnn_dropout = dropout 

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
