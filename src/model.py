import torch.nn as nn


class Forcaster(nn.Module):
    """2-layer LSTM or GRU with LayerNorm and linear multi-horizon head."""

    def __init__(self, input_size, hidden_size, num_layers, output_size, cell_type="lstm", dropout=0.2):
        super().__init__()
        rnn_dropout = dropout
        
        cell = cell_type.lower()
        if cell == "lstm":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout)
        elif cell == "gru":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout)
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}. Use 'lstm' or 'gru'.")

        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.norm(out[:, -1, :]))


def count_trainable_params(model):
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def find_matched_gru_hidden(input_size, num_layers, output_size, target_params, start_h=64):
    """Find integer GRU hidden size closest in parameter count to target_params."""
    best_h = start_h
    best_diff = float("inf")
    for h in range(start_h, start_h + 40):
        gru = Forcaster(input_size, h, num_layers, output_size, cell_type="gru")
        diff = abs(count_trainable_params(gru) - target_params)
        if diff < best_diff:
            best_diff = diff
            best_h = h
    return best_h
