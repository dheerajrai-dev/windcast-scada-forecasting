"""Unidirectional LSTM and GRU forecasting model and checkpoint loader."""

from pathlib import Path
import torch
import torch.nn as nn


# 2-layer unidirectional LSTM or GRU followed by LayerNorm and a single-output linear head.
class WindForecaster(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size=1, cell_type="lstm", dropout=0.2):
        super().__init__()
        # PyTorch applies RNN dropout only between stacked layers, so disable it when num_layers == 1.
        rnn_dropout = dropout if num_layers > 1 else 0.0
        cell = cell_type.lower()

        # Unidirectional RNNs process the 6-hour history forward in time up to forecast origin t.
        if cell == "lstm":
            self.rnn = nn.LSTM(
                input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout, bidirectional=False
            )
        elif cell == "gru":
            self.rnn = nn.GRU(
                input_size, hidden_size, num_layers, batch_first=True, dropout=rnn_dropout, bidirectional=False
            )
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}. Use 'lstm' or 'gru'.")

        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Linear(hidden_size, output_size)

    # Map input sequence (batch, 36, 26) -> last timestep state -> (batch, 1) +1h power prediction.
    def forward(self, x):
        rnn_out, _ = self.rnn(x)
        # Take the final timestep output at origin t to summarize the 6-hour input sequence.
        last_step = self.norm(rnn_out[:, -1, :])
        return self.fc(last_step)


# Instantiate WindForecaster, load saved checkpoint weights, and switch to eval mode.
def load_trained_model(checkpoint_path, input_size, hidden_size, num_layers, cell_type, device="cpu"):
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at '{ckpt}'. Run `python src/train.py` first."
        )
    model = WindForecaster(input_size, hidden_size, num_layers, output_size=1, cell_type=cell_type).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model
