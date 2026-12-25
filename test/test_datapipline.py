import numpy as np
import pandas as pd
import torch

from src.dataset import DatasetPipeline, ScadaDataset
from src.metrics import evaluate
from src.model import Forcaster, count_trainable_params, find_matched_gru_hidden


def test_pipeline_and_windows():
    """Check chronological splits, scaling, cyclical bounds, and sliding windows."""
    pipeline = DatasetPipeline()
    df = pipeline.cyclic_feature_engineering(pipeline.load_data())
    train_df, val_df, test_df = pipeline.chronological_split(df)

    # 1. Check 6-hour purge gaps between splits
    assert (val_df["Timestamps"].min() - train_df["Timestamps"].max()) >= pd.Timedelta(hours=6)
    assert (test_df["Timestamps"].min() - val_df["Timestamps"].max()) >= pd.Timedelta(hours=6)

    # 2. Check cyclical features stay in [-1, 1]
    assert train_df["hour_sin"].between(-1.0, 1.0).all()

    # 3. Check train-only scaling gives mean ~ 0 and std ~ 1
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = pipeline.feature_split(train_df, val_df, test_df)
    tr_x_sc, _, _ = pipeline.scale_features(tr_x, va_x, te_x)
    tr_y_sc, _, _ = pipeline.scale_target(tr_y, va_y, te_y)
    assert np.allclose(np.nanmean(tr_x_sc, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.nanstd(tr_x_sc, axis=0), 1.0, atol=1e-5)

    # 4. Check sliding window shapes, no NaNs, and exact t + h timestamp alignment
    tr_origins = pipeline.find_valid_windows(tr_x_sc, tr_y_sc)
    dataset = ScadaDataset(tr_x_sc, tr_y_sc, tr_origins)
    sample_x, sample_y = dataset[0]

    assert sample_x.shape == (36, 26)
    assert sample_y.shape == (5,)
    assert not torch.isnan(sample_x).any()
    assert not torch.isnan(sample_y).any()

    t = int(tr_origins[0])
    assert train_df["Timestamps"].iloc[t + 1] == train_df["Timestamps"].iloc[t] + pd.Timedelta(minutes=10)


def test_metrics_and_model():
    """Check Skill Score, clipping, ramp slicing, model shapes, and param matching."""
    y_true = np.array([[100.0, 200.0], [50.0, 300.0]])
    y_persist = np.array([[90.0, 90.0], [50.0, 50.0]])

    assert evaluate(y_true, y_persist, y_persist)["Persistence Skill Score"] == 0.0
    perfect = evaluate(y_true, y_true, y_persist)
    assert perfect["Mean Absolute Error"] == 0.0
    assert perfect["Persistence Skill Score"] == 1.0

    # Check [0, 850] kW clipping and Per Horizon Ramp RMSE calculation
    clipped = evaluate(
        np.array([[0.0, 850.0], [100.0, 200.0]]),
        np.array([[-25.0, 900.0], [100.0, 200.0]]),
        np.array([[200.0, 500.0], [100.0, 200.0]]),
    )
    assert clipped["Mean Absolute Error"] == 0.0
    assert np.isfinite(clipped["Per Horizon"]["+10m"]["Ramp RMSE"])

    dummy_x = torch.randn(16, 36, 26)
    for cell in ["lstm", "gru"]:
        model = Forcaster(input_size=26, hidden_size=64, num_layers=2, output_size=5, cell_type=cell)
        out = model(dummy_x)
        assert out.shape == (16, 5)
        assert torch.isfinite(out).all()

    lstm_params = count_trainable_params(Forcaster(26, 64, 2, 5, cell_type="lstm"))
    matched_h = find_matched_gru_hidden(26, 2, 5, lstm_params)
    gru_matched_params = count_trainable_params(Forcaster(26, matched_h, 2, 5, cell_type="gru"))
    assert abs(gru_matched_params - lstm_params) / lstm_params <= 0.03
