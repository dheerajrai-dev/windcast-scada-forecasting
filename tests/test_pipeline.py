import json
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from src.dataset import (
    ScadaDataset,
    add_cyclical_features,
    build_targets,
    find_valid_windows,
    load_config,
    load_scada,
    load_scalers,
    prepare_test_data,
    project_path,
    scale_splits,
    split_chronological,
)
from src.evaluate import evaluate, verify_saved_checkpoints
from src.models import WindForecaster, load_trained_model
from src.train import select_best_by_validation


# Verify YAML config loads cleanly for single-horizon +1h forecasting.
def test_yaml_config():
    cfg = load_config()
    assert cfg["data"]["lookback_steps"] == 36
    assert cfg["data"]["horizon_steps"] == 6
    assert cfg["data"]["horizon_label"] == "+1h"
    assert cfg["model"]["bidirectional"] is False
    assert cfg["training"]["seeds"] == [42, 100]


# Check chronological splitting, train-only scaling, (36, 26) -> (1,) shapes, and +1h alignment.
def test_pipeline_and_windows():
    cfg = load_config()
    lookback = int(cfg["data"]["lookback_steps"])
    horizon_steps = int(cfg["data"]["horizon_steps"])

    df = add_cyclical_features(load_scada(cfg))
    train_df, val_df, test_df = split_chronological(df, cfg)

    assert (val_df["Timestamps"].min() - train_df["Timestamps"].max()) >= pd.Timedelta(hours=6)
    assert (test_df["Timestamps"].min() - val_df["Timestamps"].max()) >= pd.Timedelta(hours=6)

    for col in ("wind_dir_abs_sin", "wind_dir_rel_cos", "hour_sin", "doy_cos"):
        assert train_df[col].dropna().between(-1.0, 1.0).all()

    scaled = scale_splits(train_df, val_df, test_df, save=False, cfg=cfg)
    tr_x_sc, te_x_sc = scaled["train_x_scaled"], scaled["test_x_scaled"]
    tr_y, tr_y_sc, te_y_sc = scaled["train_y"], scaled["train_y_scaled"], scaled["test_y_scaled"]
    assert np.allclose(np.nanmean(tr_x_sc, axis=0), 0.0, atol=1e-5)
    assert np.allclose(np.nanstd(tr_x_sc, axis=0), 1.0, atol=1e-5)

    tr_origins = find_valid_windows(tr_x_sc, tr_y_sc, lookback, horizon_steps)
    dataset = ScadaDataset(tr_x_sc, tr_y_sc, tr_origins, lookback, horizon_steps)
    sample_x, sample_y = dataset[0]

    assert sample_x.shape == (lookback, 26)
    assert sample_y.shape == (1,)
    assert not torch.isnan(sample_x).any()
    assert not torch.isnan(sample_y).any()

    t = int(tr_origins[0])
    assert train_df["Timestamps"].iloc[t + horizon_steps] == train_df["Timestamps"].iloc[t] + pd.Timedelta(hours=1)

    y_true, y_persist = build_targets(tr_y, tr_origins[:5], horizon_steps)
    assert y_true.shape == (5,)
    assert y_persist.shape == (5,)
    assert np.isclose(y_true[0], tr_y.iloc[t + horizon_steps])
    assert np.isclose(y_persist[0], tr_y.iloc[t])

    if project_path(cfg["paths"]["x_scaler"]).exists():
        test_bundle = prepare_test_data(cfg)
        te_origins = find_valid_windows(te_x_sc, te_y_sc, lookback, horizon_steps)
        assert np.array_equal(test_bundle["test_origins"], te_origins)
        assert np.allclose(test_bundle["test_x_scaled"], te_x_sc, equal_nan=True)


# Check MAE, RMSE, Skill Score, [0, 850] clipping, unidirectional LSTM/GRU (batch, 1) output, and val selection.
def test_metrics_and_models():
    cfg = load_config()
    lookback = int(cfg["data"]["lookback_steps"])

    y_true = np.array([100.0, 300.0])
    y_persist = np.array([90.0, 50.0])

    assert evaluate(y_true, y_persist, y_persist)["Skill Score"] == 0.0
    perfect = evaluate(y_true, y_true, y_persist)
    assert perfect["MAE"] == 0.0
    assert perfect["Skill Score"] == 1.0

    clipped = evaluate(np.array([0.0, 850.0]), np.array([-25.0, 900.0]), np.array([200.0, 500.0]))
    assert clipped["MAE"] == 0.0
    assert np.isfinite(clipped["Ramp RMSE"])

    dummy_x = torch.randn(16, lookback, 26)
    for cell in ("lstm", "gru"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            single_layer = WindForecaster(26, 32, num_layers=1, output_size=1, cell_type=cell, dropout=0.2)
            assert single_layer(dummy_x).shape == (16, 1)
            assert not any("dropout option" in str(w.message) for w in caught)

        model = WindForecaster(26, int(cfg["model"]["hidden_size"]), int(cfg["model"]["num_layers"]), 1, cell_type=cell)
        assert model.rnn.bidirectional is False
        out = model(dummy_x)
        assert out.shape == (16, 1)
        assert torch.isfinite(out).all()

    best_name, best_seed, best_val = select_best_by_validation(
        pd.DataFrame({"model_name": ["LSTM", "LSTM", "GRU", "GRU"], "seed": [42, 100, 42, 100], "val_rmse": [95.0, 94.0, 92.0, 93.0]})
    )
    assert best_name == "GRU" and best_seed == 42 and best_val == 92.0


# Verify saved scalers and final_model.pt load cleanly and produce one kW prediction per input window.
def test_saved_artifacts_and_final_model():
    cfg = load_config()
    if not (project_path(cfg["paths"]["x_scaler"]).exists() and project_path(cfg["paths"]["y_scaler"]).exists()):
        pytest.skip("Saved scalers not present.")

    x_scaler, y_scaler = load_scalers(cfg)
    assert x_scaler.n_features_in_ == 26
    sample_kw = pd.DataFrame([[425.0]], columns=["Power"])
    assert np.allclose(y_scaler.inverse_transform(y_scaler.transform(sample_kw)), sample_kw.to_numpy(), atol=1e-9)

    final_ckpt = project_path(cfg["paths"]["final_model"])
    final_meta_path = project_path(cfg["paths"]["results_dir"]) / "final_model.json"
    if not (final_ckpt.exists() and final_meta_path.exists()):
        pytest.skip("Final model artifacts not trained yet.")

    meta = json.loads(final_meta_path.read_text(encoding="utf-8"))
    model = load_trained_model(
        final_ckpt,
        input_size=26,
        hidden_size=meta["hidden_size"],
        num_layers=meta["num_layers"],
        cell_type=meta["cell_type"],
        device="cpu",
    )
    dummy_x = torch.randn(4, int(cfg["data"]["lookback_steps"]), 26)
    with torch.no_grad():
        scaled_out = model(dummy_x).numpy()
    assert scaled_out.shape == (4, 1)
    kw_out = y_scaler.inverse_transform(scaled_out)[:, 0]
    assert kw_out.shape == (4,)
    assert np.isfinite(kw_out).all()

    res = verify_saved_checkpoints(cfg)
    assert np.isclose(res["MAE"], meta["test_mae"], atol=0.01)
    assert np.isclose(res["RMSE"], meta["test_rmse"], atol=0.01)
