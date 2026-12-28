"""1-hour-ahead evaluation metrics (MAE, RMSE, Skill Score), ramp analysis, and checkpoint checks."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import torch
from torch.utils.data import DataLoader

try:
    from .dataset import ScadaDataset, build_targets, load_config, prepare_test_data, project_path
    from .models import load_trained_model
except ImportError:
    from dataset import ScadaDataset, build_targets, load_config, prepare_test_data, project_path
    from models import load_trained_model


# Compute [0, 850] kW clipped MAE, RMSE, Persistence Skill Score, and steep wind-ramp RMSE for +1h forecasts.
def evaluate(y_true, y_pred, y_persist=None, ramp_threshold=150.0, rated_power_kw=850.0):
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    # Clip predictions to physical turbine bounds [0, 850] kW before scoring.
    y_pred = np.clip(np.asarray(y_pred, dtype=float).reshape(-1), 0.0, rated_power_kw)

    results = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
    }

    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float).reshape(-1)
        rmse_persist = float(root_mean_squared_error(y_true, y_persist))
        # Positive Skill Score (> 0) confirms the model improves over naive persistence.
        results["Skill Score"] = 1.0 - (results["RMSE"] / rmse_persist) if rmse_persist > 0 else 0.0

        ramp_mask = np.abs(y_true - y_persist) >= ramp_threshold
        results["Ramp RMSE"] = (
            float(root_mean_squared_error(y_true[ramp_mask], y_pred[ramp_mask])) if ramp_mask.any() else float("nan")
        )

    return results


# Slice +1h test errors into calm vs. steep wind-ramp (>= 150 kW) events and wind-speed regimes.
def run_ramp_analysis(cfg=None):
    cfg = cfg or load_config()
    results_dir = project_path(cfg["paths"]["results_dir"])
    horizon_steps = int(cfg["data"]["horizon_steps"])
    rated_kw = float(cfg["data"]["rated_power_kw"])
    ramp_kw = float(cfg["data"]["ramp_threshold_kw"])
    seeds = list(cfg["training"]["seeds"])

    data = prepare_test_data(cfg)
    test_origins = data["test_origins"]
    y_true, y_persist = build_targets(data["test_y"], test_origins, horizon_steps)
    wind_speed = data["test_x"]["WindSpeed"].to_numpy()[test_origins]

    model_files = {
        "Persistence": [results_dir / "persistence_test.npy"],
        "Ridge": [results_dir / "ridge_test.npy"],
        "LightGBM": [results_dir / "lightgbm_test.npy"],
        "LSTM": [results_dir / f"lstm_seed{s}_test.npy" for s in seeds],
        "GRU": [results_dir / f"gru_seed{s}_test.npy" for s in seeds],
    }

    ramp_mask = np.abs(y_true - y_persist) >= ramp_kw
    calm_mask = ~ramp_mask
    assert int(calm_mask.sum()) + int(ramp_mask.sum()) == len(y_true)

    slices = {
        "Calm (<150 kW)": calm_mask,
        "Steep Ramp (>=150 kW)": ramp_mask,
        "Cut-in (<4 m/s)": wind_speed < 4.0,
        "Slope (4-14 m/s)": (wind_speed >= 4.0) & (wind_speed <= 14.0),
        "Rated (>14 m/s)": wind_speed > 14.0,
    }

    rows = []
    for model_name, paths in model_files.items():
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing prediction file '{p}'. Run `python src/baselines.py` and `python src/train.py` first."
                )
        preds_list = [np.clip(np.load(p).reshape(-1), 0.0, rated_kw) for p in paths]

        for slice_name, mask in slices.items():
            maes = [float(mean_absolute_error(y_true[mask], p[mask])) for p in preds_list]
            rmses = [float(root_mean_squared_error(y_true[mask], p[mask])) for p in preds_list]
            rows.append({
                "Model": model_name,
                "Slice": slice_name,
                "N": int(mask.sum()),
                "MAE": round(float(np.mean(maes)), 3),
                "RMSE": round(float(np.mean(rmses)), 3),
            })

    output_csv = results_dir / "ramp_event_analysis.csv"
    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv} ({len(result_df)} rows, n_test={len(y_true)})")
    return result_df


# Reload saved scalers and final_model.pt, generate +1h test predictions, and confirm MAE and RMSE.
def verify_saved_checkpoints(cfg=None):
    cfg = cfg or load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = project_path(cfg["paths"]["results_dir"])
    final_meta_path = results_dir / "final_model.json"
    if not final_meta_path.exists():
        raise FileNotFoundError(
            f"Final model metadata not found at '{final_meta_path}'. Run `python src/train.py` first."
        )

    meta = json.loads(final_meta_path.read_text(encoding="utf-8"))
    # prepare_test_data loads saved x_scaler/y_scaler and applies training scaling to the test split.
    data = prepare_test_data(cfg)
    test_origins = data["test_origins"]
    horizon_steps = int(cfg["data"]["horizon_steps"])
    lookback = int(cfg["data"]["lookback_steps"])
    rated_kw = float(cfg["data"]["rated_power_kw"])

    test_loader = DataLoader(
        ScadaDataset(data["test_x_scaled"], data["test_y_scaled"], test_origins, lookback, horizon_steps),
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
    )

    # Load only the validation-selected final checkpoint rather than reloading every seed checkpoint.
    final_model = load_trained_model(
        project_path(cfg["paths"]["final_model"]),
        input_size=data["test_x_scaled"].shape[1],
        hidden_size=int(meta["hidden_size"]),
        num_layers=int(meta["num_layers"]),
        cell_type=meta["cell_type"],
        device=device,
    )

    preds = []
    with torch.no_grad():
        for inputs, _ in test_loader:
            preds.append(final_model(inputs.to(device)).cpu().numpy())

    # Inverse-transform (N, 1) scaled outputs back to kW and clip to physical turbine limits [0, 850] kW.
    kw_preds = np.clip(data["y_scaler"].inverse_transform(np.vstack(preds))[:, 0], 0.0, rated_kw).astype(np.float32)
    y_test, _ = build_targets(data["test_y"], test_origins, horizon_steps)
    res = evaluate(y_test, kw_preds, rated_power_kw=rated_kw)

    assert len(kw_preds) == len(y_test) and np.isfinite(kw_preds).all()
    assert np.isclose(res["MAE"], meta["test_mae"], atol=0.01), (
        f"Loaded MAE {res['MAE']:.3f} differs from saved metadata {meta['test_mae']:.3f}."
    )
    assert np.isclose(res["RMSE"], meta["test_rmse"], atol=0.01), (
        f"Loaded RMSE {res['RMSE']:.3f} differs from saved metadata {meta['test_rmse']:.3f}."
    )
    print(f"FINAL MODEL ({meta['model_name']}, seed={meta['seed']}) | Test MAE={res['MAE']:.3f} kW | Test RMSE={res['RMSE']:.3f} kW")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate 1-hour-ahead models and verify the saved final model.")
    parser.add_argument(
        "--verify-checkpoints",
        action="store_true",
        help="Reload saved scalers and final_model.pt and verify test MAE and RMSE.",
    )
    args = parser.parse_args()

    if args.verify_checkpoints:
        verify_saved_checkpoints()
    else:
        df_out = run_ramp_analysis()
        summary = df_out[df_out["Slice"].isin(["Calm (<150 kW)", "Steep Ramp (>=150 kW)"])]
        print(summary.to_string(index=False))
