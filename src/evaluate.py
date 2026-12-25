import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

if __package__:
    from .dataset import DatasetPipeline
else:
    from dataset import DatasetPipeline


HORIZONS = [1, 3, 6, 18, 36]
HORIZON_NAMES = ["+10m", "+30m", "+1h", "+3h", "+6h"]

MODEL_FILES = {
    "Persistence": ["results/persistence_test.npy"],
    "Ridge": ["results/ridge_test.npy"],
    "LightGBM": ["results/lightgbm_test.npy"],
    "lstm_h64": [f"results/lstm_h64_seed{s}_test.npy" for s in (42, 100, 2026)],
    "gru_h64": [f"results/gru_h64_seed{s}_test.npy" for s in (42, 100, 2026)],
    "gru_h75": [f"results/gru_h75_seed{s}_test.npy" for s in (42, 100, 2026)],
}


def run_ramp_analysis(output_csv="results/ramp_event_analysis.csv"):
    """Evaluate all 6 models on calm vs steep-ramp windows and wind-speed regimes."""
    data = DatasetPipeline().prepare_splits()
    te_o = data["te_o"]
    te_kw = data["te_y"].to_numpy()

    y_true = np.column_stack([te_kw[te_o + h] for h in HORIZONS])
    y_persist = np.column_stack([te_kw[te_o] for _ in HORIZONS])
    wind_speed = data["te_x"]["WindSpeed"].to_numpy()[te_o]

    regime_masks = {
        "Cut-in (<4 m/s)": wind_speed < 4.0,
        "Slope (4-14 m/s)": (wind_speed >= 4.0) & (wind_speed <= 14.0),
        "Rated (>14 m/s)": wind_speed > 14.0,
    }

    rows = []
    for model_name, paths in MODEL_FILES.items():
        preds_list = [np.clip(np.load(p), 0.0, 850.0) for p in paths]

        for i, h_name in enumerate(HORIZON_NAMES):
            ramp_mask = np.abs(y_true[:, i] - y_persist[:, i]) >= 150.0
            calm_mask = ~ramp_mask
            assert int(calm_mask.sum()) + int(ramp_mask.sum()) == len(y_true)

            slices = {"Calm (<150 kW)": calm_mask, "Steep Ramp (>=150 kW)": ramp_mask, **regime_masks}
            for slice_name, mask in slices.items():
                maes = [float(mean_absolute_error(y_true[mask, i], p[mask, i])) for p in preds_list]
                rmses = [float(root_mean_squared_error(y_true[mask, i], p[mask, i])) for p in preds_list]
                rows.append({
                    "Model": model_name,
                    "Horizon": h_name,
                    "Slice": slice_name,
                    "N": int(mask.sum()),
                    "MAE": round(float(np.mean(maes)), 3),
                    "RMSE": round(float(np.mean(rmses)), 3),
                })

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    result_df = pd.DataFrame(rows)
    result_df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv} ({len(result_df)} rows, n_test={len(y_true)})")
    return result_df


if __name__ == "__main__":
    df_out = run_ramp_analysis()
    summary = df_out[(df_out["Horizon"].isin(["+1h", "+6h"])) & (df_out["Slice"].isin(["Calm (<150 kW)", "Steep Ramp (>=150 kW)"]))]
    print(summary.to_string(index=False))
