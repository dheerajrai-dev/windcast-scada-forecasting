import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)


def evaluate(y_true, y_pred, y_persist=None, ramp_threshold=150.0):
    """Compute clipped [0, 850] kW MAE, RMSE, Skill Score, and ramp-event RMSE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 850.0)

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)

    results = {
        "Mean Squared Error": mse,
        "Mean Absolute Error": mae,
        "R-squared": r2,
        "Root Mean Squared Error": rmse,
    }

    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float)
        rmse_persist = root_mean_squared_error(y_true, y_persist)
        results["Persistence Skill Score"] = 1.0 - (rmse / rmse_persist) if rmse_persist > 0 else 0.0

        if y_true.ndim == 2:
            horizon_names = ["+10m", "+30m", "+1h", "+3h", "+6h"]
            per_horizon = {}
            for i, name in enumerate(horizon_names[: y_true.shape[1]]):
                h_mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
                h_rmse = root_mean_squared_error(y_true[:, i], y_pred[:, i])
                h_rmse_p = root_mean_squared_error(y_true[:, i], y_persist[:, i])
                h_skill = 1.0 - (h_rmse / h_rmse_p) if h_rmse_p > 0 else 0.0

                # Steep wind-ramp events: |actual - persistence| >= 150 kW
                ramp_mask = np.abs(y_true[:, i] - y_persist[:, i]) >= ramp_threshold
                ramp_rmse = (
                    root_mean_squared_error(y_true[ramp_mask, i], y_pred[ramp_mask, i])
                    if ramp_mask.any()
                    else float("nan")
                )
                per_horizon[name] = {
                    "MAE": h_mae,
                    "RMSE": h_rmse,
                    "Skill Score": h_skill,
                    "Ramp RMSE": ramp_rmse,
                }
            results["Per Horizon"] = per_horizon

    return results
