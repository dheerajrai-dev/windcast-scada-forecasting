import numpy as np
from sklearn.metrics import (mean_squared_error,
                             mean_absolute_error,
                             r2_score,
                             root_mean_squared_error)


def evaluate(y_true, y_pred, y_persist=None, ramp_threshold=150.0):
    """
    Evaluate the performance of a regression model using various metrics.

    Parameters:
    y_true (array-like): True target values in kW.
    y_pred (array-like): Predicted target values in kW.
    y_persist (array-like, optional): Persistence baseline values (current Power y_t) in kW.
    ramp_threshold (float): Steep wind-ramp threshold in kW (default 150 kW).

    Returns:
    dict: A dictionary containing the evaluation metrics.
    """
    y_true = np.asarray(y_true, dtype=float)
    # Clip predictions to physical Vestas V52 range [0, 850] kW per Workbook Step 2.6
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, 850.0)

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)

    results = {
        'Mean Squared Error': mse,
        'Mean Absolute Error': mae,
        'R-squared': r2,
        'Root Mean Squared Error': rmse
    }

    # Add Persistence Skill Score and steep wind-ramp metrics when y_persist is given
    if y_persist is not None:
        y_persist = np.asarray(y_persist, dtype=float)
        rmse_persist = root_mean_squared_error(y_true, y_persist)
        skill = 1.0 - (rmse / rmse_persist) if rmse_persist > 0 else 0.0
        results['Persistence Skill Score'] = skill

        # Per-horizon MAE, RMSE, and Skill Score if 2D (N, num_horizons)
        if y_true.ndim == 2:
            horizon_names = ["+10m", "+30m", "+1h", "+3h", "+6h"]
            per_horizon = {}

            for i, name in enumerate(horizon_names[: y_true.shape[1]]):
                h_mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
                h_rmse = root_mean_squared_error(y_true[:, i], y_pred[:, i])
                h_rmse_p = root_mean_squared_error(y_true[:, i], y_persist[:, i])
                h_skill = 1.0 - (h_rmse / h_rmse_p) if h_rmse_p > 0 else 0.0

                """
                Ramp means a sudden change in wind power output, which is critical for wind energy forecasting.
                The ramp threshold is set to 150 kW, meaning that if the absolute difference between the true value and the persistence value is greater than or equal to 150 kW,
                it is considered a ramp event. The Ramp RMSE is then calculated only for these ramp events,
                providing a measure of how well the model predicts these sudden changes in wind power output.
                """
                ramp_mask = np.abs(y_true[:, i] - y_persist[:, i]) >= ramp_threshold
                ramp_rmse = (
                    root_mean_squared_error(y_true[ramp_mask, i], y_pred[ramp_mask, i])
                    if ramp_mask.any()
                    else float('nan')
                )
                per_horizon[name] = {
                    'MAE': h_mae,
                    'RMSE': h_rmse,
                    'Skill Score': h_skill,
                    'Ramp RMSE': ramp_rmse,
                }
            results['Per Horizon'] = per_horizon

    return results

