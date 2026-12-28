"""Train and evaluate 1-hour-ahead Persistence, Ridge, and LightGBM baselines."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

try:
    from .dataset import build_targets, load_config, prepare_splits, project_path
    from .evaluate import evaluate
except ImportError:
    from dataset import build_targets, load_config, prepare_splits, project_path
    from evaluate import evaluate


# Fit Ridge and LightGBM on the exact same training/test window origins used by LSTM and GRU.
def run_baselines(cfg=None):
    cfg = cfg or load_config()
    horizon_steps = int(cfg["data"]["horizon_steps"])
    rated_kw = float(cfg["data"]["rated_power_kw"])
    ramp_kw = float(cfg["data"]["ramp_threshold_kw"])
    results_dir = project_path(cfg["paths"]["results_dir"])

    data = prepare_splits(cfg)
    train_x_sc, test_x_sc = data["train_x_scaled"], data["test_x_scaled"]
    train_origins, test_origins = data["train_origins"], data["test_origins"]

    # Build 1D +1h targets in real kW so baseline metrics match LSTM/GRU evaluation directly.
    y_train, _ = build_targets(data["train_y"], train_origins, horizon_steps)
    y_test, y_persist = build_targets(data["test_y"], test_origins, horizon_steps)

    # Fit tabular baselines using the scaled SCADA features at forecast origin t.
    y_pred_ridge = Ridge().fit(train_x_sc[train_origins], y_train).predict(test_x_sc[test_origins])
    y_pred_lgbm = LGBMRegressor(random_state=42, verbose=-1).fit(train_x_sc[train_origins], y_train).predict(
        test_x_sc[test_origins]
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, preds in [("Persistence", y_persist), ("Ridge", y_pred_ridge), ("LightGBM", y_pred_lgbm)]:
        res = evaluate(y_test, preds, y_persist=y_persist, ramp_threshold=ramp_kw, rated_power_kw=rated_kw)
        print(f"{name:<11} MAE: {res['MAE']:.2f} | RMSE: {res['RMSE']:.2f} | Skill: {res['Skill Score']:.4f}")
        np.save(results_dir / f"{name.lower()}_test.npy", np.clip(preds, 0.0, rated_kw).astype(np.float32))
        rows.append({"Model": name, **res})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(results_dir / "baselines_test.csv", index=False)
    print(f"Saved {results_dir / 'baselines_test.csv'} and baseline .npy files")
    return out_df


if __name__ == "__main__":
    run_baselines()
